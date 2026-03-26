"""
Optimizable script — the agent modifies this file.
Experiment: LightGBM with rolling stats + game context, with proper row ordering.
"""

import polars as pl
import lightgbm as lgb
import numpy as np

MODEL_TYPE = "lightgbm"
DESCRIPTION = "LightGBM: rolling stats + game context, fixed row ordering"
N_FEATURES = 0

# Stats to compute rolling averages for
ROLLING_STATS = [
    "fantasy_points", "carries", "rushing_yards", "rushing_tds",
    "targets", "receptions", "receiving_yards", "receiving_tds",
    "passing_yards", "passing_tds", "attempts", "completions",
    "offense_pct", "offense_snaps",
    "passing_epa", "rushing_epa", "receiving_epa",
    "target_share", "wopr",
]

# Pre-game context features (known before kickoff)
CONTEXT_FEATURES = ["spread_line", "total_line", "is_home"]

# Static player features
PLAYER_FEATURES = ["years_exp"]

WINDOW = 4


def build_rolling_features(df: pl.DataFrame) -> pl.DataFrame:
    """Compute per-player rolling averages of key stats, shifted to avoid leakage."""
    roll_exprs = []
    for col in ROLLING_STATS:
        if col in df.columns:
            roll_exprs.append(
                pl.col(col)
                .shift(1)
                .rolling_mean(window_size=WINDOW, min_periods=1)
                .over("player_id")
                .alias(f"roll_{col}")
            )
    # Need to sort by player/time for rolling to be correct, but preserve original order
    df = df.with_row_index("_orig_idx")
    df = df.sort("player_id", "season", "week")
    df = df.with_columns(roll_exprs)
    df = df.sort("_orig_idx").drop("_orig_idx")
    return df


def encode_position(df: pl.DataFrame) -> pl.DataFrame:
    """One-hot encode position."""
    for pos in ["QB", "RB", "WR", "TE"]:
        df = df.with_columns(
            (pl.col("position") == pos).cast(pl.Int8).alias(f"pos_{pos}")
        )
    return df


def train_and_predict(train_df: pl.DataFrame, val_df: pl.DataFrame) -> pl.Series:
    global N_FEATURES

    # Tag splits, preserving original order
    train_tagged = train_df.with_columns(pl.lit("train").alias("_split"))
    val_tagged = val_df.with_columns(pl.lit("val").alias("_split"))
    combined = pl.concat([train_tagged, val_tagged])

    # Build features (rolling preserves original row order)
    combined = build_rolling_features(combined)
    combined = encode_position(combined)

    # Define feature columns
    roll_cols = [f"roll_{c}" for c in ROLLING_STATS if f"roll_{c}" in combined.columns]
    pos_cols = [f"pos_{p}" for p in ["QB", "RB", "WR", "TE"]]
    feature_cols = roll_cols + CONTEXT_FEATURES + PLAYER_FEATURES + pos_cols

    # Split back (order preserved since we didn't re-sort)
    n_train = len(train_df)
    train_data = combined.head(n_train)
    val_data = combined.tail(len(val_df))

    # Prepare arrays
    X_train = train_data.select(feature_cols).to_numpy().astype(np.float32)
    y_train = train_data["fantasy_points"].to_numpy().astype(np.float32)
    X_val = val_data.select(feature_cols).to_numpy().astype(np.float32)

    N_FEATURES = len(feature_cols)

    # Train LightGBM
    dtrain = lgb.Dataset(X_train, label=y_train, feature_name=feature_cols, free_raw_data=False)

    params = {
        "objective": "mae",
        "metric": "mae",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 50,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "verbose": -1,
    }

    model = lgb.train(params, dtrain, num_boost_round=500)

    # Predict — val_data is in same order as val_df
    preds = model.predict(X_val)
    return pl.Series("predicted", preds)
