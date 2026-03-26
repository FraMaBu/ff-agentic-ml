"""
Optimizable script — the agent modifies this file.
Experiment: LightGBM with multi-window rolling stats, variance, opponent stats, and FFO.
"""

import polars as pl
import lightgbm as lgb
import numpy as np

MODEL_TYPE = "lightgbm"
DESCRIPTION = "LightGBM: multi-window rolling + variance + opponent + FFO features"
N_FEATURES = 0

# Core player stats for rolling features
ROLLING_STATS = [
    "fantasy_points", "carries", "rushing_yards", "rushing_tds",
    "targets", "receptions", "receiving_yards", "receiving_tds",
    "passing_yards", "passing_tds", "attempts", "completions",
    "offense_pct", "offense_snaps",
    "passing_epa", "rushing_epa", "receiving_epa",
    "target_share", "wopr",
]

# Additional stats for single-window rolling
EXTRA_ROLLING = [
    "ffo_total_fp_exp", "ffo_total_fp_diff",
    "ffo_total_yards_exp", "ffo_total_td_exp",
    "ng_separation", "ng_cushion", "ng_catch_pct", "ng_yac",
    "ng_rush_efficiency", "ng_rush_yards_over_expected",
    "ng_time_to_throw", "ng_aggressiveness",
    "pfr_rec_drops", "pfr_rush_broken_tackles",
    "pfr_times_pressured", "pfr_bad_throws",
]

# Pre-game context features
CONTEXT_FEATURES = ["spread_line", "total_line", "is_home"]

# Static player features
PLAYER_FEATURES = ["years_exp"]

WINDOWS = [3, 6]


def build_rolling_features(df: pl.DataFrame) -> pl.DataFrame:
    """Compute per-player rolling stats with multiple windows, shifted to avoid leakage."""
    df = df.with_row_index("_orig_idx")
    df = df.sort("player_id", "season", "week")

    roll_exprs = []

    # Multi-window rolling means for core stats
    for col in ROLLING_STATS:
        if col not in df.columns:
            continue
        shifted = pl.col(col).shift(1).over("player_id")
        for w in WINDOWS:
            roll_exprs.append(
                shifted
                .rolling_mean(window_size=w, min_periods=1)
                .over("player_id")
                .alias(f"roll{w}_{col}")
            )
        # Rolling std for key stats (variance signal)
        if col in ("fantasy_points", "targets", "carries", "receptions", "passing_yards"):
            roll_exprs.append(
                shifted
                .rolling_std(window_size=6, min_periods=2)
                .over("player_id")
                .alias(f"std6_{col}")
            )

    # Single-window rolling for extra stats
    for col in EXTRA_ROLLING:
        if col not in df.columns:
            continue
        roll_exprs.append(
            pl.col(col)
            .shift(1)
            .rolling_mean(window_size=4, min_periods=1)
            .over("player_id")
            .alias(f"roll4_{col}")
        )

    # Last-week value (momentum signal)
    for col in ["fantasy_points", "targets", "carries", "receptions"]:
        if col in df.columns:
            roll_exprs.append(
                pl.col(col).shift(1).over("player_id").alias(f"lag1_{col}")
            )

    df = df.with_columns(roll_exprs)
    df = df.sort("_orig_idx").drop("_orig_idx")
    return df


def encode_position(df: pl.DataFrame) -> pl.DataFrame:
    for pos in ["QB", "RB", "WR", "TE"]:
        df = df.with_columns(
            (pl.col("position") == pos).cast(pl.Int8).alias(f"pos_{pos}")
        )
    return df


def train_and_predict(train_df: pl.DataFrame, val_df: pl.DataFrame) -> pl.Series:
    global N_FEATURES

    # Tag and combine
    train_tagged = train_df.with_columns(pl.lit("train").alias("_split"))
    val_tagged = val_df.with_columns(pl.lit("val").alias("_split"))
    combined = pl.concat([train_tagged, val_tagged])

    # Build features
    combined = build_rolling_features(combined)
    combined = encode_position(combined)

    # Collect all generated feature columns
    roll_cols = [c for c in combined.columns if c.startswith(("roll", "std6_", "lag1_"))]
    pos_cols = [f"pos_{p}" for p in ["QB", "RB", "WR", "TE"]]
    feature_cols = roll_cols + CONTEXT_FEATURES + PLAYER_FEATURES + pos_cols

    # Split back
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

    preds = model.predict(X_val)
    return pl.Series("predicted", preds)
