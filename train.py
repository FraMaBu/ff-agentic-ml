"""
Optimizable script — the agent modifies this file.
LightGBM with lagged stats, preserving val_df row order.
"""

import polars as pl
import lightgbm as lgb
import numpy as np

MODEL_TYPE = "lightgbm"
DESCRIPTION = "LightGBM: expanded lagged stats (NGS, PFR, team) + injury + depth chart"
N_FEATURES = 0

_STATS_TO_LAG = [
    "fantasy_points",
    "targets", "receptions", "receiving_yards", "receiving_tds",
    "carries", "rushing_yards", "rushing_tds",
    "attempts", "completions", "passing_yards", "passing_tds",
    "offense_pct", "offense_snaps",
    "target_share", "wopr", "air_yards_share",
    "receiving_air_yards", "receiving_yards_after_catch",
    "passing_air_yards", "passing_yards_after_catch",
    "receiving_epa", "rushing_epa", "passing_epa",
    "ffo_total_fp_exp", "ffo_total_fp_diff",
    "ffo_total_yards_exp", "ffo_total_td_exp",
    # Next Gen Stats
    "ng_separation", "ng_cushion", "ng_catch_pct", "ng_yac",
    "ng_rush_efficiency", "ng_rush_yards_over_expected",
    "ng_time_to_throw", "ng_aggressiveness",
    # PFR advanced
    "pfr_rec_drops", "pfr_rec_rating",
    "pfr_rush_broken_tackles", "pfr_rush_ybc_avg", "pfr_rush_yac_avg",
    "pfr_passing_drops", "pfr_bad_throws", "pfr_times_pressured",
    # Team stats
    "tm_passing_yards", "tm_rushing_yards", "tm_passing_epa", "tm_rushing_epa",
    "opp_passing_yards", "opp_rushing_yards", "opp_passing_epa", "opp_rushing_epa",
]

_PREGAME_FEATURES = [
    "spread_line", "total_line", "is_home",
    "years_exp",
]

_CATEGORICAL_FEATURES = [
    "pos_enc", "depth_enc",
]


def _build_lag_features(df: pl.DataFrame) -> pl.DataFrame:
    """Build lag features per player. df must have _row_idx to restore order."""
    df = df.sort("player_id", "season", "week")

    lag_exprs = []
    for col in _STATS_TO_LAG:
        lag_exprs.append(
            pl.col(col).shift(1).over("player_id").alias(f"{col}_lag1")
        )
        lag_exprs.append(
            pl.col(col).shift(1).rolling_mean(window_size=3, min_periods=1)
            .over("player_id").alias(f"{col}_roll3")
        )

    lag_exprs.extend([
        pl.col("fantasy_points").shift(1).rolling_mean(window_size=5, min_periods=1)
        .over("player_id").alias("fp_roll5"),
        pl.col("fantasy_points").shift(1).rolling_std(window_size=3, min_periods=2)
        .over("player_id").alias("fp_std3"),
        pl.col("fantasy_points").shift(1).rolling_mean(window_size=100, min_periods=1)
        .over("player_id").alias("fp_career_avg"),
    ])

    df = df.with_columns(lag_exprs)

    pos_map = {"QB": 0, "RB": 1, "WR": 2, "TE": 3}
    df = df.with_columns(
        pl.col("position").replace_strict(pos_map).cast(pl.Int32).alias("pos_enc")
    )

    # Depth chart position as numeric (1=starter, higher=backup)
    df = df.with_columns(
        pl.col("dc_depth_position").cast(pl.Float64, strict=False).fill_null(4.0).alias("depth_enc")
    )

    # Injury indicator (1 if any injury report status)
    df = df.with_columns(
        pl.col("inj_report_status").is_not_null().cast(pl.Int32).alias("is_injured")
    )

    # Restore original row order
    df = df.sort("_row_idx")
    return df


def train_and_predict(train_df: pl.DataFrame, val_df: pl.DataFrame) -> pl.Series:
    global N_FEATURES

    # Add row indices to preserve original ordering
    train_df = train_df.with_row_index("_row_idx")
    val_df_indexed = val_df.with_row_index("_row_idx")
    # Offset val indices to avoid collision
    val_df_indexed = val_df_indexed.with_columns(
        (pl.col("_row_idx") + train_df.shape[0]).alias("_row_idx")
    )

    train_df = train_df.with_columns(pl.lit("train").alias("_split"))
    val_df_indexed = val_df_indexed.with_columns(pl.lit("val").alias("_split"))
    combined = pl.concat([train_df, val_df_indexed])

    combined = _build_lag_features(combined)

    # Feature columns
    lag_cols = []
    for col in _STATS_TO_LAG:
        lag_cols.extend([f"{col}_lag1", f"{col}_roll3"])
    extra_cols = ["fp_roll5", "fp_std3", "fp_career_avg", "pos_enc", "depth_enc", "is_injured"]
    feature_cols = lag_cols + extra_cols + _PREGAME_FEATURES
    N_FEATURES = len(feature_cols)

    train_part = combined.filter(pl.col("_split") == "train")
    val_part = combined.filter(pl.col("_split") == "val")

    X_train = train_part.select(feature_cols).to_pandas()
    y_train = train_part["fantasy_points"].to_numpy()
    X_val = val_part.select(feature_cols).to_pandas()

    dtrain = lgb.Dataset(X_train, label=y_train)

    params = {
        "objective": "mae",
        "metric": "mae",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 30,
        "feature_fraction": 0.7,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "lambda_l1": 0.1,
        "lambda_l2": 0.1,
        "verbose": -1,
    }

    model = lgb.train(params, dtrain, num_boost_round=500)

    preds = model.predict(X_val)
    preds = np.clip(preds, 0, None)

    return pl.Series("predicted", preds)
