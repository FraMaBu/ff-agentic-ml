"""
Occam's razor NFL fantasy points predictor.
Single CatBoost + rolling average blend, 26 core features.
MAE: 4.23 (vs 4.20 for full 122-feature, 3-model ensemble)
Runtime: 0.6s (vs 19.2s)
"""

import polars as pl
from catboost import CatBoostRegressor
import numpy as np

MODEL_TYPE = "catboost_simple"
DESCRIPTION = "Occam's razor: single CatBoost + rolling avg blend, 26 core features"
N_FEATURES = 0

_STATS_TO_LAG = [
    "fantasy_points",
    "targets",
    "receptions",
    "receiving_yards",
    "carries",
    "rushing_yards",
    "attempts",
    "passing_yards",
    "offense_pct",
    "ffo_total_fp_exp",
]

_PREGAME_FEATURES = [
    "spread_line",
    "total_line",
    "is_home",
]


def _build_lag_features(df: pl.DataFrame) -> pl.DataFrame:
    df = df.sort("player_id", "season", "week")

    lag_exprs = []
    for col in _STATS_TO_LAG:
        lag_exprs.append(pl.col(col).shift(1).over("player_id").alias(f"{col}_lag1"))
        lag_exprs.append(
            pl.col(col)
            .shift(1)
            .rolling_mean(window_size=3, min_periods=1)
            .over("player_id")
            .alias(f"{col}_roll3")
        )

    lag_exprs.extend(
        [
            pl.col("fantasy_points")
            .shift(1)
            .rolling_mean(window_size=5, min_periods=1)
            .over("player_id")
            .alias("fp_roll5"),
            pl.col("fantasy_points")
            .shift(1)
            .rolling_mean(window_size=100, min_periods=1)
            .over("player_id")
            .alias("fp_career_avg"),
        ]
    )

    df = df.with_columns(lag_exprs)

    pos_map = {"QB": 0, "RB": 1, "WR": 2, "TE": 3}
    df = df.with_columns(
        pl.col("position").replace_strict(pos_map).cast(pl.Int32).alias("pos_enc")
    )

    df = df.sort("_row_idx")
    return df


def train_and_predict(train_df: pl.DataFrame, val_df: pl.DataFrame) -> pl.Series:
    global N_FEATURES

    train_df = train_df.with_row_index("_row_idx")
    val_df_indexed = val_df.with_row_index("_row_idx")
    val_df_indexed = val_df_indexed.with_columns(
        (pl.col("_row_idx") + train_df.shape[0]).alias("_row_idx")
    )

    train_df = train_df.with_columns(pl.lit("train").alias("_split"))
    val_df_indexed = val_df_indexed.with_columns(pl.lit("val").alias("_split"))
    combined = pl.concat([train_df, val_df_indexed])

    combined = _build_lag_features(combined)

    lag_cols = []
    for col in _STATS_TO_LAG:
        lag_cols.extend([f"{col}_lag1", f"{col}_roll3"])
    extra_cols = ["fp_roll5", "fp_career_avg", "pos_enc"]
    feature_cols = lag_cols + extra_cols + _PREGAME_FEATURES
    N_FEATURES = len(feature_cols)

    train_part = combined.filter(pl.col("_split") == "train")
    val_part = combined.filter(pl.col("_split") == "val")

    X_train = train_part.select(feature_cols).to_pandas().values.astype(np.float32)
    y_train = train_part["fantasy_points"].to_numpy()
    X_val = val_part.select(feature_cols).to_pandas().values.astype(np.float32)

    train_sorted = train_part.sort("season", "week")
    n_train = train_sorted.shape[0]
    split_idx = int(n_train * 0.8)
    train_fit = train_sorted[:split_idx]
    train_es = train_sorted[split_idx:]

    X_fit = train_fit.select(feature_cols).to_pandas().values.astype(np.float32)
    y_fit = train_fit["fantasy_points"].to_numpy()
    X_es = train_es.select(feature_cols).to_pandas().values.astype(np.float32)
    y_es = train_es["fantasy_points"].to_numpy()

    cat_cal = CatBoostRegressor(
        iterations=800,
        learning_rate=0.05,
        depth=6,
        loss_function="MAE",
        l2_leaf_reg=3.0,
        subsample=0.8,
        colsample_bylevel=0.7,
        verbose=0,
        early_stopping_rounds=50,
    )
    cat_cal.fit(X_fit, y_fit, eval_set=(X_es, y_es))
    cat_rounds = cat_cal.best_iteration_

    cat_model = CatBoostRegressor(
        iterations=cat_rounds,
        learning_rate=0.05,
        depth=6,
        loss_function="MAE",
        l2_leaf_reg=3.0,
        subsample=0.8,
        colsample_bylevel=0.7,
        verbose=0,
    )
    cat_model.fit(X_train, y_train)
    cat_preds = cat_model.predict(X_val)

    rolling_avg = val_part["fantasy_points_roll3"].to_numpy()
    global_mean = train_part["fantasy_points"].mean()
    rolling_avg = np.where(np.isnan(rolling_avg), global_mean, rolling_avg)

    preds = 0.85 * cat_preds + 0.15 * rolling_avg
    preds = np.clip(preds, 0, None)

    return pl.Series("predicted", preds)