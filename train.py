"""
Optimizable script — the agent modifies this file.
LightGBM with lagged stats, preserving val_df row order.
"""

import polars as pl
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor
from scipy.optimize import minimize
import numpy as np

MODEL_TYPE = "lgbm_xgb_cat_rolling"
DESCRIPTION = "Position-specific blend weights optimized per position on holdout"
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

    # Interaction features: opportunity * game context
    df = df.with_columns([
        # Rolling FP adjusted by game total (high-scoring games)
        (pl.col("fantasy_points_roll3") * pl.col("total_line")).alias("fp_roll3_x_total"),
        # Target share * game total (opportunity in high-scoring games)
        (pl.col("target_share_roll3") * pl.col("total_line")).alias("tgt_share_x_total"),
        # Snap pct * spread (featured player on favored team)
        (pl.col("offense_pct_roll3") * pl.col("spread_line")).alias("snaps_x_spread"),
        # FP trend: lag1 - roll3 (is player trending up or down?)
        (pl.col("fantasy_points_lag1") - pl.col("fantasy_points_roll3")).alias("fp_trend"),
        # FP relative to career avg
        (pl.col("fantasy_points_roll3") - pl.col("fp_career_avg")).alias("fp_vs_career"),
        # Opponent defense quality interaction
        (pl.col("fantasy_points_roll3") * pl.col("opp_passing_epa_roll3")).alias("fp_x_opp_pass_epa"),
    ])

    df = df.sort("_row_idx")
    return df


def _build_matchup_features(df: pl.DataFrame) -> pl.DataFrame:
    """Compute opponent-position matchup features: FP allowed by defense to position."""
    matchup = (
        df.group_by(["opponent_team", "position", "season", "week"])
        .agg(pl.col("fantasy_points").mean().alias("def_fp_allowed"))
        .sort("opponent_team", "position", "season", "week")
    )

    matchup = matchup.with_columns([
        pl.col("def_fp_allowed").shift(1)
        .rolling_mean(window_size=3, min_periods=1)
        .over(["opponent_team", "position"])
        .alias("opp_fp_allowed_roll3"),
        pl.col("def_fp_allowed").shift(1)
        .over(["opponent_team", "position"])
        .alias("opp_fp_allowed_lag1"),
    ])

    matchup = matchup.select([
        "opponent_team", "position", "season", "week",
        "opp_fp_allowed_roll3", "opp_fp_allowed_lag1",
    ])

    df = df.join(matchup, on=["opponent_team", "position", "season", "week"], how="left")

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
    combined = _build_matchup_features(combined)

    lag_cols = []
    for col in _STATS_TO_LAG:
        lag_cols.extend([f"{col}_lag1", f"{col}_roll3"])
    interaction_cols = [
        "fp_roll3_x_total", "tgt_share_x_total", "snaps_x_spread",
        "fp_trend", "fp_vs_career", "fp_x_opp_pass_epa",
    ]
    matchup_cols = ["opp_fp_allowed_roll3", "opp_fp_allowed_lag1"]
    extra_cols = ["fp_roll5", "fp_std3", "fp_career_avg", "pos_enc", "depth_enc", "is_injured"] + interaction_cols + matchup_cols
    feature_cols = lag_cols + extra_cols + _PREGAME_FEATURES
    N_FEATURES = len(feature_cols)

    train_part = combined.filter(pl.col("_split") == "train")
    val_part = combined.filter(pl.col("_split") == "val")

    X_train = train_part.select(feature_cols).to_pandas()
    y_train = train_part["fantasy_points"].to_numpy()
    X_val = val_part.select(feature_cols).to_pandas()

    # Use last 20% of training data (by time) as early stopping holdout
    train_sorted = train_part.sort("season", "week")
    n_train = train_sorted.shape[0]
    split_idx = int(n_train * 0.8)
    train_fit = train_sorted[:split_idx]
    train_es = train_sorted[split_idx:]

    X_fit = train_fit.select(feature_cols).to_pandas()
    y_fit = train_fit["fantasy_points"].to_numpy()
    X_es = train_es.select(feature_cols).to_pandas()
    y_es = train_es["fantasy_points"].to_numpy()

    # --- Phase 1: Calibrate rounds on 80/20 split ---
    lgb_params = {
        "objective": "mae", "metric": "mae", "learning_rate": 0.03,
        "num_leaves": 127, "min_child_samples": 25, "feature_fraction": 0.6,
        "bagging_fraction": 0.7, "bagging_freq": 5,
        "lambda_l1": 0.05, "lambda_l2": 0.1, "verbose": -1,
    }
    xgb_params = {
        "objective": "reg:absoluteerror", "eval_metric": "mae",
        "learning_rate": 0.03, "max_depth": 6, "subsample": 0.8,
        "colsample_bytree": 0.7, "reg_alpha": 0.1, "reg_lambda": 0.1,
        "verbosity": 0,
    }

    dtrain_es = lgb.Dataset(X_fit, label=y_fit)
    dval_es = lgb.Dataset(X_es, label=y_es, reference=dtrain_es)
    callbacks = [lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)]
    lgb_cal = lgb.train(lgb_params, dtrain_es, num_boost_round=2000,
                        valid_sets=[dval_es], callbacks=callbacks)
    lgb_rounds = lgb_cal.best_iteration

    dxgb_fit = xgb.DMatrix(X_fit, label=y_fit)
    dxgb_es = xgb.DMatrix(X_es, label=y_es)
    xgb_cal = xgb.train(xgb_params, dxgb_fit, num_boost_round=1500,
                         evals=[(dxgb_es, "val")],
                         early_stopping_rounds=50, verbose_eval=False)
    xgb_rounds = xgb_cal.best_iteration

    X_fit_np = X_fit.values.astype(np.float32)
    X_es_np = X_es.values.astype(np.float32)
    cat_cal = CatBoostRegressor(
        iterations=800, learning_rate=0.05, depth=6,
        loss_function="MAE", l2_leaf_reg=3.0, subsample=0.8,
        colsample_bylevel=0.7, verbose=0, early_stopping_rounds=50,
    )
    cat_cal.fit(X_fit_np, y_fit, eval_set=(X_es_np, y_es))
    cat_rounds = cat_cal.best_iteration_

    lgb_es_pred = lgb_cal.predict(X_es)
    xgb_es_pred = xgb_cal.predict(dxgb_es)
    cat_es_pred = cat_cal.predict(X_es_np)
    roll_es = train_es["fantasy_points_roll3"].to_numpy()
    global_mean = train_part["fantasy_points"].mean()
    roll_es = np.where(np.isnan(roll_es), global_mean, roll_es)
    pos_es = train_es["pos_enc"].to_numpy()

    pos_weights = {}
    for pos in [0, 1, 2, 3]:
        mask = pos_es == pos
        if mask.sum() < 20:
            pos_weights[pos] = np.array([0.3, 0.3, 0.25, 0.15])
            continue

        def mae_pos(w, m=mask):
            w = np.abs(w) / np.abs(w).sum()
            blend = w[0]*lgb_es_pred[m] + w[1]*xgb_es_pred[m] + w[2]*cat_es_pred[m] + w[3]*roll_es[m]
            return np.abs(blend - y_es[m]).mean()

        res = minimize(mae_pos, x0=[0.3, 0.3, 0.25, 0.15], method="Nelder-Mead")
        pos_weights[pos] = np.abs(res.x) / np.abs(res.x).sum()

    dtrain_full = lgb.Dataset(X_train, label=y_train)
    lgb_model = lgb.train(lgb_params, dtrain_full, num_boost_round=lgb_rounds)
    lgb_preds = lgb_model.predict(X_val)

    dxgb_full = xgb.DMatrix(X_train, label=y_train)
    dxgb_val = xgb.DMatrix(X_val)
    xgb_model = xgb.train(xgb_params, dxgb_full, num_boost_round=xgb_rounds)
    xgb_preds = xgb_model.predict(dxgb_val)

    X_train_np = X_train.values.astype(np.float32)
    X_val_np = X_val.values.astype(np.float32)
    cat_model = CatBoostRegressor(
        iterations=cat_rounds, learning_rate=0.05, depth=6,
        loss_function="MAE", l2_leaf_reg=3.0, subsample=0.8,
        colsample_bylevel=0.7, verbose=0,
    )
    cat_model.fit(X_train_np, y_train)
    cat_preds = cat_model.predict(X_val_np)

    rolling_avg = val_part["fantasy_points_roll3"].to_numpy()
    rolling_avg = np.where(np.isnan(rolling_avg), global_mean, rolling_avg)

    pos_val = val_part["pos_enc"].to_numpy()
    preds = np.zeros(len(lgb_preds))
    for pos in [0, 1, 2, 3]:
        mask = pos_val == pos
        w = pos_weights[pos]
        preds[mask] = w[0]*lgb_preds[mask] + w[1]*xgb_preds[mask] + w[2]*cat_preds[mask] + w[3]*rolling_avg[mask]
    preds = np.clip(preds, 0, None)

    return pl.Series("predicted", preds)
