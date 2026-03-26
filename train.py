"""
Optimizable script — the agent modifies this file.
Experiment: 3-model ensemble with EWMA, early stopping, leak-free team/opp stats.
"""

import polars as pl
import lightgbm as lgb
import xgboost as xgb
import numpy as np
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import time
import torch
import torch.nn as nn
torch.set_num_threads(1)  # avoid thread contention on macOS

MODEL_TYPE = "lgb_cb_xgb_blend"
DESCRIPTION = "Add PyTorch MLP as 5th model (deadline-aware, trains if time allows)"
N_FEATURES = 0

ROLLING_STATS = [
    "fantasy_points", "carries", "rushing_yards", "rushing_tds",
    "targets", "receptions", "receiving_yards", "receiving_tds",
    "passing_yards", "passing_tds", "attempts", "completions",
    "offense_pct", "offense_snaps",
    "passing_epa", "rushing_epa", "receiving_epa",
    "target_share", "wopr",
]

EXTRA_ROLLING = [
    "ffo_total_fp_exp", "ffo_total_fp_diff",
    "ffo_total_yards_exp", "ffo_total_td_exp",
    "ng_separation", "ng_cushion", "ng_catch_pct", "ng_yac",
    "ng_rush_efficiency", "ng_rush_yards_over_expected",
    "ng_time_to_throw", "ng_aggressiveness",
    "pfr_rec_drops", "pfr_rush_broken_tackles",
    "pfr_times_pressured", "pfr_bad_throws",
    "racr", "pacr", "passing_cpoe",
]

OPP_STATS = [
    "opp_passing_yards", "opp_rushing_yards",
    "opp_passing_tds", "opp_rushing_tds",
    "opp_passing_epa", "opp_rushing_epa",
]

TEAM_STATS = [
    "tm_passing_yards", "tm_rushing_yards",
    "tm_passing_tds", "tm_rushing_tds",
    "tm_passing_epa", "tm_rushing_epa",
]

CONTEXT_FEATURES = ["spread_line", "total_line", "is_home"]
PLAYER_FEATURES = ["years_exp"]
WINDOWS = [3, 6]

EWMA_STATS = ["fantasy_points", "targets", "carries", "receptions",
              "passing_yards", "rushing_yards", "receiving_yards"]


def build_rolling_features(df: pl.DataFrame) -> pl.DataFrame:
    df = df.with_row_index("_orig_idx")
    df = df.sort("player_id", "season", "week")

    roll_exprs = []
    for col in ROLLING_STATS:
        if col not in df.columns:
            continue
        shifted = pl.col(col).shift(1).over("player_id")
        for w in WINDOWS:
            roll_exprs.append(
                shifted.rolling_mean(window_size=w, min_periods=1)
                .over("player_id").alias(f"roll{w}_{col}")
            )
        if col in ("fantasy_points", "targets", "carries", "receptions", "passing_yards"):
            roll_exprs.append(
                shifted.rolling_std(window_size=6, min_periods=2)
                .over("player_id").alias(f"std6_{col}")
            )

    # Rolling max/min for fantasy points
    if "fantasy_points" in df.columns:
        shifted_fp = pl.col("fantasy_points").shift(1).over("player_id")
        roll_exprs.append(
            shifted_fp.rolling_max(window_size=6, min_periods=1)
            .over("player_id").alias("max6_fantasy_points")
        )
        roll_exprs.append(
            shifted_fp.rolling_min(window_size=6, min_periods=1)
            .over("player_id").alias("min6_fantasy_points")
        )

    for col in EXTRA_ROLLING:
        if col not in df.columns:
            continue
        roll_exprs.append(
            pl.col(col).shift(1).rolling_mean(window_size=4, min_periods=1)
            .over("player_id").alias(f"roll4_{col}")
        )

    for col in ["fantasy_points", "targets", "carries", "receptions"]:
        if col in df.columns:
            roll_exprs.append(
                pl.col(col).shift(1).over("player_id").alias(f"lag1_{col}")
            )

    # EWMA features
    for col in EWMA_STATS:
        if col not in df.columns:
            continue
        roll_exprs.append(
            pl.col(col).shift(1).ewm_mean(alpha=0.3, min_periods=1)
            .over("player_id").alias(f"ewm_{col}")
        )

    df = df.with_columns(roll_exprs)

    # --- Leak-free team/opp rolling stats ---
    # Deduplicate to 1 row per (team, week) before computing rolling
    opp_cols = [c for c in OPP_STATS if c in df.columns]
    if opp_cols:
        opp_df = (
            df.select(["opponent_team", "season", "week"] + opp_cols)
            .unique(subset=["opponent_team", "season", "week"])
            .sort("opponent_team", "season", "week")
        )
        opp_roll = []
        for col in opp_cols:
            opp_roll.append(
                pl.col(col).shift(1).rolling_mean(window_size=6, min_periods=1)
                .over("opponent_team").alias(f"opp_roll6_{col}")
            )
        opp_df = opp_df.with_columns(opp_roll)
        df = df.join(
            opp_df.select(["opponent_team", "season", "week"]
                          + [f"opp_roll6_{c}" for c in opp_cols]),
            on=["opponent_team", "season", "week"], how="left",
        )

    tm_cols = [c for c in TEAM_STATS if c in df.columns]
    if tm_cols:
        tm_df = (
            df.select(["team", "season", "week"] + tm_cols)
            .unique(subset=["team", "season", "week"])
            .sort("team", "season", "week")
        )
        tm_roll = []
        for col in tm_cols:
            tm_roll.append(
                pl.col(col).shift(1).rolling_mean(window_size=4, min_periods=1)
                .over("team").alias(f"tm_roll4_{col}")
            )
        tm_df = tm_df.with_columns(tm_roll)
        df = df.join(
            tm_df.select(["team", "season", "week"]
                          + [f"tm_roll4_{c}" for c in tm_cols]),
            on=["team", "season", "week"], how="left",
        )

    df = df.sort("_orig_idx").drop("_orig_idx")
    return df


def encode_position(df: pl.DataFrame) -> pl.DataFrame:
    for pos in ["QB", "RB", "WR", "TE"]:
        df = df.with_columns(
            (pl.col("position") == pos).cast(pl.Int8).alias(f"pos_{pos}")
        )
    return df


def time_remaining(deadline: float) -> float:
    """Seconds until the deadline."""
    return deadline - time.time()


def train_and_predict(train_df: pl.DataFrame, val_df: pl.DataFrame, deadline: float) -> pl.Series:
    global N_FEATURES

    train_tagged = train_df.with_columns(pl.lit("train").alias("_split"))
    val_tagged = val_df.with_columns(pl.lit("val").alias("_split"))
    combined = pl.concat([train_tagged, val_tagged])

    combined = build_rolling_features(combined)
    combined = encode_position(combined)
    combined = combined.with_columns(
        pl.col("depth_team").cast(pl.Float32).fill_null(3.0).alias("depth_num"),
        pl.col("week").cast(pl.Float32).alias("week_num"),
    )

    roll_cols = [c for c in combined.columns
                 if c.startswith(("roll", "std6_", "lag1_", "opp_roll", "tm_roll",
                                  "ewm_", "max6_", "min6_"))]
    pos_cols = [f"pos_{p}" for p in ["QB", "RB", "WR", "TE"]]
    feature_cols = roll_cols + CONTEXT_FEATURES + PLAYER_FEATURES + pos_cols + ["depth_num", "week_num"]

    n_train = len(train_df)
    train_data = combined.head(n_train)
    val_data = combined.tail(len(val_df))

    X_train = train_data.select(feature_cols).to_numpy().astype(np.float32)
    y_train = train_data["fantasy_points"].to_numpy().astype(np.float32)
    X_val = val_data.select(feature_cols).to_numpy().astype(np.float32)

    N_FEATURES = len(feature_cols)

    X_train_clean = np.nan_to_num(X_train, nan=0.0)
    X_val_clean = np.nan_to_num(X_val, nan=0.0)

    # Early stopping split
    n_es = int(len(X_train) * 0.2)
    dtrain_es = lgb.Dataset(X_train[:-n_es], label=y_train[:-n_es],
                            feature_name=feature_cols, free_raw_data=False)
    dval_es = lgb.Dataset(X_train[-n_es:], label=y_train[-n_es:],
                          feature_name=feature_cols, free_raw_data=False)

    BUFFER_S = 10  # seconds reserved for prediction + blending
    model_preds = []  # list of (name, predictions) for adaptive blending

    # --- LightGBM (ES + full retrain) ---
    if time_remaining(deadline) > BUFFER_S:
        lgb_params = {"objective": "mae", "metric": "mae", "learning_rate": 0.03,
                      "num_leaves": 63, "min_child_samples": 30, "subsample": 0.8,
                      "colsample_bytree": 0.7, "reg_alpha": 0.1, "reg_lambda": 1.0, "verbose": -1}
        lgb_es = lgb.train(lgb_params, dtrain_es, num_boost_round=1500,
                           valid_sets=[dval_es],
                           callbacks=[lgb.early_stopping(50, verbose=False)])
        dtrain_full = lgb.Dataset(X_train, label=y_train,
                                  feature_name=feature_cols, free_raw_data=False)
        lgb_model = lgb.train(lgb_params, dtrain_full, num_boost_round=lgb_es.best_iteration)
        model_preds.append(("lgb", lgb_model.predict(X_val)))

    # --- CatBoost (ES + full retrain) ---
    if time_remaining(deadline) > BUFFER_S:
        cb_es = CatBoostRegressor(
            iterations=1000, learning_rate=0.05, depth=6,
            loss_function="MAE", verbose=0, early_stopping_rounds=50,
        )
        cb_es.fit(X_train_clean[:-n_es], y_train[:-n_es],
                  eval_set=(X_train_clean[-n_es:], y_train[-n_es:]))
        cb_model = CatBoostRegressor(
            iterations=cb_es.best_iteration_, learning_rate=0.05, depth=6,
            loss_function="MAE", verbose=0,
        )
        cb_model.fit(X_train_clean, y_train)
        model_preds.append(("cb", cb_model.predict(X_val_clean)))

    # --- XGBoost (ES + full retrain) ---
    if time_remaining(deadline) > BUFFER_S:
        dtrain_xgb_es = xgb.DMatrix(X_train_clean[:-n_es], label=y_train[:-n_es],
                                     feature_names=feature_cols)
        dval_xgb_es = xgb.DMatrix(X_train_clean[-n_es:], label=y_train[-n_es:],
                                   feature_names=feature_cols)
        xgb_es = xgb.train(
            {"objective": "reg:absoluteerror", "eval_metric": "mae",
             "learning_rate": 0.05, "max_depth": 6, "subsample": 0.8,
             "colsample_bytree": 0.7, "verbosity": 0},
            dtrain_xgb_es, num_boost_round=1000,
            evals=[(dval_xgb_es, "val")],
            early_stopping_rounds=50, verbose_eval=False,
        )
        dtrain_xgb_full = xgb.DMatrix(X_train_clean, label=y_train,
                                       feature_names=feature_cols)
        dtest_xgb = xgb.DMatrix(X_val_clean, feature_names=feature_cols)
        xgb_model = xgb.train(
            {"objective": "reg:absoluteerror", "eval_metric": "mae",
             "learning_rate": 0.05, "max_depth": 6, "subsample": 0.8,
             "colsample_bytree": 0.7, "verbosity": 0},
            dtrain_xgb_full, num_boost_round=xgb_es.best_iteration,
        )
        model_preds.append(("xgb", xgb_model.predict(dtest_xgb)))

    # --- Ridge (fast, always fits) ---
    if time_remaining(deadline) > BUFFER_S:
        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_train_clean)
        X_val_scaled = scaler.transform(X_val_clean)
        ridge = Ridge(alpha=10.0)
        ridge.fit(X_tr_scaled, y_train)
        model_preds.append(("ridge", ridge.predict(X_val_scaled)))

    # --- PyTorch MLP (trains if time allows, ~60-90s on CPU) ---
    if time_remaining(deadline) > 60:
        scaler_mlp = StandardScaler()
        X_tr_mlp = scaler_mlp.fit_transform(X_train_clean).astype(np.float32)
        X_val_mlp = scaler_mlp.transform(X_val_clean).astype(np.float32)

        n_feat = X_tr_mlp.shape[1]
        mlp = nn.Sequential(
            nn.Linear(n_feat, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(64, 1),
        )
        optimizer = torch.optim.Adam(mlp.parameters(), lr=0.001, weight_decay=1e-4)
        X_tensor = torch.from_numpy(X_tr_mlp)
        y_tensor = torch.from_numpy(y_train).unsqueeze(1)

        mlp.train()
        batch_size = 512
        # Train until we've used half the remaining time
        mlp_deadline = time.time() + (time_remaining(deadline) - BUFFER_S) * 0.8
        epoch = 0
        while time.time() < mlp_deadline and epoch < 100:
            perm = torch.randperm(len(X_tensor))
            for i in range(0, len(X_tensor), batch_size):
                idx = perm[i:i+batch_size]
                pred = mlp(X_tensor[idx])
                loss = nn.functional.l1_loss(pred, y_tensor[idx])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            epoch += 1

        mlp.eval()
        with torch.no_grad():
            mlp_preds = mlp(torch.from_numpy(X_val_mlp)).squeeze().numpy()
        model_preds.append(("mlp", mlp_preds))

    # --- Adaptive blend: weight by model type, normalize to sum=1 ---
    MODEL_WEIGHTS = {"lgb": 0.3, "cb": 0.3, "xgb": 0.3, "ridge": 0.1, "mlp": 0.15}
    assert len(model_preds) > 0, "No models completed before deadline"
    total_w = sum(MODEL_WEIGHTS[name] for name, _ in model_preds)
    preds = sum(MODEL_WEIGHTS[name] / total_w * p for name, p in model_preds)

    return pl.Series("predicted", preds)
