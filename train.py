"""
Optimizable script — the agent modifies this file.

Pareto approach: ONE small LightGBM over a compact set of lagged,
leakage-safe features, trained with an L1 (absolute-error) loss to match
the MAE metric.

What carries the weight (learned from feature importances + ablations):
  - recent form        : rolling mean of past fantasy_points (windows 3 & 8)
  - opportunity/volume : lagged targets, carries, snaps, shares, expected-FP
  - efficiency         : lagged EPA (rush/rec/pass)
  - game environment   : vegas total/spread, home, experience, week
  - baseline level     : career-to-date means of the most stable signals

Deliberately omitted (measured as dead weight or harmful):
  - lagged TD counts & position one-hot encodings  -> ~zero importance
  - per-position models                            -> worse (pooling helps)
The single biggest lever was the loss: L1 beats L2 by ~0.24 MAE here,
because weekly fantasy points are right-skewed and MAE rewards the median.

Leakage safety: every player-stat feature is shift(1)-ed and rolled over
PAST games only; no raw current-week stat is ever used. Context features
(vegas, home, week, experience) are all known before kickoff. LightGBM
handles missing history (rookies / first games) natively as NaN.
"""

import polars as pl
import numpy as np
import lightgbm as lgb

MODEL_TYPE = "lightgbm"
DESCRIPTION = "exp8 + subsample=1.0 (no row bagging; more stable on ~16k rows) -> ~4.20"

WINDOWS = [3, 8]

# Stats summarised as rolling means of PAST games (recent form / role / efficiency).
ROLL_COLS = [
    "fantasy_points", "ffo_total_fp_exp", "ffo_total_yards_exp",
    "targets", "carries", "receptions",
    "offense_pct", "offense_snaps", "target_share", "wopr", "air_yards_share",
    "receiving_yards", "rushing_yards", "passing_yards",
    "passing_epa", "rushing_epa", "receiving_epa",
    "completions", "attempts",
]
# Stable talent/role signals also summarised as career-to-date means.
CAREER_COLS = ["fantasy_points", "ffo_total_fp_exp", "offense_pct", "target_share", "wopr"]
# Current-SEASON expanding means: catch role/team changes & breakouts that the
# career mean blurs (resets each season). Robustly worth ~0.02 MAE.
SEASON_COLS = ["fantasy_points", "ffo_total_fp_exp", "offense_pct", "target_share"]
# More current-season expanding means, on volume signals.
SEASON2_COLS = ["carries", "targets", "offense_snaps", "wopr"]
# PREVIOUS-season full averages, joined as a stable prior (strong early-season).
PREV_COLS = ["fantasy_points", "ffo_total_fp_exp", "offense_pct", "target_share"]
# Known-before-kickoff context (no leakage).
CONTEXT_COLS = ["is_home", "spread_line", "total_line", "years_exp", "week"]


def _build_features(combined: pl.DataFrame) -> pl.DataFrame:
    combined = combined.sort("player_id", "season", "week")
    exprs = []
    for w in WINDOWS:
        for c in ROLL_COLS:
            exprs.append(
                pl.col(c).shift(1).rolling_mean(window_size=w, min_samples=1)
                .over("player_id").alias(f"r{w}_{c}")
            )
    for c in CAREER_COLS:
        # window 100 w/ min_samples=1 == expanding (career-to-date) mean here.
        exprs.append(
            pl.col(c).shift(1).rolling_mean(window_size=100, min_samples=1)
            .over("player_id").alias(f"car_{c}")
        )
    for c in SEASON_COLS:
        # expanding mean within the current season only (resets each season).
        exprs.append(
            pl.col(c).shift(1).rolling_mean(window_size=100, min_samples=1)
            .over(["player_id", "season"]).alias(f"szn_{c}")
        )
    for c in SEASON2_COLS:
        exprs.append(
            pl.col(c).shift(1).rolling_mean(window_size=100, min_samples=1)
            .over(["player_id", "season"]).alias(f"szn2_{c}")
        )
    # how many games this player has already played this season (0-indexed):
    # tells the model how reliable the within-season means are.
    exprs.append(
        pl.int_range(0, pl.len()).over(["player_id", "season"]).cast(pl.Float64).alias("games_szn")
    )
    combined = combined.with_columns(exprs)

    # Pre-game role / injury signals (all known before kickoff, no leakage):
    #   depth_team_n   : 1 = starter, 2/3 = backup (string -> numeric)
    #   inj_pract_n    : 0 full/none, 1 limited, 2 did-not-practice (workload risk)
    #   inj_report_flag: on the official game-status report at all
    combined = combined.with_columns([
        pl.col("depth_team").cast(pl.Float64, strict=False).alias("depth_team_n"),
        pl.when(pl.col("inj_practice_status").str.contains("Did Not")).then(2.0)
          .when(pl.col("inj_practice_status").str.contains("Limited")).then(1.0)
          .otherwise(0.0).alias("inj_pract_n"),
        pl.col("inj_report_status").is_not_null().cast(pl.Float64).alias("inj_report_flag"),
    ])

    # Previous-season averages joined onto the current season (season+1 key).
    # A completed prior season is fully known before this season -> no leakage.
    psa = (
        combined.group_by(["player_id", "season"])
        .agg([pl.col(c).mean().alias(f"prev_{c}") for c in PREV_COLS])
        .with_columns((pl.col("season") + 1).alias("season"))
    )
    combined = combined.join(psa, on=["player_id", "season"], how="left")

    # Opponent-defense matchup: fantasy points this defense allows to this
    # position. Per-game total (dg) -> season-to-date expanding mean (lagged,
    # so current week is excluded) and previous-season mean. Both leakage-safe.
    dg = (
        combined.group_by(["opponent_team", "position", "season", "week"])
        .agg(pl.col("fantasy_points").sum().alias("dg"))
        .sort("opponent_team", "position", "season", "week")
        .with_columns(
            pl.col("dg").shift(1).rolling_mean(window_size=100, min_samples=1)
            .over(["opponent_team", "position", "season"]).alias("def_szn")
        )
    )
    dgp = (
        dg.group_by(["opponent_team", "position", "season"])
        .agg(pl.col("dg").mean().alias("def_prev"))
        .with_columns((pl.col("season") + 1).alias("season"))
    )
    combined = combined.join(
        dg.select(["opponent_team", "position", "season", "week", "def_szn"]),
        on=["opponent_team", "position", "season", "week"], how="left",
    )
    combined = combined.join(dgp, on=["opponent_team", "position", "season"], how="left")
    return combined


def _feature_names() -> list[str]:
    return (
        [f"r{w}_{c}" for w in WINDOWS for c in ROLL_COLS]
        + [f"car_{c}" for c in CAREER_COLS]
        + CONTEXT_COLS
        + ["depth_team_n", "inj_pract_n", "inj_report_flag"]
        + [f"szn_{c}" for c in SEASON_COLS]
        + [f"prev_{c}" for c in PREV_COLS]
        + [f"szn2_{c}" for c in SEASON2_COLS]
        + ["games_szn"]
        + ["def_szn", "def_prev"]
    )


def train_and_predict(train_df: pl.DataFrame, val_df: pl.DataFrame) -> pl.Series:
    # Tag val rows so we can restore their original order after sort/join.
    val_df = val_df.with_row_index("_orig_idx")
    train_tag = train_df.with_columns(pl.lit(0, dtype=pl.Int8).alias("_is_val"))
    val_tag = val_df.with_columns(pl.lit(1, dtype=pl.Int8).alias("_is_val"))

    combined = pl.concat([train_tag, val_tag], how="diagonal")
    combined = _build_features(combined)
    feat_cols = _feature_names()

    tr = combined.filter(pl.col("_is_val") == 0)
    va = combined.filter(pl.col("_is_val") == 1).sort("_orig_idx")

    X_tr = tr.select([pl.col(c).cast(pl.Float64) for c in feat_cols]).to_numpy()
    y_tr = tr["fantasy_points"].to_numpy()
    X_va = va.select([pl.col(c).cast(pl.Float64) for c in feat_cols]).to_numpy()

    model = lgb.LGBMRegressor(
        objective="regression_l1",   # optimise MAE directly (metric == loss)
        n_estimators=800,
        learning_rate=0.03,
        num_leaves=15,
        min_child_samples=80,
        subsample=1.0,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=1,
        verbose=-1,
    )
    model.fit(X_tr, y_tr)
    preds = np.clip(model.predict(X_va), -2.0, None)

    return pl.Series("predicted", preds)
