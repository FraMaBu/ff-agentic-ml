"""
FROZEN feature engineering — must stay byte-for-byte equivalent to the
training repo's train.py::_build_features / _feature_names. The fitted model
expects exactly these columns in exactly this order.

Input: a master player-week table (history + the upcoming week to project),
       one row per (player_id, season, week), with raw per-game stat columns.
Output: the same table plus the engineered feature columns.

Every player/defense stat is shift(1)-ed and rolled over PAST games only, so
the upcoming week's (null) stats never feed its own features. Game-context and
role/injury columns are known before kickoff and used as-is.
"""

import polars as pl

WINDOWS = [3, 8]

ROLL_COLS = [
    "fantasy_points", "ffo_total_fp_exp", "ffo_total_yards_exp",
    "targets", "carries", "receptions",
    "offense_pct", "offense_snaps", "target_share", "wopr", "air_yards_share",
    "receiving_yards", "rushing_yards", "passing_yards",
    "passing_epa", "rushing_epa", "receiving_epa",
    "completions", "attempts",
]
CAREER_COLS = ["fantasy_points", "ffo_total_fp_exp", "offense_pct", "target_share", "wopr"]
SEASON_COLS = ["fantasy_points", "ffo_total_fp_exp", "offense_pct", "target_share"]
SEASON2_COLS = ["carries", "targets", "offense_snaps", "wopr"]
PREV_COLS = ["fantasy_points", "ffo_total_fp_exp", "offense_pct", "target_share"]
CONTEXT_COLS = ["is_home", "spread_line", "total_line", "years_exp", "week"]


def build_features(combined: pl.DataFrame) -> pl.DataFrame:
    combined = combined.sort("player_id", "season", "week")
    exprs = []
    for w in WINDOWS:
        for c in ROLL_COLS:
            exprs.append(
                pl.col(c).shift(1).rolling_mean(window_size=w, min_samples=1)
                .over("player_id").alias(f"r{w}_{c}")
            )
    for c in CAREER_COLS:
        exprs.append(
            pl.col(c).shift(1).rolling_mean(window_size=100, min_samples=1)
            .over("player_id").alias(f"car_{c}")
        )
    for c in SEASON_COLS:
        exprs.append(
            pl.col(c).shift(1).rolling_mean(window_size=100, min_samples=1)
            .over(["player_id", "season"]).alias(f"szn_{c}")
        )
    for c in SEASON2_COLS:
        exprs.append(
            pl.col(c).shift(1).rolling_mean(window_size=100, min_samples=1)
            .over(["player_id", "season"]).alias(f"szn2_{c}")
        )
    exprs.append(
        pl.int_range(0, pl.len()).over(["player_id", "season"]).cast(pl.Float64).alias("games_szn")
    )
    combined = combined.with_columns(exprs)

    combined = combined.with_columns([
        pl.col("depth_team").cast(pl.Float64, strict=False).alias("depth_team_n"),
        pl.when(pl.col("inj_practice_status").str.contains("Did Not")).then(2.0)
          .when(pl.col("inj_practice_status").str.contains("Limited")).then(1.0)
          .otherwise(0.0).alias("inj_pract_n"),
        pl.col("inj_report_status").is_not_null().cast(pl.Float64).alias("inj_report_flag"),
    ])

    # Previous-season averages joined onto the current season (season+1 key).
    psa = (
        combined.group_by(["player_id", "season"])
        .agg([pl.col(c).mean().alias(f"prev_{c}") for c in PREV_COLS])
        .with_columns((pl.col("season") + 1).alias("season"))
    )
    combined = combined.join(psa, on=["player_id", "season"], how="left")

    # Opponent-defense FP allowed to position: per-game total -> season-to-date
    # expanding (lagged) + previous-season mean. Leakage-safe.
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


def feature_names() -> list[str]:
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
