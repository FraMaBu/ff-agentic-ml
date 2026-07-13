"""
Prediction harness for the autoresearch PoC.
Immutable during the research loop — do not modify.

Applies the current recipe in train.py to an upcoming NFL week and writes a
projection table for decision making:

    train_df = every completed week (the full dataset, always fresh)
    val_df   = the target week's player slate with null stats

It reuses the research loop's contract train_and_predict(train_df, val_df),
so it works with ANY train.py a research session produces — nothing here
references a specific model, its params, or its feature list. History is
built with prepare.build_master(), the exact code path that produces the
training splits, so serve-time data matches training data by construction.

Usage:
    uv run src/predict.py                          # auto-detect the upcoming week
    uv run src/predict.py --season 2025 --week 15  # explicit target (backtests)
    uv run src/predict.py ... --use-cache          # offline, against data/raw/

Output: data/predictions/<season>_wk<week>.csv with
    player_id, player_name, team, position, opponent, projected_points
sorted by projected_points descending.
"""

import argparse
import os
import sys
import polars as pl

# Environment hardening — mirror eval.py so train.py behaves identically here.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import prepare

PRED_DIR = os.path.join(prepare.DATA_DIR, "predictions")
FIRST_SEASON = prepare.SEASONS[0]
# roster statuses that mean "not going to play" -> excluded from the slate
INACTIVE_STATUS = ["RES", "CUT", "SUS", "EXE", "NON", "PUP", "TRC", "RET"]


def detect_target(schedules: pl.DataFrame) -> tuple[int, int]:
    """First (season, week) with unplayed games in the schedule."""
    unplayed = schedules.filter(
        pl.col("result").is_null() & pl.col("home_score").is_null()
    )
    if unplayed.height == 0:
        sys.exit(
            "No unplayed games found in the schedule — pass --season/--week "
            "explicitly (e.g. for a backtest with --use-cache)."
        )
    first = unplayed.sort("season", "week").row(0, named=True)
    return int(first["season"]), int(first["week"])


def _sched_team_view(schedules: pl.DataFrame, season: int, week: int) -> pl.DataFrame:
    """One row PER TEAM playing in the target week: opponent, venue, vegas.
    The spread is signed to the team's own perspective, matching
    prepare.join_schedules (home keeps spread_line, away negates it)."""
    s = schedules.filter(
        (pl.col("season").cast(pl.Int32) == season)
        & (pl.col("week").cast(pl.Int32) == week)
    ).select("game_id", "home_team", "away_team", "spread_line", "total_line",
             "roof", "surface")
    home = s.select(
        "game_id",
        pl.col("home_team").alias("team"),
        pl.col("away_team").alias("opponent_team"),
        pl.lit(1, dtype=pl.Int8).alias("is_home"),
        "spread_line", "total_line", "roof", "surface",
    )
    away = s.select(
        "game_id",
        pl.col("away_team").alias("team"),
        pl.col("home_team").alias("opponent_team"),
        pl.lit(0, dtype=pl.Int8).alias("is_home"),
        (-pl.col("spread_line")).alias("spread_line"),
        "total_line", "roof", "surface",
    )
    return pl.concat([home, away])


def build_slate(history: pl.DataFrame, datasets: dict,
                season: int, week: int) -> pl.DataFrame:
    """Rows for the target (season, week): eligible players, null stats.
    Adapted from the discarded inference bundle's assembly.build_upcoming
    (plans/bundle/), which already fixed the known serve-time pitfalls."""
    games = _sched_team_view(datasets["schedules"], season, week)
    if games.height == 0:
        return history.head(0)

    # Established contributors: players seen in the current season's history;
    # before the season starts, fall back to last season's contributors.
    cur = history.filter(pl.col("season") == season)
    if cur.height == 0:
        cur = history.filter(pl.col("season") == season - 1)
    if cur.height == 0:
        return history.head(0)
    attrs = (
        cur.sort("season", "week", descending=True)
        .unique(subset=["player_id"], keep="first", maintain_order=True)
        .select("player_id", "player_name", "player_display_name", "position",
                pl.col("team").alias("_hist_team"),
                pl.col("years_exp").alias("_hist_exp"))
    )

    # Player attributes from the target week's roster, falling back to the
    # season's most recent roster, then to the history row.
    rost = (
        datasets["rosters_weekly"]
        .filter(pl.col("gsis_id").is_not_null())
        .select(pl.col("gsis_id").alias("player_id"),
                pl.col("season").cast(pl.Int32), pl.col("week").cast(pl.Int32),
                "team", "height", "weight", "years_exp", "status",
                "depth_chart_position")
    )
    rw = rost.filter((pl.col("season") == season) & (pl.col("week") == week))
    if rw.height == 0:
        rw = (rost.filter((pl.col("season") == season) & (pl.col("week") < week))
              .sort("week", descending=True))
    rw = rw.unique(subset=["player_id"], keep="first", maintain_order=True).select(
        "player_id",
        pl.col("team").alias("_r_team"),
        "height", "weight",
        pl.col("years_exp").alias("_r_exp"),
        "status", "depth_chart_position",
    )

    slate = (
        attrs.join(rw, on="player_id", how="left")
        .with_columns(
            pl.coalesce("_r_team", "_hist_team").alias("team"),
            pl.coalesce("_r_exp", "_hist_exp").alias("years_exp"),
        )
        # drop clearly-inactive players
        .filter(~pl.col("status").is_in(INACTIVE_STATUS) | pl.col("status").is_null())
        # attach the target week's game context (drops bye-week teams)
        .join(games, on="team", how="inner")
    )

    # Target week's depth chart + injury report (pre-game, may be partial).
    dc = (prepare._depth_to_weekly(datasets["depth_charts"], datasets["schedules"])
          .filter((pl.col("season") == season) & (pl.col("week") == week))
          .select(pl.col("gsis_id").alias("player_id"),
                  "depth_team", "dc_depth_position"))
    slate = slate.join(dc, on="player_id", how="left")

    inj = (datasets["injuries"]
           .filter((pl.col("season").cast(pl.Int32) == season)
                   & (pl.col("week").cast(pl.Int32) == week))
           .select(pl.col("gsis_id").alias("player_id"),
                   pl.col("report_primary_injury").alias("inj_report_primary"),
                   pl.col("report_status").alias("inj_report_status"),
                   pl.col("practice_status").alias("inj_practice_status")))
    slate = slate.join(inj, on="player_id", how="left")
    # players already ruled OUT don't play
    slate = slate.filter(
        (pl.col("inj_report_status") != "Out") | pl.col("inj_report_status").is_null()
    )

    slate = slate.with_columns(
        pl.lit(season, dtype=pl.Int32).alias("season"),
        pl.lit(week, dtype=pl.Int32).alias("week"),
    )
    return slate.unique(subset=["player_id"], keep="first", maintain_order=True)


def align_to_schema(df: pl.DataFrame, schema) -> pl.DataFrame:
    """Project df onto the training schema: present columns cast to the
    training dtype, absent columns (the not-yet-played stats) become typed
    nulls. Guarantees val_df matches train_df for any train.py."""
    have = set(df.columns)
    return df.select([
        (pl.col(c).cast(dt, strict=False) if c in have else pl.lit(None, dtype=dt)).alias(c)
        for c, dt in schema.items()
    ])


def main():
    ap = argparse.ArgumentParser(description="Project fantasy points for an NFL week")
    ap.add_argument("--season", type=int, help="target season (with --week)")
    ap.add_argument("--week", type=int, help="target week (with --season)")
    ap.add_argument("--use-cache", action="store_true",
                    help="use data/raw/ parquets instead of downloading")
    args = ap.parse_args()
    if (args.season is None) != (args.week is None):
        ap.error("--season and --week must be given together")

    # ---- load raw sources & resolve the target week ------------------------
    if args.use_cache:
        datasets = prepare.load_cached_raw()
        schedules = datasets["schedules"]
        if args.season is not None:
            season, week = args.season, args.week
        else:
            season, week = detect_target(schedules)
    else:
        import nflreadpy as nfl
        schedules = nfl.load_schedules(seasons=True)  # all seasons, incl. upcoming
        if args.season is not None:
            season, week = args.season, args.week
        else:
            season, week = detect_target(schedules)
        # Fetch history seasons; include the target season only if it has
        # completed games (an unstarted season has no stats/rosters to fetch).
        started = schedules.filter(
            (pl.col("season") == season) & pl.col("result").is_not_null()
        ).height > 0
        last = season if started else season - 1
        datasets = prepare.download_all(seasons=list(range(FIRST_SEASON, last + 1)))
        datasets["schedules"] = schedules.filter(
            pl.col("season").is_between(FIRST_SEASON, season)
        )

    print(f"\nTarget: season {season}, week {week}")

    # ---- history = every completed week strictly before the target ---------
    master = prepare.build_master(datasets)
    history = master.filter(
        (pl.col("season") < season)
        | ((pl.col("season") == season) & (pl.col("week") < week))
    )
    if history.height == 0:
        sys.exit(f"No completed weeks before {season} week {week} — nothing to train on.")
    if history.filter(pl.col("season") == season).height == 0:
        print(f"WARNING: no completed {season} games yet — projections are based "
              f"on {season - 1} rosters and history only.")

    # ---- upcoming slate, aligned to the training schema --------------------
    slate = build_slate(history, datasets, season, week)
    if slate.height == 0:
        sys.exit(f"No games or eligible players found for {season} week {week}.")
    val_df = align_to_schema(slate, history.schema)
    print(f"History: {history.height} player-weeks | Slate: {val_df.height} players")

    # ---- apply the current recipe via the loop's contract ------------------
    from train import train_and_predict, MODEL_TYPE, DESCRIPTION
    print(f"Model: {MODEL_TYPE} — {DESCRIPTION}")
    predictions = train_and_predict(history, val_df)
    assert len(predictions) == val_df.height, (
        f"Expected {val_df.height} predictions, got {len(predictions)}"
    )

    # ---- projection table ---------------------------------------------------
    out = (
        val_df.select(
            "player_id",
            pl.coalesce("player_display_name", "player_name").alias("player_name"),
            "team", "position",
            pl.col("opponent_team").alias("opponent"),
        )
        .with_columns(predictions.round(2).alias("projected_points"))
        .sort("projected_points", descending=True)
    )

    os.makedirs(PRED_DIR, exist_ok=True)
    out_path = os.path.join(PRED_DIR, f"{season}_wk{week}.csv")
    out.write_csv(out_path)

    with pl.Config(tbl_rows=20, tbl_hide_dataframe_shape=True):
        print(f"\nTop 20 projected players, {season} week {week}:")
        print(out.head(20))
    print(f"\nWrote {out.height} projections to {out_path}")


if __name__ == "__main__":
    main()
