"""
Download, filter, and store all NFL data for the autoresearch PoC.
Run once. Produces parquet files in data/.
"""

import os
import polars as pl
import nflreadpy as nfl

SEASONS = [2021, 2022, 2023, 2024, 2025]
POSITIONS = ["QB", "RB", "WR", "TE"]
MIN_SNAP_SHARE = 0.10
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


def download_all():
    """Download all datasets and return as dict of DataFrames."""
    print("Downloading datasets...")

    datasets = {}

    loaders = {
        "player_stats": lambda: nfl.load_player_stats(seasons=SEASONS),
        "schedules": lambda: nfl.load_schedules(seasons=SEASONS),
        "rosters_weekly": lambda: nfl.load_rosters_weekly(seasons=SEASONS),
        "injuries": lambda: nfl.load_injuries(seasons=SEASONS),
        "pbp": lambda: nfl.load_pbp(seasons=SEASONS),
        "snap_counts": lambda: nfl.load_snap_counts(seasons=SEASONS),
        "nextgen_passing": lambda: nfl.load_nextgen_stats(seasons=SEASONS, stat_type="passing"),
        "nextgen_receiving": lambda: nfl.load_nextgen_stats(seasons=SEASONS, stat_type="receiving"),
        "nextgen_rushing": lambda: nfl.load_nextgen_stats(seasons=SEASONS, stat_type="rushing"),
        "pfr_pass": lambda: nfl.load_pfr_advstats(seasons=SEASONS, stat_type="pass"),
        "pfr_rush": lambda: nfl.load_pfr_advstats(seasons=SEASONS, stat_type="rush"),
        "pfr_rec": lambda: nfl.load_pfr_advstats(seasons=SEASONS, stat_type="rec"),
        "team_stats": lambda: nfl.load_team_stats(seasons=SEASONS),
        "ff_opportunity": lambda: nfl.load_ff_opportunity(seasons=SEASONS),
    }

    # depth_charts errors on multi-season list, load per-season
    dfs = []
    for s in SEASONS:
        dfs.append(nfl.load_depth_charts(seasons=s))
    datasets["depth_charts"] = pl.concat(dfs, how="diagonal")
    print(f"  depth_charts: {datasets['depth_charts'].shape[0]} rows")

    for name, loader in loaders.items():
        df = loader()
        datasets[name] = df
        print(f"  {name}: {df.shape[0]} rows")

    return datasets


def load_cached_raw() -> dict:
    """Load previously-downloaded raw frames from data/raw/ instead of hitting
    the network. Used for deterministic, offline regeneration of the splits
    (set env var PREPARE_USE_CACHE=1) — e.g. re-running the joins after a
    pipeline fix without re-downloading every source."""
    raw_dir = os.path.join(DATA_DIR, "raw")
    datasets = {}
    for fn in sorted(os.listdir(raw_dir)):
        if fn.endswith(".parquet"):
            name = fn[: -len(".parquet")]
            datasets[name] = pl.read_parquet(os.path.join(raw_dir, fn))
            print(f"  (cached) {name}: {datasets[name].shape[0]} rows")
    return datasets


def build_id_map(rosters: pl.DataFrame) -> pl.DataFrame:
    """Build a mapping from pfr_id to gsis_id using rosters."""
    return (
        rosters
        .filter(pl.col("pfr_id").is_not_null() & pl.col("gsis_id").is_not_null())
        .select("pfr_id", "gsis_id")
        .unique()
    )


def filter_snap_counts(snap_counts: pl.DataFrame, id_map: pl.DataFrame) -> pl.DataFrame:
    """
    Filter snap counts to skill positions with snap share > threshold.
    Map pfr_player_id to gsis_id for joining with other datasets.
    """
    return (
        snap_counts
        .filter(
            pl.col("position").is_in(POSITIONS)
            & (pl.col("offense_pct") >= MIN_SNAP_SHARE)
        )
        .join(id_map, left_on="pfr_player_id", right_on="pfr_id", how="inner")
        .select("season", "week", "gsis_id", "offense_pct", "offense_snaps",
                "pfr_player_id")
        .unique(subset=["season", "week", "gsis_id"])
    )


def compute_fantasy_points(stats: pl.DataFrame) -> pl.DataFrame:
    """Compute half-PPR fantasy points from player stats."""
    fumbles_lost = (
        pl.col("rushing_fumbles_lost").fill_null(0)
        + pl.col("receiving_fumbles_lost").fill_null(0)
        + pl.col("sack_fumbles_lost").fill_null(0)
    )
    return stats.with_columns(
        (
            pl.col("passing_yards").fill_null(0) * 0.04
            + pl.col("passing_tds").fill_null(0) * 4
            + pl.col("passing_interceptions").fill_null(0) * -2
            + pl.col("rushing_yards").fill_null(0) * 0.1
            + pl.col("rushing_tds").fill_null(0) * 6
            + pl.col("receptions").fill_null(0) * 0.5
            + pl.col("receiving_yards").fill_null(0) * 0.1
            + pl.col("receiving_tds").fill_null(0) * 6
            + fumbles_lost * -2
            + pl.col("passing_2pt_conversions").fill_null(0) * 2
            + pl.col("rushing_2pt_conversions").fill_null(0) * 2
            + pl.col("receiving_2pt_conversions").fill_null(0) * 2
            + pl.col("special_teams_tds").fill_null(0) * 6
        ).alias("fantasy_points_half_ppr")
    )


def join_schedules(df: pl.DataFrame, schedules: pl.DataFrame) -> pl.DataFrame:
    """Add game context: spread, over/under, home/away."""
    sched = schedules.select(
        "game_id",
        pl.col("spread_line"),
        pl.col("total_line"),
        pl.col("home_team"),
        pl.col("away_team"),
        pl.col("roof"),
        pl.col("surface"),
    )
    df = df.join(sched, on="game_id", how="left")
    # Add home/away indicator
    df = df.with_columns(
        (pl.col("team") == pl.col("home_team")).cast(pl.Int8).alias("is_home")
    )
    # Sign the spread to the player's OWN team perspective. `spread_line` is a
    # single game-level number from the home team's view (positive => home
    # favored); flip it for the away team so the value becomes each team's own
    # expected margin (positive => that team favored) instead of both teams
    # sharing the home-perspective number.
    df = df.with_columns(
        pl.when(pl.col("team") == pl.col("home_team"))
          .then(pl.col("spread_line"))
          .otherwise(-pl.col("spread_line"))
          .alias("spread_line")
    )
    return df.drop("home_team", "away_team")


def join_injuries(df: pl.DataFrame, injuries: pl.DataFrame) -> pl.DataFrame:
    """Add injury report and practice status."""
    inj = injuries.select(
        pl.col("gsis_id"),
        pl.col("season"),
        pl.col("week"),
        pl.col("report_primary_injury").alias("inj_report_primary"),
        pl.col("report_status").alias("inj_report_status"),
        pl.col("practice_status").alias("inj_practice_status"),
    )
    return df.join(
        inj,
        left_on=["player_id", "season", "week"],
        right_on=["gsis_id", "season", "week"],
        how="left",
    )


def join_rosters(df: pl.DataFrame, rosters: pl.DataFrame) -> pl.DataFrame:
    """Add player physical attributes and experience."""
    rost = (
        rosters
        .select("gsis_id", "season", "week", "height", "weight", "years_exp",
                "status", "depth_chart_position")
        .unique(subset=["gsis_id", "season", "week"])
    )
    return df.join(
        rost,
        left_on=["player_id", "season", "week"],
        right_on=["gsis_id", "season", "week"],
        how="left",
    )


def _kickoffs(schedules: pl.DataFrame) -> pl.DataFrame:
    """One row PER TEAM per game with a UTC kickoff timestamp."""
    g = (
        schedules
        .filter(pl.col("gameday").is_not_null())
        .with_columns(
            (pl.col("gameday") + " " + pl.col("gametime").fill_null("13:00"))
            .str.to_datetime("%Y-%m-%d %H:%M", time_zone="America/New_York",
                             strict=False)
            .dt.convert_time_zone("UTC")
            .alias("_kick")
        )
        .filter(pl.col("_kick").is_not_null())
    )
    home = g.select(pl.col("home_team").alias("team"),
                    pl.col("season").cast(pl.Int32), pl.col("week").cast(pl.Int32), "_kick")
    away = g.select(pl.col("away_team").alias("team"),
                    pl.col("season").cast(pl.Int32), pl.col("week").cast(pl.Int32), "_kick")
    return pl.concat([home, away]).sort("_kick")


def _depth_to_weekly(depth_charts: pl.DataFrame,
                     schedules: pl.DataFrame) -> pl.DataFrame:
    """Normalize depth charts to one row per (gsis_id, season, week) carrying a
    numeric depth rank, handling BOTH nflverse schemas:

      * old weekly schema (<=2024): explicit season/week + `depth_team` (1/2/3).
      * new daily-snapshot schema (2025+): keyed by `dt`/`pos_rank` with no
        season/week. Each snapshot is assigned to the (season, week) whose
        kickoff it most recently precedes (per team, as-of backward), and
        `pos_rank` is used as the depth rank.

    Resilient to receiving only one schema (missing columns => branch skipped).
    """
    cols = set(depth_charts.columns)
    parts = []

    # --- old weekly schema -------------------------------------------------
    if "depth_team" in cols:
        old = (
            depth_charts
            .filter(pl.col("gsis_id").is_not_null() & pl.col("depth_team").is_not_null())
            .select("gsis_id",
                    pl.col("season").cast(pl.Int32),
                    pl.col("week").cast(pl.Int32),
                    pl.col("depth_team").cast(pl.Utf8).alias("depth_team"),
                    pl.col("depth_position").cast(pl.Utf8).alias("dc_depth_position"))
        )
        parts.append(old)

    # --- new daily-snapshot schema ----------------------------------------
    if {"dt", "pos_rank"} <= cols:
        # Restrict to the OFFENSIVE skill slot: a player also appears on the
        # depth chart under special-teams / secondary roles (KR, PR, LCB, ...)
        # with their own pos_rank, which must not be mistaken for offensive depth.
        new = depth_charts.filter(
            pl.col("gsis_id").is_not_null()
            & pl.col("pos_rank").is_not_null()
            & pl.col("dt").is_not_null()
            & pl.col("pos_abb").is_in(POSITIONS)
        )
        if new.height:
            new = new.with_columns(
                pl.col("dt").str.to_datetime(time_zone="UTC").alias("_snap_ts")
            )
            snap_ts = new.select("team", "_snap_ts").unique().sort("_snap_ts")
            # for each team-game, the latest snapshot at/just before kickoff
            chosen = (
                _kickoffs(schedules)
                .join_asof(snap_ts, left_on="_kick", right_on="_snap_ts",
                           by="team", strategy="backward")
                .filter(pl.col("_snap_ts").is_not_null())
            )
            new_weekly = (
                chosen
                .join(new.select("team", "_snap_ts", "gsis_id", "pos_rank", "pos_abb"),
                      on=["team", "_snap_ts"], how="inner")
                # a player can hold >1 skill slot (e.g. RB + WR) in one snapshot;
                # keep their top (minimum) rank for a deterministic depth value.
                .sort("pos_rank")
                .unique(subset=["gsis_id", "season", "week"], keep="first", maintain_order=True)
                .select("gsis_id", "season", "week",
                        pl.col("pos_rank").cast(pl.Utf8).alias("depth_team"),
                        pl.col("pos_abb").cast(pl.Utf8).alias("dc_depth_position"))
            )
            parts.append(new_weekly)

    if not parts:
        return pl.DataFrame(schema={"gsis_id": pl.Utf8, "season": pl.Int32,
                                    "week": pl.Int32, "depth_team": pl.Utf8,
                                    "dc_depth_position": pl.Utf8})
    return pl.concat(parts, how="vertical").unique(subset=["gsis_id", "season", "week"])


def join_depth_charts(df: pl.DataFrame, depth_charts: pl.DataFrame,
                      schedules: pl.DataFrame) -> pl.DataFrame:
    """Add depth chart rank (schema-drift tolerant; see `_depth_to_weekly`)."""
    dc = _depth_to_weekly(depth_charts, schedules)
    return df.join(
        dc,
        left_on=["player_id", "season", "week"],
        right_on=["gsis_id", "season", "week"],
        how="left",
    )


def join_nextgen(df: pl.DataFrame, ng_pass: pl.DataFrame,
                 ng_rec: pl.DataFrame, ng_rush: pl.DataFrame) -> pl.DataFrame:
    """Add Next Gen Stats (position-specific, so many will be null)."""
    # Passing
    ngp = ng_pass.select(
        "player_gsis_id", "season", "week",
        pl.col("avg_time_to_throw").alias("ng_time_to_throw"),
        pl.col("avg_completed_air_yards").alias("ng_completed_air_yards"),
        pl.col("avg_intended_air_yards").alias("ng_intended_air_yards"),
        pl.col("aggressiveness").alias("ng_aggressiveness"),
        pl.col("avg_air_yards_to_sticks").alias("ng_air_yards_to_sticks"),
        pl.col("completion_percentage").alias("ng_completion_pct"),
        pl.col("passer_rating").alias("ng_passer_rating"),
    )
    df = df.join(ngp, left_on=["player_id", "season", "week"],
                 right_on=["player_gsis_id", "season", "week"], how="left")

    # Receiving
    ngr = ng_rec.select(
        "player_gsis_id", "season", "week",
        pl.col("avg_cushion").alias("ng_cushion"),
        pl.col("avg_separation").alias("ng_separation"),
        pl.col("catch_percentage").alias("ng_catch_pct"),
        pl.col("avg_yac").alias("ng_yac"),
        pl.col("avg_expected_yac").alias("ng_expected_yac"),
        pl.col("avg_yac_above_expectation").alias("ng_yac_above_exp"),
    )
    df = df.join(ngr, left_on=["player_id", "season", "week"],
                 right_on=["player_gsis_id", "season", "week"], how="left")

    # Rushing
    ngru = ng_rush.select(
        "player_gsis_id", "season", "week",
        pl.col("efficiency").alias("ng_rush_efficiency"),
        pl.col("avg_time_to_los").alias("ng_time_to_los"),
        pl.col("expected_rush_yards").alias("ng_expected_rush_yards"),
        pl.col("rush_yards_over_expected").alias("ng_rush_yards_over_expected"),
    )
    df = df.join(ngru, left_on=["player_id", "season", "week"],
                 right_on=["player_gsis_id", "season", "week"], how="left")

    return df


def join_pfr(df: pl.DataFrame, pfr_pass: pl.DataFrame,
             pfr_rush: pl.DataFrame, pfr_rec: pl.DataFrame,
             id_map: pl.DataFrame) -> pl.DataFrame:
    """Add PFR advanced stats (uses pfr_player_id, needs ID bridge)."""
    # Build gsis_id lookup for pfr data
    bridge = id_map.rename({"pfr_id": "pfr_player_id", "gsis_id": "pfr_gsis_id"})

    # Passing
    pp = (
        pfr_pass
        .join(bridge, on="pfr_player_id", how="inner")
        .select(
            "pfr_gsis_id", "season", "week",
            pl.col("passing_drops").alias("pfr_passing_drops"),
            pl.col("passing_bad_throws").alias("pfr_bad_throws"),
            pl.col("times_blitzed").alias("pfr_times_blitzed"),
            pl.col("times_hurried").alias("pfr_times_hurried"),
            pl.col("times_pressured").alias("pfr_times_pressured"),
        )
        .unique(subset=["pfr_gsis_id", "season", "week"])
    )
    df = df.join(pp, left_on=["player_id", "season", "week"],
                 right_on=["pfr_gsis_id", "season", "week"], how="left")

    # Rushing
    pr = (
        pfr_rush
        .join(bridge, on="pfr_player_id", how="inner")
        .select(
            "pfr_gsis_id", "season", "week",
            pl.col("rushing_yards_before_contact").alias("pfr_rush_yds_before_contact"),
            pl.col("rushing_yards_before_contact_avg").alias("pfr_rush_ybc_avg"),
            pl.col("rushing_yards_after_contact").alias("pfr_rush_yds_after_contact"),
            pl.col("rushing_yards_after_contact_avg").alias("pfr_rush_yac_avg"),
            pl.col("rushing_broken_tackles").alias("pfr_rush_broken_tackles"),
        )
        .unique(subset=["pfr_gsis_id", "season", "week"])
    )
    df = df.join(pr, left_on=["player_id", "season", "week"],
                 right_on=["pfr_gsis_id", "season", "week"], how="left")

    # Receiving
    pc = (
        pfr_rec
        .join(bridge, on="pfr_player_id", how="inner")
        .select(
            "pfr_gsis_id", "season", "week",
            pl.col("receiving_broken_tackles").alias("pfr_rec_broken_tackles"),
            pl.col("receiving_drop").alias("pfr_rec_drops"),
            pl.col("receiving_rat").alias("pfr_rec_rating"),
        )
        .unique(subset=["pfr_gsis_id", "season", "week"])
    )
    df = df.join(pc, left_on=["player_id", "season", "week"],
                 right_on=["pfr_gsis_id", "season", "week"], how="left")

    return df


def join_team_stats(df: pl.DataFrame, team_stats: pl.DataFrame) -> pl.DataFrame:
    """Add team-level offensive stats and opponent defensive context."""
    # Own team stats (prefixed with tm_)
    own = team_stats.select(
        "season", "week", "team",
        pl.col("completions").alias("tm_completions"),
        pl.col("attempts").alias("tm_attempts"),
        pl.col("passing_yards").alias("tm_passing_yards"),
        pl.col("passing_tds").alias("tm_passing_tds"),
        pl.col("rushing_yards").alias("tm_rushing_yards"),
        pl.col("rushing_tds").alias("tm_rushing_tds"),
        pl.col("passing_epa").alias("tm_passing_epa"),
        pl.col("rushing_epa").alias("tm_rushing_epa"),
    )
    df = df.join(own, on=["season", "week", "team"], how="left")

    # Opponent team stats (prefixed with opp_)
    opp = team_stats.select(
        "season", "week", "team",
        pl.col("completions").alias("opp_completions"),
        pl.col("attempts").alias("opp_attempts"),
        pl.col("passing_yards").alias("opp_passing_yards"),
        pl.col("passing_tds").alias("opp_passing_tds"),
        pl.col("rushing_yards").alias("opp_rushing_yards"),
        pl.col("rushing_tds").alias("opp_rushing_tds"),
        pl.col("passing_epa").alias("opp_passing_epa"),
        pl.col("rushing_epa").alias("opp_rushing_epa"),
    )
    df = df.join(
        opp,
        left_on=["season", "week", "opponent_team"],
        right_on=["season", "week", "team"],
        how="left",
    )

    return df


def join_ff_opportunity(df: pl.DataFrame, ff_opp: pl.DataFrame) -> pl.DataFrame:
    """Add fantasy opportunity expected stats."""
    # ff_opportunity has season as string, cast if needed
    ffo = ff_opp.with_columns(pl.col("season").cast(pl.Int32))
    ffo = ffo.with_columns(pl.col("week").cast(pl.Int32))
    ffo = ffo.select(
        "player_id", "season", "week",
        pl.col("total_fantasy_points_exp").alias("ffo_total_fp_exp"),
        pl.col("total_fantasy_points_diff").alias("ffo_total_fp_diff"),
        pl.col("total_yards_gained_exp").alias("ffo_total_yards_exp"),
        pl.col("total_yards_gained_diff").alias("ffo_total_yards_diff"),
        pl.col("total_touchdown_exp").alias("ffo_total_td_exp"),
        pl.col("total_touchdown_diff").alias("ffo_total_td_diff"),
    )
    return df.join(ffo, on=["player_id", "season", "week"], how="left")


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    # Download everything (or reuse cached raw frames for offline regeneration).
    use_cache = bool(os.environ.get("PREPARE_USE_CACHE"))
    if use_cache:
        print("PREPARE_USE_CACHE set -> loading raw frames from data/raw/ "
              "(no download)")
        datasets = load_cached_raw()
    else:
        datasets = download_all()

    # Build ID bridge
    id_map = build_id_map(datasets["rosters_weekly"])
    print(f"\nID map: {id_map.shape[0]} unique pfr->gsis mappings")

    # Filter by snap share and position
    eligible = filter_snap_counts(datasets["snap_counts"], id_map)
    print(f"Eligible player-weeks (snap share > {MIN_SNAP_SHARE}): {eligible.shape[0]}")

    # Filter player stats to eligible player-weeks and compute fantasy points
    df = (
        datasets["player_stats"]
        .filter(pl.col("position").is_in(POSITIONS))
        .join(
            eligible.select("season", "week", "gsis_id", "offense_pct",
                            "offense_snaps", "pfr_player_id"),
            left_on=["season", "week", "player_id"],
            right_on=["season", "week", "gsis_id"],
            how="inner",
        )
    )
    df = compute_fantasy_points(df)
    df = (
        df
        .drop("fantasy_points", "fantasy_points_ppr")
        .rename({"fantasy_points_half_ppr": "fantasy_points"})
    )
    print(f"Base player stats: {df.shape[0]} rows, {df.shape[1]} cols")

    # Join all supplementary datasets
    print("\nJoining supplementary datasets...")

    df = join_schedules(df, datasets["schedules"])
    print(f"  + schedules: {df.shape[1]} cols")

    df = join_injuries(df, datasets["injuries"])
    print(f"  + injuries: {df.shape[1]} cols")

    df = join_rosters(df, datasets["rosters_weekly"])
    print(f"  + rosters: {df.shape[1]} cols")

    df = join_depth_charts(df, datasets["depth_charts"], datasets["schedules"])
    print(f"  + depth_charts: {df.shape[1]} cols")

    df = join_nextgen(df, datasets["nextgen_passing"],
                      datasets["nextgen_receiving"], datasets["nextgen_rushing"])
    print(f"  + nextgen stats: {df.shape[1]} cols")

    df = join_pfr(df, datasets["pfr_pass"], datasets["pfr_rush"],
                  datasets["pfr_rec"], id_map)
    print(f"  + pfr stats: {df.shape[1]} cols")

    df = join_team_stats(df, datasets["team_stats"])
    print(f"  + team stats: {df.shape[1]} cols")

    df = join_ff_opportunity(df, datasets["ff_opportunity"])
    print(f"  + ff opportunity: {df.shape[1]} cols")

    # Deduplicate (rare cases like mid-week trades can produce dupes)
    df = df.unique(subset=["player_id", "season", "week"])

    print(f"\nMaster table: {df.shape[0]} rows, {df.shape[1]} cols")

    # Split by season
    train = df.filter(pl.col("season").is_in([2021, 2022, 2023]))
    val = df.filter(pl.col("season") == 2024)
    test = df.filter(pl.col("season") == 2025)

    print(f"Splits — train: {train.shape[0]}, val: {val.shape[0]}, test: {test.shape[0]}")

    # Save splits
    train.write_parquet(os.path.join(DATA_DIR, "train.parquet"))
    val.write_parquet(os.path.join(DATA_DIR, "val.parquet"))
    test.write_parquet(os.path.join(DATA_DIR, "test.parquet"))

    # Save raw datasets for reference (skip when reusing the cache — they are
    # already on disk and identical).
    if not use_cache:
        raw_dir = os.path.join(DATA_DIR, "raw")
        os.makedirs(raw_dir, exist_ok=True)
        for name, dset in datasets.items():
            dset.write_parquet(os.path.join(raw_dir, f"{name}.parquet"))

    print(f"\nDone. Data saved to {DATA_DIR}/")


if __name__ == "__main__":
    main()
