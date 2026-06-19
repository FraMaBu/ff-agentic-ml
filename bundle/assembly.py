"""
Raw nflreadpy frames -> master player-week table.

Two paths:
  build_master(raw)            : completed weeks WITH actuals (history).
  build_upcoming(hist, raw, as_of) : the target week, eligible players, NULL
                                     stats (the game hasn't happened yet).
  assemble(raw, as_of)         : returns (combined, upcoming_keys) ready for
                                     feature engineering + prediction.

Only the 7 sources the model actually consumes are joined here (player_stats,
snap_counts, schedules, rosters_weekly, ff_opportunity, depth_charts,
injuries). pbp / team_stats / nextgen / pfr are deliberately omitted -- those
columns were dropped as noise during training, so they are not fetched.

The completed-week joins below are frozen copies of the training repo's
prepare.py so serve-time history matches training byte-for-byte.
"""

import polars as pl

SKILL = ["QB", "RB", "WR", "TE"]
MIN_SNAP_SHARE = 0.10
# roster statuses that mean "not going to play" -> excluded from the slate
INACTIVE_STATUS = {"RES", "CUT", "SUS", "EXE", "NON", "PUP", "TRC", "RET"}

# Stable master schema (superset of every feature input + output identity).
# Enforced on both history and upcoming so absent columns become TYPED nulls
# (e.g. missing injuries -> String-null, not Null-dtype) and the two stack
# cleanly. season/week stay Int32 (joins/group_by/int_range); identity & raw
# categoricals are String; all model-stat columns are Float64.
_STR = pl.String
_I32 = pl.Int32
_F64 = pl.Float64
MASTER_SCHEMA = {
    "player_id": _STR, "player_name": _STR, "player_display_name": _STR,
    "position": _STR, "team": _STR, "opponent_team": _STR,
    "season": _I32, "week": _I32, "game_id": _STR,
    "fantasy_points": _F64,
    "completions": _F64, "attempts": _F64, "passing_yards": _F64, "passing_epa": _F64,
    "carries": _F64, "rushing_yards": _F64, "rushing_epa": _F64,
    "receptions": _F64, "targets": _F64, "receiving_yards": _F64, "receiving_epa": _F64,
    "target_share": _F64, "air_yards_share": _F64, "wopr": _F64,
    "offense_pct": _F64, "offense_snaps": _F64,
    "spread_line": _F64, "total_line": _F64, "is_home": _F64, "roof": _STR, "surface": _STR,
    "years_exp": _F64, "status": _STR, "depth_chart_position": _STR,
    "depth_team": _STR, "dc_depth_position": _STR,
    "inj_report_status": _STR, "inj_practice_status": _STR, "inj_report_primary": _STR,
    "ffo_total_fp_exp": _F64, "ffo_total_yards_exp": _F64,
}
MASTER_COLS = list(MASTER_SCHEMA.keys())


# ---------------------------------------------------------------- frozen joins
def _id_map(rosters: pl.DataFrame) -> pl.DataFrame:
    return (rosters.filter(pl.col("pfr_id").is_not_null() & pl.col("gsis_id").is_not_null())
            .select("pfr_id", "gsis_id").unique())


def _eligible_snaps(snap_counts: pl.DataFrame, id_map: pl.DataFrame) -> pl.DataFrame:
    return (snap_counts
            .filter(pl.col("position").is_in(SKILL) & (pl.col("offense_pct") >= MIN_SNAP_SHARE))
            .join(id_map, left_on="pfr_player_id", right_on="pfr_id", how="inner")
            .select("season", "week", "gsis_id", "offense_pct", "offense_snaps")
            .unique(subset=["season", "week", "gsis_id"]))


def _fantasy_points(stats: pl.DataFrame) -> pl.Series:
    fl = (pl.col("rushing_fumbles_lost").fill_null(0)
          + pl.col("receiving_fumbles_lost").fill_null(0)
          + pl.col("sack_fumbles_lost").fill_null(0))
    return (pl.col("passing_yards").fill_null(0) * 0.04
            + pl.col("passing_tds").fill_null(0) * 4
            + pl.col("passing_interceptions").fill_null(0) * -2
            + pl.col("rushing_yards").fill_null(0) * 0.1
            + pl.col("rushing_tds").fill_null(0) * 6
            + pl.col("receptions").fill_null(0) * 0.5
            + pl.col("receiving_yards").fill_null(0) * 0.1
            + pl.col("receiving_tds").fill_null(0) * 6
            + fl * -2
            + pl.col("passing_2pt_conversions").fill_null(0) * 2
            + pl.col("rushing_2pt_conversions").fill_null(0) * 2
            + pl.col("receiving_2pt_conversions").fill_null(0) * 2
            + pl.col("special_teams_tds").fill_null(0) * 6)


def _sched_team_view(schedules: pl.DataFrame) -> pl.DataFrame:
    """One row PER TEAM per game: team, opponent, is_home, vegas, venue."""
    s = schedules.select("game_id", "season", "week", "home_team", "away_team",
                         "spread_line", "total_line", "roof", "surface")
    # `spread_line` is the HOME team's expected margin (positive => home
    # favored). Sign it per team so each row carries the team's OWN expected
    # margin: home keeps it, away negates it. (Matches prepare.py::join_schedules.)
    home = s.select("game_id", "season", "week",
                    pl.col("home_team").alias("team"), pl.col("away_team").alias("opponent_team"),
                    pl.lit(1, dtype=pl.Int8).alias("is_home"),
                    pl.col("spread_line"), "total_line", "roof", "surface")
    away = s.select("game_id", "season", "week",
                    pl.col("away_team").alias("team"), pl.col("home_team").alias("opponent_team"),
                    pl.lit(0, dtype=pl.Int8).alias("is_home"),
                    (-pl.col("spread_line")).alias("spread_line"), "total_line", "roof", "surface")
    return pl.concat([home, away])


def _roster_view(rosters: pl.DataFrame) -> pl.DataFrame:
    return (rosters.select("gsis_id", "season", "week", "years_exp", "status",
                          "depth_chart_position")
            .unique(subset=["gsis_id", "season", "week"]))


def _kickoffs(schedules: pl.DataFrame) -> pl.DataFrame:
    """One row PER TEAM per game with a UTC kickoff timestamp."""
    g = (schedules.filter(pl.col("gameday").is_not_null())
         .with_columns(
            (pl.col("gameday") + " " + pl.col("gametime").fill_null("13:00"))
            .str.to_datetime("%Y-%m-%d %H:%M", time_zone="America/New_York", strict=False)
            .dt.convert_time_zone("UTC").alias("_kick"))
         .filter(pl.col("_kick").is_not_null()))
    home = g.select(pl.col("home_team").alias("team"),
                    pl.col("season").cast(pl.Int32), pl.col("week").cast(pl.Int32), "_kick")
    away = g.select(pl.col("away_team").alias("team"),
                    pl.col("season").cast(pl.Int32), pl.col("week").cast(pl.Int32), "_kick")
    return pl.concat([home, away]).sort("_kick")


def _depth_view(depth_charts: pl.DataFrame, schedules: pl.DataFrame) -> pl.DataFrame:
    """Depth charts -> one row per (gsis_id, season, week) with a numeric depth
    rank, tolerant of BOTH nflverse schemas (frozen copy of
    prepare.py::_depth_to_weekly):
      * old weekly schema (<=2024): season/week + `depth_team` (1/2/3).
      * new daily-snapshot schema (2025+): `dt`/`pos_rank`, no season/week ->
        assign each snapshot to the (season, week) whose kickoff it most
        recently precedes (per team, as-of backward); `pos_rank` is the rank.
    """
    cols = set(depth_charts.columns)
    parts = []

    if "depth_team" in cols:
        parts.append(
            depth_charts
            .filter(pl.col("gsis_id").is_not_null() & pl.col("depth_team").is_not_null())
            .select("gsis_id", pl.col("season").cast(pl.Int32), pl.col("week").cast(pl.Int32),
                    pl.col("depth_team").cast(pl.Utf8).alias("depth_team"),
                    pl.col("depth_position").cast(pl.Utf8).alias("dc_depth_position")))

    if {"dt", "pos_rank"} <= cols:
        # offensive skill slot only — a player also appears under special-teams /
        # secondary roles (KR, PR, LCB, ...) with their own pos_rank.
        new = depth_charts.filter(pl.col("gsis_id").is_not_null()
                                  & pl.col("pos_rank").is_not_null()
                                  & pl.col("dt").is_not_null()
                                  & pl.col("pos_abb").is_in(SKILL))
        if new.height:
            new = new.with_columns(pl.col("dt").str.to_datetime(time_zone="UTC").alias("_snap_ts"))
            snap_ts = new.select("team", "_snap_ts").unique().sort("_snap_ts")
            chosen = (_kickoffs(schedules)
                      .join_asof(snap_ts, left_on="_kick", right_on="_snap_ts",
                                 by="team", strategy="backward")
                      .filter(pl.col("_snap_ts").is_not_null()))
            parts.append(
                chosen.join(new.select("team", "_snap_ts", "gsis_id", "pos_rank", "pos_abb"),
                            on=["team", "_snap_ts"], how="inner")
                # a player can hold >1 skill slot (e.g. RB + WR); keep the top rank
                .sort("pos_rank")
                .unique(subset=["gsis_id", "season", "week"], keep="first", maintain_order=True)
                .select("gsis_id", "season", "week",
                        pl.col("pos_rank").cast(pl.Utf8).alias("depth_team"),
                        pl.col("pos_abb").cast(pl.Utf8).alias("dc_depth_position")))

    if not parts:
        return pl.DataFrame(schema={"gsis_id": pl.Utf8, "season": pl.Int32,
                                    "week": pl.Int32, "depth_team": pl.Utf8,
                                    "dc_depth_position": pl.Utf8})
    return pl.concat(parts, how="vertical").unique(subset=["gsis_id", "season", "week"])


def _inj_view(injuries: pl.DataFrame) -> pl.DataFrame:
    return injuries.select(
        "gsis_id", "season", "week",
        pl.col("report_primary_injury").alias("inj_report_primary"),
        pl.col("report_status").alias("inj_report_status"),
        pl.col("practice_status").alias("inj_practice_status"))


def _ffo_view(ff_opp: pl.DataFrame) -> pl.DataFrame:
    return (ff_opp.with_columns(pl.col("season").cast(pl.Int32), pl.col("week").cast(pl.Int32))
            .select("player_id", "season", "week",
                    pl.col("total_fantasy_points_exp").alias("ffo_total_fp_exp"),
                    pl.col("total_yards_gained_exp").alias("ffo_total_yards_exp")))


def _present(raw: dict, name: str) -> bool:
    """True if an (enhancing) source was supplied and has rows."""
    f = raw.get(name)
    return f is not None and f.height > 0


# ---------------------------------------------------------------- history
def build_master(raw: dict) -> pl.DataFrame:
    """Completed-week master table (history), one row per player-week."""
    id_map = _id_map(raw["rosters_weekly"])
    eligible = _eligible_snaps(raw["snap_counts"], id_map)

    base = (raw["player_stats"]
            .filter(pl.col("position").is_in(SKILL))
            .join(eligible, left_on=["season", "week", "player_id"],
                  right_on=["season", "week", "gsis_id"], how="inner"))
    base = base.with_columns(_fantasy_points(base).alias("fantasy_points_half_ppr"))
    base = base.drop([c for c in ("fantasy_points", "fantasy_points_ppr") if c in base.columns])
    base = base.rename({"fantasy_points_half_ppr": "fantasy_points"})

    # Join the per-team schedule view on (game_id, TEAM) so each player gets
    # their own team's is_home / signed spread. Joining on game_id alone would
    # match both the home and away variants and mislabel ~half the rows.
    sched = _sched_team_view(raw["schedules"]).select(
        "game_id", "team", "is_home", "spread_line", "total_line", "roof", "surface")
    base = base.join(sched, on=["game_id", "team"], how="left")
    base = base.join(_roster_view(raw["rosters_weekly"]),
                     left_on=["player_id", "season", "week"],
                     right_on=["gsis_id", "season", "week"], how="left")
    if _present(raw, "injuries"):
        base = base.join(_inj_view(raw["injuries"]),
                         left_on=["player_id", "season", "week"],
                         right_on=["gsis_id", "season", "week"], how="left")
    if _present(raw, "depth_charts"):
        base = base.join(_depth_view(raw["depth_charts"], raw["schedules"]),
                         left_on=["player_id", "season", "week"],
                         right_on=["gsis_id", "season", "week"], how="left")
    if _present(raw, "ff_opportunity"):
        base = base.join(_ffo_view(raw["ff_opportunity"]),
                         on=["player_id", "season", "week"], how="left")
    base = base.unique(subset=["player_id", "season", "week"])
    return _select_master(base)


def _select_master(df: pl.DataFrame) -> pl.DataFrame:
    """Project to MASTER_SCHEMA: present columns cast to the canonical dtype,
    absent columns filled with a typed null. Guarantees a stable schema whether
    or not every (enhancing) source was supplied."""
    have = set(df.columns)
    return df.select([
        (pl.col(c).cast(dt, strict=False) if c in have else pl.lit(None, dtype=dt)).alias(c)
        for c, dt in MASTER_SCHEMA.items()
    ])


# ---------------------------------------------------------------- upcoming
def build_upcoming(history: pl.DataFrame, raw: dict, as_of: dict) -> pl.DataFrame:
    """Rows for the target (season, week): eligible players, NULL stats."""
    S, W = int(as_of["season"]), int(as_of["week"])

    games = _sched_team_view(raw["schedules"]).filter(
        (pl.col("season") == S) & (pl.col("week") == W)
    ).select("team", "opponent_team", "is_home", "spread_line", "total_line",
             "roof", "surface", "game_id")
    teams_playing = games["team"].unique().to_list()
    if not teams_playing:
        return _select_master(history.head(0))  # empty, correct schema

    # Established contributors: players in the current season's history; if the
    # season hasn't started, fall back to last season's contributors.
    cur = history.filter(pl.col("season") == S)
    if cur.height == 0:
        cur = history.filter(pl.col("season") == S - 1)
    if cur.height == 0:
        return _select_master(history.head(0))
    attrs = (cur.sort("week", descending=True)
             .unique(subset=["player_id"], keep="first", maintain_order=True)
             .select("player_id", "player_name", "player_display_name", "position",
                     pl.col("team").alias("_hist_team"), pl.col("years_exp").alias("_hist_exp")))

    # Current team / experience / status from the target week's roster, with
    # graceful fallback to the most recent roster, then to the history team.
    rost = _roster_view(raw["rosters_weekly"])
    rw = rost.filter((pl.col("season") == S) & (pl.col("week") == W))
    if rw.height == 0:
        rw = (rost.filter((pl.col("season") == S) & (pl.col("week") < W))
              .sort("week", descending=True).unique(subset=["gsis_id"], keep="first"))
    rw = rw.select(pl.col("gsis_id").alias("player_id"),
                   pl.col("years_exp").alias("_r_exp"),
                   pl.col("status").alias("status"),
                   "depth_chart_position")
    # current team from rosters_weekly (carries team column)
    team_now = (raw["rosters_weekly"]
                .filter((pl.col("season") == S) & (pl.col("week") <= W) & pl.col("gsis_id").is_not_null())
                .sort("week", descending=True)
                .unique(subset=["gsis_id"], keep="first")
                .select(pl.col("gsis_id").alias("player_id"), pl.col("team").alias("_r_team")))

    up = (attrs
          .join(rw, on="player_id", how="left")
          .join(team_now, on="player_id", how="left")
          .with_columns([
              pl.coalesce("_r_team", "_hist_team").alias("team"),
              pl.coalesce("_r_exp", "_hist_exp").alias("years_exp"),
          ]))
    # drop clearly-inactive players
    up = up.filter(~pl.col("status").is_in(list(INACTIVE_STATUS)) | pl.col("status").is_null())

    # attach the target week's game context (drops byes via inner join)
    up = up.join(games, on="team", how="inner")

    # week-W depth chart + injuries (pre-game, may be partially posted)
    if _present(raw, "depth_charts"):
        up = up.join(_depth_view(raw["depth_charts"], raw["schedules"])
                     .filter((pl.col("season") == S) & (pl.col("week") == W))
                     .select(pl.col("gsis_id").alias("player_id"), "depth_team", "dc_depth_position"),
                     on="player_id", how="left")
    if _present(raw, "injuries"):
        up = up.join(_inj_view(raw["injuries"]).filter((pl.col("season") == S) & (pl.col("week") == W))
                     .select(pl.col("gsis_id").alias("player_id"),
                             "inj_report_primary", "inj_report_status", "inj_practice_status"),
                     on="player_id", how="left")
        # players ruled OUT don't play
        up = up.filter((pl.col("inj_report_status") != "Out") | pl.col("inj_report_status").is_null())

    up = up.with_columns(pl.lit(S, dtype=pl.Int32).alias("season"),
                         pl.lit(W, dtype=pl.Int32).alias("week"))
    up = up.unique(subset=["player_id"], keep="first")
    return _select_master(up)


# ---------------------------------------------------------------- entrypoint
def assemble(raw: dict, as_of: dict):
    """Return (combined master = history + upcoming, upcoming key frame)."""
    S, W = int(as_of["season"]), int(as_of["week"])
    master = build_master(raw)
    history = master.filter((pl.col("season") < S) | ((pl.col("season") == S) & (pl.col("week") < W)))
    upcoming = build_upcoming(history, raw, as_of)
    # both already conform to MASTER_SCHEMA, so they stack cleanly
    combined = pl.concat([history, upcoming], how="vertical")
    keys = upcoming.select("player_id", "season", "week")
    return combined, keys
