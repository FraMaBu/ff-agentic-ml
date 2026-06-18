"""
Inference bundle for the Fantasy Weekly Projections app.

Self-contained: given raw nflreadpy frames + an as_of week, returns one
half-PPR point projection per eligible skill player. The app treats this as
an opaque dependency (see the app spec, §4).

Public contract:
    required_sources() -> manifest
    predict(raw_frames: dict[str, pl.DataFrame], as_of: {season, week}) -> pl.DataFrame
    METADATA: dict

The fitted model is a single L1 LightGBM (val MAE 4.20 / held-out-2025 4.15).
The spec's "LightGBM+CatBoost+MLP ensemble" was not adopted: the extra models
were measured to add nothing (residuals 0.996-correlated). The contract is
model-agnostic, so this single-model bundle satisfies it.
"""

import os
import json
import polars as pl
import numpy as np
import lightgbm as lgb

from . import assembly
from . import features

_DIR = os.path.dirname(__file__)


def _load_json(name: str) -> dict:
    with open(os.path.join(_DIR, name)) as f:
        return json.load(f)


CONFIG = _load_json("config.json")
METADATA = _load_json("METADATA.json")

_booster = None


def _model() -> lgb.Booster:
    global _booster
    if _booster is None:
        _booster = lgb.Booster(model_file=os.path.join(_DIR, "models", "model.txt"))
    return _booster


class MissingCriticalSource(Exception):
    """Raised by predict() when a critical source is absent or empty."""


_SOURCES = [
    ("player_stats", "critical"),
    ("snap_counts", "critical"),
    ("schedules", "critical"),
    ("rosters_weekly", "critical"),
    ("ff_opportunity", "enhancing"),
    ("depth_charts", "enhancing"),
    ("injuries", "enhancing"),
]
_CRITICAL = [n for n, t in _SOURCES if t == "critical"]


def required_sources() -> dict:
    return {
        "sources": [{"name": n, "tier": t} for n, t in _SOURCES],
        # longest fixed rolling window the features use
        "history_weeks": CONFIG["history_weeks"],
        # the model uses prior-season averages, so the FULL prior season is
        # needed (not just its tail) for best fidelity.
        "include_prior_season_tail": True,
        "prior_seasons": CONFIG.get("prior_seasons", 1),
    }


def predict(raw_frames: dict, as_of: dict) -> pl.DataFrame:
    """One row per eligible player for the upcoming (season, week)."""
    if not isinstance(as_of, dict) or "season" not in as_of or "week" not in as_of:
        raise ValueError("as_of must be a dict with integer 'season' and 'week'")
    int(as_of["season"]); int(as_of["week"])  # fail fast on non-int
    if not isinstance(raw_frames, dict):
        raise ValueError("raw_frames must be a dict[str, polars.DataFrame]")
    for s in _CRITICAL:
        f = raw_frames.get(s)
        if f is None or getattr(f, "height", 0) == 0:
            raise MissingCriticalSource(s)

    combined, keys = assembly.assemble(raw_frames, as_of)
    if keys.height == 0:
        return _empty_output()

    feat = features.build_features(combined)
    S, W = int(as_of["season"]), int(as_of["week"])
    up = feat.filter((pl.col("season") == S) & (pl.col("week") == W))

    order = CONFIG["feature_order"]
    X = up.select([pl.col(c).cast(pl.Float64) for c in order]).to_numpy()
    preds = np.clip(_model().predict(X), CONFIG["clip_min"], None)

    out = up.select(
        pl.col("player_id"),
        pl.col("player_display_name").alias("player_name"),
        pl.col("team"),
        pl.col("position"),
        pl.col("opponent_team").alias("opponent"),
    ).with_columns(pl.Series("projected_points", np.round(preds, 2)))
    return out.sort("projected_points", descending=True)


def _empty_output() -> pl.DataFrame:
    return pl.DataFrame(schema={
        "player_id": pl.String, "player_name": pl.String, "team": pl.String,
        "position": pl.String, "opponent": pl.String, "projected_points": pl.Float64,
    })
