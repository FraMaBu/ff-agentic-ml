# Inference Bundle — NFL Weekly Fantasy Projections

Self-contained artifact that turns raw nflreadpy frames into half-PPR weekly
projections. Built from the training repo (`nfl-poc`); consumed by the
projections app as an opaque dependency at `BUNDLE_DIR` (app spec §4).

## What's inside

```
bundle/
  __init__.py     # contract: required_sources(), predict(), METADATA
  assembly.py     # raw frames -> master table (history) + upcoming-week rows
  features.py     # frozen feature engineering (matches training exactly)
  models/model.txt# fitted LightGBM booster
  config.json     # feature order, history needs, clip, params, global_mean
  METADATA.json   # version, contract_version, model_type, trained_through, ...
```

## The model

A **single L1-loss LightGBM** (66 lagged, leakage-safe features). Validation
MAE 4.20 (2024); held-out test MAE 4.15 (2025) — 13% better than a 3-game
rolling-average baseline.

> Note: the app spec described a "LightGBM + CatBoost + MLP ensemble." That was
> **not** adopted — the extra models were measured to add nothing (prediction
> residuals 0.996-correlated, no diversity to blend). The contract is
> model-agnostic, so this single-model bundle satisfies it. `model_type` is
> `lightgbm_l1`. Worth updating the spec text to match.

## Contract

```python
import bundle
bundle.required_sources()          # manifest: which nflreadpy frames to fetch
bundle.predict(raw_frames, as_of)  # -> polars.DataFrame of projections
bundle.METADATA                    # version / contract_version / trained_through
```

`predict(raw_frames, as_of={"season": int, "week": int})` returns one row per
eligible player for the upcoming week:
`player_id, player_name, team, position, opponent, projected_points`
(sorted by `projected_points` desc). Eligibility is decided inside the bundle.

### Sources (7 — a lean subset; the model dropped the rest as noise)

| source           | tier      | used for |
|------------------|-----------|----------|
| `player_stats`   | critical  | fantasy points + all volume/yards/EPA features |
| `snap_counts`    | critical  | snap share (opportunity features + eligibility) |
| `schedules`      | critical  | opponent, vegas lines, home/away, who plays |
| `rosters_weekly` | critical  | pfr→gsis id bridge, experience, current team |
| `ff_opportunity` | enhancing | expected-FP / expected-yards features |
| `depth_charts`   | enhancing | depth-chart role |
| `injuries`       | enhancing | practice / report status |

Not fetched (unused by the model): `pbp`, `team_stats`, `nextgen_*`, `pfr_*`.

A missing **critical** source raises `bundle.MissingCriticalSource`. A missing
**enhancing** source still returns projections (its columns fall back to null).

## Rebuilding

From the training repo, after `python prepare.py` has produced `data/*.parquet`:

```bash
python build_bundle.py     # retrains on ALL data (2021-2025) -> writes model/config/metadata
```

The shipped model is trained on **every** completed week (the train/val/test
split was only for choosing the recipe). Re-run after each new completed week to
bake in fresh signals.

## Integration notes for the app

1. **Fetch the FULL prior season, not just its tail.** The model uses
   prior-season averages (`prev_*`) and career-to-date means (`car_*`), so
   `required_sources()` returns `prior_seasons: 1` alongside `history_weeks`.
   Fetch current-season-to-date **plus the entire prior season** for the 7
   sources. (`history_weeks: 18` covers the rolling windows within the current
   season.)
2. **Career features are approximated at serve time.** Training computed
   `car_*` over all seasons; serving sees ~2 seasons. Impact is small (career is
   one of several horizons; recent/season/prior-season features dominate and are
   exact). Increase `prior_seasons` for closer fidelity at the cost of larger
   pulls.
3. **Validated:** serve-time feature construction reproduces the training
   pipeline's predictions for completed weeks to within 0.0000 MAE.

## Dependencies

`polars`, `numpy`, `lightgbm` (see `requirements.txt`). No network access — the
app fetches data and hands frames in.
