# Known data/feature bugs

Three bugs found while serving the **v1.0.0** bundle in the `ml-fantasy-app`
projections app. All live in the data/feature pipeline here.

- **Issues 1 & 2 are baked into the shipped model** → require a **retrain**.
- **Issue 3 is serving-only** (bundle `assembly.py`) and currently harmless, but
  it's a latent correctness bug worth fixing.

**Retrain chain for #1 and #2:**
`prepare.py` (fix) → re-run `prepare.py` to regenerate `data/*.parquet` →
re-run `build_bundle.py` to retrain → ship a new bundle (bump `version`).
`build_bundle.py` itself needs **no code change** — but it must be re-run on
regenerated data, and it *can't* be (for #1) until `prepare.py`'s depth-chart
ingestion is fixed (otherwise `prepare.py` crashes).

---

## Issue 1 — `depth_charts` schema drift: model trained on a feature it no longer receives

**Labels:** bug · data-pipeline · train-serve-skew **Severity:** medium-high

### Summary
nflverse reformatted the `depth_charts` dataset to a new daily-snapshot schema.
`prepare.py` (and the frozen bundle copy) still read the **old weekly columns**,
so: (a) live data no longer has them, and (b) the shipped model was trained on
`depth_team` values that can **no longer be reproduced at serve time** →
train/serve skew on `depth_team_n`.

### Evidence
- Current `nflreadpy.load_depth_charts(seasons=[2025])` columns:
  `['dt','team','player_name','espn_id','gsis_id','pos_grp_id','pos_grp','pos_id','pos_name','pos_abb','pos_slot','pos_rank']`
  — no `season` / `week` / `depth_team` / `depth_position`.
- `prepare.py:161` `join_depth_charts` selects
  `gsis_id, season, week, depth_team, depth_position` → now `ColumnNotFoundError`.
- `data/train.parquet`: `depth_team` is present and **94.6% non-null** → the
  shipped model learned it.
- At serve time the app detects the drift, drops `depth_charts` (enhancing →
  `degraded`), and `depth_team_n` is null for every player.
- **Not** a client-version issue: nflreadpy 0.1.0–0.1.5 all download the same
  reformatted release file, so pinning can't restore the old columns.

### Affected code
- `prepare.py:39-43` (load), `prepare.py:161-168` (`join_depth_charts`)
- `bundle/assembly.py::_depth_view` (frozen copy)
- `build_bundle.py` — **indirectly**: trains on `data/*.parquet` carrying the
  now-unreproducible `depth_team`; and fresh data can't be generated until this
  is fixed.

### Proposed fix (training)
Rewrite depth ingestion for the new schema (confirm semantics vs. the nflverse
dictionary): map `pos_rank` → depth order (the numeric `depth_team_n` wants),
`pos_abb` → position; derive `(season, week)` from `dt` by joining the schedule,
selecting the pre-kickoff snapshot per `(gsis_id, season, week)` and deduping to
weekly granularity. Then regenerate data → retrain → ship.

### Acceptance
`prepare.py` ingests depth without error; `depth_team` repopulates; serve-time
`depth_team_n` is non-null for current players; app data-health shows
`depth_charts` healthy.

---

## Issue 2 — `spread_line` is not team-relative: the model can't see favoritism

**Labels:** bug · feature-engineering · model-quality **Severity:** medium-high

### Summary
`spread_line` is a single **game-level** number (home-team perspective). The
pipeline assigns it to every player on **both** teams without signing it, so the
favorite and the underdog get an identical value. The model can only recover who
is favored indirectly via the `is_home × spread_line` interaction. Baked into
the training data and the shipped model.

### Evidence
- `prepare.py:108-124` `join_schedules` joins `spread_line` and computes
  `is_home`, but **never signs the spread per team**.
- `data/train.parquet`: of 569 games with both home & away players present,
  **569 (100%) share the same `spread_line`** across the two teams → unsigned.
- Serving reproduces it: 2026 Wk 1 `SF @ LA` (LA favored by 3) → Purdy (SF) and
  Stafford (LA) both get `spread_line = 3.0`; only `is_home` differs. SHAP shows
  the model has no directional favoritism signal beyond home field.
- Sign convention (verified on 2025): `corr(spread_line, home_margin) = +0.51`
  ⇒ positive `spread_line` = **home** favored.

### Affected code
- `prepare.py:108-124` (`join_schedules`)
- `bundle/assembly.py::_sched_team_view` / `build_upcoming` (frozen copy)
- `build_bundle.py` — **indirectly**: trained on the unsigned feature.

### Proposed fix (training)
Sign the spread per team in `join_schedules` — the team's own expected margin:
```python
df = df.with_columns(
    pl.when(pl.col("team") == pl.col("home_team"))
      .then(pl.col("spread_line"))
      .otherwise(-pl.col("spread_line"))
      .alias("spread_line")
)
```
Then regenerate data → retrain → ship. (Keep the same fix in the bundle's
serving copy so train/serve stay aligned.)

### Acceptance
Away team's `spread_line` = negation of the home team's for the same game; the
retrained model shows non-trivial sensitivity to the signed spread; held-out MAE
holds or improves.

---

## Issue 3 — bundle `build_master` mislabels `is_home`/`spread` for history rows (serving-only)

**Labels:** bug · serving · latent **Severity:** low (currently harmless)

### Summary
In the bundle's `assembly.py`, `build_master` joins the per-team schedule view on
`game_id` **only** (the `.select(...)` drops `team`), so every history row
matches **both** the home and away variants and `.unique()` keeps one —
mislabeling ~half the rows.

### Evidence
- `build_master` on 2025: **2713 / 5428 history rows (50%)** have `is_home`
  ≠ `(team == home_team)` — every away-team player is flagged `is_home = 1` and
  gets the home-perspective spread.

### Why it's currently harmless
`predict()` outputs only the upcoming-week rows, which come from
`build_upcoming` (joins the schedule on `team` → correct `is_home`/spread).
History `is_home`/`spread_line` are context features used only on the predicted
row and are **not** rolled, so the mislabeled history values never feed a
feature. (This is also why the README's 0.0000-MAE reproduction still holds.)
But it's a latent correctness bug and diverges from `prepare.py`, which gets
`is_home` right.

### Affected code
- `bundle/assembly.py::build_master` — the
  `_sched_team_view(raw["schedules"]).select("game_id", "is_home", ...)` join on
  `game_id`.
- **Not** `build_bundle.py` / training (those use `prepare.py`'s correct master).

### Proposed fix (serving)
Keep `team` in the team-schedule view and join `build_master` on
`["game_id", "team"]` (or rewrite `build_master` to mirror
`prepare.py::join_schedules`). Fold in alongside the Issue-2 sign fix.

### Acceptance
`build_master`'s `is_home` matches `team == home_team` for 100% of rows.
