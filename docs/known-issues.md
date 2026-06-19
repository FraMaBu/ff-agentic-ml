# Known data/feature bugs

Three bugs found while serving the **v1.0.0** bundle in the `ml-fantasy-app`
projections app. All lived in the data/feature pipeline here.

> **Status: all three RESOLVED in bundle v1.1.0** (2026-06-19). Fixes applied to
> `prepare.py` (training) and `bundle/assembly.py` (serving, kept in lockstep),
> data regenerated, and the model retrained. Multi-seed held-out validation
> (fit 2021–23, eval 2024/2025; 5 seeds): **2025 test MAE 4.167 → 4.125**
> (−0.042, ~9× the run-to-run std) and **2024 val 4.204 → 4.204** (flat, as
> expected — 2024 only saw the spread fix). The 2021–2024 `depth_team` values
> are byte-identical to pre-fix, so the only training-data deltas are the
> repopulated 2025 depth and the team-signed spread.

**Retrain chain that was run:** `prepare.py` (fixed) → regenerate `data/*.parquet`
→ `build_bundle.py` (retrain) → bundle `version` bumped `1.0.0` → `1.1.0`.
The splits were regenerated from the cached `data/raw/` frames (offline mode:
`PREPARE_USE_CACHE=1`), which already contained the 2025 new-schema depth charts
— isolating the change to exactly these fixes.

---

## Issue 1 — `depth_charts` schema drift: model trained on a feature it no longer receives

**Labels:** bug · data-pipeline · train-serve-skew **Severity:** medium-high
**Status:** ✅ RESOLVED (v1.1.0)

### Summary
nflverse reformatted the `depth_charts` dataset to a new daily-snapshot schema.
`prepare.py` (and the frozen bundle copy) still read the **old weekly columns**,
so: (a) live data no longer has them, and (b) the shipped model was trained on
`depth_team` values that could **no longer be reproduced at serve time** →
train/serve skew on `depth_team_n`.

### Evidence
- The live API is **split by season**: `load_depth_charts(seasons=2021)` returns
  the OLD schema (`season`, `week`, `depth_team` ∈ {1,2,3}); `seasons=2025`
  returns the NEW daily-snapshot schema
  `['dt','team','player_name','espn_id','gsis_id','pos_grp_id','pos_grp','pos_id','pos_name','pos_abb','pos_slot','pos_rank']`
  — no `season`/`week`/`depth_team`, ranks 1–15 (positional rank, not team unit).
- `prepare.py` `join_depth_charts` selected `gsis_id, season, week, depth_team,
  depth_position` → `ColumnNotFoundError` on the new schema.
- `data/train.parquet`: `depth_team` was present and **94.6% non-null** → the
  shipped model learned it; but 2025 (`test.parquet`) was **0% non-null**.
- At serve time the app detected the drift, dropped `depth_charts`, and
  `depth_team_n` was null for every player.
- **Not** a client-version issue: nflreadpy 0.1.0–0.1.5 all download the same
  reformatted release file.

### Fix applied
Rewrote depth ingestion to be **schema-drift tolerant** (handles both schemas,
since training data spans the boundary): old weekly rows pass through; new
daily-snapshot rows are restricted to the **offensive skill slot** (`pos_abb ∈
{QB,RB,WR,TE}` — a player also appears under special-teams/secondary roles like
KR/PR/LCB with their own `pos_rank`), assigned a `(season, week)` via an **as-of
join** to each team's pre-kickoff snapshot (latest `dt` ≤ kickoff, per team), and
deduped to their top (minimum) `pos_rank` → `depth_team`. See
`prepare.py::_depth_to_weekly` / `_kickoffs` and the frozen copy
`bundle/assembly.py::_depth_view` / `_kickoffs`.

### Acceptance — met
`prepare.py` ingests depth without error; regenerated 2025 `depth_team`
**0% → 99.3%** non-null; serve-time (in-season) `depth_team_n` **~94–96%**
non-null; 2021–2024 `depth_team` unchanged.

---

## Issue 2 — `spread_line` is not team-relative: the model can't see favoritism

**Labels:** bug · feature-engineering · model-quality **Severity:** medium-high
**Status:** ✅ RESOLVED (v1.1.0)

### Summary
`spread_line` is a single **game-level** number (home-team perspective). The
pipeline assigned it to every player on **both** teams without signing it, so the
favorite and the underdog got an identical value. Baked into the training data
and the shipped model.

### Evidence
- `prepare.py` `join_schedules` joined `spread_line` and computed `is_home`, but
  **never signed the spread per team**.
- `data/train.parquet`: of 569 games with both home & away players present,
  **569 (100%) shared the same `spread_line`** → unsigned.
- Sign convention (verified on 2025): `corr(spread_line, home_margin) = +0.51`
  ⇒ positive `spread_line` = **home** favored.

### Fix applied
Signed the spread to each team's own expected-margin perspective in
`prepare.py::join_schedules` (`team == home_team ? spread_line : -spread_line`)
and in the frozen serving copy `bundle/assembly.py::_sched_team_view` (away row
negates `spread_line`). Train and serve now produce identical team-signed values.

### Acceptance — met
Away team's `spread_line` = negation of the home team's for the same game
(regenerated 2025: **285/285** two-sided games sign-flipped, 0 sharing one
value; serve-time history: **854/854**); retrained held-out 2025 MAE improved
(see status block).

---

## Issue 3 — bundle `build_master` mislabels `is_home`/`spread` for history rows (serving-only)

**Labels:** bug · serving · latent **Severity:** low (was harmless)
**Status:** ✅ RESOLVED (v1.1.0)

### Summary
In the bundle's `assembly.py`, `build_master` joined the per-team schedule view on
`game_id` **only** (the `.select(...)` dropped `team`), so every history row
matched **both** the home and away variants and `.unique()` kept one —
mislabeling ~half the rows.

### Evidence
- `build_master` on 2025: **2713 / 5428 history rows (50%)** had `is_home`
  ≠ `(team == home_team)`.

### Why it was harmless
`predict()` outputs only the upcoming-week rows (from `build_upcoming`, which
joins on `team` → correct). History `is_home`/`spread_line` are context features
used only on the predicted row and are **not** rolled, so the mislabeled history
values never fed a feature. Still a latent correctness bug and a divergence from
`prepare.py`.

### Fix applied
Kept `team` in the team-schedule view and joined `build_master` on
`["game_id", "team"]` (folded in alongside the Issue-2 sign fix, so the per-team
view now carries the correctly-signed spread too).

### Acceptance — met
`build_master`'s `is_home` matches `team == home_team` for **100%** of rows
(0 / 26,788 mismatches).
