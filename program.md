# Research Plan: NFL Fantasy Points Prediction

## Objective

Minimize MAE on half-PPR fantasy point predictions for offensive skill positions (QB, RB, WR, TE). The current best MAE is recorded in `results.tsv`. Beat it.

## Setup

To set up a new experiment run:

1. **Agree on a run tag** with the human (e.g., `mar20`). The branch `autoresearch/<tag>` must not already exist.
2. **Create the branch:** `git checkout -b autoresearch/<tag>` from current main.
3. **Read the in-scope files:** The repo is small. Read these for full context:
   - `program.md` — this file, your instructions. Do not modify
   - `eval.py` — fixed evaluation harness. Do not modify.
   - `train.py` — the file you modify.
4. **Verify data exists:** Check that `data/train.parquet` and `data/val.parquet` exist. If not, tell the human to run `python prepare.py`.
5. **Initialize `results.tsv`** if it doesn't exist (the first eval run creates it).
6. **Confirm and go.**

Once you get confirmation, kick off the experimentation.

## Rules

1. **You may only modify `train.py`.** Everything else is locked: `program.md` (this file), `eval.py`, `prepare.py`, `data/`. Do not touch them.
2. **Run every experiment with `python eval.py`.** It loads the data, calls your `train_and_predict`, computes MAE, and logs the result. You never compute MAE yourself.
3. **Each experiment has a 2-minute time budget.** If `train_and_predict` exceeds 120 seconds, it is killed and logged as a discard.
4. **Do not install new packages or add dependencies.** Use only what's available in the virtual environment.

## The Experiment Loop

LOOP FOREVER:
1. Review the current state: `results.tsv`, the current `train.py`, and what has/hasn't worked.
2. Modify `train.py` with an experimental idea.
3. `git commit` the change with a descriptive message.
4. Run `python eval.py > run.log 2>&1` (redirect output — do NOT flood your context).
5. Check the exit code: `echo $?` — 0 = keep, 1 = discard.
6. Read the result: `tail -5 run.log`.
7. Log interpretation:
   - **Keep (exit 0):** MAE improved. The branch advances.
   - **Discard (exit 1):** MAE did not improve. Run `git reset --hard HEAD~1` to revert.
8. Repeat.

The branch tip always represents the best result so far.

## Crash Handling

- If a run crashes, use your judgement:
  - **Trivial fix** (typo, missing import, wrong column name): fix it and re-run.
  - **Fundamentally broken idea** (can't work within the constraints): log it mentally, revert, move on.
- If you can't get something to work after 2–3 attempts, give up on that idea and try something else.

## Autonomy

**NEVER STOP.** Once the experiment loop begins, do NOT pause to ask the human. Do NOT ask "should I keep going?" or "is this a good stopping point?". The human might be asleep or away from the computer and expects you to continue working **indefinitely** until manually stopped.

If you run out of ideas, think harder:
- Re-read the data columns for angles you haven't tried.
- Try combining previous near-misses.
- Try the opposite of what failed (if adding features hurt, try removing them).
- Try more radical changes (different model class, different target transformation).
- Check `results.tsv` for patterns in what worked vs. what didn't.

## Contract with eval.py

`train.py` must define:
- `train_and_predict(train_df: pl.DataFrame, val_df: pl.DataFrame) -> pl.Series` — one predicted fantasy_points value per row in val_df
- `MODEL_TYPE: str` — model class name (e.g., "rolling_avg", "ridge", "xgboost")
- `DESCRIPTION: str` — one-line summary of what this experiment tries

## Data

The train and val DataFrames are wide master tables (~184 columns) with all features pre-joined. Key column groups:

- **Player stats:** passing_yards, rushing_yards, receptions, targets, etc.
- **Snap counts:** offense_pct, offense_snaps
- **Schedule/game context:** spread_line, total_line, is_home, surface, roof
- **Injuries:** inj_report_status, inj_practice_status, inj_report_primary
- **Roster:** height, weight, years_exp
- **Depth charts:** dc_depth_position, depth_team
- **Next Gen Stats (passing):** ng_time_to_throw, ng_aggressiveness, ng_passer_rating, etc.
- **Next Gen Stats (receiving):** ng_cushion, ng_separation, ng_catch_pct, ng_yac, etc.
- **Next Gen Stats (rushing):** ng_rush_efficiency, ng_time_to_los, ng_rush_yards_over_expected, etc.
- **PFR advanced:** pfr_passing_drops, pfr_bad_throws, pfr_times_pressured, pfr_rush_broken_tackles, pfr_rec_drops, etc.
- **Team stats:** tm_passing_yards, tm_rushing_epa, opp_passing_yards, opp_rushing_epa, etc.
- **Fantasy opportunity:** ffo_total_fp_exp, ffo_total_fp_diff, ffo_total_yards_exp, etc.

Target column: `fantasy_points`
Player identifier: `player_id`
Time keys: `season`, `week`
Position: `position` (QB, RB, WR, TE)

## Strategy

Start simple, increase complexity only when it clearly pays off. Use Occam's razor as a guiding principle.

Potential progression (not binding - just for inspiration):
1. **Rolling average baseline** — This is the floor to beat.
2. **Ridge regression** with basic features (recent averages, position, home/away).
3. **Feature engineering** — rolling stats, matchup features, lag features. Be careful about leakage: never use current or future week actuals as features.
4. **Gradient-boosted trees** (XGBoost, LightGBM, or CatBoost) if linear models plateau. CatBoost handles categorical features (position, team, surface, injury status) natively — no encoding needed.
5. **Position-specific models** — QBs, RBs, WRs, TEs score differently. Splitting may help.
6. **Bayesian modeling** (PyMC) — a fundamentally different paradigm. Hierarchical models can share information across positions while allowing position-specific effects. Priors can encode domain knowledge (e.g., QBs score higher than TEs).

## What to Avoid

- **Data leakage:** Never use current-week or future-week actuals as features. All features must be computable before the game starts.
- **Over-engineering:** A marginal gain from a fragile 500-line pipeline is worse than a robust 50-line model.
- **Ignoring failures:** When an experiment is discarded, understand why before trying the next thing. Check `results.tsv` for patterns.
