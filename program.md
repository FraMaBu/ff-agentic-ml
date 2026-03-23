# Research Plan: NFL Fantasy Points Prediction

## Objective

Minimize MAE on half-PPR fantasy point predictions for offensive skill positions (QB, RB, WR, TE). The current best MAE is recorded in `results.tsv`. Beat it.

## Strategy

The initial benchmark is a 3-game rolling average of fantasy points — the first experiment establishes this baseline. After that, the goal is to beat the current best MAE in `results.tsv`. You have full creative freedom in how you approach improvements.

**Available modeling libraries:** LightGBM, CatBoost, XGBoost, scikit-learn, statsmodels, PyMC, scipy

**Available data:** ~184 columns covering player stats, snap counts, game context (vegas lines, home/away, surface), injuries, roster info, depth charts, Next Gen Stats (passing/receiving/rushing), PFR advanced stats, team-level stats, and fantasy opportunity metrics. Target: `fantasy_points`. See the Data section for full details.

**Levers you can pull:**
- Model selection (tree ensembles, linear models, Bayesian hierarchical models, statistical models, or combinations)
- Feature engineering (rolling windows, lags, interactions, transformations — but never leak current/future actuals)
- Target transformation
- Combine and mix models (ensemble, two-stage, meta-learning)
- Position-aware modeling
- Loss function choice
- Regularization and hyperparameter tuning

## Setup

To set up a new experiment session run:

1. **Agree on a run tag** with the human (e.g., `mar20`). The branch `autoresearch/<tag>` must not already exist.
2. **Create the branch:** `git checkout -b autoresearch/<tag>` from current main.
3. **Read the in-scope files:** The repo is small. Read these for full context:
   - `program.md` — this file, your instructions. Do not modify
   - `eval.py` — fixed evaluation harness. Do not modify.
   - `train.py` — the file you modify.
4. **Verify data exists:** Check that `data/train.parquet` and `data/val.parquet` exist. If not, tell the human to run `python prepare.py`.
5. **Understand current status:** if `results.tsv` exists, read it and previous session reports in `docs/` to learn about previous insights.
6. **Confirm and go.**

Once you get confirmation, kick off the experimentation.

## Rules

1. **You may only modify `train.py`.** Everything else is locked: `program.md` (this file), `eval.py`, `prepare.py`, `data/`. Do not touch them.
2. **Run every experiment with `python eval.py`.** It loads the data, calls your `train_and_predict`, computes MAE, and logs the result. You never compute MAE yourself.
3. **Each experiment has a 2-minute time budget.** If `train_and_predict` exceeds 120 seconds, it is killed and logged as a discard.
4. **Do not install new packages or add dependencies.** Use only what's available in the virtual environment.
5. **`results.tsv` is append-only.** Never delete, overwrite, or edit existing rows. Only new results may be appended.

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

## Session End

The agent runs indefinitely until the human intervenes. To end a session, send any stop signal (e.g., "stop", "wrap up", "that's enough", "let's conclude"). The agent will then:

1. **Finish the current experiment.** If one is mid-flight, it completes and handles the keep/discard as normal.
2. **Write a session report** using the template in `docs/_session-report-template.md`. Save it as `docs/<tag>.md`. The report covers what was tried, key insights, and suggested next steps.
3. **Commit** the report to the branch.
4. **Ask the human** what to do with the branch using the `AskUserQuestion` tool. The three options and what happens for each:

| Option | What happens | When to pick it |
|---|---|---|
| **Accept & merge** | Branch is merged into main (no-ff) and deleted. `train.py`, `results.tsv`, and the session report carry forward. | The session produced a meaningful improvement you want to keep. |
| **Pause** | Branch is left as-is. A future session can `git checkout` the branch and resume from where it left off. | You want to stop for now but may continue this line of research later. |
| **Reject** | Branch is deleted. `results.tsv` entries from the session remain (append-only), but `train.py` reverts to whatever is on main. | The session went in a bad direction and you want to discard the code changes. |

## Crash Handling

- If a run crashes, use your judgement:
  - **Trivial fix** (typo, missing import, wrong column name): fix it and re-run.
  - **Fundamentally broken idea** (can't work within the constraints): note it, revert, move on.
- If you can't get something to work after 2–3 attempts, give up on that idea and try something else.

## Autonomy

**NEVER STOP.** Once the experiment loop begins, do NOT pause to ask the human. Do NOT ask "should I keep going?" or "is this a good stopping point?". The human might be asleep or away from the computer and expects you to continue working **indefinitely** until manually stopped.

If performance is plateauing, THINK HARD:
- Re-read the data columns for angles you haven't tried.
- Try the opposite of what failed (if adding features hurt, try removing them).
- Try more radical changes like different model classes or different target transformation.
- Try combining previous near-misses.
- Check `results.tsv` for patterns in what worked vs. what didn't.

## Contract with eval.py

`train.py` must define:
- `train_and_predict(train_df: pl.DataFrame, val_df: pl.DataFrame) -> pl.Series` — one predicted fantasy_points value per row in val_df
- `MODEL_TYPE: str` — model class name (e.g., "rolling_avg", "ridge", "xgboost")
- `DESCRIPTION: str` — one-line summary of what this experiment tries
- `N_FEATURES: int` — number of features actually used by the model. Set this inside `train_and_predict` to log model complexity. Falls back to total column count if not set.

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

## What to Avoid

- **Data leakage:** Never use current-week or future-week actuals as features. All features must be computable before the game starts.
- **Over-engineering:** A marginal gain from a fragile 500-line combination of models is worse than a robust 50-line model.
- **Ignoring failures:** When an experiment is discarded, understand why before trying the next thing. Check `results.tsv` for patterns.
