# NFL Fantasy Points — Autoresearch PoC

Autonomous research loop that optimizes weekly fantasy point predictions (half PPR) for NFL skill positions (QB, RB, WR, TE).

Based on the [autoresearch](https://github.com/karpathy/autoresearch) pattern by Karpathy.

## Setup

```bash
git init
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python prepare.py
git add -A && git commit -m "initial commit"
```

`prepare.py` downloads all data from nflreadpy, applies filters (snap share > 10%, skill positions only), and saves train/val/test splits to `data/`.

## Running the experiment loop

Start the agent and point it at the research plan:

```bash
claude --print "Read program.md and start the experiment loop."
```

The agent will agree on a run tag, create a branch (`autoresearch/<tag>`), verify the data, and ask for confirmation before kicking off. It then modifies `train.py` and runs `python eval.py` in a loop — autonomously, indefinitely, until manually stopped. Results are logged to `results.tsv`.

## Approach

The agent starts from a rolling average baseline (MAE ~4.70) and progressively explores more complex models: ridge regression, feature engineering, gradient-boosted trees (XGBoost/LightGBM/CatBoost), position-specific models, and Bayesian hierarchical models (PyMC). Each experiment is time-boxed to 2 minutes and scored on MAE against a validation set (2024 season). The test set (2025 season) is held out and never seen during the loop.

## Ending a session

The agent runs autonomously and indefinitely until you intervene. To end a session, send any stop signal — e.g., "stop", "wrap up", "that's enough". The agent will:

1. Finish the current experiment (if one is mid-flight).
2. Write a session report to `docs/<tag>.md` covering what was tried, key insights, and suggested next steps.
3. Commit the report to the branch.
4. Ask you what to do with the branch:

| Option | What happens | When to pick it |
|---|---|---|
| **Accept & merge** | Branch is merged into main and deleted. `train.py`, `results.tsv`, and the session report carry forward. | The session produced an improvement you want to keep. |
| **Pause** | Branch is left as-is. A future session can check it out and resume. | You want to stop now but may continue later. |
| **Reject** | Branch is deleted. `results.tsv` entries remain (append-only), but `train.py` reverts to main. | The session went in a bad direction. |

## Project structure

| File | Role | Mutable? |
|---|---|---|
| `program.md` | Research plan for the agent | No |
| `prepare.py` | Data pipeline (run once during setup) | No |
| `eval.py` | Evaluation harness | No |
| `train.py` | Model code | Yes — agent modifies this |
| `results.tsv` | Experiment log (auto-generated) | Append-only |
