# Fantasy Football Agentic ML

The purpose of this repo is to train a machine learning model with an agentic, autonomous research loop that optimizes weekly fantasy point predictions (half PPR) for NFL skill positions (QB, RB, WR, TE).

Inspired by the [autoresearch](https://github.com/karpathy/autoresearch) pattern by Karpathy.

## Setup

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
git clone https://github.com/FraMaBu/ff-agentic-ml.git
cd ff-agentic-ml
uv sync
uv run prepare.py
```

`prepare.py` downloads all data from nflreadpy, applies filters (snap share > 10%, skill positions only), and saves train/val/test splits to `data/`.

## Running the experiment loop

Start the agent and point it at the research plan:

```bash
claude --print "Read program.md and setup."
```

The agent will agree on a run tag, create a branch (`autoresearch/<tag>`), verify the data, and ask for confirmation before kicking off. It then modifies `train.py` and runs `uv run eval.py` in a loop — autonomously, indefinitely, until manually stopped. Results are logged to `results.tsv`.

## Predicting the upcoming week

Turn the current best model into actual projections:

```bash
uv run predict.py                          # auto-detect the upcoming week
uv run predict.py --season 2025 --week 15  # explicit target (e.g. backtests)
uv run predict.py ... --use-cache          # offline, against data/raw/
```

`predict.py` retrains the recipe in `train.py` on **every** completed week (~2 s) and predicts the target week's player slate, so there is no model artifact to version or sync — any `train.py` a research session produces is served automatically via the loop's `train_and_predict` contract. Projections land in `data/predictions/<season>_wk<week>.csv` (`player_id, player_name, team, position, opponent, projected_points`, sorted descending).

## Approach

The agent starts from a rolling average baseline (MAE ~4.70) and progressively explores more complex models: ridge regression, feature engineering, gradient-boosted trees (XGBoost/LightGBM/CatBoost), and position-specific models. Each experiment is time-boxed to 2 minutes and scored on MAE against a validation set (2024 season). The test set (2025 season) is held out and never seen during the loop.

## Project structure

The key files - making the agentic autoresearch loop work - are listed below:

| File | Role | Agent Mutable? |
|---|---|---|
| `program.md` | Research plan for the agent | No |
| `prepare.py` | Data pipeline (run once during setup) | No |
| `eval.py` | Evaluation harness | No |
| `predict.py` | Prediction harness (serves the current `train.py`) | No |
| `train.py` | Model code | Yes — agent modifies this |
| `results.tsv` | Experiment log (auto-generated) | Append-only |
