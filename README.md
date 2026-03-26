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
claude --print "Read program.md and setup."
```

The agent will agree on a run tag, create a branch (`autoresearch/<tag>`), verify the data, and ask for confirmation before kicking off. It then modifies `train.py` and runs `python eval.py` in a loop — autonomously, indefinitely, until manually stopped. Results are logged to `results.tsv`.

## Approach

The agent starts from a rolling average baseline (MAE ~4.70) and progressively explores more complex models: ridge regression, feature engineering, gradient-boosted trees (XGBoost/LightGBM/CatBoost), position-specific models, and Bayesian hierarchical models (PyMC). Each experiment is time-boxed to 2 minutes and scored on MAE against a validation set (2024 season). The test set (2025 season) is held out and never seen during the loop.

## Project structure

The key files - making the agentic autoresearch loop work - are listed below:

| File | Role | Agent Mutable? |
|---|---|---|
| `program.md` | Research plan for the agent | No |
| `prepare.py` | Data pipeline (run once during setup) | No |
| `eval.py` | Evaluation harness | No |
| `train.py` | Model code | Yes — agent modifies this |
| `results.tsv` | Experiment log (auto-generated) | Append-only |
