---
name: diagnose-model
description: Run model diagnostics and generate an evaluation report with metrics, plots, and analysis. Use when the user asks to evaluate, diagnose, or analyze a model — e.g., "run diagnostics", "evaluate the model", "how good is experiment 38", "model report", "analyze predictions", "diagnose model". Also trigger on "/diagnose-model".
---

# Model Diagnostics

Run the diagnostic script to compute metrics and generate plots, then write an evaluation report with analytical commentary.

## Steps

### 1. Determine which model to evaluate

- **Current model** (default): Evaluate the current `train.py`.
- **By experiment number**: If the user says e.g. "experiment 38", look up its commit hash in `results.tsv` and pass `--commit <hash>`.
- **By commit hash**: Pass directly via `--commit <hash>`.

### 2. Identify the grouping column

Read `train.py` to understand the model. Choose the most meaningful categorical column in the validation data for the performance breakdown. Pass it as `--group-by <column>`.

### 3. Run the diagnostic script

```bash
python .claude/skills/diagnose-model/scripts/diagnose.py \
  --group-by <column> \
  --output-dir docs/diagnostics \
  [--commit <hash>] \
  > /dev/null 2>&1
```

The script never modifies `train.py` — it loads previous commits via a temp directory.

### 4. Read results and plots

- Read `docs/diagnostics/results.json` for all computed metrics.
- The script generates individual plot files — view each one:
  - `mae_by_group.png` — for Section 2 (Performance Breakdown), only if `--group-by` was used
  - `error_histogram.png` — for Section 4 (Error Distribution)
  - `prediction_buckets.png` — for Section 5 (Prediction Bucket Analysis)

### 5. Write the evaluation report

Use the JSON data and plots to write the report. The script provides the numbers — your job is to choose the most relevant metrics for this model and domain, present them clearly, and add analytical commentary that interprets what they mean.

For the baselines section, check `results.tsv` for baseline experiments to compare against. The script always computes a global mean baseline.

The report must start with a header block (date, model, target, data sizes) followed by these 6 sections. Embed the generated plots in the sections where they belong (referenced as `diagnostics/<filename>.png`). Choose table columns, metrics, and framing appropriate to the model and domain — don't use a one-size-fits-all table layout.

**Section 1 — Overall Performance.** Present the key metrics from the JSON. Interpret what they reveal about model quality — how much variance is explained, whether predictions are biased, how the error distribution is shaped.

**Section 2 — Performance Breakdown.** Show how performance varies across the groups. Embed `diagnostics/mae_by_group.png`. Analyze which groups are hardest or easiest to predict and hypothesize why.

**Section 3 — Improvement Over Baselines.** Compare this model against the baseline from the script and any relevant baselines from `results.tsv`. Quantify whether the model adds meaningful value over simpler approaches.

**Section 4 — Error Distribution.** Embed `diagnostics/error_histogram.png`. Present the error distribution and percentiles. Focus on what fraction of predictions are practically useful and where the tail errors come from.

**Section 5 — Prediction Bucket Analysis.** Embed `diagnostics/prediction_buckets.png`. Analyze how the model performs across different ranges of the target variable — does it compress predictions toward the center? How does it handle extremes?

**Section 6 — Conclusions.** Numbered list of key findings: does the model work, what are its failure modes, practical recommendations, and what would it take to improve further.

### 6. Save and show

Save the report to `docs/diagnostics-<exp-id>.md` where `<exp-id>` is the experiment number from `results.tsv`. If evaluating the current model, use the most recent experiment ID that matches it.

The `docs/diagnostics/` folder is gitignored — it only stores plot assets. The report in `docs/` references them via relative paths (`diagnostics/filename.png`).

Show the report to the user inline after saving.
