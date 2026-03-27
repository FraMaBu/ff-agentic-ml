---
name: analyze-model
description: Run model diagnostics and generate an evaluation report with metrics, plots, and analysis. Use when the user asks to evaluate, diagnose, or analyze a model — e.g., "run diagnostics", "evaluate the model", "how good is experiment 38", "model report", "analyze predictions", "analyze model". Also trigger on "/analyze-model".
---

# Model Diagnostics

Run the current model, compute diagnostic metrics, generate plots, and write an evaluation report. This is a **read-only** operation — do not modify any training code, evaluation code, or data files.

## Steps

### 1. Understand the project

Read the training script (`train.py`), evaluation script (`eval.py`), and any results log (`results.tsv`). Determine:
- What type of task this is (regression, classification, ranking, etc.)
- What the target variable is and what it represents
- How train/validation/test splits are defined
- What the initial benchmark to beat is
- What the model architecture is
- What meaningful categorical or temporal segments exist in the data for breakdown analysis

### 2. Run the model

Train and generate predictions on the validation set using the current training script. If the user specifies a particular experiment or commit, retrieve that version first (via `git show <hash>:train.py` into a temp file).

### 3. Run the diagnostic analyses

Execute each analysis by writing and running code. Adapt the specific metrics, plots, and breakdowns to the task type and domain. Generate plots as PNG files in `docs/diagnostics/`. Report findings for every analysis — never skip one.

#### Analysis A — Overall Performance

How good is the model, and does it beat the baseline?
- Regression: MAE, RMSE, R², bias. Compare against the baseline.
- Classification: accuracy, F1 (macro), AUC-ROC. Compare against the baseline.

#### Analysis B — Segmented Performance

Where does the model succeed and fail?
- Pick the 1–2 most meaningful categorical columns in the data. Compute the primary metric and sample count per segment. Generate a bar chart. Flag segments that are notably worse than average.

#### Analysis C — Error Analysis

What do the errors look like?
- Regression: histogram of absolute errors with percentiles (p50, p90, p95). Is the distribution long-tailed or symmetric?
- Classification: confusion matrix. Which classes are most commonly confused?

#### Analysis D — Calibration

Does the model predict accurately across the full range of outcomes?
- Regression: bucket actuals into quantiles. Plot average predicted vs average actual per bucket. Flag compression toward the mean or poor tail predictions.
- Classification: reliability diagram (predicted probability vs observed frequency). Compute ECE. Flag over- or under-confidence.

#### Analysis E — Residual Patterns

Is the model missing something systematic?
- Regression: scatter residuals vs predicted values. Look for non-linear patterns or heteroscedasticity.
- Classification: check if misclassifications concentrate in specific subpopulations.
- If temporal data exists: plot error over time to check for drift.

### 4. Write the evaluation report

Compile findings into a structured report. The report must start with a header block followed by one section per analysis. Embed generated plots where they belong.

Each section should present the numbers clearly AND include analytical commentary — interpret what the metrics mean in context, don't just list them. Choose table layouts, metrics, and framing appropriate to the domain.

End with a **Conclusions** section: numbered list of key findings, practical recommendations, and what would improve the model further.

### 5. Save and show

- Save plots to `docs/assets/` (this directory is gitignored — only for plot assets).
- Save the report to `docs/analysis-<identifier>.md` where `<identifier>` is the commit hash, or experiment-id (fallback).
- Display the full report inline to the user.

## Important

- This is a **read-only** operation. Do not modify training code, evaluation code, data files, or results logs.
- Always run empirical analyses — write and execute code to compute every metric and generate every plot. Do not estimate or approximate.
- Adapt to the domain. Read the data and code to determine what metrics, segments, and visualizations are most informative. A time-series forecasting model needs different diagnostics than an image classifier.
- Be honest and specific. State what the numbers show, not what you hope they show. If the model has clear weaknesses, say so plainly with evidence.
