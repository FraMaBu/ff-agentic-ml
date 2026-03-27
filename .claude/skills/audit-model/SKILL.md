---
name: audit-model
description: Audit a data/ML project for common pitfalls — leakage, overfitting, data quality, and correctness. Use when the user wants to validate results, is suspicious about performance, or asks to "audit", "check for leakage", "validate the model", or "sanity check". Also trigger on "/audit-model".
---

# Model Audit

Run a systematic audit of the current project, checking for the most common problems in data and ML pipelines. This is a **read-only** operation — do not modify any code or data files.

## Steps

### 1. Read the code

Read all relevant scripts (training, evaluation, feature engineering). Understand:
- How the data is split into train/validation/test
- How features are computed and whether they use future information
- Where validation labels are used during training
- How predictions are ordered and returned

### 2. Run the audit checks

Execute each relevant check by writing and running a script. Report findings for every relevant check. Always verify empirically — don't just read the code and assume it's correct.

#### Check A — Data Leakage

Verify that no feature uses information that wouldn't be available at prediction time.

- For time-series data: confirm that rolling/lag features use a lag of at least 1 period (`shift(1)`) before any aggregation. **Group-level rolling features are high-risk!** When `shift()` or `rolling_mean()` operates over a group that has multiple rows per time period, the window slides over *rows*, not *time periods*. This silently leaks current-period data into most rows. Verify empirically: pick a specific group and time period, confirm the feature value matches a manual calculation using only prior periods.
- Flag any feature with Pearson |correlation| > 0.8 with the target as a potential target proxy.

#### Check B — Train/Val/Test Contamination

Verify that splits don't share rows and are ordered correctly.

- Check for overlapping IDs or rows between splits.
- For time-based data, verify that all train data precedes validation, and all validation data precedes test.
- Check that any preprocessing (scaling, encoding, imputation) is fit on train only and applied to val/test.

#### Check C — Overfitting on Validation

Identify every place where validation labels are used to make decisions.

- Low risk: Early stopping with patience.
- Medium risk: Hyperparameter selection based on val performance.
- High risk: Iterative optimization of blend weights, thresholds, or ensembles directly on val labels.

#### Check D — Data Quality

Spot-check the data for obvious problems.

- Check for unexpected nulls, infinities, or out-of-range values in features and the target.
- Check class/target distribution: is the val/test distribution representative of train?
- Check for duplicate rows that could inflate metrics.

#### Check E — Reproducibility

Run the model twice. If results differ, the model is non-deterministic.

- Note whether random seeds are set. If not, estimate variance across 2–3 runs.

### 3. Summarize findings

```markdown
# Model Audit Report

**Date:** YYYY-MM-DD
**Model:**
**Githash:**

## Verdict: PASS / PASS WITH CONCERNS / FAIL

One-line summary.

## Check Results

| Check | Status | Finding |
|-------|--------|---------|
| A. Data Leakage | PASS/FAIL | ... |
| B. Train/Val Contamination | PASS/FAIL | ... |
| C. Overfitting on Validation | PASS/CONCERN/FAIL | ... |
| D. Data Quality | PASS/CONCERN/FAIL | ... |
| E. Reproducibility | PASS/CONCERN | ... |

## Detail: [one section per FAIL or CONCERN check]

What was found, with evidence. Impact on reported metrics.

## Recommendations

Numbered, actionable, ordered by impact.
```

### 4. Save and show

Save to `docs/audit-<short-git-hash>.md` and display inline.

## Important

- This is a **read-only audit**. Do not modify `train.py`, `eval.py`, data files, or `results.tsv`.
- Always run empirical checks — don't just read the code and assume it's correct. Execute the computations and verify with real data.
- Be honest and specific. Vague warnings like "there might be a problem" are useless. Either demonstrate the problem with numbers or confirm there isn't any.
- The goal is to help the user trust (or distrust) their results with evidence, not to be alarmist or reassuring.
