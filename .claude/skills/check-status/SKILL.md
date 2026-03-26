---
name: check-status
description: Check the status and progress of a running NFL fantasy research loop. Use when the user asks about progress, status, or results of the current research session — e.g., "how's it going", "status", "what's the progress", "show me results", or when they come back after being away and want an update. Also trigger when the user says "check status" or "/check-status".
---

# Check Research Status

Generate a progress report for the current autonomous research session and save it to `docs/`.

## Steps

### 1. Identify the session

Run `git branch --show-current` to get the current branch name. Extract the tag from the `autoresearch/<tag>` pattern. If not on an `autoresearch/` branch, tell the user no research session is active and stop.

### 2. Find session experiments

- Run `git log main..HEAD --format="%h"` to get commit hashes unique to this branch.
- Read `results.tsv` and filter to rows whose `commit` column matches one of those hashes.
- The starting MAE is the best `keep` MAE from rows that are NOT in this session (i.e., the baseline the session inherited).
- If `results.tsv` doesn't exist or has no matching experiments, report that the session has no results yet.

### 3. Gather context

Read `train.py` to understand the current model approach.

### 4. Generate the progress report

Use the template below. Fill every section — be specific about experiments and numbers, not vague. The summary should be at most 150 words. Insights should focus on patterns that inform what to try next, not just restate experiment descriptions.

```markdown
# Session Report: `autoresearch/<tag>`

**Date:** YYYY-MM-DD
**Branch:** `autoresearch/<tag>`
**Experiments run:** N (M kept, K discarded)
**Best MAE this session:** X.XX (experiment #N)
**Starting MAE:** X.XX

## Summary

<!-- 150 words max. What has been tried, what worked, what didn't, current trajectory. -->

## Key Insights

<!-- Up to 5. Focus on patterns from the data, not just listing experiments. -->

1. **Insight title.** Explanation.

## Experiment Log

| # | MAE | Status | Description |
|---|-----|--------|-------------|
| N | X.XX | keep/discard | Description from results.tsv |

## Current Approach

<!-- Brief description of what train.py currently does — model type, key features, ensemble strategy. -->

## Suggested Next Steps

<!-- Up to 3. Based on what has/hasn't worked, what angles remain unexplored. Must be feasible within project constraints. -->

1. **Approach name.** What it does, why it could help.
```

### 5. Save the report

Write the report to `docs/<tag>.md`. If the file already exists, overwrite it — this is a snapshot of the current session state, always reflecting the latest progress.

### 6. Show the report

After saving, output the full report to the user so they can read it inline.

## Important

- This is a read-only operation except for writing the report. Do not modify `train.py`, `eval.py`, `results.tsv`, or any other file.
- The experiment log table must include ALL session experiments, both kept and discarded, in chronological order.
- Commit hashes in `results.tsv` are short hashes (7 chars). The `git log` output should use the same length for matching.
