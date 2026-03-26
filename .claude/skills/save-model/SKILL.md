---
name: save-model
description: Save a trained model for production use as a single joblib file. Use when the user asks to save, export, or package a model — e.g., "save the model", "export experiment 38", "package for production", "save model". Also trigger on "/save-model".
---

# Save Model

Train the model on train+val and save it as a single joblib artifact for production use.

## Steps

### 1. Determine which model to save

- **Current model** (default): Use the current `train.py`.
- **By experiment number**: Look up the commit hash in `results.tsv`.
- **By commit hash**: Use directly.

### 2. Read and understand the model

Read the relevant `train.py` (current file, or via `git show <commit>:train.py`). Identify:
- Model class(es) used (CatBoost, LightGBM, XGBoost, etc.)
- Feature engineering pipeline (lag columns, rolling windows, encodings)
- Feature column list
- Ensemble/blend strategy and weights
- Early stopping / hyperparameter calibration approach

### 3. Write the save script

Write a Python script to `models/save-<exp-id>.py` that:

1. **Loads and combines data**: `pl.concat([train.parquet, val.parquet])` as a single training set.
2. **Runs feature engineering**: Replicate the feature pipeline from train.py (lag features, encodings, etc.) on the combined dataset.
3. **Calibrates rounds**: Use an 80/20 chronological split of the combined data for early stopping — same approach as train.py but on more data.
4. **Trains the final model(s)**: Retrain on the full combined dataset with calibrated parameters.
5. **Saves the artifact**: A single joblib file following the schema below.

The script should be self-contained — it should not import from train.py. Replicate the necessary logic directly so the script works independently of the current train.py state.

### 4. Run the script

```bash
python models/save-<exp-id>.py
```

### 5. Report

Confirm the joblib file was created. Report file path, size, and what's inside to the user.

## Artifact Schema

The joblib file must be a dict with these standardized keys:

```python
{
    # --- Trained models ---
    "models": {
        "catboost": cat_model,       # trained model objects
        # "lgb": lgb_model,          # include all models used in ensemble
        # "xgb": xgb_model,
    },

    # --- Inference config ---
    "feature_cols": [...],           # ordered list of feature names the model(s) expect
    "blend_weights": {               # how to combine model outputs
        "catboost": 0.85,
        "rolling": 0.15,
    },
    "global_mean": 7.76,             # fallback for missing rolling averages

    # --- Feature engineering config ---
    "stats_to_lag": [...],           # columns that need lag1/roll3 computation
    "pregame_features": [...],       # columns used directly (no lag needed)

    # --- Metadata ---
    "experiment_id": 86,
    "model_type": "catboost_simple",
    "description": "...",
    "trained_on": "train+val",
    "n_samples": 21360,
    "created_at": "2026-03-26T12:00:00",
}
```

Adapt the keys to match the actual model — e.g., if position-specific blend weights are used, store them under `"pos_weights"` instead of scalar `"blend_weights"`.

## Output

- Model artifact: `models/model-<exp-id>.joblib`
- Save script: `models/save-<exp-id>.py` (kept for reproducibility)

Create the `models/` directory if it doesn't exist. The directory is gitignored.
