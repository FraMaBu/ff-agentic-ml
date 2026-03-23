# Session Report: `autoresearch/mar23`

**Date:** 2026-03-23
**Branch:** `autoresearch/mar23`
**Experiments run:** 19
**Best Metric:** 4.22 (experiment #14)
**Baseline Metric:** 4.70

## Summary

Started from a 3-week rolling average baseline (MAE 4.70). Early LightGBM attempts failed due to a row-ordering bug — predictions were misaligned with val_df after sorting for lag computation. Fixing this immediately beat the baseline (4.32). Progressive improvements came from: expanding lagged features (NGS, PFR, team stats), adding interaction features, multi-model ensembling (LightGBM + XGBoost + CatBoost + rolling avg), and a two-phase training strategy (calibrate rounds on 80/20 split, retrain on full data). Optimization of blend weights via scipy helped marginally. Hit a plateau at 4.22 — attempts at feature selection, recency weighting, multi-seed averaging, residual modeling, sqrt-target transformation, and EWM features all failed to break through.

## Key Insights

1. **Row ordering is critical.** Polars sort operations silently reorder DataFrames. When computing lag features on concatenated train+val data, the original val_df order must be preserved (via `_row_idx`) or predictions will be misaligned. This caused a 2-point MAE penalty.

2. **Ensembling diverse algorithms helps, but with diminishing returns.** Going from single LightGBM (4.28) to LGB+rolling (4.27) to LGB+XGB+rolling (4.25) to LGB+XGB+Cat+rolling (4.24) each helped, but gains shrank from 0.01-0.02 per addition.

3. **Training on full data beats early-stopping holdout.** Calibrating round counts on an 80/20 split, then retraining all three models on 100% of training data, consistently outperformed models trained on only 80%.

4. **Interaction features provide small but real signal.** Features like `fp_roll3 * total_line` (performance in high-scoring game context) and `fp_trend` (lag1 - roll3) contributed to the best result.

5. **The noise floor appears to be around 4.22.** Multiple orthogonal approaches (feature selection, recency weighting, multi-seed, residual modeling, target transforms) all converged to the same MAE, suggesting the remaining error is largely irreducible week-to-week variance.

## Next Steps

1. **K-fold stacking meta-learner.** Instead of fixed/optimized blend weights, use 5-fold temporal CV to generate out-of-fold predictions from each base model, then train a Ridge or LightGBM meta-learner on those. This is more principled than weight optimization on a single holdout and could find nonlinear model combinations.

2. **Opponent-position matchup features.** Compute lagged "fantasy points allowed by opponent to position" — e.g., how many fantasy points the opposing defense gave up to WRs over the last 3 weeks. This captures defensive matchup quality more directly than generic team EPA stats.

3. **Player-level random effects (mixed model).** Use a two-stage approach: (1) fit a simple mixed-effects model with player random intercepts to capture stable player-level baselines, (2) feed the random intercept estimate as a feature to the tree ensemble. This separates persistent player ability from week-to-week variation.
