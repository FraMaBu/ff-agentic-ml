# Session Report: `autoresearch/mar25`

**Date:** 2026-03-25
**Branch:** `autoresearch/mar25`
**Experiments run:** 66
**Best Metric:** 4.20 (experiment #38)
**Baseline Metric:** 4.22

## Summary

Started from the mar23 session's best (MAE 4.22, 4-model ensemble with matchup features). The session's sole improvement came from position-specific blend weight optimization via Nelder-Mead (experiment #38, MAE 4.20). This optimizes LGB/XGB/CatBoost/rolling weights separately for QB, RB, WR, and TE on the early-stopping holdout. The remaining 47 experiments (#39–#85) exhaustively attacked the 4.20 wall from every angle — multi-seed averaging, alternative loss functions (Huber, Tweedie, MSE, quantile), model diversity (Ridge, RandomForest, ExtraTrees, HistGBT, MLP), feature engineering (ratio features, scoring lags, shrinkage intercepts), calibration (isotonic, bias correction), weight optimization variants (SLSQP, differential evolution, multi-restart), and structural changes (component models, meta-learners, LOO-CV). None broke through. Error analysis confirmed CatBoost dominates the ensemble (65–79% weight) while LGB gets ~0% in most positions.

## Key Insights

1. **Position-specific blend weights matter.** Optimizing ensemble weights per position (QB/RB/WR/TE) rather than globally improved MAE from 4.22 to 4.20. Different positions have fundamentally different predictability profiles — QBs favor XGBoost (64%) while skill positions favor CatBoost (65–79%).

2. **CatBoost dominates; LightGBM is redundant.** The Nelder-Mead optimizer consistently drives LGB weight to ~0% in 3/4 positions. CatBoost's ordered boosting and symmetric trees apparently capture the same signal as LGB plus additional structure. Adding model diversity (MLP, Ridge, ExtraTrees, HistGBT) as LGB replacements never helped either.

3. **The 4.20 barrier is a genuine noise floor.** 47 orthogonal approaches — spanning model architecture, features, loss functions, training strategies, calibration methods, and optimization algorithms — all converge to the same MAE. The remaining error is dominated by irreducible week-to-week variance in NFL performance.

4. **Calibration and post-processing hurt more than help.** Isotonic regression (4.34), bias correction (4.36), multiplicative calibration (4.30), and adaptive blending (4.27) all degraded performance. The base models are already well-calibrated; post-hoc adjustments introduce overfitting to the holdout.

5. **Training data quantity beats recency.** Dropping 2021 data to focus on 2022–2023 (experiment #53, 4.28) was significantly worse. Even with potential distribution shift, more data wins for tree ensembles in this domain.

## Next Steps

1. **External data sources.** The current feature set is exhaustive for what's in the dataset. Breaking through 4.20 likely requires new information: weather data, player prop betting lines (market-implied projections), or real-time injury/lineup confirmations. These represent genuinely new signal rather than recombinations of existing features.

2. **Per-player models or embeddings.** Instead of treating player_id as opaque, learn player-specific prediction adjustments. A two-tower approach — one model for the "typical player at this position with these stats" and another for "how does this specific player deviate" — could capture persistent individual tendencies that tree models miss.

3. **Temporal model with explicit autoregressive structure.** Current lag features are hand-engineered windows. A sequence model (even a simple LSTM or temporal fusion transformer) that directly models each player's fantasy point time series could better capture momentum, regression-to-mean, and usage trend dynamics.
