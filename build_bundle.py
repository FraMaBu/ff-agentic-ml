"""
Build/export the inference bundle from the training repo.

Trains the FINAL production model on ALL labeled data (2021-2025, every
completed week) -- validation/test splits were only for choosing the recipe;
the shipped model uses everything so the freshest signals are baked in.

Writes:  bundle/models/model.txt, bundle/config.json, bundle/METADATA.json
Run:     python build_bundle.py
"""

import os
import sys
import json
from datetime import datetime, timezone

import polars as pl
import numpy as np
import lightgbm as lgb

# import the bundle's FROZEN feature module directly (without triggering
# bundle/__init__.py, whose config/model don't exist until this script runs).
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "bundle"))
import features as F  # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), "data")
BUNDLE = os.path.join(os.path.dirname(__file__), "bundle")

LGB_PARAMS = dict(
    objective="regression_l1", n_estimators=800, learning_rate=0.03,
    num_leaves=15, min_child_samples=80, subsample=1.0, subsample_freq=1,
    colsample_bytree=0.8, reg_lambda=1.0, random_state=42, n_jobs=1, verbose=-1,
)


def main():
    # Full master table = all splits stacked (2021-2025 completed weeks).
    master = pl.concat([
        pl.read_parquet(os.path.join(DATA, "train.parquet")),
        pl.read_parquet(os.path.join(DATA, "val.parquet")),
        pl.read_parquet(os.path.join(DATA, "test.parquet")),
    ], how="vertical_relaxed")
    print(f"Full training data: {master.shape[0]} rows, "
          f"seasons {sorted(master['season'].unique().to_list())}")

    feat = F.build_features(master)
    order = F.feature_names()
    X = feat.select([pl.col(c).cast(pl.Float64) for c in order]).to_numpy()
    y = feat["fantasy_points"].to_numpy()

    model = lgb.LGBMRegressor(**LGB_PARAMS)
    model.fit(X, y)
    print(f"Trained on {X.shape[0]} rows x {X.shape[1]} features.")

    os.makedirs(os.path.join(BUNDLE, "models"), exist_ok=True)
    model.booster_.save_model(os.path.join(BUNDLE, "models", "model.txt"))

    max_season = int(master["season"].max())
    max_week = int(master.filter(pl.col("season") == max_season)["week"].max())

    config = dict(
        feature_order=order,
        global_mean=float(y.mean()),
        clip_min=-2.0,
        history_weeks=18,        # > longest rolling window (8) + bye buffer
        prior_seasons=1,         # also fetch the full prior season (prev-season feats)
        min_snap_share=0.10,
        scoring="half_ppr",
        lgb_params=LGB_PARAMS,
    )
    with open(os.path.join(BUNDLE, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    metadata = dict(
        version="1.2.0",
        contract_version=1,
        model_type="lightgbm_l1",
        trained_through={"season": max_season, "week": max_week},
        scoring="half_ppr",
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    with open(os.path.join(BUNDLE, "METADATA.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Bundle written to {BUNDLE}/")
    print(f"  trained_through: {max_season} wk {max_week} | features: {len(order)}"
          f" | global_mean: {config['global_mean']:.3f}")


if __name__ == "__main__":
    main()
