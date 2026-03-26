#!/usr/bin/env python3
"""Model diagnostics: compute metrics, generate plots, output JSON.

Run from the project root:
    python .claude/skills/diagnose-model/scripts/diagnose.py [OPTIONS]

Options:
    --commit HASH       Evaluate model from a specific git commit
    --group-by COL      Column for performance breakdown
    --output-dir DIR    Where to save results (default: docs/diagnostics)
    --target COL        Target column name (default: fantasy_points)
"""

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl


def parse_args():
    p = argparse.ArgumentParser(description="Model diagnostics")
    p.add_argument("--commit", help="Evaluate model from a specific git commit")
    p.add_argument("--group-by", help="Column for performance breakdown")
    p.add_argument("--output-dir", default="docs/diagnostics", help="Output directory")
    p.add_argument("--target", default="fantasy_points", help="Target column name")
    return p.parse_args()


def compute_metrics(actual, predicted):
    """Compute regression metrics. Bias = mean(predicted - actual)."""
    err = predicted - actual
    ae = np.abs(err)
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((actual - actual.mean()) ** 2))
    return {
        "n": int(len(actual)),
        "mae": round(float(ae.mean()), 2),
        "rmse": round(float(np.sqrt((err ** 2).mean())), 2),
        "median_ae": round(float(np.median(ae)), 2),
        "r2": round(1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0, 3),
        "bias": round(float(err.mean()), 2),
        "avg_actual": round(float(actual.mean()), 2),
    }


def load_model(commit=None):
    """Load train module, optionally from a specific commit. Never modifies train.py."""
    if commit:
        r = subprocess.run(
            ["git", "show", f"{commit}:train.py"],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            print(f"ERROR: Cannot retrieve train.py from commit {commit}", file=sys.stderr)
            sys.exit(1)
        tmpdir = tempfile.mkdtemp()
        path = os.path.join(tmpdir, "train.py")
        with open(path, "w") as f:
            f.write(r.stdout)
    else:
        path = os.path.join(os.getcwd(), "train.py")
        tmpdir = None

    spec = importlib.util.spec_from_file_location("_train_diag", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    if tmpdir:
        shutil.rmtree(tmpdir, ignore_errors=True)

    return mod


def generate_plots(actual, predicted, abs_errors, groups, group_col, buckets, output_dir):
    """Generate individual diagnostic plots for embedding in report sections."""
    plots = {}

    # Error histogram
    fig, ax = plt.subplots(figsize=(10, 5))
    mae_val = float(abs_errors.mean())
    med_val = float(np.median(abs_errors))
    ax.hist(abs_errors, bins=50, edgecolor="black", alpha=0.7, color="#4C72B0")
    ax.axvline(mae_val, color="red", ls="--", lw=1.5, label=f"MAE = {mae_val:.2f}")
    ax.axvline(med_val, color="orange", ls="--", lw=1.5, label=f"Median = {med_val:.2f}")
    ax.set_xlabel("Absolute Error")
    ax.set_ylabel("Count")
    ax.set_title("Distribution of Absolute Errors")
    ax.legend()
    plt.tight_layout()
    path = os.path.join(output_dir, "error_histogram.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    plots["error_histogram"] = path

    # MAE by group
    if groups:
        fig, ax = plt.subplots(figsize=(8, 5))
        names = list(groups.keys())
        maes = [groups[g]["mae"] for g in names]
        bars = ax.bar(names, maes, edgecolor="black", alpha=0.7, color="#4C72B0")
        ax.set_xlabel(group_col or "Group")
        ax.set_ylabel("MAE")
        ax.set_title(f"MAE by {group_col or 'Group'}")
        for bar, v in zip(bars, maes):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                    f"{v:.2f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
        plt.tight_layout()
        path = os.path.join(output_dir, "mae_by_group.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        plots["mae_by_group"] = path

    # Actual vs Predicted by bucket
    if buckets:
        fig, ax = plt.subplots(figsize=(10, 5))
        bucket_labels = [b["range"] for b in buckets]
        avg_actual = [b["avg_actual"] for b in buckets]
        avg_predicted = [b["avg_predicted"] for b in buckets]
        x = np.arange(len(bucket_labels))
        w = 0.35
        bars1 = ax.bar(x - w / 2, avg_actual, w, label="Avg Actual", color="#4C72B0",
                        edgecolor="black", alpha=0.8)
        bars2 = ax.bar(x + w / 2, avg_predicted, w, label="Avg Predicted", color="#DD8452",
                        edgecolor="black", alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(bucket_labels, rotation=15, ha="right", fontsize=9)
        ax.set_ylabel("Value")
        ax.set_title("Actual vs Predicted by Target Bucket")
        ax.legend()
        for bar in bars1:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
                    f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=8)
        for bar in bars2:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
                    f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=8)
        plt.tight_layout()
        path = os.path.join(output_dir, "prediction_buckets.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        plots["prediction_buckets"] = path

    return plots


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # Load data
    train_df = pl.read_parquet("data/train.parquet")
    val_df = pl.read_parquet("data/val.parquet")

    # Load and run model
    mod = load_model(args.commit)
    preds = mod.train_and_predict(train_df, val_df)

    actual = val_df[args.target].to_numpy().astype(float)
    predicted = preds.to_numpy().astype(float)
    abs_errors = np.abs(predicted - actual)

    # 1. Overall metrics
    overall = compute_metrics(actual, predicted)

    # 2. Per-group metrics
    groups = {}
    if args.group_by and args.group_by in val_df.columns:
        gv = val_df[args.group_by].to_numpy()
        for g in sorted(set(gv)):
            mask = gv == g
            groups[str(g)] = compute_metrics(actual[mask], predicted[mask])

    # 3. Global mean baseline
    gm = float(train_df[args.target].mean())
    baseline = compute_metrics(actual, np.full_like(actual, gm))

    # 4. Error distribution
    edges = [0, 1, 2, 3, 5, 8, 12, 20, np.inf]
    labels = ["[0,1)", "[1,2)", "[2,3)", "[3,5)", "[5,8)", "[8,12)", "[12,20)", "[20+)"]
    error_dist = []
    for i in range(len(edges) - 1):
        cnt = int(((abs_errors >= edges[i]) & (abs_errors < edges[i + 1])).sum())
        error_dist.append({
            "range": labels[i], "count": cnt,
            "pct": round(100 * cnt / len(abs_errors), 1),
        })

    # 5. Error percentiles
    pctiles = {
        f"p{p}": round(float(np.percentile(abs_errors, p)), 2)
        for p in [10, 25, 50, 75, 90, 95, 99]
    }

    # 6. Prediction buckets (quintiles of actual values)
    q_edges = list(np.percentile(actual, [0, 20, 40, 60, 80, 100]))
    buckets = []
    for i in range(len(q_edges) - 1):
        lo, hi = q_edges[i], q_edges[i + 1]
        mask = (actual >= lo) & (actual <= hi if i == len(q_edges) - 2 else actual < hi)
        if mask.sum() > 0:
            b = compute_metrics(actual[mask], predicted[mask])
            b["range"] = f"[{lo:.1f}, {hi:.1f}]" if i == len(q_edges) - 2 else f"[{lo:.1f}, {hi:.1f})"
            b["avg_predicted"] = round(float(predicted[mask].mean()), 2)
            buckets.append(b)

    # Generate plots
    plots = generate_plots(actual, predicted, abs_errors, groups, args.group_by, buckets, args.output_dir)

    # Build and save results
    results = {
        "model_type": mod.MODEL_TYPE,
        "description": mod.DESCRIPTION,
        "commit": args.commit or "current",
        "target": args.target,
        "train_size": train_df.shape[0],
        "val_size": val_df.shape[0],
        "overall": overall,
        "groups": groups,
        "group_column": args.group_by,
        "baseline_global_mean": baseline,
        "error_distribution": error_dist,
        "error_percentiles": pctiles,
        "prediction_buckets": buckets,
        "plots": plots,
    }

    json_path = os.path.join(args.output_dir, "results.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
