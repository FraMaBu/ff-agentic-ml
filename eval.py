"""
Evaluation harness for the autoresearch PoC.
Immutable during the research loop — do not modify.

Contract: train.py must define:
    train_and_predict(train_df: pl.DataFrame, val_df: pl.DataFrame, deadline: float) -> pl.Series
    returning one predicted fantasy_points value per row in val_df.
    deadline is a time.time() value — the absolute time by which the function must return.
"""

import os
import sys
import time
import signal
import subprocess
import polars as pl

# Environment hardening — prevent threading issues with PyTorch on macOS
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
try:
    import torch
    torch.set_num_threads(1)
except ImportError:
    pass

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
RESULTS_FILE = os.path.join(os.path.dirname(__file__), "results.tsv")
TARGET_COL = "fantasy_points"
TIME_BUDGET_S = 300  # 5 minutes


class TimeoutError(Exception):
    pass


def _timeout_handler(signum, frame):
    raise TimeoutError("Experiment exceeded time budget")


def load_split(name: str) -> pl.DataFrame:
    return pl.read_parquet(os.path.join(DATA_DIR, f"{name}.parquet"))


def compute_mae(actual: pl.Series, predicted: pl.Series) -> float:
    return (actual - predicted).abs().mean()


def get_git_hash() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, cwd=os.path.dirname(__file__),
        )
        return result.stdout.strip()
    except Exception:
        return "unknown"


def log_result(experiment_id: int, commit: str, mae: float,
               description: str, status: str, model_type: str,
               n_features: int, runtime_s: float):
    """Append one row to results.tsv."""
    header = "id\tcommit\tmae\tdescription\tstatus\tmodel_type\tn_features\truntime_s\n"
    row = f"{experiment_id}\t{commit}\t{mae:.2f}\t{description}\t{status}\t{model_type}\t{n_features}\t{runtime_s:.1f}\n"

    if not os.path.exists(RESULTS_FILE):
        with open(RESULTS_FILE, "w") as f:
            f.write(header)

    with open(RESULTS_FILE, "a") as f:
        f.write(row)


def get_next_experiment_id() -> int:
    if not os.path.exists(RESULTS_FILE):
        return 1
    with open(RESULTS_FILE, "r") as f:
        lines = f.readlines()
    return len(lines)  # header + existing rows = next id


def main():
    from train import train_and_predict, MODEL_TYPE, DESCRIPTION

    train_df = load_split("train")
    val_df = load_split("val")

    print(f"Train: {train_df.shape[0]} rows, Val: {val_df.shape[0]} rows")
    print(f"Features available: {train_df.shape[1]} cols")

    # Run and time the experiment with time budget enforcement
    start = time.time()
    signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(TIME_BUDGET_S)

    try:
        deadline = start + TIME_BUDGET_S
        predictions = train_and_predict(train_df, val_df, deadline=deadline)
        runtime_s = time.time() - start
        signal.alarm(0)  # cancel the alarm
    except TimeoutError:
        runtime_s = time.time() - start
        print(f"\nTIMEOUT: Experiment killed after {TIME_BUDGET_S}s budget")
        experiment_id = get_next_experiment_id()
        commit = get_git_hash()
        log_result(experiment_id, commit, mae=999.0,
                   description=f"TIMEOUT: {DESCRIPTION}", status="discard",
                   model_type=MODEL_TYPE, n_features=0, runtime_s=runtime_s)
        sys.exit(1)

    # Validate predictions
    assert len(predictions) == len(val_df), (
        f"Expected {len(val_df)} predictions, got {len(predictions)}"
    )

    # Compute MAE
    actual = val_df[TARGET_COL]
    mae = compute_mae(actual, predictions)

    # Determine keep/discard
    best_mae = None
    if os.path.exists(RESULTS_FILE):
        results = pl.read_csv(RESULTS_FILE, separator="\t")
        kept = results.filter(pl.col("status") == "keep")
        if kept.shape[0] > 0:
            best_mae = kept["mae"].min()

    mae_r = round(mae, 2)
    best_mae_r = round(best_mae, 2) if best_mae is not None else None
    if best_mae_r is None or mae_r < best_mae_r:
        status = "keep"
    else:
        status = "discard"

    # Count features used — train.py can set N_FEATURES during execution
    import train as _train_mod
    n_features = getattr(_train_mod, "N_FEATURES", train_df.shape[1] - 1)

    # Log
    experiment_id = get_next_experiment_id()
    commit = get_git_hash()
    log_result(experiment_id, commit, mae, DESCRIPTION, status,
               MODEL_TYPE, n_features, runtime_s)

    # Report
    print(f"\n{'='*50}")
    print(f"Experiment {experiment_id}: {DESCRIPTION}")
    print(f"Model: {MODEL_TYPE}")
    print(f"MAE: {mae:.2f}")
    print(f"Runtime: {runtime_s:.1f}s")
    print(f"Status: {status}" + (f" (best so far: {best_mae:.2f})" if best_mae else " (first run)"))
    print(f"{'='*50}")

    # Exit code signals keep/discard to the agent
    sys.exit(0 if status == "keep" else 1)


if __name__ == "__main__":
    main()
