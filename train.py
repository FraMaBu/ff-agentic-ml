"""
Optimizable script — the agent modifies this file.
Baseline: rolling average of last 3 weeks' fantasy points.
"""

import polars as pl

MODEL_TYPE = "rolling_avg"
DESCRIPTION = "Baseline: 3-week rolling average of fantasy points"
N_FEATURES = 0
WINDOW = 3


def train_and_predict(train_df: pl.DataFrame, val_df: pl.DataFrame) -> pl.Series:
    """
    For each player-week in val_df, predict fantasy_points as the average
    of that player's last WINDOW weeks (using all available history).
    """
    # Combine train + val for history lookup, sorted by time
    history = (
        pl.concat([
            train_df.select("player_id", "season", "week", "fantasy_points"),
            val_df.select("player_id", "season", "week", "fantasy_points"),
        ])
        .sort("player_id", "season", "week")
    )

    # Compute rolling average per player (shift by 1 to exclude current week)
    history = history.with_columns(
        pl.col("fantasy_points")
        .shift(1)
        .rolling_mean(window_size=WINDOW, min_periods=1)
        .over("player_id")
        .alias("predicted")
    )

    # Join predictions back to val_df
    val_with_preds = val_df.select("player_id", "season", "week").join(
        history.select("player_id", "season", "week", "predicted"),
        on=["player_id", "season", "week"],
        how="left",
    )

    # Fill missing predictions (new players) with global train mean
    global_mean = train_df["fantasy_points"].mean()
    predictions = val_with_preds["predicted"].fill_null(global_mean)

    return predictions
