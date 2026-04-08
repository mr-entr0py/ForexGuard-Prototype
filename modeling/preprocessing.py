"""
ForexGuard: Modeling Preprocessing.

Load data, build temporal splits, scale features,
construct LSTM sequences, and provide label alignment for evaluation.
"""

import os
import json

import numpy as np
import polars as pl
from sklearn.preprocessing import StandardScaler

from .config import (
    TRAIN_DAYS,
    VAL_DAYS,
    TEST_DAYS,
    UW_EXCLUDE_COLS,
    LSTM_FEATURE_COLUMNS,
    LSTM_PARAMS,
    ARTIFACTS_DIR,
    OUTPUT_DIR,
)


def load_data():
    """Load all required parquet files."""
    uw = pl.read_parquet(os.path.join(OUTPUT_DIR, "user_window_features.parquet"))
    events = pl.read_parquet(os.path.join(OUTPUT_DIR, "event_features.parquet"))
    labels = pl.read_parquet(os.path.join(OUTPUT_DIR, "label_key.parquet"))
    return uw, events, labels


def get_simulation_start(events: pl.DataFrame):
    """Get the simulation start date from event timestamps."""
    return events["timestamp"].min().date()


def add_day_offset(df: pl.DataFrame, date_col: str, start_date) -> pl.DataFrame:
    """Add a day_offset column relative to simulation start."""
    if df[date_col].dtype == pl.Date:
        return df.with_columns(
            ((pl.col(date_col) - start_date).dt.total_days()).alias("day_offset")
        )
    else:
        return df.with_columns(
            ((pl.col(date_col).dt.date() - start_date).dt.total_days()).alias(
                "day_offset"
            )
        )


def split_by_days(df: pl.DataFrame, day_range: tuple) -> pl.DataFrame:
    """Filter DataFrame to rows within day_offset range [start, end] inclusive."""
    return df.filter(
        (pl.col("day_offset") >= day_range[0]) & (pl.col("day_offset") <= day_range[1])
    )


#
# Isolation Forest Preprocessing
#


def prepare_if_data(uw: pl.DataFrame, start_date):
    """
    Prepare user-window data for Isolation Forest.

    Returns:
        feature_cols: list of feature column names
        X_train, X_val, X_test: numpy arrays
        meta_train, meta_val, meta_test: DataFrames with identity columns
    """
    uw = add_day_offset(uw, "window_date", start_date)

    # Add inactivity-context features
    uw = _add_inactivity_features(uw)

    # Determine feature columns (all numeric, excluding identity)
    numeric_types = {
        pl.Float64,
        pl.Float32,
        pl.Int8,
        pl.Int16,
        pl.Int32,
        pl.Int64,
        pl.UInt8,
        pl.UInt16,
        pl.UInt32,
        pl.UInt64,
    }
    feature_cols = [
        c
        for c in uw.columns
        if c not in UW_EXCLUDE_COLS
        and c != "day_offset"
        and uw[c].dtype in numeric_types
    ]

    # Split: IF trains on days 0-22 (warmup + train) only.
    # Val and test are temporally unseen.
    IF_TRAIN_DAYS = (0, TRAIN_DAYS[1])  # days 0-22
    train = split_by_days(uw, IF_TRAIN_DAYS)
    val = split_by_days(uw, VAL_DAYS)
    test = split_by_days(uw, TEST_DAYS)

    X_train = train.select(feature_cols).to_numpy().astype(np.float32)
    X_val = val.select(feature_cols).to_numpy().astype(np.float32)
    X_test = test.select(feature_cols).to_numpy().astype(np.float32)

    # Replace any remaining NaN/inf
    for X in [X_train, X_val, X_test]:
        np.nan_to_num(X, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    meta_train = train.select(["user_id", "window_date", "day_offset"])
    meta_val = val.select(["user_id", "window_date", "day_offset"])
    meta_test = test.select(["user_id", "window_date", "day_offset"])

    return feature_cols, X_train, X_val, X_test, meta_train, meta_val, meta_test


def _add_inactivity_features(uw: pl.DataFrame) -> pl.DataFrame:
    """Add inactivity-context features for IF input."""
    # is_active_day
    uw = uw.with_columns(
        (pl.col("daily_event_count") > 0).cast(pl.Int8).alias("is_active_day")
    )

    # consecutive_inactive_days: running count of zero-activity days before this row
    # per user, sorted by date
    uw = uw.sort(["user_id", "window_date"])
    uw = uw.with_columns(
        pl.when(pl.col("daily_event_count") > 0)
        .then(0)
        .otherwise(1)
        .cast(pl.Int32)
        .alias("_inactive_flag")
    )

    # Cumsum with reset on active day: use a group_by approach
    # Simple approach: cumsum of inactive flags, reset when active
    uw = uw.with_columns(
        pl.when(pl.col("_inactive_flag") == 0)
        .then(0)
        .otherwise(pl.col("_inactive_flag").cum_sum().over("user_id"))
        .alias("_raw_cumsum")
    )

    # This isn't perfect for reset logic, use a shift-based approach
    # Active days in last 7 rows per user
    uw = uw.with_columns(
        pl.col("is_active_day")
        .rolling_sum_by("window_date", window_size="7d", closed="left")
        .over("user_id")
        .fill_null(0)
        .alias("active_days_last_7d")
    )

    # Consecutive inactive: simpler: just count backwards
    uw = uw.with_columns(
        (7 - pl.col("active_days_last_7d"))
        .clip(lower_bound=0)
        .alias("consecutive_inactive_days")
    )

    uw = uw.drop(["_inactive_flag", "_raw_cumsum"])
    return uw


#
# LSTM Autoencoder Preprocessing
#


def prepare_lstm_data(events: pl.DataFrame, start_date):
    """
    Prepare event data for LSTM Autoencoder.

    Returns:
        scaler: fitted StandardScaler
        feature_cols: list of feature column names used
        sequences_train, sequences_val, sequences_test: list of (seq, event_ids) tuples
    """
    events = add_day_offset(events, "timestamp", start_date)

    # Select only numeric model features that exist
    feature_cols = [c for c in LSTM_FEATURE_COLUMNS if c in events.columns]

    # Split events by temporal period
    events_train = split_by_days(events, TRAIN_DAYS)
    events_val = split_by_days(events, VAL_DAYS)
    events_test = split_by_days(events, TEST_DAYS)

    print(
        f"   LSTM splits: train: {events_train.height:,}, "
        f"val: {events_val.height:,}, test: {events_test.height:,}"
    )

    # Fit scaler on training data only
    X_train_raw = events_train.select(feature_cols).to_numpy().astype(np.float32)
    np.nan_to_num(X_train_raw, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    scaler = StandardScaler()
    scaler.fit(X_train_raw)

    # Build sequences for each split
    seq_len = LSTM_PARAMS["seq_len"]
    stride = LSTM_PARAMS["stride"]

    sequences_train = _build_sequences(
        events_train, feature_cols, scaler, seq_len, stride
    )
    sequences_val = _build_sequences(events_val, feature_cols, scaler, seq_len, stride)
    sequences_test = _build_sequences(
        events_test, feature_cols, scaler, seq_len, stride
    )

    print(
        f"   Sequences: train: {len(sequences_train):,}, "
        f"val: {len(sequences_val):,}, test: {len(sequences_test):,}"
    )

    return scaler, feature_cols, sequences_train, sequences_val, sequences_test


def _build_sequences(
    events: pl.DataFrame,
    feature_cols: list[str],
    scaler: StandardScaler,
    seq_len: int,
    stride: int,
) -> list[tuple[np.ndarray, list[str]]]:
    """
    Build sliding window sequences per user WITHIN this split.

    Returns list of (sequence_array, event_id_list) tuples.
    sequence_array shape: (seq_len, n_features)
    """
    sequences = []

    # Group by user, sorted by timestamp
    user_groups = events.sort("timestamp").partition_by("user_id", maintain_order=True)

    for user_df in user_groups:
        if user_df.height < 2:
            continue

        # Extract features and scale
        X = user_df.select(feature_cols).to_numpy().astype(np.float32)
        np.nan_to_num(X, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        X = scaler.transform(X)

        event_ids = user_df["event_id"].to_list()

        n = X.shape[0]

        if n >= seq_len:
            # Sliding window
            for start in range(0, n - seq_len + 1, stride):
                end = start + seq_len
                seq = X[start:end]
                eids = event_ids[start:end]
                sequences.append((seq, eids))
        else:
            # Pad shorter sequences
            padded = np.zeros((seq_len, X.shape[1]), dtype=np.float32)
            padded[:n] = X
            eids = event_ids + ["__pad__"] * (seq_len - n)
            sequences.append((padded, eids))

    return sequences


#
# Label Alignment (evaluation only)
#


def align_labels_user_day(labels: pl.DataFrame, start_date) -> pl.DataFrame:
    """
    Create user-day level labels for IF evaluation.

    A (user_id, date) is anomalous if ANY event on that date has is_anomaly=True.
    """
    labels = labels.with_columns(
        pl.col("event_id").alias("event_id"),
    )

    # Need to join with events to get timestamps
    events = pl.read_parquet(os.path.join(OUTPUT_DIR, "event_features.parquet"))
    events = events.select(["event_id", "user_id", "timestamp"])

    joined = labels.join(events, on="event_id", how="left", suffix="_evt")

    joined = joined.with_columns(pl.col("timestamp").dt.date().alias("window_date"))

    # User-day is anomalous if any event that day is anomalous
    user_day_labels = joined.group_by(["user_id", "window_date"]).agg(
        [
            pl.col("is_anomaly").max().alias("is_anomaly"),
            pl.col("anomaly_type")
            .filter(pl.col("is_anomaly"))
            .first()
            .alias("anomaly_type"),
            pl.col("episode_id")
            .filter(pl.col("is_anomaly"))
            .first()
            .alias("episode_id"),
        ]
    )

    return user_day_labels


def align_labels_event(labels: pl.DataFrame) -> dict:
    """
    Create event-level label lookup for LSTM evaluation.

    Returns dict: event_id -> (is_anomaly, anomaly_type, episode_id)
    """
    result = {}
    for row in labels.iter_rows(named=True):
        result[row["event_id"]] = {
            "is_anomaly": row["is_anomaly"],
            "anomaly_type": row["anomaly_type"],
            "episode_id": row["episode_id"],
        }
    return result


def save_feature_list(feature_cols: list[str], name: str):
    """Save feature column list as JSON for schema freeze."""
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    path = os.path.join(ARTIFACTS_DIR, f"{name}_features.json")
    with open(path, "w") as f:
        json.dump(feature_cols, f, indent=2)
    return path
