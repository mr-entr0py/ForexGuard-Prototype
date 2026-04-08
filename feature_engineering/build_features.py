"""
ForexGuard: Feature Pipeline Orchestrator.

Reads events_unlabeled.parquet, computes all features,
outputs 3 parquet artifacts:
  - event_features.parquet
  - session_features.parquet
  - user_window_features.parquet

Usage:
    python -m feature_engineering.build_features
"""

import time
import os
from datetime import datetime, timedelta

import polars as pl

from .config import (
    WARMUP_DAYS,
    OUTPUT_DIR,
    EVENT_FEATURES_FILE,
    SESSION_FEATURES_FILE,
    USER_WINDOW_FEATURES_FILE,
    EVENT_TYPE_MAP,
)
from .transformers.temporal import TemporalTransformer
from .transformers.rolling_stats import RollingStatsTransformer
from .transformers.network import NetworkTransformer
from .transformers.financial import FinancialTransformer
from .transformers.trading import TradingTransformer
from .transformers.session import SessionTransformer
from .transformers.cross_user import CrossUserTransformer
from .transformers.deviation import DeviationTransformer
from .aggregator import aggregate_to_sessions, aggregate_to_user_windows
from .quality import run_quality_checks


def build_features():
    """Run the complete feature engineering pipeline."""
    t0 = time.time()

    print("=" * 60)
    print("ForexGuard: Feature Engineering Pipeline")
    print("=" * 60)

    #  Step 1: Load raw data
    print("\n Loading data...")
    events_path = os.path.join(OUTPUT_DIR, "events_unlabeled.parquet")
    users_path = os.path.join(OUTPUT_DIR, "user_metadata.csv")

    events = pl.read_parquet(events_path)
    users = pl.read_csv(users_path)

    print(f"   Events: {events.height:,} rows  {len(events.columns)} columns")
    print(f"   Users:  {users.height:,} rows")

    #  Step 2: Pre-processing
    print("\n  Pre-processing...")

    # 2a. Parse timestamps if needed
    if events["timestamp"].dtype == pl.Utf8:
        events = events.with_columns(
            pl.col("timestamp").str.to_datetime().alias("timestamp")
        )

    # 2b. Deterministic sort: timestamp  user_id  event_id
    events = events.sort(["timestamp", "user_id", "event_id"])
    print("    Deterministic sort applied")

    # 2c. Detect simulation date range
    start_date = events["timestamp"].min().date()
    end_date_exclusive = start_date + timedelta(days=30)

    # Timestamp clipping: half-open [start, start+30d)
    events = events.filter(
        (pl.col("timestamp").dt.date() >= start_date)
        & (pl.col("timestamp").dt.date() < end_date_exclusive)
    )
    print(f"    Timestamps clipped to [{start_date}, {end_date_exclusive})")
    print(f"   Events after clipping: {events.height:,}")

    # 2d. Add split tags (time-derived, label-free)
    warmup_end = start_date + timedelta(days=WARMUP_DAYS)
    events = events.with_columns(
        pl.when(pl.col("timestamp").dt.date() < warmup_end)
        .then(pl.lit("warmup"))
        .otherwise(pl.lit("scoreable"))
        .alias("split_tag")
    )
    warmup_count = events.filter(pl.col("split_tag") == "warmup").height
    scoreable_count = events.filter(pl.col("split_tag") == "scoreable").height
    print(f"    Split tags: warmup={warmup_count:,}, scoreable={scoreable_count:,}")

    # 2e. Join user metadata (non-label columns only)
    user_cols_to_join = [
        "user_id",
        "country",
        "persona",
        "timezone_offset_hours",
        "registration_date",
        "primary_device_id",
        "home_geo",
    ]
    available_cols = [c for c in user_cols_to_join if c in users.columns]
    events = events.join(
        users.select(available_cols),
        on="user_id",
        how="left",
    )

    # Parse registration_date if present
    if "registration_date" in events.columns:
        if events["registration_date"].dtype == pl.Utf8:
            events = events.with_columns(
                pl.col("registration_date")
                .str.to_datetime(format=None, time_zone="UTC")
                .alias("registration_date")
            )
        # T6: Days since registration
        events = events.with_columns(
            (
                (pl.col("timestamp") - pl.col("registration_date"))
                .dt.total_days()
                .fill_null(0)
                .alias("days_since_registration")
            )
        )
    else:
        events = events.with_columns(pl.lit(0).alias("days_since_registration"))

    print("    User metadata joined")

    # 2f. Add event type integer encoding (for LSTM)
    events = events.with_columns(
        pl.col("event_type")
        .replace_strict(EVENT_TYPE_MAP, default=99)
        .cast(pl.Int8)
        .alias("event_type_encoded")
    )

    #  Step 3: Compute event-level features
    print("\n Computing event-level features...")
    df = events.lazy()

    # 3a. Temporal + Freshness
    print("    Temporal features (T1-T7, F1-F3)...")
    df = TemporalTransformer().transform(df)

    # 3b. Session features (need to compute before rolling stats depend on session_duration)
    print("    Session features (S1-S6)...")
    df = SessionTransformer().transform(df)

    # Collect to eager for rolling operations (Polars rolling_*_by needs eager)
    print("    Materializing for rolling operations...")
    df = df.collect()
    df = df.lazy()

    # 3c. Rolling statistical windows
    print("    Rolling stats (R1-R18)...")
    df = RollingStatsTransformer().transform(df)

    # 3d. Financial features (depends on rolling stats)
    print("    Financial features (FN1-FN9)...")
    df = FinancialTransformer().transform(df)

    # 3e. Trading features (depends on rolling stats and pnl)
    print("    Trading features (TR1-TR9)...")
    # Load news calendar if available
    news_timestamps = _load_news_timestamps()
    df = TradingTransformer(news_timestamps=news_timestamps).transform(df)

    # Need to collect before network transformer (uses _warmup_device_set)
    df = df.collect()

    # 3f. Network features
    print("    Network features (N1-N6)...")
    # Prepare warmup device set per user
    df = _add_warmup_device_set(df, warmup_end)
    df = df.lazy()
    df = NetworkTransformer().transform(df)
    df = df.collect()

    # 3g. Cross-user features
    print("    Cross-user features (X1-X2)...")
    df = df.lazy()
    df = CrossUserTransformer().transform(df)
    df = df.collect()

    # 3h. Deviation features
    print("    Deviation features (D1-D5)...")
    df = df.lazy()
    df = DeviationTransformer().transform(df)
    df = df.collect()

    # 3i. Availability flags
    print("    Availability flags (A1-A5)...")

    # Compute history_days from first observed event per user (not registration)
    first_event_per_user = df.group_by("user_id").agg(
        pl.col("timestamp").min().alias("_first_event_ts")
    )
    df = df.join(first_event_per_user, on="user_id", how="left")

    df = df.with_columns(
        [
            (pl.col("event_type") == "trade").cast(pl.Int8).alias("has_trade_context"),
            (pl.col("event_type").is_in(["deposit", "withdrawal"]))
            .cast(pl.Int8)
            .alias("has_financial_context"),
            (pl.col("session_event_count") >= 2)
            .cast(pl.Int8)
            .alias("has_session_context"),
            # has_history: 1 if user has at least 1 prior event
            (pl.col("inter_event_delta_s") > 0).cast(pl.Int8).alias("has_history"),
            # history_days: days since user's FIRST observed event (not registration)
            (
                (pl.col("timestamp") - pl.col("_first_event_ts"))
                .dt.total_days()
                .fill_null(0)
                .clip(lower_bound=0)
            ).alias("history_days"),
        ]
    )
    df = df.drop("_first_event_ts")

    # Drop metadata and temp columns not needed in feature output
    cols_to_drop = [c for c in df.columns if c.startswith("_")]
    if "registration_date" in df.columns:
        cols_to_drop.append("registration_date")
    if "primary_device_id" in df.columns:
        cols_to_drop.append("primary_device_id")
    df = df.drop(cols_to_drop)

    event_features = df

    print(
        f"\n    Event features: {event_features.height:,} rows  {len(event_features.columns)} columns"
    )

    #  Step 4: Session aggregation
    print("\n Aggregating to session-level...")
    session_features = aggregate_to_sessions(event_features)
    print(
        f"    Session features: {session_features.height:,} rows  {len(session_features.columns)} columns"
    )

    #  Step 5: User-window aggregation (full grid)
    print("\n Aggregating to user-window-level (full grid)...")
    # Use ALL user IDs from metadata (not events) to include zero-event users
    all_user_ids = sorted(users["user_id"].unique().to_list())
    user_window_features = aggregate_to_user_windows(
        event_features,
        session_features,
        user_ids=all_user_ids,
        start_date=start_date,
        num_days=30,
    )
    expected_rows = len(all_user_ids) * 30
    print(
        f"    User-window features: {user_window_features.height:,} rows  {len(user_window_features.columns)} columns"
    )
    print(
        f"    Grid completeness: {user_window_features.height:,} / {expected_rows:,} expected"
    )

    #  Step 6: Quality checks
    run_quality_checks(event_features, session_features, user_window_features)

    #  Step 7: Export
    print("\n Exporting feature artifacts...")
    event_features.write_parquet(os.path.join(OUTPUT_DIR, EVENT_FEATURES_FILE))
    session_features.write_parquet(os.path.join(OUTPUT_DIR, SESSION_FEATURES_FILE))
    user_window_features.write_parquet(
        os.path.join(OUTPUT_DIR, USER_WINDOW_FEATURES_FILE)
    )

    print(f"    {EVENT_FEATURES_FILE}")
    print(f"    {SESSION_FEATURES_FILE}")
    print(f"    {USER_WINDOW_FEATURES_FILE}")

    elapsed = time.time() - t0
    print(f"\n  Total time: {elapsed:.1f}s")
    print(" Feature pipeline complete!")


def _load_news_timestamps() -> list[datetime]:
    """Load news event timestamps from the data generator's news calendar."""
    try:
        from data_generator.news_calendar import generate_news_calendar
        import numpy as np

        rng = np.random.default_rng(42)
        events = generate_news_calendar(rng)

        # Extract timestamps from news events
        timestamps = [e.timestamp for e in events]
        return sorted(timestamps)
    except Exception as e:
        print(f"    Could not load news calendar: {e}")
        return []


def _add_warmup_device_set(df: pl.DataFrame, warmup_end) -> pl.DataFrame:
    """Add warmup device set per user for N6 (is_new_device) computation."""
    # Get devices seen per user during warmup period
    warmup_devices = (
        df.filter(pl.col("timestamp").dt.date() < warmup_end)
        .group_by("user_id")
        .agg(pl.col("device_id").unique().alias("_warmup_devices"))
    )

    # Join back
    df = df.join(warmup_devices, on="user_id", how="left")

    # Rename for NetworkTransformer convention
    df = df.rename({"_warmup_devices": "_warmup_device_set"})

    return df


if __name__ == "__main__":
    build_features()
