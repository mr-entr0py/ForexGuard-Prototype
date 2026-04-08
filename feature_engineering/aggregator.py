"""
ForexGuard: Feature Aggregator.

Rolls up event-level features into:
1. Session-level features (one row per session_id)
2. User-window features (full user-day grid, one row per user per day)
"""

import polars as pl
from datetime import timedelta

from .config import EPSILON


def aggregate_to_sessions(events_df: pl.DataFrame) -> pl.DataFrame:
    """
    Aggregate event-level features to session-level.

    One row per session_id with behavioral metrics.
    """
    session_df = events_df.group_by("session_id").agg(
        [
            # Identity
            pl.col("user_id").first().alias("user_id"),
            pl.col("timestamp").min().alias("session_start"),
            pl.col("timestamp").max().alias("session_end"),
            # Session structure
            (pl.col("timestamp").max() - pl.col("timestamp").min())
            .dt.total_seconds()
            .alias("session_duration_s"),
            pl.col("event_id").count().alias("session_event_count"),
            # Timing regularity
            pl.col("inter_event_delta_s").mean().alias("inter_event_time_mean"),
            pl.col("inter_event_delta_s").std().alias("inter_event_time_std"),
            # Event type diversity
            pl.col("event_type").n_unique().alias("_n_types"),
            # Failed login ratio
            (pl.col("event_type") == "failed_login").sum().alias("_failed_logins"),
            (pl.col("event_type").is_in(["login", "failed_login"]))
            .sum()
            .alias("_total_logins"),
            # Trading
            (pl.col("event_type") == "trade").sum().alias("trade_count"),
            pl.col("lot_size")
            .filter(pl.col("event_type") == "trade")
            .sum()
            .alias("total_lots"),
            pl.col("pnl")
            .filter(pl.col("event_type") == "trade")
            .sum()
            .alias("total_pnl"),
            # Financial
            (pl.col("event_type") == "deposit").sum().alias("deposit_count"),
            pl.col("amount")
            .filter(pl.col("event_type") == "deposit")
            .sum()
            .alias("deposit_sum"),
            (pl.col("event_type") == "withdrawal").sum().alias("withdrawal_count"),
            pl.col("amount")
            .filter(pl.col("event_type") == "withdrawal")
            .sum()
            .alias("withdrawal_sum"),
            # Network
            pl.col("ip_address").n_unique().alias("distinct_ips"),
            pl.col("device_id").n_unique().alias("distinct_devices"),
            (pl.col("geo_location").n_unique() > 1).cast(pl.Int8).alias("geo_changed"),
            # Cross-user (take max per session)
            pl.col("coordinated_trade_score").max().alias("coordinated_trade_score"),
            pl.col("withdrawal_sync_score").max().alias("withdrawal_sync_score"),
            # Split tag (from first event)
            pl.col("split_tag").first().alias("split_tag"),
        ]
    )

    # Add derived session features
    session_df = session_df.with_columns(
        [
            # Events per minute
            (
                pl.col("session_event_count").cast(pl.Float64)
                / (pl.col("session_duration_s") / 60.0 + EPSILON)
            ).alias("events_per_minute"),
            # Inter-event time CV
            (
                pl.col("inter_event_time_std").fill_null(0.0)
                / (pl.col("inter_event_time_mean").fill_null(0.0) + EPSILON)
            ).alias("inter_event_time_cv"),
            # Event type entropy (log2 of unique types)
            (pl.col("_n_types").cast(pl.Float64).log(base=2))
            .fill_null(0.0)
            .alias("event_type_entropy"),
            # Failed login ratio
            (
                pl.col("_failed_logins").cast(pl.Float64)
                / (pl.col("_total_logins").cast(pl.Float64) + EPSILON)
            ).alias("failed_login_ratio"),
            # Fill nulls
            pl.col("total_lots").fill_null(0.0),
            pl.col("total_pnl").fill_null(0.0),
            pl.col("deposit_sum").fill_null(0.0),
            pl.col("withdrawal_sum").fill_null(0.0),
        ]
    )

    # Drop temp columns
    session_df = session_df.drop(["_n_types", "_failed_logins", "_total_logins"])

    return session_df.sort("session_start")


def aggregate_to_user_windows(
    events_df: pl.DataFrame,
    session_df: pl.DataFrame,
    user_ids: list[str],
    start_date,
    num_days: int = 30,
) -> pl.DataFrame:
    """
    Aggregate to user-window level (full user-day grid).

    One row per (user_id, date) for all users for all 30 days.
    """

    # Build full grid: every user  every day
    dates = [start_date + timedelta(days=d) for d in range(num_days)]
    grid = pl.DataFrame(
        {
            "user_id": [uid for uid in user_ids for _ in dates],
            "window_date": [d for _ in user_ids for d in dates],
        }
    )

    # Add date column to events for joining
    events_with_date = events_df.with_columns(
        pl.col("timestamp").dt.date().alias("event_date")
    )

    # --- Event-level daily aggregates ---
    daily_events = events_with_date.group_by(["user_id", "event_date"]).agg(
        [
            # Counts
            pl.col("event_id").count().alias("daily_event_count"),
            (pl.col("event_type") == "trade").sum().alias("daily_trade_count"),
            (pl.col("event_type") == "deposit").sum().alias("daily_deposit_count"),
            (pl.col("event_type") == "withdrawal")
            .sum()
            .alias("daily_withdrawal_count"),
            (pl.col("event_type") == "failed_login")
            .sum()
            .alias("daily_failed_login_count"),
            # Rolling stats (take last value of the day: most recent state)
            pl.col("event_count_1h").last().alias("event_count_1h"),
            pl.col("event_count_24h").last().alias("event_count_24h"),
            pl.col("trade_volume_mean_24h").last().alias("trade_volume_mean_24h"),
            pl.col("trade_volume_std_24h").last().alias("trade_volume_std_24h"),
            pl.col("trade_volume_zscore_24h").last().alias("trade_volume_zscore_24h"),
            pl.col("trade_volume_median_24h").last().alias("trade_volume_median_24h"),
            pl.col("trade_volume_iqr_24h").last().alias("trade_volume_iqr_24h"),
            pl.col("trade_volume_mean_7d").last().alias("trade_volume_mean_7d"),
            pl.col("trade_volume_zscore_7d").last().alias("trade_volume_zscore_7d"),
            pl.col("deposit_sum_24h").last().alias("deposit_sum_24h"),
            pl.col("withdrawal_sum_24h").last().alias("withdrawal_sum_24h"),
            pl.col("pnl_mean_24h").last().alias("pnl_mean_24h"),
            pl.col("pnl_std_24h").last().alias("pnl_std_24h"),
            pl.col("pnl_mean_7d").last().alias("pnl_mean_7d"),
            pl.col("pnl_std_7d").last().alias("pnl_std_7d"),
            # Financial features (last value)
            pl.col("deposit_withdrawal_ratio_24h")
            .last()
            .alias("deposit_withdrawal_ratio_24h"),
            pl.col("deposits_near_threshold_24h")
            .last()
            .alias("deposits_near_threshold_24h"),
            pl.col("deposit_to_trade_ratio_24h")
            .last()
            .alias("deposit_to_trade_ratio_24h"),
            pl.col("net_balance_change_24h").last().alias("net_balance_change_24h"),
            # Trading features (last value)
            pl.col("instrument_concentration_hhi")
            .last()
            .alias("instrument_concentration_hhi"),
            pl.col("lot_size_cv").last().alias("lot_size_cv"),
            pl.col("win_rate_24h").last().alias("win_rate_24h"),
            pl.col("pnl_sharpe_7d").last().alias("pnl_sharpe_7d"),
            pl.col("trade_direction_bias").last().alias("trade_direction_bias"),
            pl.col("volume_ratio_to_personal_7d")
            .last()
            .alias("volume_ratio_to_personal_7d"),
            pl.col("trades_per_hour_24h").last().alias("trades_per_hour_24h"),
            pl.col("trade_burst_count_1h").max().alias("trade_burst_count_1h"),
            # Network features (last/max)
            pl.col("distinct_ips_24h").last().alias("distinct_ips_24h"),
            pl.col("distinct_geos_24h").last().alias("distinct_geos_24h"),
            pl.col("geo_is_home").min().alias("geo_is_home"),  # min=0 if any non-home
            # Cross-user (max per day)
            pl.col("coordinated_trade_score").max().alias("coordinated_trade_score"),
            pl.col("withdrawal_sync_score").max().alias("withdrawal_sync_score"),
            # Deviation features (max deviation in day)
            pl.col("activity_hour_deviation").max().alias("activity_hour_deviation"),
            pl.col("volume_vs_personal_14d").max().alias("volume_vs_personal_14d"),
            pl.col("session_duration_vs_personal")
            .max()
            .alias("session_duration_vs_personal"),
            # Freshness (last value of day)
            pl.col("age_since_last_trade_h").last().alias("age_since_last_trade_h"),
            pl.col("age_since_last_deposit_h").last().alias("age_since_last_deposit_h"),
            pl.col("age_since_last_login_h").last().alias("age_since_last_login_h"),
            # Availability
            pl.col("has_history").last().alias("has_history"),
            pl.col("history_days").last().alias("history_days"),
            # Split tag
            pl.col("split_tag").first().alias("split_tag"),
        ]
    )

    # --- Session-level daily aggregates ---
    session_with_date = session_df.with_columns(
        pl.col("session_start").dt.date().alias("event_date")
    )

    daily_sessions = session_with_date.group_by(["user_id", "event_date"]).agg(
        [
            pl.col("session_id").count().alias("daily_session_count"),
            pl.col("session_duration_s").mean().alias("avg_session_duration_s"),
            pl.col("session_duration_s").max().alias("max_session_duration_s"),
            pl.col("events_per_minute").max().alias("max_events_per_minute"),
            pl.col("inter_event_time_cv").min().alias("min_inter_event_time_cv"),
            pl.col("event_type_entropy").mean().alias("avg_event_type_entropy"),
            pl.col("failed_login_ratio").max().alias("max_failed_login_ratio"),
            pl.col("distinct_ips").max().alias("max_session_distinct_ips"),
        ]
    )

    # Join grid with event and session aggregates
    result = grid.join(
        daily_events,
        left_on=["user_id", "window_date"],
        right_on=["user_id", "event_date"],
        how="left",
    )

    result = result.join(
        daily_sessions,
        left_on=["user_id", "window_date"],
        right_on=["user_id", "event_date"],
        how="left",
    )

    # Fill nulls for inactive days: catch ALL numeric types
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
    numeric_cols = [
        c
        for c in result.columns
        if c not in ("user_id", "window_date", "split_tag")
        and result[c].dtype in numeric_types
    ]

    result = result.with_columns([pl.col(c).fill_null(0) for c in numeric_cols])

    # Fill split_tag for inactive days based on date
    warmup_end = start_date + timedelta(days=7)
    result = result.with_columns(
        pl.when(pl.col("split_tag").is_not_null())
        .then(pl.col("split_tag"))
        .when(pl.col("window_date") < warmup_end)
        .then(pl.lit("warmup"))
        .otherwise(pl.lit("scoreable"))
        .alias("split_tag")
    )

    return result.sort(["user_id", "window_date"])
