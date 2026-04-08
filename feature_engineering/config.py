"""
ForexGuard: Feature Layer Configuration.

Central registry of window sizes, thresholds, and feature settings.
"""

from datetime import timedelta

#
# Window Sizes
#
WINDOW_1H = timedelta(hours=1)
WINDOW_24H = timedelta(hours=24)
WINDOW_7D = timedelta(days=7)
WINDOW_14D = timedelta(days=14)

# In seconds for Polars duration strings
WINDOW_1H_S = "1h"
WINDOW_24H_S = "24h"
WINDOW_7D_S = "7d"
WINDOW_14D_S = "14d"

#
# Warm-Up Period
#
WARMUP_DAYS = 7  # Days 0-6

#
# Thresholds (from data_generator config)
#
REPORTING_THRESHOLD = 1000.0  # USD, structuring detection threshold
BONUS_DEPOSIT_THRESHOLD = 500.0  # USD, bonus abuse detection threshold

#
# Feature Defaults
#
EPSILON = 1e-8  # Division safety
DEFAULT_FRESHNESS = 999.0  # Hours, when no prior event exists
DEFAULT_NEWS_DISTANCE = 999.0  # Hours, when no news event nearby

#
# Trade Burst Detection
#
BURST_WINDOW_MINUTES = 5  # Micro-window for trade clustering
BURST_MIN_TRADES = 3  # Minimum trades in window to count as burst

#
# Cross-User Feature Buckets
#
COORD_TRADE_BUCKET_MINUTES = 5  # Bucket width for coordinated trade self-join
COORD_TRADE_LOOKBACK_MINUTES = 10  # Trailing lookback for X1
WITHDRAWAL_SYNC_BUCKET_HOURS = 1  # Bucket width for withdrawal sync self-join
WITHDRAWAL_SYNC_LOOKBACK_HOURS = 4  # Trailing lookback for X2

#
# Collinearity Pruning
#
COLLINEARITY_THRESHOLD = 0.95  # Pearson r above which to drop

#
# Event Type Encoding (integer for LSTM)
#
EVENT_TYPE_MAP = {
    "login": 0,
    "logout": 1,
    "trade": 2,
    "deposit": 3,
    "withdrawal": 4,
    "browse": 5,
    "kyc_change": 6,
    "profile_update": 7,
    "support_ticket": 8,
    "failed_login": 9,
}

#
# Output Paths
#
OUTPUT_DIR = "output"
EVENT_FEATURES_FILE = "event_features.parquet"
SESSION_FEATURES_FILE = "session_features.parquet"
USER_WINDOW_FEATURES_FILE = "user_window_features.parquet"

#
# Model-Ready Feature Columns
#
# Use these lists when training models. Raw/debug columns are retained
# in parquet for analysis but MUST NOT be passed to models.

IDENTITY_COLUMNS = [
    "event_id",
    "user_id",
    "timestamp",
    "session_id",
    "event_type",
    "split_tag",
    "window_date",
]

RAW_SCHEMA_COLUMNS = [
    "ip_address",
    "geo_location",
    "device_id",
    "user_agent",
    "amount",
    "currency",
    "instrument",
    "trade_action",
    "lot_size",
    "margin_used",
    "pnl",
    "kyc_field",
    "old_value",
    "new_value",
    "payload_json",
    "country",
    "persona",
    "timezone_offset_hours",
    "home_geo",
    "registration_date",
    "primary_device_id",
    "days_since_registration",
    "event_type_encoded",
]

# Features safe for model training (event-level)
# Training code should select: [c for c in df.columns if c in MODEL_FEATURE_COLUMNS]
MODEL_FEATURE_COLUMNS = [
    # Temporal
    "inter_event_delta_s",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
    # Freshness
    "age_since_last_trade_h",
    "age_since_last_deposit_h",
    "age_since_last_login_h",
    # Rolling Stats
    "event_count_1h",
    "event_count_24h",
    "trade_volume_mean_24h",
    "trade_volume_std_24h",
    "trade_volume_zscore_24h",
    "trade_volume_median_24h",
    "trade_volume_iqr_24h",
    "trade_volume_mean_7d",
    "trade_volume_zscore_7d",
    "deposit_sum_24h",
    "deposit_mean_24h",
    "deposit_median_24h",
    "withdrawal_sum_24h",
    "withdrawal_mean_24h",
    "pnl_mean_24h",
    "pnl_std_24h",
    "pnl_mean_7d",
    "pnl_std_7d",
    # Network
    "distinct_ips_24h",
    "distinct_geos_24h",
    "geo_is_home",
    "geo_changed_since_last_login",
    "device_changed_since_last",
    "is_new_device",
    # Financial
    "deposit_withdrawal_ratio_24h",
    "deposits_near_threshold_24h",
    "deposit_to_trade_ratio_24h",
    "net_balance_change_24h",
    "max_single_deposit_vs_avg",
    "max_single_withdrawal_vs_avg",
    "withdrawal_after_dormancy",
    "deposit_at_bonus_threshold",
    "kyc_changes_before_withdrawal_24h",
    # Trading
    "instrument_concentration_hhi",
    "lot_size_cv",
    "win_rate_24h",
    "pnl_sharpe_7d",
    "trade_direction_bias",
    "volume_ratio_to_personal_7d",
    "trades_per_hour_24h",
    "trade_burst_count_1h",
    "time_to_nearest_news_h",
    # Session
    "session_duration_s",
    "session_event_count",
    "events_per_minute",
    "inter_event_time_cv",
    "session_event_type_entropy",
    "failed_login_ratio_session",
    # Cross-User
    "coordinated_trade_score",
    "withdrawal_sync_score",
    # Deviation
    "activity_hour_deviation",
    "geo_deviation_from_home",
    "volume_vs_personal_14d",
    "session_duration_vs_personal",
    "instrument_outside_basket",
    # Availability
    "has_trade_context",
    "has_financial_context",
    "has_session_context",
    "has_history",
    "history_days",
]

TOTAL_USERS = 700
SIMULATION_DAYS = 30
