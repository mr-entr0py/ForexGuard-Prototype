"""
ForexGuard: Streaming Configuration.
"""

import os

#  Paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STREAM_SOURCE = os.path.join(PROJECT_ROOT, "output", "events_stream.jsonl")
MODEL_ARTIFACTS = os.path.join(PROJECT_ROOT, "modeling", "artifacts")
NEWS_CALENDAR = os.path.join(PROJECT_ROOT, "output", "news_calendar.csv")
STREAM_OUTPUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")

#  Timing
SESSION_TIMEOUT_S = 1800  # 30 minutes
DEDUPE_BUFFER_SIZE = 20000  # max event_ids to track
METRICS_LOG_INTERVAL = 1000  # log every N events
SHARED_STATE_EVICT_INTERVAL = 500  # evict stale cross-user buckets every N events

#  Time Windows (seconds)
WINDOW_1H = 3600
WINDOW_24H = 86400
WINDOW_7D = 604800
WINDOW_14D = 1209600

#  Cross-User Buckets
TRADE_BUCKET_S = 300  # 5-minute buckets
WITHDRAWAL_BUCKET_S = 3600  # 1-hour buckets
BUCKET_TTL_S = 7200  # evict buckets older than 2 hours

#  Thresholds
DEPOSIT_THRESHOLD = 9500.0  # near-threshold structuring boundary
BONUS_THRESHOLD = 500.0  # bonus abuse deposit level

#  Scoring
IF_COLD_START_THRESHOLD = 0  # min events before IF scoring (0 = always)
LSTM_MIN_EVENTS = 32  # LSTM buffer size
LSTM_STRIDE = 16  # not used in streaming (always score on full buffer)

#  Severity Percentiles (from training distribution)
SEVERITY_CRITICAL = 99.5
SEVERITY_HIGH = 99.0
SEVERITY_MEDIUM = 95.0

#  LLM
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
LLM_ENABLED_SEVERITIES = {"critical", "high"}
LLM_MAX_CALLS = 200  # cap total LLM calls per run

#  Alert Cooldown
ALERT_COOLDOWN_S = 300  # 5 minutes per user between alerts

#  Speed
DEFAULT_SPEED = 1.0  # 1.0 = realtime, 0 = no delay
DEFAULT_MODE = "realtime"

#  State
STATE_VERSION = 1

#  Event type encoding (must match batch pipeline: feature_engineering/config.py)
EVENT_TYPE_MAP = {
    "login": 0,
    "logout": 1,
    "trade": 2,
    "deposit": 3,
    "withdrawal": 4,
    "browse": 5,
    "kyc_change": 6,
    "kyc_update": 6,
    "profile_update": 7,
    "password_change": 7,
    "support_ticket": 8,
    "failed_login": 9,
}
