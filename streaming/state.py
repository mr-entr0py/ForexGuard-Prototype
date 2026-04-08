"""
ForexGuard: Streaming State Manager.

TimeWindowDeque for rolling accumulators.
UserState for per-user state.
SharedState for cross-user coordination features.
"""

from __future__ import annotations

import math
from collections import deque, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, date


from .config import (
    WINDOW_1H,
    WINDOW_24H,
    WINDOW_7D,
    WINDOW_14D,
    SESSION_TIMEOUT_S,
    STATE_VERSION,
    LSTM_MIN_EVENTS,
    TRADE_BUCKET_S,
    WITHDRAWAL_BUCKET_S,
    BUCKET_TTL_S,
    DEDUPE_BUFFER_SIZE,
)


#
# TimeWindowDeque
#


class TimeWindowDeque:
    """
    Maintains (timestamp, value) pairs within a time window.
    Evicts expired entries on access. All operations amortized O(1).
    """

    __slots__ = ("window", "data", "_sum", "_count", "_sq_sum")

    def __init__(self, window_seconds: int):
        self.window = timedelta(seconds=window_seconds)
        self.data: deque[tuple[datetime, float]] = deque()
        self._sum: float = 0.0
        self._count: int = 0
        self._sq_sum: float = 0.0

    def add(self, ts: datetime, value: float) -> None:
        self.data.append((ts, value))
        self._sum += value
        self._sq_sum += value * value
        self._count += 1

    def evict(self, current_ts: datetime) -> None:
        cutoff = current_ts - self.window
        while self.data and self.data[0][0] < cutoff:
            _, old_val = self.data.popleft()
            self._sum -= old_val
            self._sq_sum -= old_val * old_val
            self._count -= 1

    @property
    def count(self) -> int:
        return self._count

    @property
    def sum(self) -> float:
        return self._sum

    @property
    def mean(self) -> float:
        return self._sum / self._count if self._count > 0 else 0.0

    @property
    def std(self) -> float:
        if self._count < 2:
            return 0.0
        variance = max(self._sq_sum / self._count - (self._sum / self._count) ** 2, 0.0)
        return math.sqrt(variance)

    @property
    def values(self) -> list[float]:
        return [v for _, v in self.data]

    @property
    def median(self) -> float:
        vals = sorted(self.values)
        n = len(vals)
        if n == 0:
            return 0.0
        mid = n // 2
        return vals[mid] if n % 2 == 1 else (vals[mid - 1] + vals[mid]) / 2

    @property
    def iqr(self) -> float:
        vals = sorted(self.values)
        n = len(vals)
        if n < 4:
            return 0.0
        q1 = vals[n // 4]
        q3 = vals[3 * n // 4]
        return q3 - q1

    @property
    def cv(self) -> float:
        m = self.mean
        s = self.std
        return s / abs(m) if abs(m) > 1e-9 else 0.0

    def zscore(self, value: float) -> float:
        s = self.std
        return (value - self.mean) / s if s > 1e-9 else 0.0


class DistinctWindowTracker:
    """Track distinct values within a time window."""

    __slots__ = ("window", "data")

    def __init__(self, window_seconds: int):
        self.window = timedelta(seconds=window_seconds)
        self.data: deque[tuple[datetime, str]] = deque()

    def add(self, ts: datetime, value: str) -> None:
        self.data.append((ts, value))

    def evict(self, current_ts: datetime) -> None:
        cutoff = current_ts - self.window
        while self.data and self.data[0][0] < cutoff:
            self.data.popleft()

    @property
    def distinct_count(self) -> int:
        return len({v for _, v in self.data})


#
# UserState
#


@dataclass
class UserState:
    """Per-user streaming state. Version-tagged for migration safety."""

    version: int = STATE_VERSION
    user_id: str = ""

    # Lifecycle
    first_seen: datetime | None = None
    last_event_ts: datetime | None = None
    last_trade_ts: datetime | None = None
    last_deposit_ts: datetime | None = None
    last_login_ts: datetime | None = None

    # Network
    home_geo: str = ""
    last_ip: str = ""
    last_device: str = ""
    last_login_geo: str = ""
    known_devices: set = field(default_factory=set)

    # Session
    current_session_id: str | None = None
    session_start_ts: datetime | None = None
    session_event_count: int = 0
    session_event_types: list = field(default_factory=list)
    session_inter_deltas: list = field(default_factory=list)
    session_ips: set = field(default_factory=set)
    completed_session_durations: TimeWindowDeque = field(default=None)
    daily_session_count: int = 0
    max_session_duration_s: float = 0.0
    max_session_distinct_ips: int = 0
    max_events_per_minute: float = 0.0

    # Alert cooldown
    last_alert_ts: datetime | None = None

    # All-time counters
    instrument_counts: dict = field(default_factory=dict)
    total_trades: int = 0
    total_events: int = 0

    # Activity pattern (Welford online algorithm)
    hour_mean: float = 12.0
    hour_m2: float = 0.0
    hour_count: int = 0

    # Multi-day tracking
    active_dates: set = field(default_factory=set)
    last_active_date: date | None = None
    current_day_str: str = ""

    # Daily counters (reset on UTC day rollover)
    daily_event_count: int = 0
    daily_trade_count: int = 0
    daily_deposit_count: int = 0
    daily_withdrawal_count: int = 0
    daily_failed_login_count: int = 0

    # LSTM event buffer
    lstm_feature_buffer: deque = field(
        default_factory=lambda: deque(maxlen=LSTM_MIN_EVENTS)
    )
    lstm_event_id_buffer: deque = field(
        default_factory=lambda: deque(maxlen=LSTM_MIN_EVENTS)
    )

    # Rolling accumulators (initialized in __post_init__)
    events_1h: TimeWindowDeque = field(default=None)
    events_24h: TimeWindowDeque = field(default=None)
    trade_volumes_24h: TimeWindowDeque = field(default=None)
    trade_volumes_7d: TimeWindowDeque = field(default=None)
    trade_volumes_14d: TimeWindowDeque = field(default=None)
    deposits_24h: TimeWindowDeque = field(default=None)
    withdrawals_24h: TimeWindowDeque = field(default=None)
    pnl_24h: TimeWindowDeque = field(default=None)
    pnl_7d: TimeWindowDeque = field(default=None)
    failed_logins_24h: TimeWindowDeque = field(default=None)
    inter_event_times_24h: TimeWindowDeque = field(default=None)
    ips_24h: DistinctWindowTracker = field(default=None)
    geos_24h: DistinctWindowTracker = field(default=None)

    def __post_init__(self):
        if self.events_1h is None:
            self.events_1h = TimeWindowDeque(WINDOW_1H)
        if self.events_24h is None:
            self.events_24h = TimeWindowDeque(WINDOW_24H)
        if self.trade_volumes_24h is None:
            self.trade_volumes_24h = TimeWindowDeque(WINDOW_24H)
        if self.trade_volumes_7d is None:
            self.trade_volumes_7d = TimeWindowDeque(WINDOW_7D)
        if self.trade_volumes_14d is None:
            self.trade_volumes_14d = TimeWindowDeque(WINDOW_14D)
        if self.deposits_24h is None:
            self.deposits_24h = TimeWindowDeque(WINDOW_24H)
        if self.withdrawals_24h is None:
            self.withdrawals_24h = TimeWindowDeque(WINDOW_24H)
        if self.pnl_24h is None:
            self.pnl_24h = TimeWindowDeque(WINDOW_24H)
        if self.pnl_7d is None:
            self.pnl_7d = TimeWindowDeque(WINDOW_7D)
        if self.failed_logins_24h is None:
            self.failed_logins_24h = TimeWindowDeque(WINDOW_24H)
        if self.inter_event_times_24h is None:
            self.inter_event_times_24h = TimeWindowDeque(WINDOW_24H)
        if self.completed_session_durations is None:
            self.completed_session_durations = TimeWindowDeque(WINDOW_24H)
        if self.ips_24h is None:
            self.ips_24h = DistinctWindowTracker(WINDOW_24H)
        if self.geos_24h is None:
            self.geos_24h = DistinctWindowTracker(WINDOW_24H)

    def evict_all(self, current_ts: datetime) -> None:
        """Evict expired entries from all time-windowed accumulators."""
        self.events_1h.evict(current_ts)
        self.events_24h.evict(current_ts)
        self.trade_volumes_24h.evict(current_ts)
        self.trade_volumes_7d.evict(current_ts)
        self.trade_volumes_14d.evict(current_ts)
        self.deposits_24h.evict(current_ts)
        self.withdrawals_24h.evict(current_ts)
        self.pnl_24h.evict(current_ts)
        self.pnl_7d.evict(current_ts)
        self.failed_logins_24h.evict(current_ts)
        self.inter_event_times_24h.evict(current_ts)
        self.completed_session_durations.evict(current_ts)
        self.ips_24h.evict(current_ts)
        self.geos_24h.evict(current_ts)

    def check_day_rollover(self, event_date: date) -> None:
        """Reset daily counters on UTC day change."""
        day_str = str(event_date)
        if day_str != self.current_day_str:
            self.current_day_str = day_str
            self.daily_event_count = 0
            self.daily_trade_count = 0
            self.daily_deposit_count = 0
            self.daily_withdrawal_count = 0
            self.daily_failed_login_count = 0
            self.daily_session_count = 0
            self.max_session_distinct_ips = 0
            self.max_events_per_minute = 0.0
            self.max_session_duration_s = 0.0

    def check_session_timeout(self, current_ts: datetime) -> None:
        """Close session if timed out. Start implicit new one."""
        if self.last_event_ts is not None and self.current_session_id is not None:
            gap = (current_ts - self.last_event_ts).total_seconds()
            if gap > SESSION_TIMEOUT_S:
                self._close_session()

    def _close_session(self) -> None:
        """Record completed session stats and reset."""
        if self.session_start_ts is not None and self.last_event_ts is not None:
            duration = (self.last_event_ts - self.session_start_ts).total_seconds()
            self.completed_session_durations.add(self.last_event_ts, duration)
            if duration > self.max_session_duration_s:
                self.max_session_duration_s = duration
            ips = len(self.session_ips)
            if ips > self.max_session_distinct_ips:
                self.max_session_distinct_ips = ips
            if duration > 0:
                epm = self.session_event_count / (duration / 60.0)
                if epm > self.max_events_per_minute:
                    self.max_events_per_minute = epm

        self.current_session_id = None
        self.session_start_ts = None
        self.session_event_count = 0
        self.session_event_types = []
        self.session_inter_deltas = []
        self.session_ips = set()

    def start_session(self, session_id: str, ts: datetime) -> None:
        """Start a new session."""
        if self.current_session_id is not None:
            self._close_session()
        self.current_session_id = session_id
        self.session_start_ts = ts
        self.session_event_count = 0
        self.session_event_types = []
        self.session_inter_deltas = []
        self.session_ips = set()
        self.daily_session_count += 1

    def update_welford_hour(self, hour: float) -> None:
        """Welford online update for activity hour mean/variance."""
        self.hour_count += 1
        delta = hour - self.hour_mean
        self.hour_mean += delta / self.hour_count
        delta2 = hour - self.hour_mean
        self.hour_m2 += delta * delta2

    @property
    def hour_std(self) -> float:
        if self.hour_count < 2:
            return 6.0  # default wide std
        return math.sqrt(max(self.hour_m2 / self.hour_count, 0.0))

    @property
    def avg_session_duration(self) -> float:
        return self.completed_session_durations.mean

    @property
    def active_days_last_7d(self) -> int:
        return len(self.active_dates)

    @property
    def has_history(self) -> bool:
        return self.first_seen is not None and self.total_events > 1

    def history_days(self, current_ts: datetime) -> float:
        if self.first_seen is None:
            return 0.0
        return (current_ts - self.first_seen).total_seconds() / 86400.0


#
# SharedState (cross-user)
#


class SharedState:
    """Cross-user state for coordination and collusion detection."""

    def __init__(self):
        # (ip, bucket_key)  set of (user_id, instrument)
        self.trade_buckets: dict[tuple, set] = defaultdict(set)
        # (ip, bucket_key)  set of user_ids
        self.withdrawal_buckets: dict[tuple, set] = defaultdict(set)
        self._last_evict_ts: datetime | None = None

    @staticmethod
    def time_bucket(ts: datetime, bucket_seconds: int) -> int:
        return int(ts.timestamp()) // bucket_seconds

    def record_trade(
        self, ts: datetime, ip: str, user_id: str, instrument: str
    ) -> None:
        bucket = self.time_bucket(ts, TRADE_BUCKET_S)
        # Current + previous bucket for trailing window coverage
        for b in (bucket, bucket - 1):
            self.trade_buckets[(ip, b)].add((user_id, instrument))

    def record_withdrawal(self, ts: datetime, ip: str, user_id: str) -> None:
        bucket = self.time_bucket(ts, WITHDRAWAL_BUCKET_S)
        for b in (bucket, bucket - 1):
            self.withdrawal_buckets[(ip, b)].add(user_id)

    def get_coordinated_trade_score(self, ts: datetime, ip: str, user_id: str) -> int:
        bucket = self.time_bucket(ts, TRADE_BUCKET_S)
        count = 0
        for b in (bucket, bucket - 1):
            key = (ip, b)
            if key in self.trade_buckets:
                others = {uid for uid, _ in self.trade_buckets[key] if uid != user_id}
                count = max(count, len(others))
        return count

    def get_withdrawal_sync_score(self, ts: datetime, ip: str, user_id: str) -> int:
        bucket = self.time_bucket(ts, WITHDRAWAL_BUCKET_S)
        count = 0
        for b in (bucket, bucket - 1):
            key = (ip, b)
            if key in self.withdrawal_buckets:
                others = {uid for uid in self.withdrawal_buckets[key] if uid != user_id}
                count = max(count, len(others))
        return count

    def evict_stale(self, current_ts: datetime) -> None:
        """Remove buckets older than TTL."""
        cutoff_trade = self.time_bucket(current_ts, TRADE_BUCKET_S) - (
            BUCKET_TTL_S // TRADE_BUCKET_S
        )
        cutoff_withdrawal = self.time_bucket(current_ts, WITHDRAWAL_BUCKET_S) - (
            BUCKET_TTL_S // WITHDRAWAL_BUCKET_S
        )

        stale_keys = [k for k in self.trade_buckets if k[1] < cutoff_trade]
        for k in stale_keys:
            del self.trade_buckets[k]

        stale_keys = [k for k in self.withdrawal_buckets if k[1] < cutoff_withdrawal]
        for k in stale_keys:
            del self.withdrawal_buckets[k]


#
# State Manager
#


class StateManager:
    """
    In-memory state manager. Keyed by user_id.
    Interface is Redis-swappable by design.
    """

    def __init__(self):
        self.users: dict[str, UserState] = {}
        self.shared = SharedState()
        self.seen_events: deque = deque()  # no maxlen: manual eviction only
        self._seen_set: set = set()

    def get_or_create(self, user_id: str) -> UserState:
        if user_id not in self.users:
            self.users[user_id] = UserState(user_id=user_id)
        return self.users[user_id]

    def is_duplicate(self, event_id: str) -> bool:
        if event_id in self._seen_set:
            return True
        self._seen_set.add(event_id)
        self.seen_events.append(event_id)
        # Evict oldest to keep bounded: single eviction path keeps set in sync
        while len(self._seen_set) > DEDUPE_BUFFER_SIZE:
            old = self.seen_events.popleft()
            self._seen_set.discard(old)
        return False

    @property
    def active_user_count(self) -> int:
        return len(self.users)
