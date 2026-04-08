"""
ForexGuard: Online Feature Engine.

Pure function: (event, user_state, shared_state)  feature dict.
NO state mutation. Read-only access to state.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from collections import Counter

from .config import (
    EVENT_TYPE_MAP,
    DEPOSIT_THRESHOLD,
    BONUS_THRESHOLD,
)
from .state import UserState, SharedState


def compute_features(
    event: dict,
    state: UserState,
    shared: SharedState,
    news_times: list[datetime] | None = None,
) -> dict[str, float]:
    """
    Compute ALL features for this event from current state (read-only).

    Returns a flat dict: feature_name  float value.
    Covers all 56 IF features and all 69 LSTM features (85 unique).
    """
    ts = event["_ts"]  # pre-parsed datetime
    etype = event.get("event_type", "")
    user_id = event.get("user_id", "")
    ip = event.get("ip_address", "")
    device = event.get("device_id", "")
    geo = event.get("geo_location", "")
    event.get("session_id", "")

    # Trade-specific fields
    lot_size = float(event.get("lot_size", 0) or 0)
    float(event.get("pnl", 0) or 0)
    float(event.get("leverage", 0) or 0)
    float(event.get("close_price", 0) or 0)
    instrument = event.get("instrument", "")
    event.get("direction", "")

    # Financial fields
    float(event.get("amount", 0) or 0)

    f = {}

    #
    # Tier 1: Trivially online (from event alone)
    #
    hour = ts.hour + ts.minute / 60.0
    f["hour_sin"] = math.sin(2 * math.pi * hour / 24.0)
    f["hour_cos"] = math.cos(2 * math.pi * hour / 24.0)
    dow = ts.weekday()
    f["dow_sin"] = math.sin(2 * math.pi * dow / 7.0)
    f["dow_cos"] = math.cos(2 * math.pi * dow / 7.0)
    f["is_weekend"] = 1.0 if dow >= 5 else 0.0

    f["has_trade_context"] = 1.0 if etype == "trade" else 0.0
    f["has_financial_context"] = 1.0 if etype in ("deposit", "withdrawal") else 0.0
    f["has_session_context"] = 1.0 if state.current_session_id is not None else 0.0

    # Inter-event delta
    if state.last_event_ts is not None:
        f["inter_event_delta_s"] = (ts - state.last_event_ts).total_seconds()
    else:
        f["inter_event_delta_s"] = 0.0

    f["is_active_day"] = 1.0

    #
    # Tier 2: State comparison
    #
    f["device_changed_since_last"] = (
        1.0 if (device and state.last_device and device != state.last_device) else 0.0
    )
    f["geo_changed_since_last_login"] = (
        1.0 if (geo and state.last_login_geo and geo != state.last_login_geo) else 0.0
    )
    f["is_new_device"] = 1.0 if (device and device not in state.known_devices) else 0.0
    f["geo_deviation_from_home"] = (
        1.0 if (geo and state.home_geo and geo != state.home_geo) else 0.0
    )
    f["geo_is_home"] = (
        1.0 if (geo and geo == state.home_geo) else (0.0 if state.home_geo else 1.0)
    )

    # History
    f["has_history"] = 1.0 if state.has_history else 0.0
    f["history_days"] = state.history_days(ts)

    # Instrument basket
    if instrument and state.instrument_counts:
        top_instruments = sorted(state.instrument_counts.items(), key=lambda x: -x[1])[
            :3
        ]
        top_set = {inst for inst, _ in top_instruments}
        f["instrument_outside_basket"] = 0.0 if instrument in top_set else 1.0
    else:
        f["instrument_outside_basket"] = 0.0

    #
    # Tier 3: TimeWindowDeque: rolling stats
    #

    # Event counts
    f["event_count_1h"] = float(state.events_1h.count)
    f["event_count_24h"] = float(state.events_24h.count)
    f["daily_event_count"] = float(state.daily_event_count)

    # Trade volumes
    f["daily_trade_count"] = float(state.daily_trade_count)
    f["trade_volume_mean_24h"] = state.trade_volumes_24h.mean
    f["trade_volume_std_24h"] = state.trade_volumes_24h.std
    f["trade_volume_median_24h"] = state.trade_volumes_24h.median
    f["trade_volume_iqr_24h"] = state.trade_volumes_24h.iqr
    f["trade_volume_mean_7d"] = state.trade_volumes_7d.mean

    # Z-scores for current trade
    if etype == "trade" and lot_size > 0:
        f["trade_volume_zscore_24h"] = state.trade_volumes_24h.zscore(lot_size)
        f["trade_volume_zscore_7d"] = state.trade_volumes_7d.zscore(lot_size)
    else:
        f["trade_volume_zscore_24h"] = 0.0
        f["trade_volume_zscore_7d"] = 0.0

    # Lot size CV
    f["lot_size_cv"] = state.trade_volumes_24h.cv

    # Trade rates
    f["trades_per_hour_24h"] = state.trade_volumes_24h.count / 24.0
    f["trade_burst_count_1h"] = float(
        sum(1 for _, v in state.events_1h.data if v == 2.0)  # trade type encoded as 2
    )

    # Volume ratios
    mean_7d = state.trade_volumes_7d.mean
    f["volume_ratio_to_personal_7d"] = (
        (lot_size / mean_7d) if (etype == "trade" and mean_7d > 1e-9) else 0.0
    )
    mean_14d = state.trade_volumes_14d.mean
    f["volume_vs_personal_14d"] = (
        (lot_size / mean_14d) if (etype == "trade" and mean_14d > 1e-9) else 0.0
    )

    # Deposits
    f["daily_deposit_count"] = float(state.daily_deposit_count)
    f["deposit_sum_24h"] = state.deposits_24h.sum
    f["deposit_mean_24h"] = state.deposits_24h.mean
    f["deposit_median_24h"] = state.deposits_24h.median

    # Count near-threshold deposits
    near_thresh = sum(1 for _, v in state.deposits_24h.data if v >= DEPOSIT_THRESHOLD)
    f["deposits_near_threshold_24h"] = float(near_thresh)

    # Deposit ratios
    f["deposit_to_trade_ratio_24h"] = (
        state.deposits_24h.sum / state.trade_volumes_24h.sum
        if state.trade_volumes_24h.sum > 1e-9
        else 0.0
    )

    # Max single deposit vs average
    if state.deposits_24h.count > 0:
        max_dep = max(state.deposits_24h.values) if state.deposits_24h.values else 0.0
        avg_dep = state.deposits_24h.mean
        f["max_single_deposit_vs_avg"] = (max_dep / avg_dep) if avg_dep > 1e-9 else 0.0
    else:
        f["max_single_deposit_vs_avg"] = 0.0

    # Deposit at bonus threshold
    f["deposit_at_bonus_threshold"] = float(
        sum(1 for _, v in state.deposits_24h.data if abs(v - BONUS_THRESHOLD) < 50)
    )

    # Withdrawals
    f["daily_withdrawal_count"] = float(state.daily_withdrawal_count)
    f["withdrawal_sum_24h"] = state.withdrawals_24h.sum
    f["withdrawal_mean_24h"] = state.withdrawals_24h.mean

    # DW ratio
    w_sum = state.withdrawals_24h.sum
    d_sum = state.deposits_24h.sum
    f["deposit_withdrawal_ratio_24h"] = (d_sum / w_sum) if w_sum > 1e-9 else 0.0
    f["net_balance_change_24h"] = d_sum - w_sum

    # Max single withdrawal vs average
    if state.withdrawals_24h.count > 0:
        max_wd = (
            max(state.withdrawals_24h.values) if state.withdrawals_24h.values else 0.0
        )
        avg_wd = state.withdrawals_24h.mean
        f["max_single_withdrawal_vs_avg"] = (max_wd / avg_wd) if avg_wd > 1e-9 else 0.0
    else:
        f["max_single_withdrawal_vs_avg"] = 0.0

    # Withdrawal after dormancy
    if etype == "withdrawal" and state.last_event_ts is not None:
        hours_since_last = (ts - state.last_event_ts).total_seconds() / 3600
        f["withdrawal_after_dormancy"] = 1.0 if hours_since_last > 48 else 0.0
    else:
        f["withdrawal_after_dormancy"] = 0.0

    # PnL stats
    f["pnl_mean_24h"] = state.pnl_24h.mean
    f["pnl_std_24h"] = state.pnl_24h.std
    f["pnl_mean_7d"] = state.pnl_7d.mean
    f["pnl_std_7d"] = state.pnl_7d.std

    # Sharpe
    pnl_std_7d = state.pnl_7d.std
    f["pnl_sharpe_7d"] = (state.pnl_7d.mean / pnl_std_7d) if pnl_std_7d > 1e-9 else 0.0

    # Win rate (fraction of positive PnL trades in 24h)
    pnl_vals = state.pnl_24h.values
    if pnl_vals:
        f["win_rate_24h"] = sum(1 for v in pnl_vals if v > 0) / len(pnl_vals)
    else:
        f["win_rate_24h"] = 0.0

    # Trade direction bias
    if state.trade_volumes_24h.count > 0:
        # Use PnL sign as proxy for direction
        if pnl_vals:
            longs = sum(1 for v in pnl_vals if v >= 0)
            f["trade_direction_bias"] = longs / len(pnl_vals) - 0.5
        else:
            f["trade_direction_bias"] = 0.0
    else:
        f["trade_direction_bias"] = 0.0

    # Failed logins
    f["daily_failed_login_count"] = float(state.daily_failed_login_count)

    # Instrument concentration HHI
    total_inst = sum(state.instrument_counts.values()) if state.instrument_counts else 0
    if total_inst > 0:
        shares = [c / total_inst for c in state.instrument_counts.values()]
        f["instrument_concentration_hhi"] = sum(s**2 for s in shares)
    else:
        f["instrument_concentration_hhi"] = 0.0

    # Distinct IPs/geos
    f["distinct_ips_24h"] = float(state.ips_24h.distinct_count)
    f["distinct_geos_24h"] = float(state.geos_24h.distinct_count)

    # Inter-event time CV
    f["min_inter_event_time_cv"] = state.inter_event_times_24h.cv

    #
    # Tier 4: Session tracking
    #
    if state.session_start_ts is not None:
        session_dur = (ts - state.session_start_ts).total_seconds()
        f["session_duration_s"] = session_dur
        f["session_event_count"] = float(state.session_event_count)
        f["events_per_minute"] = (
            state.session_event_count / (session_dur / 60.0) if session_dur > 0 else 0.0
        )

        # Inter-event time CV within session
        if len(state.session_inter_deltas) > 1:
            deltas = state.session_inter_deltas
            m = sum(deltas) / len(deltas)
            if m > 1e-9:
                s = math.sqrt(max(sum((d - m) ** 2 for d in deltas) / len(deltas), 0.0))
                f["inter_event_time_cv"] = s / m
            else:
                f["inter_event_time_cv"] = 0.0
        else:
            f["inter_event_time_cv"] = 0.0

        # Session event type entropy
        if state.session_event_types:
            counts = Counter(state.session_event_types)
            total = sum(counts.values())
            entropy = 0.0
            for c in counts.values():
                p = c / total
                if p > 0:
                    entropy -= p * math.log2(p)
            f["session_event_type_entropy"] = entropy
        else:
            f["session_event_type_entropy"] = 0.0

        # Failed login ratio in session
        if state.session_event_types:
            fl_count = state.session_event_types.count("failed_login")
            f["failed_login_ratio_session"] = fl_count / len(state.session_event_types)
        else:
            f["failed_login_ratio_session"] = 0.0
    else:
        f["session_duration_s"] = 0.0
        f["session_event_count"] = 0.0
        f["events_per_minute"] = 0.0
        f["inter_event_time_cv"] = 0.0
        f["session_event_type_entropy"] = 0.0
        f["failed_login_ratio_session"] = 0.0

    f["daily_session_count"] = float(state.daily_session_count)
    f["avg_session_duration_s"] = state.avg_session_duration
    f["max_session_duration_s"] = state.max_session_duration_s
    f["max_events_per_minute"] = state.max_events_per_minute
    f["max_session_distinct_ips"] = float(state.max_session_distinct_ips)

    # Session duration vs personal average
    avg_sd = state.avg_session_duration
    if state.session_start_ts is not None and avg_sd > 0:
        curr_sd = (ts - state.session_start_ts).total_seconds()
        f["session_duration_vs_personal"] = curr_sd / avg_sd
    else:
        f["session_duration_vs_personal"] = 0.0

    # Event type entropy for the day (approximated from 24h window)
    event_types_24h = [int(v) for _, v in state.events_24h.data]
    if event_types_24h:
        counts = Counter(event_types_24h)
        total = sum(counts.values())
        entropy = 0.0
        for c in counts.values():
            p = c / total
            if p > 0:
                entropy -= p * math.log2(p)
        f["avg_event_type_entropy"] = entropy
    else:
        f["avg_event_type_entropy"] = 0.0

    # Max failed login ratio (across sessions today): use daily ratio
    if state.daily_event_count > 0:
        f["max_failed_login_ratio"] = (
            state.daily_failed_login_count / state.daily_event_count
        )
    else:
        f["max_failed_login_ratio"] = 0.0

    #
    # Tier 5: Cross-user features
    #
    f["coordinated_trade_score"] = float(
        shared.get_coordinated_trade_score(ts, ip, user_id)
    )
    f["withdrawal_sync_score"] = float(
        shared.get_withdrawal_sync_score(ts, ip, user_id)
    )

    #
    # Tier 6: Multi-day state
    #
    f["activity_hour_deviation"] = (
        abs(hour - state.hour_mean) / state.hour_std if state.hour_std > 1e-9 else 0.0
    )
    f["active_days_last_7d"] = float(state.active_days_last_7d)
    # Consecutive inactive: days since last active if not today
    if state.last_active_date is not None and ts.date() != state.last_active_date:
        f["consecutive_inactive_days"] = float(
            (ts.date() - state.last_active_date).days - 1
        )
    else:
        f["consecutive_inactive_days"] = 0.0

    # Age since last action
    if state.last_trade_ts is not None:
        f["age_since_last_trade_h"] = (
            ts - state.last_trade_ts
        ).total_seconds() / 3600.0
    else:
        f["age_since_last_trade_h"] = 0.0

    if state.last_deposit_ts is not None:
        f["age_since_last_deposit_h"] = (
            ts - state.last_deposit_ts
        ).total_seconds() / 3600.0
    else:
        f["age_since_last_deposit_h"] = 0.0

    if state.last_login_ts is not None:
        f["age_since_last_login_h"] = (
            ts - state.last_login_ts
        ).total_seconds() / 3600.0
    else:
        f["age_since_last_login_h"] = 0.0

    #
    # Tier 7: News context
    #
    if news_times:
        # Binary search for nearest news time
        import bisect

        idx = bisect.bisect_left(news_times, ts)
        candidates = []
        if idx > 0:
            candidates.append(abs((ts - news_times[idx - 1]).total_seconds()))
        if idx < len(news_times):
            candidates.append(abs((ts - news_times[idx]).total_seconds()))
        f["time_to_nearest_news_h"] = min(candidates) / 3600.0 if candidates else 999.0
    else:
        f["time_to_nearest_news_h"] = 0.0

    # KYC changes before withdrawal (count kyc_update events in 24h)
    f["kyc_changes_before_withdrawal_24h"] = 0.0  # Tracked via events_24h type counts
    if etype == "withdrawal":
        # Count kyc_update type (encoded as 6) in 24h window
        f["kyc_changes_before_withdrawal_24h"] = float(
            sum(
                1
                for _, v in state.events_24h.data
                if int(v) == EVENT_TYPE_MAP.get("kyc_update", 6)
            )
        )

    return f


def update_state(event: dict, state: UserState, shared: SharedState) -> None:
    """
    Update user state AFTER feature computation and scoring.
    This is the WRITE phase: mutates state.
    """
    ts = event["_ts"]
    etype = event.get("event_type", "")
    ip = event.get("ip_address", "")
    device = event.get("device_id", "")
    geo = event.get("geo_location", "")
    session_id = event.get("session_id", "")

    lot_size = float(event.get("lot_size", 0) or 0)
    pnl = float(event.get("pnl", 0) or 0)
    amount = float(event.get("amount", 0) or 0)
    instrument = event.get("instrument", "")

    event_date = ts.date()

    # Day rollover
    state.check_day_rollover(event_date)

    # Session management
    if etype == "login":
        state.start_session(session_id or f"implicit_{ts.isoformat()}", ts)
        state.last_login_ts = ts
        state.last_login_geo = geo
    elif etype == "logout":
        state._close_session()
    else:
        state.check_session_timeout(ts)
        if state.current_session_id is None:
            # Start implicit session
            state.start_session(session_id or f"implicit_{ts.isoformat()}", ts)

    # Update session
    state.session_event_count += 1
    state.session_event_types.append(etype)
    if ip:
        state.session_ips.add(ip)
    if state.last_event_ts is not None:
        delta = (ts - state.last_event_ts).total_seconds()
        state.session_inter_deltas.append(delta)
        state.inter_event_times_24h.add(ts, delta)

    # Evict expired entries
    state.evict_all(ts)

    # Add to time-windowed accumulators
    etype_code = float(EVENT_TYPE_MAP.get(etype, 0))
    state.events_1h.add(ts, etype_code)
    state.events_24h.add(ts, etype_code)

    if etype == "trade":
        state.trade_volumes_24h.add(ts, lot_size)
        state.trade_volumes_7d.add(ts, lot_size)
        state.trade_volumes_14d.add(ts, lot_size)
        state.pnl_24h.add(ts, pnl)
        state.pnl_7d.add(ts, pnl)
        state.daily_trade_count += 1
        state.total_trades += 1
        state.last_trade_ts = ts
        if instrument:
            state.instrument_counts[instrument] = (
                state.instrument_counts.get(instrument, 0) + 1
            )
        shared.record_trade(ts, ip, state.user_id, instrument)

    elif etype == "deposit":
        state.deposits_24h.add(ts, amount)
        state.daily_deposit_count += 1
        state.last_deposit_ts = ts

    elif etype == "withdrawal":
        state.withdrawals_24h.add(ts, amount)
        state.daily_withdrawal_count += 1
        shared.record_withdrawal(ts, ip, state.user_id)

    elif etype == "failed_login":
        state.failed_logins_24h.add(ts, 1.0)
        state.daily_failed_login_count += 1

    # Network tracking
    if ip:
        state.ips_24h.add(ts, ip)
    if geo:
        state.geos_24h.add(ts, geo)

    # Update lifecycle
    if state.first_seen is None:
        state.first_seen = ts
        state.home_geo = geo  # first geo = home
    state.last_event_ts = ts
    state.last_ip = ip
    if device:
        state.last_device = device
        state.known_devices.add(device)
    state.total_events += 1
    state.daily_event_count += 1

    # Activity hour (Welford)
    hour = ts.hour + ts.minute / 60.0
    state.update_welford_hour(hour)

    # Active days tracking (keep last 7 days)
    day_str = str(event_date)
    state.active_dates.add(day_str)
    # Evict dates older than 7 days
    cutoff_date = event_date - timedelta(days=7)
    state.active_dates = {d for d in state.active_dates if d >= str(cutoff_date)}
    state.last_active_date = event_date
