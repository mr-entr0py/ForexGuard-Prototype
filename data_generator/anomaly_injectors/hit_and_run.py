"""
ForexGuard: Hit-and-Run Injector.

Simulates deposit  minimal trading  full withdrawal pattern.
Classic abuse/money laundering indicator.

Mild: deposit  3-5 small trades  withdrawal within 48h
Severe: deposit  1-2 minimum trades  full withdrawal within 24h
"""

from datetime import datetime, timedelta

from .base import BaseInjector
from ..schemas import Event, LabelEntry, UserAgent, make_event_id, make_session_id
from ..config import Persona, PERSONA_LOT_SIZE_RANGE


class HitAndRunInjector(BaseInjector):
    """Generates deposit-trade-withdrawal abuse pattern."""

    def generate(
        self,
        user: UserAgent,
        day: int,
        day_start: datetime,
        normal_engine=None,
    ) -> tuple[list[Event], list[LabelEntry]]:
        events = []
        labels = []
        episode_id = user.anomaly.next_episode_id()

        is_severe = user.anomaly.severity == "severe"
        ip, geo = self._select_normal_ip_geo(user)
        device, ua = self._select_normal_device(user)

        # Session 1: Large deposit
        session_id = make_session_id(user.user_id, 0, day)
        current_time = day_start + timedelta(hours=float(self.rng.uniform(8, 14)))

        # Login
        login = Event(
            event_id=make_event_id(),
            user_id=user.user_id,
            timestamp=current_time,
            session_id=session_id,
            event_type="login",
            ip_address=ip,
            geo_location=geo,
            device_id=device,
            user_agent=ua,
        )
        events.append(login)
        labels.append(self._make_label(login, user, episode_id))

        # Large deposit
        current_time += timedelta(minutes=float(self.rng.uniform(1, 5)))
        deposit_amount = round(float(self.rng.uniform(5000, 50000)), 2)
        deposit = Event(
            event_id=make_event_id(),
            user_id=user.user_id,
            timestamp=current_time,
            session_id=session_id,
            event_type="deposit",
            ip_address=ip,
            geo_location=geo,
            device_id=device,
            user_agent=ua,
            amount=deposit_amount,
            currency="USD",
        )
        events.append(deposit)
        labels.append(self._make_label(deposit, user, episode_id))
        user.state.current_balance += deposit_amount

        # Minimal trades (just enough to appear as real activity)
        num_trades = (
            int(self.rng.integers(1, 3)) if is_severe else int(self.rng.integers(3, 6))
        )
        persona = Persona(user.persona)
        lot_min = PERSONA_LOT_SIZE_RANGE[persona][0]

        for _ in range(num_trades):
            current_time += timedelta(minutes=float(self.rng.uniform(2, 15)))
            lot = round(lot_min + float(self.rng.uniform(0, 0.05)), 2)
            trade = Event(
                event_id=make_event_id(),
                user_id=user.user_id,
                timestamp=current_time,
                session_id=session_id,
                event_type="trade",
                ip_address=ip,
                geo_location=geo,
                device_id=device,
                user_agent=ua,
                instrument="EUR/USD",
                trade_action="buy",
                lot_size=lot,
                margin_used=round(lot * 1000, 2),
                pnl=round(float(self.rng.normal(0, 10)), 2),
            )
            events.append(trade)
            labels.append(self._make_label(trade, user, episode_id))

        # Logout
        current_time += timedelta(minutes=float(self.rng.uniform(1, 5)))
        logout = Event(
            event_id=make_event_id(),
            user_id=user.user_id,
            timestamp=current_time,
            session_id=session_id,
            event_type="logout",
            ip_address=ip,
            geo_location=geo,
            device_id=device,
            user_agent=ua,
        )
        events.append(logout)
        labels.append(self._make_label(logout, user, episode_id))

        # Session 2: Full withdrawal (same day for severe, next day for mild)
        if is_severe:
            gap_hours = float(self.rng.uniform(2, 8))
        else:
            gap_hours = float(self.rng.uniform(12, 36))

        current_time += timedelta(hours=gap_hours)
        session_id_2 = make_session_id(user.user_id, 1, day)

        # Login
        login2 = Event(
            event_id=make_event_id(),
            user_id=user.user_id,
            timestamp=current_time,
            session_id=session_id_2,
            event_type="login",
            ip_address=ip,
            geo_location=geo,
            device_id=device,
            user_agent=ua,
        )
        events.append(login2)
        labels.append(self._make_label(login2, user, episode_id))

        # Full withdrawal
        current_time += timedelta(minutes=float(self.rng.uniform(1, 3)))
        withdraw_amount = round(
            user.state.current_balance * float(self.rng.uniform(0.90, 0.99)), 2
        )
        withdrawal = Event(
            event_id=make_event_id(),
            user_id=user.user_id,
            timestamp=current_time,
            session_id=session_id_2,
            event_type="withdrawal",
            ip_address=ip,
            geo_location=geo,
            device_id=device,
            user_agent=ua,
            amount=withdraw_amount,
            currency="USD",
        )
        events.append(withdrawal)
        labels.append(self._make_label(withdrawal, user, episode_id))
        user.state.current_balance -= withdraw_amount

        # Logout
        current_time += timedelta(minutes=float(self.rng.uniform(1, 3)))
        logout2 = Event(
            event_id=make_event_id(),
            user_id=user.user_id,
            timestamp=current_time,
            session_id=session_id_2,
            event_type="logout",
            ip_address=ip,
            geo_location=geo,
            device_id=device,
            user_agent=ua,
        )
        events.append(logout2)
        labels.append(self._make_label(logout2, user, episode_id))

        return events, labels
