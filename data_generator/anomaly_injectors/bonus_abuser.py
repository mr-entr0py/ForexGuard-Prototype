"""
ForexGuard: Bonus Abuser Injector.

Simulates bonus abuse: deposit at exact bonus threshold, trade minimum
required lots, then withdraw deposit + bonus immediately.

Mild: slightly above minimum trading requirements
Severe: exactly at minimum, fastest possible cycle
"""

from datetime import datetime, timedelta

from .base import BaseInjector
from ..schemas import Event, LabelEntry, UserAgent, make_event_id, make_session_id
from ..config import BONUS_DEPOSIT_THRESHOLD, BONUS_MIN_LOTS


class BonusAbuserInjector(BaseInjector):
    """Generates bonus abuse cycle: deposit  min trades  withdraw."""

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

        session_id = make_session_id(user.user_id, 0, day)
        current_time = day_start + timedelta(hours=float(self.rng.uniform(9, 17)))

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

        # Deposit at exact bonus threshold
        current_time += timedelta(minutes=float(self.rng.uniform(1, 3)))
        deposit_amount = BONUS_DEPOSIT_THRESHOLD  # exactly at threshold
        if not is_severe:
            deposit_amount += round(
                float(self.rng.uniform(10, 50)), 2
            )  # slightly above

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
            amount=float(deposit_amount),
            currency="USD",
        )
        events.append(deposit)
        labels.append(self._make_label(deposit, user, episode_id))
        user.state.current_balance += deposit_amount

        # Minimum required trades to unlock bonus
        remaining_lots = BONUS_MIN_LOTS
        trade_count = 0
        if is_severe:
            # Severe: large lots to hit requirement fast
            lot_sizes = [round(BONUS_MIN_LOTS / 2, 2)] * 2
            if BONUS_MIN_LOTS % 2 != 0:
                lot_sizes.append(round(BONUS_MIN_LOTS - sum(lot_sizes), 2))
        else:
            # Mild: more natural-looking trades
            lot_sizes = []
            while remaining_lots > 0.01:
                lot = round(min(remaining_lots, float(self.rng.uniform(0.3, 1.5))), 2)
                lot_sizes.append(lot)
                remaining_lots -= lot

        for lot in lot_sizes:
            current_time += timedelta(minutes=float(self.rng.uniform(2, 10)))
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
                trade_action="buy" if trade_count % 2 == 0 else "sell",
                lot_size=lot,
                margin_used=round(lot * 1000, 2),
                pnl=round(float(self.rng.normal(0, 10)), 2),  # minimal risk
            )
            events.append(trade)
            labels.append(self._make_label(trade, user, episode_id))
            trade_count += 1

        # Withdrawal: deposit + bonus (assume 100% bonus)
        current_time += timedelta(minutes=float(self.rng.uniform(5, 30)))
        bonus = deposit_amount  # 100% deposit bonus
        total_withdrawal = round(deposit_amount + bonus * 0.9, 2)  # withdraw most of it

        withdrawal = Event(
            event_id=make_event_id(),
            user_id=user.user_id,
            timestamp=current_time,
            session_id=session_id,
            event_type="withdrawal",
            ip_address=ip,
            geo_location=geo,
            device_id=device,
            user_agent=ua,
            amount=total_withdrawal,
            currency="USD",
        )
        events.append(withdrawal)
        labels.append(self._make_label(withdrawal, user, episode_id))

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

        return events, labels
