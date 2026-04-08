"""
ForexGuard: Structurer Injector.

Simulates money structuring: many small deposits just under the reporting
threshold ($1000) to avoid detection. Classic smurfing indicator.

Mild: 3-5 structured deposits spread over activation days
Severe: 8-15 structured deposits, sometimes multiple per day
"""

from datetime import datetime, timedelta

from .base import BaseInjector
from ..schemas import Event, LabelEntry, UserAgent, make_event_id, make_session_id
from ..config import REPORTING_THRESHOLD


class StructurerInjector(BaseInjector):
    """Generates structured deposits just under reporting threshold."""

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

        # Number of structured deposits today
        if is_severe:
            num_deposits = int(self.rng.integers(2, 4))
        else:
            # Mild: sometimes no deposits on a given day (spread out)
            if self.rng.random() < 0.4:
                # Generate normal-ish session instead
                return self._generate_normal_session_with_structured_deposit(
                    user, day, day_start, episode_id, ip, geo, device, ua
                )
            num_deposits = 1

        session_id = make_session_id(user.user_id, 0, day)
        current_time = day_start + timedelta(hours=float(self.rng.uniform(8, 20)))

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

        # Some browsing before deposits (to look normal)
        current_time += timedelta(minutes=float(self.rng.uniform(1, 5)))
        browse = Event(
            event_id=make_event_id(),
            user_id=user.user_id,
            timestamp=current_time,
            session_id=session_id,
            event_type="browse",
            ip_address=ip,
            geo_location=geo,
            device_id=device,
            user_agent=ua,
        )
        events.append(browse)
        labels.append(self._make_label(browse, user, episode_id))

        # Structured deposits
        for _ in range(num_deposits):
            current_time += timedelta(minutes=float(self.rng.uniform(3, 15)))

            # Amount just under threshold: $900-$999
            amount = round(
                float(
                    self.rng.uniform(
                        REPORTING_THRESHOLD * 0.90, REPORTING_THRESHOLD * 0.999
                    )
                ),
                2,
            )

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
                amount=amount,
                currency="USD",
            )
            events.append(deposit)
            labels.append(self._make_label(deposit, user, episode_id))
            user.state.current_balance += amount
            user.state.total_deposits += amount

        # Maybe one small trade to look legitimate
        if self.rng.random() < 0.5:
            current_time += timedelta(minutes=float(self.rng.uniform(5, 20)))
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
                lot_size=0.01,
                margin_used=10.0,
                pnl=round(float(self.rng.normal(0, 5)), 2),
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

        return events, labels

    def _generate_normal_session_with_structured_deposit(
        self,
        user,
        day,
        day_start,
        episode_id,
        ip,
        geo,
        device,
        ua,
    ):
        """Generate a mostly-normal session with one structured deposit hidden in it."""
        events = []
        labels = []
        session_id = make_session_id(user.user_id, 0, day)
        current_time = day_start + timedelta(hours=float(self.rng.uniform(9, 18)))

        # Login  browse  deposit (structured)  trade  logout
        for evt_type in ["login", "browse", "deposit", "trade", "logout"]:
            current_time += timedelta(minutes=float(self.rng.uniform(2, 10)))
            evt = Event(
                event_id=make_event_id(),
                user_id=user.user_id,
                timestamp=current_time,
                session_id=session_id,
                event_type=evt_type,
                ip_address=ip,
                geo_location=geo,
                device_id=device,
                user_agent=ua,
            )

            if evt_type == "deposit":
                evt.amount = round(
                    float(
                        self.rng.uniform(
                            REPORTING_THRESHOLD * 0.90, REPORTING_THRESHOLD * 0.999
                        )
                    ),
                    2,
                )
                evt.currency = "USD"
                user.state.current_balance += evt.amount
            elif evt_type == "trade":
                evt.instrument = "EUR/USD"
                evt.trade_action = "buy"
                evt.lot_size = 0.01
                evt.margin_used = 10.0
                evt.pnl = 0.0

            events.append(evt)
            labels.append(self._make_label(evt, user, episode_id))

        return events, labels
