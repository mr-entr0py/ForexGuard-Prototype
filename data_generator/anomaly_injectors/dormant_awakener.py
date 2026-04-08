"""
ForexGuard: Dormant Awakener Injector.

Simulates accounts that are dormant for 20-25 days then suddenly
activate with large withdrawals or unusual activity.

Mild: dormant 20 days  moderate activity burst
Severe: dormant 25+ days  immediate large withdrawal (account drain)
"""

from datetime import datetime, timedelta

from .base import BaseInjector
from ..schemas import Event, LabelEntry, UserAgent, make_event_id, make_session_id


class DormantAwakenerInjector(BaseInjector):
    """Generates dormant-then-sudden-activity anomaly pattern."""

    def should_suppress(self, user: UserAgent, day: int) -> bool:
        """
        Check if this user should be completely dormant on this day.
        Dormant awakeners are silent until their activation window.
        """
        if not user.anomaly:
            return False
        return day < user.anomaly.activation_day_start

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
        current_time = day_start + timedelta(
            hours=float(self.rng.uniform(2, 6))
        )  # unusual hour

        # Login (first activity in weeks)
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

        if is_severe:
            # Severe: Immediate large withdrawal (account drain)
            current_time += timedelta(minutes=float(self.rng.uniform(1, 5)))
            amount = round(
                user.state.current_balance * float(self.rng.uniform(0.85, 0.99)), 2
            )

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
                amount=amount,
                currency="USD",
            )
            events.append(withdrawal)
            labels.append(self._make_label(withdrawal, user, episode_id))
            user.state.current_balance -= amount

            # Maybe a second withdrawal to clean out remaining
            if self.rng.random() < 0.5 and user.state.current_balance > 100:
                current_time += timedelta(minutes=float(self.rng.uniform(5, 15)))
                remaining = round(user.state.current_balance * 0.95, 2)
                w2 = Event(
                    event_id=make_event_id(),
                    user_id=user.user_id,
                    timestamp=current_time,
                    session_id=session_id,
                    event_type="withdrawal",
                    ip_address=ip,
                    geo_location=geo,
                    device_id=device,
                    user_agent=ua,
                    amount=remaining,
                    currency="USD",
                )
                events.append(w2)
                labels.append(self._make_label(w2, user, episode_id))
                user.state.current_balance -= remaining
        else:
            # Mild: Browse a bit, make a couple trades, moderate withdrawal
            for evt_type in ["browse", "trade", "trade", "withdrawal"]:
                current_time += timedelta(minutes=float(self.rng.uniform(3, 15)))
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
                if evt_type == "trade":
                    evt.instrument = str(self.rng.choice(["EUR/USD", "GBP/USD"]))
                    evt.trade_action = "buy" if self.rng.random() < 0.5 else "sell"
                    evt.lot_size = round(float(self.rng.uniform(0.5, 3.0)), 2)
                    evt.margin_used = round(evt.lot_size * 1000, 2)
                    evt.pnl = round(float(self.rng.normal(0, 100)), 2)
                elif evt_type == "withdrawal":
                    evt.amount = round(
                        user.state.current_balance * float(self.rng.uniform(0.3, 0.6)),
                        2,
                    )
                    evt.currency = "USD"
                    user.state.current_balance -= evt.amount

                events.append(evt)
                labels.append(self._make_label(evt, user, episode_id))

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
