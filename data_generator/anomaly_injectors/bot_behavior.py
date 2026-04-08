"""
ForexGuard: Bot Behavior Injector.

Simulates inhuman session patterns: rapid navigation with near-zero
idle time, impossible click speeds, very high event count per session.

Mild: 50-100 rapid events per session, ~1-2s inter-event
Severe: 200+ events per session, <0.5s inter-event, zero idle
"""

from datetime import datetime, timedelta

from .base import BaseInjector
from ..schemas import Event, LabelEntry, UserAgent, make_event_id, make_session_id


class BotBehaviorInjector(BaseInjector):
    """Generates inhuman, bot-like session patterns."""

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
        current_time = day_start + timedelta(hours=float(self.rng.uniform(2, 22)))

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

        # Bot-like rapid events (capped to prevent dominating anomaly event share)
        # The signal is the timing pattern + regularity, not raw volume
        num_events = (
            int(self.rng.integers(20, 40))
            if is_severe
            else int(self.rng.integers(10, 20))
        )
        inter_event_ms = (
            float(self.rng.uniform(100, 500))
            if is_severe
            else float(self.rng.uniform(1000, 2000))
        )

        # Bots cycle through predictable patterns
        bot_pattern = [
            "browse",
            "browse",
            "trade",
            "browse",
            "browse",
            "trade",
            "browse",
            "trade",
            "browse",
            "browse",
        ]

        for i in range(num_events):
            # Near-constant inter-event delay (inhuman regularity)
            delay_ms = inter_event_ms + float(self.rng.normal(0, inter_event_ms * 0.05))
            delay_ms = max(50, delay_ms)  # minimum 50ms
            current_time += timedelta(milliseconds=delay_ms)

            evt_type = bot_pattern[i % len(bot_pattern)]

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
                evt.trade_action = "buy" if i % 2 == 0 else "sell"
                evt.lot_size = 0.10  # consistent lot size (bot behavior)
                evt.margin_used = 100.0
                evt.pnl = round(float(self.rng.normal(0, 20)), 2)

            events.append(evt)
            labels.append(self._make_label(evt, user, episode_id))

        # Logout
        current_time += timedelta(milliseconds=inter_event_ms)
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
