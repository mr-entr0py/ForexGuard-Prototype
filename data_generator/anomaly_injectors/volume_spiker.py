"""
ForexGuard: Volume Spiker Injector.

Simulates sudden 10-15 spike in trade volume over normal baseline.
Uses normal session structure but amplifies lot sizes and trade frequency.

Mild: 5-8 volume spike
Severe: 12-20 volume spike
"""

from datetime import datetime, timedelta

from .base import BaseInjector
from ..schemas import Event, LabelEntry, UserAgent, make_event_id, make_session_id
from ..config import (
    Persona,
    PERSONA_LOT_SIZE_RANGE,
    PERSONA_PREFERRED_INSTRUMENTS,
)


class VolumeSpikerInjector(BaseInjector):
    """Generates anomalously high-volume trading sessions."""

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
        persona = Persona(user.persona)

        # Volume multiplier
        multiplier = (
            float(self.rng.uniform(12, 20))
            if is_severe
            else float(self.rng.uniform(5, 8))
        )
        lot_min, lot_max = PERSONA_LOT_SIZE_RANGE[persona]

        # Fewer but more intense sessions
        num_sessions = int(self.rng.integers(1, 3))
        current_time = day_start + timedelta(hours=float(self.rng.uniform(6, 10)))

        for s in range(num_sessions):
            session_id = make_session_id(user.user_id, s, day)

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

            # High-volume trades (fewer, but much larger than normal)
            num_trades = (
                int(self.rng.integers(4, 8))
                if is_severe
                else int(self.rng.integers(3, 6))
            )

            for _ in range(num_trades):
                current_time += timedelta(seconds=float(self.rng.exponential(45)))

                # Amplified lot size
                lot = round(float(self.rng.uniform(lot_min, lot_max)) * multiplier, 2)

                # May concentrate on single instrument (another red flag)
                if is_severe and self.rng.random() < 0.7:
                    instrument = str(
                        self.rng.choice(PERSONA_PREFERRED_INSTRUMENTS[persona][:2])
                    )
                else:
                    instrument = str(
                        self.rng.choice(PERSONA_PREFERRED_INSTRUMENTS[persona])
                    )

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
                    instrument=instrument,
                    trade_action="buy" if self.rng.random() < 0.5 else "sell",
                    lot_size=lot,
                    margin_used=round(lot * 1000, 2),
                    pnl=round(float(self.rng.normal(0, lot * 100)), 2),
                )
                events.append(trade)
                labels.append(self._make_label(trade, user, episode_id))

            # Logout
            current_time += timedelta(seconds=float(self.rng.exponential(60)))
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

            # Gap between sessions
            current_time += timedelta(minutes=float(self.rng.uniform(30, 120)))

        return events, labels
