"""
ForexGuard: IP Hopper Injector.

Simulates users logging in from multiple geographies rapidly,
switching IPs within and across sessions.

Mild: 3-5 different geos per day
Severe: 7-12 different geos per day, some simultaneous sessions from different IPs
"""

from datetime import datetime, timedelta
import numpy as np

from .base import BaseInjector
from ..schemas import Event, LabelEntry, UserAgent, make_event_id, make_session_id
from ..ip_geo_pool import IPGeoAllocator
from ..config import PERSONA_INTER_EVENT_DELAY, Persona


class IPHopperInjector(BaseInjector):
    """Generates events from rapidly switching IP addresses/geos."""

    def __init__(self, rng: np.random.Generator):
        super().__init__(rng)
        self.geo_allocator = IPGeoAllocator(rng)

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
        num_geos = (
            int(self.rng.integers(7, 13)) if is_severe else int(self.rng.integers(3, 6))
        )

        # Get diverse foreign geolocations
        foreign_geos = self.geo_allocator.get_multiple_foreign_geos(
            # Create a temporary GeoEntry-like for home
            type("G", (), {"country": user.profile.country})(),
            count=num_geos,
        )

        # Generate 1-2 sessions from different geos (fewer to control event share)
        num_sessions = int(self.rng.integers(1, 3))
        current_time = day_start + timedelta(hours=float(self.rng.uniform(6, 20)))

        for s in range(min(num_sessions, len(foreign_geos))):
            geo = foreign_geos[s]
            ip = self.geo_allocator.generate_ip(geo)
            session_id = make_session_id(user.user_id, s, day)

            # Login from this geo
            login = Event(
                event_id=make_event_id(),
                user_id=user.user_id,
                timestamp=current_time,
                session_id=session_id,
                event_type="login",
                ip_address=ip,
                geo_location=f"{geo.country}/{geo.city}",
                device_id=user.device.primary_device_id,
                user_agent=user.device.primary_user_agent,
            )
            events.append(login)
            labels.append(self._make_label(login, user, episode_id))

            # Some browsing/trading events from this IP
            persona = Persona(user.persona)
            delay_mean = PERSONA_INTER_EVENT_DELAY[persona][0]
            num_events = int(self.rng.integers(2, 6))

            for _ in range(num_events):
                current_time += timedelta(
                    seconds=float(self.rng.exponential(delay_mean))
                )

                # Sometimes switch IP mid-session (severe behavior)
                if is_severe and self.rng.random() < 0.3 and s + 1 < len(foreign_geos):
                    next_geo = foreign_geos[
                        int(self.rng.integers(0, len(foreign_geos)))
                    ]
                    ip = self.geo_allocator.generate_ip(next_geo)
                    geo = next_geo

                evt_type = str(
                    self.rng.choice(["browse", "trade", "browse", "trade", "deposit"])
                )
                evt = Event(
                    event_id=make_event_id(),
                    user_id=user.user_id,
                    timestamp=current_time,
                    session_id=session_id,
                    event_type=evt_type,
                    ip_address=ip,
                    geo_location=f"{geo.country}/{geo.city}",
                    device_id=user.device.primary_device_id,
                    user_agent=user.device.primary_user_agent,
                )

                if evt_type == "trade":
                    evt.instrument = str(
                        self.rng.choice(["EUR/USD", "GBP/USD", "USD/JPY"])
                    )
                    evt.trade_action = "buy" if self.rng.random() < 0.5 else "sell"
                    evt.lot_size = round(float(self.rng.uniform(0.01, 1.0)), 2)
                    evt.margin_used = round(evt.lot_size * 1000, 2)
                    evt.pnl = round(float(self.rng.normal(0, 50)), 2)
                elif evt_type == "deposit":
                    evt.amount = round(float(self.rng.uniform(100, 5000)), 2)
                    evt.currency = "USD"

                events.append(evt)
                labels.append(self._make_label(evt, user, episode_id))

            # Logout
            current_time += timedelta(seconds=float(self.rng.exponential(30)))
            logout = Event(
                event_id=make_event_id(),
                user_id=user.user_id,
                timestamp=current_time,
                session_id=session_id,
                event_type="logout",
                ip_address=ip,
                geo_location=f"{geo.country}/{geo.city}",
                device_id=user.device.primary_device_id,
                user_agent=user.device.primary_user_agent,
            )
            events.append(logout)
            labels.append(self._make_label(logout, user, episode_id))

            # Short gap before next session (suspiciously fast for different geo)
            gap = (
                float(self.rng.uniform(60, 600))
                if is_severe
                else float(self.rng.uniform(600, 3600))
            )
            current_time += timedelta(seconds=gap)

        return events, labels
