"""
ForexGuard: Session Engine.

Session-level simulation: determines how many sessions a user has per day
and when each session starts, based on persona active hours and regime.
"""

import numpy as np
from datetime import datetime, timedelta

from ..config import (
    Persona,
    Regime,
    PERSONA_SESSION_RANGE,
    PERSONA_ACTIVE_HOURS,
    REGIME_MULTIPLIERS,
)
from ..schemas import UserAgent, make_session_id


class SessionEngine:
    """Generates session schedules for users on a given day."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    def generate_sessions(
        self,
        user: UserAgent,
        regime: Regime,
        day: int,
        day_start: datetime,
    ) -> list[dict]:
        """
        Generate session schedule for a user on a given day.

        Returns list of dicts:
        [
            {"session_id": str, "start_time": datetime, "day": int},
            ...
        ]
        """
        if regime == Regime.DORMANT:
            return []

        persona = Persona(user.persona)
        min_sessions, max_sessions = PERSONA_SESSION_RANGE[persona]
        active_start, active_end = PERSONA_ACTIVE_HOURS[persona]

        # Apply user's timezone offset to active hours
        tz_offset = user.profile.timezone_offset_hours
        utc_active_start = (active_start - tz_offset) % 24
        utc_active_end = (active_end - tz_offset) % 24

        # Regime scaling: light regime = fewer sessions
        multiplier = REGIME_MULTIPLIERS[regime]
        expected_sessions = (min_sessions + max_sessions) / 2 * multiplier

        # Sample session count (Poisson-like, clamped)
        num_sessions = int(self.rng.poisson(max(expected_sessions, 0.5)))
        num_sessions = max(min_sessions, min(num_sessions, max_sessions + 1))

        if num_sessions == 0:
            return []

        # Generate session start times within active hours
        sessions = []
        for s in range(num_sessions):
            start_hour = self._sample_start_hour(utc_active_start, utc_active_end)
            start_minute = float(self.rng.integers(0, 60))
            start_second = float(self.rng.integers(0, 60))

            session_start = day_start + timedelta(
                hours=start_hour,
                minutes=start_minute,
                seconds=start_second,
            )

            sessions.append(
                {
                    "session_id": make_session_id(user.user_id, s, day),
                    "start_time": session_start,
                    "day": day,
                }
            )

        # Sort by start time
        sessions.sort(key=lambda s: s["start_time"])

        # Ensure no overlapping sessions (minimum 30 min gap)
        filtered = [sessions[0]]
        for s in sessions[1:]:
            if (s["start_time"] - filtered[-1]["start_time"]).total_seconds() > 1800:
                filtered.append(s)

        return filtered

    def _sample_start_hour(self, active_start: float, active_end: float) -> float:
        """
        Sample a session start hour from a distribution focused on active hours.

        Uses a truncated normal centered on the middle of the active window.
        80% of sessions start within active hours, 20% outside (with lower probability).
        """
        if active_start < active_end:
            center = (active_start + active_end) / 2
            spread = (active_end - active_start) / 4
        else:
            # Wraps around midnight (e.g., 17-23  22-5 UTC)
            center = (active_start + active_end + 24) / 2 % 24
            spread = 3.0

        hour = float(self.rng.normal(center, spread))
        hour = hour % 24  # wrap around
        return max(0, min(23.99, hour))
