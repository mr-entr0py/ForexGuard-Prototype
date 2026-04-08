"""
ForexGuard: Base Anomaly Injector.

Abstract base class for all anomaly injectors. Provides:
- Activation window checking
- Episode ID generation
- Common event creation utilities
- Interface contract for subclasses
"""

from abc import ABC, abstractmethod
from datetime import datetime
import numpy as np

from ..schemas import Event, LabelEntry, UserAgent


class BaseInjector(ABC):
    """
    Abstract injector. Subclasses override `generate()` to produce
    anomalous events for a user on an active day.
    """

    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    def is_active(self, user: UserAgent, day: int) -> bool:
        """Check if this injector should fire for this user on this day."""
        if not user.anomaly:
            return False
        return user.anomaly.is_active(day)

    @abstractmethod
    def generate(
        self,
        user: UserAgent,
        day: int,
        day_start: datetime,
        normal_engine=None,
    ) -> tuple[list[Event], list[LabelEntry]]:
        """
        Generate anomalous events for this user on this day.

        Args:
            user: The UserAgent with anomaly config
            day: Simulation day index
            day_start: Start datetime of the day
            normal_engine: MarkovEngine instance for generating baseline events
                          that get modified (optional, for overlay-style injectors)

        Returns:
            (events, labels) tuple
        """
        ...

    def _make_label(self, event: Event, user: UserAgent, episode_id: str) -> LabelEntry:
        """Create an anomaly label for an event."""
        return LabelEntry(
            event_id=event.event_id,
            user_id=user.user_id,
            is_anomaly=True,
            anomaly_type=user.anomaly.archetype,
            episode_id=episode_id,
            severity=user.anomaly.severity,
            severity_score=user.anomaly.severity_score,
        )

    def _make_normal_label(self, event: Event, user: UserAgent) -> LabelEntry:
        """Create a normal (non-anomalous) label for an event."""
        return LabelEntry(
            event_id=event.event_id,
            user_id=user.user_id,
            is_anomaly=False,
        )

    def _select_normal_ip_geo(self, user: UserAgent) -> tuple[str, str]:
        """Select normal IP/geo from user's home pool."""
        if user.network.ip_pool:
            idx = int(self.rng.integers(0, len(user.network.ip_pool)))
            return user.network.ip_pool[idx], user.network.geo_pool[idx]
        return user.network.home_ip, user.network.home_geo

    def _select_normal_device(self, user: UserAgent) -> tuple[str, str]:
        """Select normal device for a user."""
        return user.device.primary_device_id, user.device.primary_user_agent
