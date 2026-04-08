"""
ForexGuard: Simulation Clock.

Manages the 30-day simulation window, providing day iteration
and timestamp generation utilities.
"""

from datetime import datetime, timedelta

from ..config import START_DATE, SIM_DAYS


class SimulationClock:
    """Manages the simulation time window."""

    def __init__(self, start_date: datetime = START_DATE, num_days: int = SIM_DAYS):
        self.start_date = start_date
        self.num_days = num_days
        self.end_date = start_date + timedelta(days=num_days)

    def days(self) -> range:
        """Iterate over simulation day indices (0 to SIM_DAYS-1)."""
        return range(self.num_days)

    def day_start(self, day: int) -> datetime:
        """Get the start timestamp of a given day."""
        return self.start_date + timedelta(days=day)

    def day_end(self, day: int) -> datetime:
        """Get the end timestamp of a given day."""
        return self.start_date + timedelta(days=day + 1)

    def make_timestamp(
        self, day: int, hour: float, minute: float = 0, second: float = 0
    ) -> datetime:
        """Create a specific timestamp within a day."""
        base = self.day_start(day)
        return base + timedelta(hours=hour, minutes=minute, seconds=second)

    def is_weekday(self, day: int) -> bool:
        """Check if a simulation day falls on a weekday (forex markets open)."""
        dt = self.day_start(day)
        return dt.weekday() < 5  # Mon=0 ... Fri=4

    def is_weekend(self, day: int) -> bool:
        """Check if a simulation day falls on a weekend."""
        return not self.is_weekday(day)
