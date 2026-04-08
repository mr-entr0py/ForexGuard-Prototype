"""
ForexGuard: Synthetic News Calendar.

Generates ~15-20 major economic events across the 30-day simulation window.
Used by:
  1. Latency Arb injector (trades clustered suspiciously before events)
  2. Feature engineering layer (proximity-to-news as a feature)
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
import numpy as np

from .config import START_DATE, SIM_DAYS


@dataclass
class NewsEvent:
    """A single economic news event."""

    timestamp: datetime
    event_name: str
    impact: str  # "high", "medium", "low"
    currency: str  # primary currency affected
    description: str


# Template of recurring economic events (day offset is randomized during generation)
NEWS_TEMPLATES = [
    # High-impact US events
    ("US Non-Farm Payrolls", "high", "USD", "Monthly jobs report"),
    ("FOMC Interest Rate Decision", "high", "USD", "Federal Reserve rate decision"),
    ("US CPI (Inflation)", "high", "USD", "Consumer price index release"),
    ("US GDP (Advance)", "high", "USD", "Quarterly GDP first estimate"),
    ("US Retail Sales", "medium", "USD", "Monthly retail sales data"),
    ("US ISM Manufacturing PMI", "medium", "USD", "Manufacturing PMI survey"),
    # High-impact European events
    (
        "ECB Interest Rate Decision",
        "high",
        "EUR",
        "European Central Bank rate decision",
    ),
    ("Eurozone CPI Flash", "high", "EUR", "Eurozone inflation flash estimate"),
    ("German Ifo Business Climate", "medium", "EUR", "German business sentiment"),
    # High-impact UK events
    ("BoE Interest Rate Decision", "high", "GBP", "Bank of England rate decision"),
    ("UK CPI", "high", "GBP", "UK consumer price index"),
    # High-impact Japan events
    ("BoJ Interest Rate Decision", "high", "JPY", "Bank of Japan rate decision"),
    ("Japan CPI", "medium", "JPY", "Japan consumer price index"),
    # Other
    ("AU RBA Interest Rate Decision", "high", "AUD", "Reserve Bank of Australia rate"),
    ("China PMI", "medium", "CNY", "Chinese manufacturing PMI"),
    ("OPEC Meeting", "medium", "USD", "OPEC production decision"),
    ("US Initial Jobless Claims", "low", "USD", "Weekly jobless claims"),
    ("Eurozone PMI", "low", "EUR", "Eurozone manufacturing PMI composite"),
]

# Typical release times (hours UTC) for different regions
RELEASE_TIMES_UTC = {
    "USD": [13, 14, 15, 18, 19],  # US data released 8:30-14:00 ET  13:30-19:00 UTC
    "EUR": [9, 10, 11, 12],  # European data released 09:00-12:00 UTC
    "GBP": [7, 9, 12],  # UK data released 07:00-12:00 UTC
    "JPY": [0, 1, 5, 6],  # Japan data released late night / early morning UTC
    "AUD": [3, 4],  # Australia data released 03:00-04:00 UTC
    "CNY": [1, 2],  # China data released 01:00-02:00 UTC
}


def generate_news_calendar(rng: np.random.Generator) -> list[NewsEvent]:
    """
    Generate a synthetic news calendar across the simulation window.

    Returns a sorted list of NewsEvent objects distributed across SIM_DAYS.
    """
    events = []

    # Distribute events roughly evenly across the 30-day window
    # ~15-20 events total, so roughly one every 1.5-2 days
    available_days = list(range(1, SIM_DAYS - 1))  # skip day 0 and last day
    rng.shuffle(available_days)

    num_events = min(len(NEWS_TEMPLATES), len(available_days))
    selected_days = sorted(available_days[:num_events])

    for i, day in enumerate(selected_days):
        template_idx = i % len(NEWS_TEMPLATES)
        name, impact, currency, description = NEWS_TEMPLATES[template_idx]

        # Pick a realistic release time for this currency
        possible_hours = RELEASE_TIMES_UTC.get(currency, [12])
        hour = int(rng.choice(possible_hours))
        minute = int(rng.choice([0, 30]))  # typically on the hour or half-hour
        second = 0

        ts = START_DATE + timedelta(
            days=int(day), hours=hour, minutes=minute, seconds=second
        )

        events.append(
            NewsEvent(
                timestamp=ts,
                event_name=name,
                impact=impact,
                currency=currency,
                description=description,
            )
        )

    events.sort(key=lambda e: e.timestamp)
    return events


def get_high_impact_events(calendar: list[NewsEvent]) -> list[NewsEvent]:
    """Filter calendar to only high-impact events."""
    return [e for e in calendar if e.impact == "high"]


def find_nearest_news_event(
    timestamp: datetime,
    calendar: list[NewsEvent],
    max_delta_hours: float = 2.0,
) -> tuple[NewsEvent | None, float]:
    """
    Find the nearest news event to a given timestamp.

    Returns (event, seconds_delta) or (None, inf) if no event within max_delta.
    """
    best_event = None
    best_delta = float("inf")

    max_delta_s = max_delta_hours * 3600

    for event in calendar:
        delta = abs((timestamp - event.timestamp).total_seconds())
        if delta < best_delta and delta <= max_delta_s:
            best_delta = delta
            best_event = event

    return best_event, best_delta
