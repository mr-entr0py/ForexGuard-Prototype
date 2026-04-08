"""
ForexGuard: Hard Negatives.

Benign perturbation operators applied to noisy-normal users.
These create anomaly-like patterns from innocent causes:
- Travel-driven timezone shift
- One-off large trade
- Temporary device change
- Vacation inactivity gap
- Curiosity trade in unusual instrument
"""

import numpy as np
from datetime import timedelta

from .schemas import Event, UserAgent
from .ip_geo_pool import IPGeoAllocator
from .config import ALL_INSTRUMENTS, PERSONA_PREFERRED_INSTRUMENTS, Persona, USER_AGENTS


class HardNegativeEngine:
    """Applies benign perturbations to noisy-normal users' events."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.geo_allocator = IPGeoAllocator(rng)

        self.operators = [
            self._shift_login_hour,
            self._inflate_single_trade,
            self._add_device_change,
            self._add_unusual_instrument,
            self._shift_geo_temporarily,
        ]

    def apply(
        self,
        events: list[Event],
        users: list[UserAgent],
    ) -> list[Event]:
        """
        Apply hard-negative perturbations to noisy-normal users' events.

        Modifies events in-place and returns the same list.
        """
        noisy_users = {u.user_id for u in users if u.is_noisy_normal}

        if not noisy_users:
            return events

        # Group events by user
        user_events = {}
        for i, evt in enumerate(events):
            if evt.user_id in noisy_users:
                if evt.user_id not in user_events:
                    user_events[evt.user_id] = []
                user_events[evt.user_id].append(i)

        # Apply 1-3 random perturbation operators per noisy user
        user_map = {u.user_id: u for u in users if u.is_noisy_normal}

        for user_id, event_indices in user_events.items():
            if not event_indices:
                continue

            user = user_map.get(user_id)
            if not user:
                continue

            num_perturbations = int(self.rng.integers(1, 4))
            selected_ops = self.rng.choice(
                len(self.operators),
                size=min(num_perturbations, len(self.operators)),
                replace=False,
            )

            for op_idx in selected_ops:
                operator = self.operators[op_idx]
                # Apply to 1-3 random events
                num_affected = min(int(self.rng.integers(1, 4)), len(event_indices))
                affected_indices = self.rng.choice(
                    event_indices, size=num_affected, replace=False
                )

                for idx in affected_indices:
                    operator(events[idx], user)

        return events

    def _shift_login_hour(self, event: Event, user: UserAgent):
        """Shift event timestamp by 6-12 hours (simulates travel/timezone change)."""
        shift_hours = float(self.rng.choice([-8, -6, 6, 8, 10, 12]))
        event.timestamp = event.timestamp + timedelta(hours=shift_hours)

    def _inflate_single_trade(self, event: Event, user: UserAgent):
        """Make one trade larger than normal (one-off bonus spending)."""
        if event.event_type == "trade" and event.lot_size:
            event.lot_size = round(event.lot_size * float(self.rng.uniform(3, 6)), 2)
            event.margin_used = round(event.lot_size * 1000, 2)

    def _add_device_change(self, event: Event, user: UserAgent):
        """Switch to an unfamiliar device (new phone/laptop)."""
        event.device_id = f"DEV_NEW_{user.user_id}_{self.rng.integers(10000, 99999)}"
        event.user_agent = str(self.rng.choice(USER_AGENTS))

    def _add_unusual_instrument(self, event: Event, user: UserAgent):
        """Trade an instrument outside the user's normal basket."""
        if event.event_type == "trade":
            persona = Persona(user.persona)
            preferred = set(PERSONA_PREFERRED_INSTRUMENTS[persona])
            unusual = [i for i in ALL_INSTRUMENTS if i not in preferred]
            if unusual:
                event.instrument = str(self.rng.choice(unusual))

    def _shift_geo_temporarily(self, event: Event, user: UserAgent):
        """Change IP/geo to simulate travel."""
        new_geo = self.geo_allocator.get_random_foreign_geo(
            type("G", (), {"country": user.profile.country})()
        )
        event.ip_address = self.geo_allocator.generate_ip(new_geo)
        event.geo_location = f"{new_geo.country}/{new_geo.city}"
