"""
ForexGuard: User Factory.

Population synthesis: creates ~700 UserAgent objects with persona
assignments, profile baselines, anomaly designations, and noisy-normal flags.
"""

import numpy as np
from datetime import timedelta

from .config import (
    NUM_USERS,
    START_DATE,
    PERSONA_MIX,
    ANOMALOUS_USER_FRACTION,
    HARD_NEGATIVE_USER_FRACTION,
    ANOMALY_ALLOCATION,
    Persona,
    PERSONA_DEPOSIT_RANGE,
    USER_AGENTS,
)
from .schemas import (
    UserProfile,
    AccountProfile,
    DeviceProfile,
    NetworkProfile,
    AnomalyConfig,
    UserAgent,
    SimulationState,
)
from .ip_geo_pool import IPGeoAllocator


class UserFactory:
    """Creates the full user population for the simulation."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.geo_allocator = IPGeoAllocator(rng)

    def create_population(self) -> list[UserAgent]:
        """
        Create all users: normal, anomalous, and noisy-normal.

        Returns list[UserAgent] with all profiles and configs assigned.
        """
        num_anomalous = int(NUM_USERS * ANOMALOUS_USER_FRACTION)
        num_noisy = int(NUM_USERS * HARD_NEGATIVE_USER_FRACTION)
        NUM_USERS - num_anomalous - num_noisy

        # Step 1: Assign personas to all users
        personas = self._assign_personas(NUM_USERS)

        # Step 2: Create base UserAgents
        users = []
        for i in range(NUM_USERS):
            user = self._create_user(f"U{i:04d}", personas[i])
            users.append(user)

        # Step 3: Designate anomalous users
        # Shuffle to randomize which users become anomalous
        indices = list(range(NUM_USERS))
        self.rng.shuffle(indices)

        anomalous_indices = indices[:num_anomalous]
        noisy_indices = indices[num_anomalous : num_anomalous + num_noisy]

        self._assign_anomalies(users, anomalous_indices)
        self._assign_noisy_normal(users, noisy_indices)

        return users

    def _assign_personas(self, count: int) -> list[str]:
        """Assign personas based on configured mix proportions."""
        persona_names = list(PERSONA_MIX.keys())
        persona_probs = list(PERSONA_MIX.values())

        # Normalize in case weights don't sum to 1
        total = sum(persona_probs)
        persona_probs = [p / total for p in persona_probs]

        indices = self.rng.choice(len(persona_names), size=count, p=persona_probs)
        return [persona_names[i].value for i in indices]

    def _create_user(self, user_id: str, persona: str) -> UserAgent:
        """Create a single UserAgent with all profiles."""

        # Registration date: randomly within 180 days before simulation start
        reg_offset = int(self.rng.integers(30, 365))
        reg_date = START_DATE - timedelta(days=reg_offset)

        # Geo assignment
        country = self.geo_allocator.assign_country()
        home_geo = self.geo_allocator.assign_home_geo(country)
        home_ip = self.geo_allocator.generate_ip(home_geo)

        # Nearby IPs (same prefix, different last octet) for normal variation
        nearby_ips = [self.geo_allocator.generate_ip(home_geo) for _ in range(2)]

        # Device assignment
        primary_device = f"DEV_{user_id}_{self.rng.integers(1000, 9999)}"
        primary_ua = str(self.rng.choice(USER_AGENTS))
        secondary_device = f"DEV_{user_id}_{self.rng.integers(1000, 9999)}"
        secondary_ua = str(self.rng.choice(USER_AGENTS))

        # Account parameters based on persona
        persona_enum = Persona(persona)
        deposit_range = PERSONA_DEPOSIT_RANGE[persona_enum]
        initial_balance = float(
            self.rng.uniform(deposit_range[0], deposit_range[1] * 0.5)
        )

        account_types = {
            Persona.RETAIL: "standard",
            Persona.INSTITUTIONAL: "vip",
            Persona.CASUAL: "standard",
            Persona.SCALPER: "premium",
            Persona.SWING: "premium",
        }
        leverage_map = {
            Persona.RETAIL: 100,
            Persona.INSTITUTIONAL: 50,
            Persona.CASUAL: 200,
            Persona.SCALPER: 200,
            Persona.SWING: 100,
        }

        return UserAgent(
            profile=UserProfile(
                user_id=user_id,
                registration_date=reg_date,
                country=country,
                persona=persona,
                timezone_offset_hours=home_geo.timezone_offset,
            ),
            account=AccountProfile(
                leverage=leverage_map[persona_enum],
                base_currency="USD",
                account_type=account_types[persona_enum],
                initial_balance=initial_balance,
                balance=initial_balance,
            ),
            device=DeviceProfile(
                primary_device_id=primary_device,
                primary_user_agent=primary_ua,
                device_switching_tendency=float(self.rng.uniform(0.02, 0.10)),
                fingerprint_stability=float(self.rng.uniform(0.90, 0.99)),
                secondary_device_ids=[secondary_device],
                secondary_user_agents=[secondary_ua],
            ),
            network=NetworkProfile(
                home_ip=home_ip,
                home_geo=f"{home_geo.country}/{home_geo.city}",
                home_asn=home_geo.asn,
                ip_pool=[home_ip] + nearby_ips,
                geo_pool=[f"{home_geo.country}/{home_geo.city}"] * 3,
                vpn_likelihood=float(self.rng.uniform(0.01, 0.08)),
            ),
            state=SimulationState(
                current_balance=initial_balance,
            ),
            anomaly=None,
            is_noisy_normal=False,
        )

    def _assign_anomalies(self, users: list[UserAgent], indices: list[int]):
        """Assign anomaly archetypes to designated users."""
        # Build assignment queue from allocation config
        assignments = []
        for archetype, (
            count,
            day_start,
            day_end,
            mild_frac,
        ) in ANOMALY_ALLOCATION.items():
            num_mild = int(count * mild_frac)
            count - num_mild
            for j in range(count):
                is_mild = j < num_mild
                severity = "mild" if is_mild else "severe"
                severity_score = (
                    float(self.rng.uniform(0.2, 0.5))
                    if is_mild
                    else float(self.rng.uniform(0.7, 1.0))
                )

                # Add jitter to activation windows
                jitter_start = int(self.rng.integers(-2, 3))
                jitter_end = int(self.rng.integers(-2, 3))
                act_start = max(1, day_start + jitter_start)
                act_end = min(29, day_end + jitter_end)

                assignments.append(
                    AnomalyConfig(
                        archetype=archetype.value,
                        activation_day_start=act_start,
                        activation_day_end=act_end,
                        severity=severity,
                        severity_score=severity_score,
                    )
                )

        # Shuffle and assign
        self.rng.shuffle(assignments)

        # Handle collusion rings: group ring members together
        ring_assignments = [a for a in assignments if a.archetype == "collusion_ring"]
        other_assignments = [a for a in assignments if a.archetype != "collusion_ring"]

        # Assign collusion ring members with shared ring_id
        ring_idx = 0
        ring_counter = 0
        members_per_ring = 3
        for a in ring_assignments:
            a.ring_id = f"ring_{ring_counter:02d}"
            ring_idx += 1
            if ring_idx % members_per_ring == 0:
                ring_counter += 1

        # Recombine and assign to user indices
        all_assignments = other_assignments + ring_assignments
        self.rng.shuffle(all_assignments)

        for i, idx in enumerate(indices):
            if i < len(all_assignments):
                users[idx].anomaly = all_assignments[i]
                # Dormant awakener: override to be dormant persona behavior
                if all_assignments[i].archetype == "dormant_awakener":
                    users[idx].state.days_since_last_activity = 0

    def _assign_noisy_normal(self, users: list[UserAgent], indices: list[int]):
        """Flag designated users as noisy-normal."""
        for idx in indices:
            users[idx].is_noisy_normal = True
