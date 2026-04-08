"""
ForexGuard: Brute Forcer Injector.

Simulates credential stuffing / brute force: multiple failed login
attempts followed by success, then immediate account changes and withdrawal.

Mild: 3-5 failed attempts  success  profile change
Severe: 8-15 failed attempts  success  KYC change  immediate large withdrawal
"""

from datetime import datetime, timedelta

from .base import BaseInjector
from ..schemas import Event, LabelEntry, UserAgent, make_event_id, make_session_id
from ..ip_geo_pool import IPGeoAllocator


class BruteForceInjector(BaseInjector):
    """Generates brute force login  account takeover pattern."""

    def __init__(self, rng):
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

        # Attacker uses different IP than the user's home
        attacker_geo = self.geo_allocator.get_random_foreign_geo(
            type("G", (), {"country": user.profile.country})()
        )
        attacker_ip = self.geo_allocator.generate_ip(attacker_geo)
        device, ua = self._select_normal_device(user)

        session_id = make_session_id(user.user_id, 0, day)
        current_time = day_start + timedelta(
            hours=float(self.rng.uniform(1, 5))
        )  # unusual hour

        # Phase 1: Failed login attempts (rapid fire)
        num_failures = (
            int(self.rng.integers(8, 16)) if is_severe else int(self.rng.integers(3, 6))
        )

        for _ in range(num_failures):
            delay = float(self.rng.uniform(2, 15))  # very fast retries
            current_time += timedelta(seconds=delay)

            fail_event = Event(
                event_id=make_event_id(),
                user_id=user.user_id,
                timestamp=current_time,
                session_id=session_id,
                event_type="failed_login",
                ip_address=attacker_ip,
                geo_location=f"{attacker_geo.country}/{attacker_geo.city}",
                device_id=device,
                user_agent=ua,
            )
            events.append(fail_event)
            labels.append(self._make_label(fail_event, user, episode_id))

        # Phase 2: Successful login
        current_time += timedelta(seconds=float(self.rng.uniform(5, 30)))
        login = Event(
            event_id=make_event_id(),
            user_id=user.user_id,
            timestamp=current_time,
            session_id=session_id,
            event_type="login",
            ip_address=attacker_ip,
            geo_location=f"{attacker_geo.country}/{attacker_geo.city}",
            device_id=device,
            user_agent=ua,
        )
        events.append(login)
        labels.append(self._make_label(login, user, episode_id))

        # Phase 3: Immediate account changes
        if is_severe:
            # KYC change (changing withdrawal destination)
            current_time += timedelta(seconds=float(self.rng.uniform(30, 120)))
            kyc_event = Event(
                event_id=make_event_id(),
                user_id=user.user_id,
                timestamp=current_time,
                session_id=session_id,
                event_type="kyc_change",
                ip_address=attacker_ip,
                geo_location=f"{attacker_geo.country}/{attacker_geo.city}",
                device_id=device,
                user_agent=ua,
                kyc_field="email",
                old_value=f"user_{user.user_id}@original.com",
                new_value=f"hacked_{self.rng.integers(1000, 9999)}@temp.com",
            )
            events.append(kyc_event)
            labels.append(self._make_label(kyc_event, user, episode_id))

        # Profile update (password change attempt)
        current_time += timedelta(seconds=float(self.rng.uniform(20, 60)))
        profile_event = Event(
            event_id=make_event_id(),
            user_id=user.user_id,
            timestamp=current_time,
            session_id=session_id,
            event_type="profile_update",
            ip_address=attacker_ip,
            geo_location=f"{attacker_geo.country}/{attacker_geo.city}",
            device_id=device,
            user_agent=ua,
            kyc_field="password",
            old_value="***",
            new_value="***_changed",
        )
        events.append(profile_event)
        labels.append(self._make_label(profile_event, user, episode_id))

        # Phase 4: Large withdrawal (severe only)
        if is_severe:
            current_time += timedelta(seconds=float(self.rng.uniform(60, 300)))
            amount = round(
                user.state.current_balance * float(self.rng.uniform(0.80, 0.95)), 2
            )
            withdrawal = Event(
                event_id=make_event_id(),
                user_id=user.user_id,
                timestamp=current_time,
                session_id=session_id,
                event_type="withdrawal",
                ip_address=attacker_ip,
                geo_location=f"{attacker_geo.country}/{attacker_geo.city}",
                device_id=device,
                user_agent=ua,
                amount=amount,
                currency="USD",
            )
            events.append(withdrawal)
            labels.append(self._make_label(withdrawal, user, episode_id))

        # Logout
        current_time += timedelta(seconds=float(self.rng.uniform(10, 60)))
        logout = Event(
            event_id=make_event_id(),
            user_id=user.user_id,
            timestamp=current_time,
            session_id=session_id,
            event_type="logout",
            ip_address=attacker_ip,
            geo_location=f"{attacker_geo.country}/{attacker_geo.city}",
            device_id=device,
            user_agent=ua,
        )
        events.append(logout)
        labels.append(self._make_label(logout, user, episode_id))

        return events, labels
