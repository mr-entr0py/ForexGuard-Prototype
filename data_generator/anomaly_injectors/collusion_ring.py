"""
ForexGuard: Collusion Ring Injector.

Simulates coordinated fraud: multiple accounts sharing IP/device,
executing mirror trades, and coordinating withdrawals.

This is the only multi-agent injector: operates on a list of ring members.

Mild ring: shared IPs, loose timing coordination
Severe ring: shared IPs + devices, tight mirror trades, synchronized withdrawals
"""

from datetime import datetime, timedelta

from .base import BaseInjector
from ..schemas import Event, LabelEntry, UserAgent, make_event_id, make_session_id
from ..ip_geo_pool import IPGeoAllocator


class CollusionRingInjector(BaseInjector):
    """Generates coordinated ring-based anomalous behavior."""

    def __init__(self, rng):
        super().__init__(rng)
        self.geo_allocator = IPGeoAllocator(rng)

    def generate_ring(
        self,
        ring_members: list[UserAgent],
        day: int,
        day_start: datetime,
    ) -> tuple[list[Event], list[LabelEntry]]:
        """
        Generate coordinated events for all ring members on a day.
        This is the main entry point (not generate()).
        """
        events = []
        labels = []

        if not ring_members:
            return events, labels

        # All ring members share one episode
        episode_id = ring_members[0].anomaly.next_episode_id()
        is_severe = ring_members[0].anomaly.severity == "severe"

        # Shared IP and device (ring indicator)
        shared_ip = ring_members[0].network.home_ip
        shared_geo = ring_members[0].network.home_geo

        if is_severe:
            # Severe: also share device
            shared_device = ring_members[0].device.primary_device_id
        else:
            shared_device = None  # each uses their own device

        # Base time for coordinated activity
        base_time = day_start + timedelta(hours=float(self.rng.uniform(9, 16)))

        # Phase 1: Coordinated logins from shared IP
        for i, member in enumerate(ring_members):
            session_id = make_session_id(member.user_id, 0, day)
            jitter = timedelta(minutes=float(self.rng.uniform(0, 30)))
            login_time = base_time + jitter

            device = shared_device or member.device.primary_device_id
            ua = member.device.primary_user_agent

            login = Event(
                event_id=make_event_id(),
                user_id=member.user_id,
                timestamp=login_time,
                session_id=session_id,
                event_type="login",
                ip_address=shared_ip,
                geo_location=shared_geo,
                device_id=device,
                user_agent=ua,
            )
            events.append(login)
            labels.append(self._make_label(login, member, episode_id))

        # Phase 2: Mirror trades
        trade_time = base_time + timedelta(minutes=float(self.rng.uniform(35, 60)))
        num_mirror_trades = (
            int(self.rng.integers(3, 8)) if is_severe else int(self.rng.integers(1, 4))
        )

        for t in range(num_mirror_trades):
            instrument = str(self.rng.choice(["EUR/USD", "GBP/USD", "USD/JPY"]))
            base_lot = round(float(self.rng.uniform(0.5, 5.0)), 2)

            for i, member in enumerate(ring_members):
                session_id = make_session_id(member.user_id, 0, day)
                # Tight timing: within 2 min for severe, 30 min for mild
                time_jitter = (
                    float(self.rng.uniform(0, 120))
                    if is_severe
                    else float(self.rng.uniform(0, 1800))
                )
                time_offset = timedelta(seconds=time_jitter)

                # Mirror: alternating buy/sell
                action = "buy" if i % 2 == 0 else "sell"
                lot_jitter = float(self.rng.uniform(-0.1, 0.1)) * base_lot
                lot = round(max(0.01, base_lot + lot_jitter), 2)

                device = shared_device or member.device.primary_device_id

                trade = Event(
                    event_id=make_event_id(),
                    user_id=member.user_id,
                    timestamp=trade_time + time_offset,
                    session_id=session_id,
                    event_type="trade",
                    ip_address=shared_ip,
                    geo_location=shared_geo,
                    device_id=device,
                    user_agent=member.device.primary_user_agent,
                    instrument=instrument,
                    trade_action=action,
                    lot_size=lot,
                    margin_used=round(lot * 1000, 2),
                    pnl=round(float(self.rng.normal(0, lot * 50)), 2),
                )
                events.append(trade)
                labels.append(self._make_label(trade, member, episode_id))

            trade_time += timedelta(minutes=float(self.rng.uniform(5, 30)))

        # Phase 3: Coordinated withdrawals (within 2-hour window)
        if self.rng.random() < 0.6:  # not every day has withdrawals
            withdraw_time = trade_time + timedelta(
                hours=float(self.rng.uniform(0.5, 2))
            )

            for member in ring_members:
                session_id = make_session_id(member.user_id, 0, day)
                w_jitter = timedelta(minutes=float(self.rng.uniform(0, 30)))
                amount = round(float(self.rng.uniform(1000, 5000)), 2)

                device = shared_device or member.device.primary_device_id

                withdrawal = Event(
                    event_id=make_event_id(),
                    user_id=member.user_id,
                    timestamp=withdraw_time + w_jitter,
                    session_id=session_id,
                    event_type="withdrawal",
                    ip_address=shared_ip,
                    geo_location=shared_geo,
                    device_id=device,
                    user_agent=member.device.primary_user_agent,
                    amount=amount,
                    currency="USD",
                )
                events.append(withdrawal)
                labels.append(self._make_label(withdrawal, member, episode_id))

        # Phase 4: Logouts
        logout_time = trade_time + timedelta(hours=float(self.rng.uniform(1, 3)))
        for member in ring_members:
            session_id = make_session_id(member.user_id, 0, day)
            jitter = timedelta(minutes=float(self.rng.uniform(0, 20)))
            device = shared_device or member.device.primary_device_id

            logout = Event(
                event_id=make_event_id(),
                user_id=member.user_id,
                timestamp=logout_time + jitter,
                session_id=session_id,
                event_type="logout",
                ip_address=shared_ip,
                geo_location=shared_geo,
                device_id=device,
                user_agent=member.device.primary_user_agent,
            )
            events.append(logout)
            labels.append(self._make_label(logout, member, episode_id))

        return events, labels

    def generate(
        self,
        user,
        day,
        day_start,
        normal_engine=None,
    ) -> tuple[list[Event], list[LabelEntry]]:
        """Single-user fallback (not primary interface for rings)."""
        # For a single ring member, generate normal-ish events with shared IP
        return [], []
