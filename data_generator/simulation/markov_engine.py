"""
ForexGuard: Markov Engine.

Within-session event generation: uses persona-specific Markov transition
matrices to generate sequences of events, with exponential inter-event timing.
"""

import numpy as np
from datetime import datetime, timedelta

from ..config import (
    Persona,
    PERSONA_EVENTS_PER_SESSION,
    PERSONA_INTER_EVENT_DELAY,
    PERSONA_LOT_SIZE_RANGE,
    PERSONA_DEPOSIT_RANGE,
    PERSONA_WITHDRAWAL_FRACTION,
    PERSONA_PREFERRED_INSTRUMENTS,
    ALL_INSTRUMENTS,
    MARGIN_PER_LOT,
    KYC_FIELDS,
    INITIAL_STATE_PROBS,
    BASE_TRANSITIONS,
    PERSONA_TRANSITION_SCALING,
)
from ..schemas import Event, LabelEntry, UserAgent, make_event_id


class MarkovEngine:
    """Generates event sequences within a session using Markov transitions."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    def generate_session_events(
        self,
        user: UserAgent,
        session: dict,
        is_anomaly: bool = False,
        anomaly_type: str = None,
        episode_id: str = None,
        severity: str = None,
        severity_score: float = None,
    ) -> tuple[list[Event], list[LabelEntry]]:
        """
        Generate all events for a single session.

        Returns (events, labels) tuple.
        """
        persona = Persona(user.persona)
        events = []
        labels = []

        # Determine number of events in this session
        mean_events = PERSONA_EVENTS_PER_SESSION[persona]
        num_events = max(1, int(self.rng.poisson(mean_events)))

        # Inter-event timing
        delay_mean, delay_std = PERSONA_INTER_EVENT_DELAY[persona]

        current_time = session["start_time"]
        session_id = session["session_id"]

        # Always start with login
        login_event = self._make_event(
            user,
            current_time,
            session_id,
            "login",
        )
        events.append(login_event)
        labels.append(
            self._make_label(
                login_event.event_id,
                user.user_id,
                is_anomaly,
                anomaly_type,
                episode_id,
                severity,
                severity_score,
            )
        )

        # Generate subsequent events via Markov chain
        current_state = self._sample_initial_state(persona)
        for _ in range(num_events):
            # Advance time
            delay = max(5, float(self.rng.normal(delay_mean, delay_std)))
            current_time = current_time + timedelta(seconds=delay)

            # Generate event based on current state
            event = self._make_event(user, current_time, session_id, current_state)
            events.append(event)
            labels.append(
                self._make_label(
                    event.event_id,
                    user.user_id,
                    is_anomaly,
                    anomaly_type,
                    episode_id,
                    severity,
                    severity_score,
                )
            )

            # Update user state
            self._update_user_state(user, event)

            # Transition to next state
            next_state = self._transition(current_state, persona)
            if next_state == "logout":
                break
            current_state = next_state

        # Always end with logout
        delay = max(5, float(self.rng.normal(delay_mean / 2, delay_std / 2)))
        current_time = current_time + timedelta(seconds=delay)
        logout_event = self._make_event(user, current_time, session_id, "logout")
        events.append(logout_event)
        labels.append(
            self._make_label(
                logout_event.event_id,
                user.user_id,
                is_anomaly,
                anomaly_type,
                episode_id,
                severity,
                severity_score,
            )
        )

        return events, labels

    def _sample_initial_state(self, persona: Persona) -> str:
        """Sample the first event type after login."""
        probs = INITIAL_STATE_PROBS[persona]
        states = list(probs.keys())
        weights = np.array([probs[s] for s in states])
        weights = weights / weights.sum()
        return str(self.rng.choice(states, p=weights))

    def _transition(self, current_state: str, persona: Persona) -> str:
        """Sample next state from Markov transition matrix."""
        if current_state not in BASE_TRANSITIONS:
            return "logout"

        base_probs = BASE_TRANSITIONS[current_state]
        scaling = PERSONA_TRANSITION_SCALING.get(persona, {})

        # Apply persona scaling
        states = list(base_probs.keys())
        weights = []
        for s in states:
            w = base_probs[s]
            if s in scaling:
                w *= scaling[s]
            weights.append(w)

        # Add implicit logout probability
        states.append("logout")
        logout_prob = max(0.05, 1.0 - sum(weights))
        weights.append(logout_prob)

        weights = np.array(weights)
        weights = weights / weights.sum()

        return str(self.rng.choice(states, p=weights))

    def _make_event(
        self,
        user: UserAgent,
        timestamp: datetime,
        session_id: str,
        event_type: str,
    ) -> Event:
        """Create a fully populated Event based on event_type."""
        # Select IP and device (normal behavior: mostly home)
        ip, geo = self._select_ip_geo(user)
        device_id, ua = self._select_device(user)

        event = Event(
            event_id=make_event_id(),
            user_id=user.user_id,
            timestamp=timestamp,
            session_id=session_id,
            event_type=event_type,
            ip_address=ip,
            geo_location=geo,
            device_id=device_id,
            user_agent=ua,
        )

        # Populate domain-specific fields
        if event_type == "trade":
            self._populate_trade(event, user)
        elif event_type == "deposit":
            self._populate_deposit(event, user)
        elif event_type == "withdrawal":
            self._populate_withdrawal(event, user)
        elif event_type == "kyc_change":
            self._populate_kyc(event, user)
        elif event_type == "profile_update":
            self._populate_profile_update(event, user)
        elif event_type == "support_ticket":
            self._populate_support_ticket(event, user)

        return event

    def _populate_trade(self, event: Event, user: UserAgent):
        """Fill trading fields on an event."""
        persona = Persona(user.persona)
        lot_min, lot_max = PERSONA_LOT_SIZE_RANGE[persona]

        preferred = PERSONA_PREFERRED_INSTRUMENTS[persona]
        # 80% chance of preferred instrument, 20% any instrument
        if self.rng.random() < 0.80:
            instrument = str(self.rng.choice(preferred))
        else:
            instrument = str(self.rng.choice(ALL_INSTRUMENTS))

        lot_size = round(float(self.rng.uniform(lot_min, lot_max)), 2)
        trade_action = "buy" if self.rng.random() < 0.50 else "sell"
        margin = round(lot_size * MARGIN_PER_LOT, 2)

        # PnL: normally distributed around 0 with persona-dependent spread
        pnl_spread = lot_size * 100  # rough: $100 per lot SD
        pnl = round(float(self.rng.normal(0, pnl_spread)), 2)

        event.instrument = instrument
        event.trade_action = trade_action
        event.lot_size = lot_size
        event.margin_used = margin
        event.pnl = pnl
        event.currency = "USD"

    def _populate_deposit(self, event: Event, user: UserAgent):
        """Fill deposit fields."""
        persona = Persona(user.persona)
        dep_min, dep_max = PERSONA_DEPOSIT_RANGE[persona]
        amount = round(float(self.rng.uniform(dep_min, dep_max)), 2)

        event.amount = amount
        event.currency = str(self.rng.choice(["USD", "EUR", "GBP"]))

    def _populate_withdrawal(self, event: Event, user: UserAgent):
        """Fill withdrawal fields."""
        persona = Persona(user.persona)
        frac_min, frac_max = PERSONA_WITHDRAWAL_FRACTION[persona]
        fraction = float(self.rng.uniform(frac_min, frac_max))
        amount = round(max(10, user.state.current_balance * fraction), 2)

        event.amount = amount
        event.currency = "USD"

    def _populate_kyc(self, event: Event, user: UserAgent):
        """Fill KYC change fields."""
        field_name = str(self.rng.choice(KYC_FIELDS))
        event.kyc_field = field_name
        event.old_value = f"old_{field_name}_{self.rng.integers(100, 999)}"
        event.new_value = f"new_{field_name}_{self.rng.integers(100, 999)}"

    def _populate_profile_update(self, event: Event, user: UserAgent):
        """Fill profile update fields."""
        fields = ["display_name", "notification_prefs", "language", "two_factor"]
        field_name = str(self.rng.choice(fields))
        event.kyc_field = field_name
        event.old_value = "previous_value"
        event.new_value = "updated_value"

    def _populate_support_ticket(self, event: Event, user: UserAgent):
        """Fill support ticket fields (using payload_json)."""
        import json

        categories = [
            "withdrawal_issue",
            "login_problem",
            "trade_dispute",
            "deposit_not_credited",
            "platform_bug",
            "general_inquiry",
        ]
        event.payload_json = json.dumps(
            {
                "ticket_category": str(self.rng.choice(categories)),
                "priority": str(self.rng.choice(["low", "medium", "high"])),
            }
        )

    def _select_ip_geo(self, user: UserAgent) -> tuple[str, str]:
        """Select IP and geo for this event (normal behavior)."""
        # Normal users: 95% home IP, 5% slight variation (nearby IP)
        if self.rng.random() < 0.95 and user.network.ip_pool:
            idx = int(self.rng.integers(0, len(user.network.ip_pool)))
            ip = user.network.ip_pool[idx]
            geo = (
                user.network.geo_pool[idx]
                if idx < len(user.network.geo_pool)
                else user.network.home_geo
            )
        else:
            ip = user.network.home_ip
            geo = user.network.home_geo
        return ip, geo

    def _select_device(self, user: UserAgent) -> tuple[str, str]:
        """Select device and user agent (normal behavior)."""
        if (
            self.rng.random() < user.device.device_switching_tendency
            and user.device.secondary_device_ids
        ):
            return user.device.secondary_device_ids[
                0
            ], user.device.secondary_user_agents[0]
        return user.device.primary_device_id, user.device.primary_user_agent

    def _update_user_state(self, user: UserAgent, event: Event):
        """Update mutable user state after generating an event."""
        if event.event_type == "deposit" and event.amount:
            user.state.total_deposits += event.amount
            user.state.current_balance += event.amount
        elif event.event_type == "withdrawal" and event.amount:
            user.state.total_withdrawals += event.amount
            user.state.current_balance = max(
                0, user.state.current_balance - event.amount
            )
        elif event.event_type == "trade":
            user.state.total_trades += 1
            if event.lot_size:
                user.state.total_lots_traded += event.lot_size
            if event.pnl:
                user.state.total_pnl += event.pnl
                user.state.current_balance += event.pnl

        user.state.last_event_timestamp = event.timestamp

    def _make_label(
        self,
        event_id: str,
        user_id: str,
        is_anomaly: bool,
        anomaly_type: str = None,
        episode_id: str = None,
        severity: str = None,
        severity_score: float = None,
    ) -> LabelEntry:
        """Create a label entry for an event."""
        return LabelEntry(
            event_id=event_id,
            user_id=user_id,
            is_anomaly=is_anomaly,
            anomaly_type=anomaly_type,
            episode_id=episode_id,
            severity=severity,
            severity_score=severity_score,
        )
