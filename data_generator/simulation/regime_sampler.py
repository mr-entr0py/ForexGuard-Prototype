"""
ForexGuard: Regime Sampler.

Day-level regime selection: determines whether a user is Active, Light,
or Dormant on a given day. Applies persona-specific and weekday/weekend weights.
"""

import numpy as np

from ..config import Persona, Regime, REGIME_WEIGHTS, REGIME_MULTIPLIERS
from ..schemas import UserAgent


class RegimeSampler:
    """Samples daily regime for each user."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self._regimes = list(REGIME_WEIGHTS.keys())
        self._base_weights = np.array([REGIME_WEIGHTS[r] for r in self._regimes])

    def sample(self, user: UserAgent, day: int, is_weekend: bool = False) -> Regime:
        """
        Sample a regime for this user on this day.

        Weekend days increase dormancy probability.
        Casual users have higher dormancy on weekdays.
        Scalpers never go dormant on weekdays.
        """
        weights = self._base_weights.copy()

        # Weekend adjustment: much higher dormancy
        if is_weekend:
            # Forex markets mostly closed on weekends
            weights = np.array([0.10, 0.20, 0.70])

        # Persona adjustments
        persona = Persona(user.persona)
        if persona == Persona.CASUAL:
            # Casual users: more dormant days
            weights[2] *= 1.5  # boost dormant
            weights[0] *= 0.7  # reduce active
        elif persona == Persona.SCALPER:
            # Scalpers rarely dormant on weekdays
            if not is_weekend:
                weights[2] *= 0.3
                weights[0] *= 1.3
        elif persona == Persona.INSTITUTIONAL:
            # Institutional: very active on weekdays, dormant on weekends
            if not is_weekend:
                weights[0] *= 1.4
                weights[2] *= 0.5

        # Normalize
        weights = weights / weights.sum()

        idx = self.rng.choice(len(self._regimes), p=weights)
        return self._regimes[idx]

    def get_multiplier(self, regime: Regime) -> float:
        """Get the event rate multiplier for a regime."""
        return REGIME_MULTIPLIERS[regime]
