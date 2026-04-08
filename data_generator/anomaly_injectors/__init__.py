# Anomaly injectors: 10 archetype-specific behavior overrides.
from .base import BaseInjector as BaseInjector
from .ip_hopper import IPHopperInjector
from .hit_and_run import HitAndRunInjector
from .volume_spiker import VolumeSpikerInjector
from .structurer import StructurerInjector
from .bot_behavior import BotBehaviorInjector
from .collusion_ring import CollusionRingInjector
from .brute_forcer import BruteForceInjector
from .dormant_awakener import DormantAwakenerInjector
from .bonus_abuser import BonusAbuserInjector
from .latency_arb import LatencyArbInjector

INJECTOR_REGISTRY = {
    "ip_hopper": IPHopperInjector,
    "hit_and_run": HitAndRunInjector,
    "volume_spiker": VolumeSpikerInjector,
    "structurer": StructurerInjector,
    "bot_behavior": BotBehaviorInjector,
    "collusion_ring": CollusionRingInjector,
    "brute_forcer": BruteForceInjector,
    "dormant_awakener": DormantAwakenerInjector,
    "bonus_abuser": BonusAbuserInjector,
    "latency_arb": LatencyArbInjector,
}
