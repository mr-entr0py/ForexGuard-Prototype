"""
ForexGuard: Data Generation Orchestrator.

Runs the full synthetic data generation pipeline:
1. Create user population
2. Generate news calendar
3. Initialize anomaly injectors
4. Run daysessionevent simulation
5. Apply hard negatives
6. Sort, export, validate

Usage:
    python -m data_generator.generate
"""

import time
import numpy as np

from .config import (
    SEED,
    SIM_DAYS,
    NUM_USERS,
    Regime,
    OUTPUT_DIR,
)
from .schemas import UserAgent
from .user_factory import UserFactory
from .news_calendar import generate_news_calendar
from .simulation.clock import SimulationClock
from .simulation.regime_sampler import RegimeSampler
from .simulation.session_engine import SessionEngine
from .simulation.markov_engine import MarkovEngine
from .anomaly_injectors.ip_hopper import IPHopperInjector
from .anomaly_injectors.hit_and_run import HitAndRunInjector
from .anomaly_injectors.volume_spiker import VolumeSpikerInjector
from .anomaly_injectors.structurer import StructurerInjector
from .anomaly_injectors.bot_behavior import BotBehaviorInjector
from .anomaly_injectors.collusion_ring import CollusionRingInjector
from .anomaly_injectors.brute_forcer import BruteForceInjector
from .anomaly_injectors.dormant_awakener import DormantAwakenerInjector
from .anomaly_injectors.bonus_abuser import BonusAbuserInjector
from .anomaly_injectors.latency_arb import LatencyArbInjector
from .hard_negatives import HardNegativeEngine
from .export import export_all
from .validate import validate_dataset


def main():
    """Run the full data generation pipeline."""
    print("=" * 60)
    print("ForexGuard: Synthetic Data Generator")
    print("=" * 60)

    start_time = time.time()

    #  Step 1: Initialize independent RNG streams
    print("\n Initializing RNG streams (seed={})...".format(SEED))
    seed_seq = np.random.SeedSequence(SEED)
    rng_factory, rng_news, rng_sim, rng_anomaly, rng_hard_neg = [
        np.random.default_rng(s) for s in seed_seq.spawn(5)
    ]

    #  Step 2: Generate news calendar
    print(" Generating news calendar...")
    news_calendar = generate_news_calendar(rng_news)
    print(f"   {len(news_calendar)} news events generated")

    #  Step 3: Create user population
    print(f" Creating {NUM_USERS} users...")
    factory = UserFactory(rng_factory)
    users = factory.create_population()

    anomalous = [u for u in users if u.is_anomalous]
    noisy = [u for u in users if u.is_noisy_normal]
    normal = [u for u in users if not u.is_anomalous and not u.is_noisy_normal]
    print(
        f"   Normal: {len(normal)}, Anomalous: {len(anomalous)}, Noisy-Normal: {len(noisy)}"
    )

    # Print anomaly archetype distribution
    from collections import Counter

    arch_dist = Counter(u.anomaly.archetype for u in anomalous)
    for arch, count in sorted(arch_dist.items()):
        print(f"     {arch}: {count} users")

    #  Step 4: Initialize engines
    print("  Initializing simulation engines...")
    clock = SimulationClock()
    regime_sampler = RegimeSampler(rng_sim)
    session_engine = SessionEngine(rng_sim)
    markov_engine = MarkovEngine(rng_sim)

    # Initialize anomaly injectors
    injectors = {
        "ip_hopper": IPHopperInjector(rng_anomaly),
        "hit_and_run": HitAndRunInjector(rng_anomaly),
        "volume_spiker": VolumeSpikerInjector(rng_anomaly),
        "structurer": StructurerInjector(rng_anomaly),
        "bot_behavior": BotBehaviorInjector(rng_anomaly),
        "brute_forcer": BruteForceInjector(rng_anomaly),
        "dormant_awakener": DormantAwakenerInjector(rng_anomaly),
        "bonus_abuser": BonusAbuserInjector(rng_anomaly),
        "latency_arb": LatencyArbInjector(rng_anomaly, news_calendar),
    }
    ring_injector = CollusionRingInjector(rng_anomaly)

    # Group collusion ring members
    rings = _group_rings(anomalous)

    #  Step 5: Run simulation
    print(f"\n Running simulation ({SIM_DAYS} days)...")
    all_events = []
    all_labels = []

    for day in clock.days():
        day_start = clock.day_start(day)
        is_weekend = clock.is_weekend(day)

        if day % 5 == 0:
            print(f"   Day {day}/{SIM_DAYS - 1} ({day_start.strftime('%Y-%m-%d %a')})")

        #  Handle collusion rings (multi-agent)
        ring_user_ids = set()
        for ring_id, ring_members in rings.items():
            # Check if ring is active on this day
            if ring_members[0].anomaly.is_active(day):
                evts, lbls = ring_injector.generate_ring(ring_members, day, day_start)
                all_events.extend(evts)
                all_labels.extend(lbls)
                ring_user_ids.update(m.user_id for m in ring_members)

        #  Handle individual users
        for user in users:
            # Skip ring members already handled
            if user.user_id in ring_user_ids:
                continue

            # Dormant awakener: suppress events before activation
            if user.is_anomalous and user.anomaly.archetype == "dormant_awakener":
                dormant_inj = injectors["dormant_awakener"]
                if dormant_inj.should_suppress(user, day):
                    continue  # totally dormant
                elif user.anomaly.is_active(day):
                    evts, lbls = dormant_inj.generate(user, day, day_start)
                    all_events.extend(evts)
                    all_labels.extend(lbls)
                    continue

            # Check if anomaly injector should override
            if user.is_anomalous and user.anomaly.is_active(day):
                archetype = user.anomaly.archetype
                if archetype in injectors and archetype != "collusion_ring":
                    evts, lbls = injectors[archetype].generate(
                        user, day, day_start, normal_engine=markov_engine
                    )
                    all_events.extend(evts)
                    all_labels.extend(lbls)
                    continue

            # Normal simulation (or anomalous user on non-active day)
            regime = regime_sampler.sample(user, day, is_weekend)
            if regime == Regime.DORMANT:
                user.state.days_since_last_activity += 1
                continue

            sessions = session_engine.generate_sessions(user, regime, day, day_start)

            for session in sessions:
                evts, lbls = markov_engine.generate_session_events(user, session)
                all_events.extend(evts)
                all_labels.extend(lbls)

            user.state.days_since_last_activity = 0

    print(f"\n   Generated {len(all_events)} raw events")

    #  Step 6: Apply hard negatives
    print(" Applying hard negatives...")
    hard_neg_engine = HardNegativeEngine(rng_hard_neg)
    all_events = hard_neg_engine.apply(all_events, users)
    print("   Perturbed noisy-normal user events")

    #  Step 7: Sort by timestamp
    print("  Sorting events by timestamp...")
    all_events.sort(key=lambda e: e.timestamp)

    # Re-sort labels to match event order
    event_id_to_idx = {e.event_id: i for i, e in enumerate(all_events)}
    all_labels.sort(key=lambda lbl: event_id_to_idx.get(lbl.event_id, 0))

    #  Step 8: Export
    print("\n Exporting artifacts...")
    export_all(all_events, all_labels, users, OUTPUT_DIR)

    #  Step 9: Validate
    print("\n Running validation...")
    result = validate_dataset(all_events, all_labels, users)

    elapsed = time.time() - start_time
    print(f"\n  Total time: {elapsed:.1f}s")

    if result.all_passed:
        print(" All validation checks passed!")
    else:
        print("  Some validation checks failed. Review output above.")

    return all_events, all_labels, users


def _group_rings(anomalous_users: list[UserAgent]) -> dict:
    """Group collusion ring members by ring_id."""
    rings = {}
    for user in anomalous_users:
        if (
            user.anomaly
            and user.anomaly.archetype == "collusion_ring"
            and user.anomaly.ring_id
        ):
            ring_id = user.anomaly.ring_id
            if ring_id not in rings:
                rings[ring_id] = []
            rings[ring_id].append(user)
    return rings


if __name__ == "__main__":
    main()
