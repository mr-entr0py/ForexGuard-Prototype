"""
ForexGuard: Validation Layer.

Quality gates to verify the generated dataset meets:
1. Structural integrity
2. Temporal realism
3. Contamination targets
4. Leakage prevention

Designed to complete within a 1-hour timebox.
"""

from collections import Counter

from .schemas import Event, LabelEntry, UserAgent
from .config import (
    TARGET_ANOMALY_EVENT_RATE_MIN,
    TARGET_ANOMALY_EVENT_RATE_MAX,
    EVENT_TYPES,
    AnomalyArchetype,
)


class ValidationResult:
    """Tracks pass/fail of validation checks."""

    def __init__(self):
        self.checks = []
        self.warnings = []

    def add_check(self, name: str, passed: bool, detail: str = ""):
        status = " PASS" if passed else " FAIL"
        self.checks.append((name, passed, detail))
        print(f"  {status}: {name}" + (f": {detail}" if detail else ""))

    def add_warning(self, name: str, detail: str = ""):
        self.warnings.append((name, detail))
        print(f"    WARN: {name}: {detail}")

    @property
    def all_passed(self) -> bool:
        return all(passed for _, passed, _ in self.checks)

    def summary(self):
        total = len(self.checks)
        passed = sum(1 for _, p, _ in self.checks if p)
        print(f"\n{'=' * 60}")
        print(
            f"Validation: {passed}/{total} checks passed, {len(self.warnings)} warnings"
        )
        if not self.all_passed:
            failed = [(n, d) for n, p, d in self.checks if not p]
            print("Failed checks:")
            for name, detail in failed:
                print(f"  - {name}: {detail}")
        print(f"{'=' * 60}")


def validate_dataset(
    events: list[Event],
    labels: list[LabelEntry],
    users: list[UserAgent],
) -> ValidationResult:
    """Run all validation checks on the generated dataset."""
    result = ValidationResult()
    print("\n Running validation checks...\n")

    _check_structural(events, labels, users, result)
    _check_temporal(events, result)
    _check_contamination(events, labels, result)
    _check_realism(events, users, result)
    _check_leakage(events, result)

    result.summary()
    return result


def _check_structural(events, labels, users, result: ValidationResult):
    """Structural integrity checks."""
    print("  [Structural]")

    # Unique event IDs
    event_ids = [e.event_id for e in events]
    unique_ids = len(set(event_ids))
    result.add_check(
        "Unique event_ids",
        unique_ids == len(event_ids),
        f"{unique_ids}/{len(event_ids)} unique",
    )

    # Labels match events
    label_event_ids = {lbl.event_id for lbl in labels}
    event_id_set = set(event_ids)
    result.add_check(
        "Labels match events",
        label_event_ids == event_id_set,
        f"labels={len(label_event_ids)}, events={len(event_id_set)}",
    )

    # Valid event types
    valid_types = set(EVENT_TYPES) | {"browse"}  # browse is in our states
    actual_types = {e.event_type for e in events}
    invalid = actual_types - valid_types
    result.add_check(
        "Valid event_types",
        len(invalid) == 0,
        f"invalid types: {invalid}" if invalid else f"types found: {actual_types}",
    )

    # All event user_ids exist in user metadata
    user_ids = {u.user_id for u in users}
    event_user_ids = {e.user_id for e in events}
    orphans = event_user_ids - user_ids
    result.add_check(
        "No orphan user_ids",
        len(orphans) == 0,
        f"orphans: {orphans}" if orphans else "",
    )

    # Null rate for core fields
    null_ips = sum(1 for e in events if not e.ip_address)
    null_rate = null_ips / len(events) if events else 0
    result.add_check(
        "IP address null rate < 1%",
        null_rate < 0.01,
        f"null rate: {null_rate:.4f}",
    )


def _check_temporal(events, result: ValidationResult):
    """Temporal sanity checks."""
    print("  [Temporal]")

    # Per-user monotonic timestamps
    user_events = {}
    for e in events:
        if e.user_id not in user_events:
            user_events[e.user_id] = []
        user_events[e.user_id].append(e.timestamp)

    non_monotonic = 0
    for uid, timestamps in user_events.items():
        for i in range(1, len(timestamps)):
            if timestamps[i] < timestamps[i - 1]:
                non_monotonic += 1
                break

    result.add_check(
        "Per-user monotonic timestamps",
        non_monotonic == 0,
        f"{non_monotonic} users with non-monotonic events",
    )

    # Event count in target range
    total = len(events)
    result.add_check(
        "Total events in range [40000, 70000]",
        40_000 <= total <= 70_000,
        f"total events: {total}",
    )


def _check_contamination(events, labels, result: ValidationResult):
    """Anomaly contamination rate checks."""
    print("  [Contamination]")

    anomaly_labels = [lbl for lbl in labels if lbl.is_anomaly]
    anomaly_rate = len(anomaly_labels) / len(labels) if labels else 0

    result.add_check(
        f"Anomaly event rate in [{TARGET_ANOMALY_EVENT_RATE_MIN}, {TARGET_ANOMALY_EVENT_RATE_MAX}]",
        TARGET_ANOMALY_EVENT_RATE_MIN <= anomaly_rate <= TARGET_ANOMALY_EVENT_RATE_MAX,
        f"actual rate: {anomaly_rate:.4f} ({len(anomaly_labels)}/{len(labels)})",
    )

    # All archetypes represented
    archetype_counts = Counter(lbl.anomaly_type for lbl in anomaly_labels if lbl.anomaly_type)
    expected_archetypes = {a.value for a in AnomalyArchetype}
    found_archetypes = set(archetype_counts.keys())
    missing = expected_archetypes - found_archetypes

    result.add_check(
        "All 10 anomaly archetypes present",
        len(missing) == 0,
        f"missing: {missing}" if missing else f"all present: {len(found_archetypes)}",
    )

    # Print archetype distribution
    print("    Archetype distribution:")
    for arch, count in sorted(archetype_counts.items()):
        print(f"      {arch}: {count} events")

    # Episode count
    episodes = {lbl.episode_id for lbl in anomaly_labels if lbl.episode_id}
    result.add_check(
        "Episode count reasonable (>10)",
        len(episodes) > 10,
        f"episodes: {len(episodes)}",
    )


def _check_realism(events, users, result: ValidationResult):
    """Basic realism checks."""
    print("  [Realism]")

    # Hourly activity distribution should peak during business hours
    hours = [e.timestamp.hour for e in events]
    hour_counts = Counter(hours)

    # Business hours (8-18 UTC) should have more events than off-hours (0-6 UTC)
    business = sum(hour_counts.get(h, 0) for h in range(8, 19))
    off_hours = sum(hour_counts.get(h, 0) for h in range(0, 7))

    result.add_check(
        "Business hours have more events than off-hours",
        business > off_hours,
        f"business: {business}, off-hours: {off_hours}",
    )

    # Multiple event types present
    type_counts = Counter(e.event_type for e in events)
    result.add_check(
        "At least 6 different event types",
        len(type_counts) >= 6,
        f"types: {len(type_counts)}: {dict(type_counts)}",
    )

    # Persona distribution
    persona_counts = Counter(u.persona for u in users)
    result.add_check(
        "All 5 personas represented",
        len(persona_counts) >= 5,
        f"personas: {dict(persona_counts)}",
    )


def _check_leakage(events, result: ValidationResult):
    """Verify no label information leaks into event data."""
    print("  [Leakage]")

    # Check that Event objects don't have anomaly-related attributes
    sample = events[:100] if len(events) > 100 else events
    has_leakage = False
    for e in sample:
        d = e.to_dict()
        if "is_anomaly" in d or "anomaly_type" in d or "episode_id" in d:
            has_leakage = True
            break

    result.add_check(
        "No label fields in event data",
        not has_leakage,
        "labels excluded from event schema" if not has_leakage else "LEAKAGE DETECTED",
    )
