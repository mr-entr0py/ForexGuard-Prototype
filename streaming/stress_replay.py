"""
ForexGuard: Stress Replay Validation.

Injects synthetic chaos into the event stream and validates crash-free execution:
1. Duplicate events (exact replays)
2. Out-of-order injection (time-shuffled windows)
3. Burst traffic (concentrated event windows)

Usage:
    python -m streaming.stress_replay
"""

from __future__ import annotations

import json
import random
import time
import os
from datetime import datetime

from .processor import StreamProcessor
from .config import STREAM_SOURCE, STREAM_OUTPUT


def _load_events(path: str, max_events: int = 10000) -> list[dict]:
    """Load events from JSONL."""
    events = []
    with open(path) as f:
        for i, line in enumerate(f):
            if i >= max_events:
                break
            try:
                event = json.loads(line.strip())
                ts_str = event.get("timestamp", "")
                ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
                event["_ts"] = ts.replace(tzinfo=None)
                events.append(event)
            except (json.JSONDecodeError, ValueError):
                continue
    return events


def _inject_duplicates(events: list[dict], rate: float = 0.05) -> list[dict]:
    """Inject exact duplicate events at ~rate fraction."""
    rng = random.Random(42)
    result = []
    dup_count = 0
    for ev in events:
        result.append(ev)
        if rng.random() < rate:
            result.append(ev.copy())  # exact duplicate
            dup_count += 1
    print(f"   Injected {dup_count} duplicate events ({rate * 100:.0f}% rate)")
    return result


def _inject_out_of_order(events: list[dict], window: int = 20) -> list[dict]:
    """Shuffle events within sliding windows of given size."""
    rng = random.Random(42)
    result = []
    ooo_count = 0
    for i in range(0, len(events), window):
        chunk = events[i : i + window]
        original_order = [e["event_id"] for e in chunk if "event_id" in e]
        rng.shuffle(chunk)
        shuffled_order = [e["event_id"] for e in chunk if "event_id" in e]
        if original_order != shuffled_order:
            ooo_count += 1
        result.extend(chunk)
    print(f"   Shuffled {ooo_count} windows of {window} events")
    return result


def _inject_bursts(
    events: list[dict], burst_size: int = 50, num_bursts: int = 5
) -> list[dict]:
    """Insert concentrated burst windows by duplicating random segments."""
    rng = random.Random(42)
    result = list(events)
    burst_events = 0
    for _ in range(num_bursts):
        if len(events) < burst_size:
            break
        start = rng.randint(0, len(events) - burst_size)
        burst = events[start : start + burst_size]
        # Insert at a random position
        insert_pos = rng.randint(0, len(result))
        result = result[:insert_pos] + burst + result[insert_pos:]
        burst_events += burst_size
    print(f"   Injected {num_bursts} burst windows ({burst_events} extra events)")
    return result


def _write_stress_stream(events: list[dict], path: str) -> str:
    """Write modified events to a temporary JSONL file."""
    with open(path, "w") as f:
        for ev in events:
            # Remove internal _ts field for serialization
            out = {k: v for k, v in ev.items() if k != "_ts"}
            f.write(json.dumps(out) + "\n")
    return path


def run_stress_replay():
    """Execute stress replay validation."""
    print("\n" + "=" * 60)
    print("ForexGuard: Stress Replay Validation")
    print("=" * 60)

    # Load a subset of events (10K for speed)
    print("\n Loading base events...")
    events = _load_events(STREAM_SOURCE, max_events=10000)
    print(f"   Loaded {len(events)} events")

    # Apply chaos injections
    print("\n Applying chaos injections...")
    stressed = _inject_duplicates(events, rate=0.05)
    stressed = _inject_out_of_order(stressed, window=20)
    stressed = _inject_bursts(stressed, burst_size=50, num_bursts=5)

    total_stressed = len(stressed)
    print(
        f"   Total stress stream: {total_stressed} events "
        f"({total_stressed - len(events)} injected)"
    )

    # Write to temp file
    stress_path = os.path.join(STREAM_OUTPUT, "stress_stream.jsonl")
    _write_stress_stream(stressed, stress_path)

    # Run processor on the stress stream
    print("\n Running stress benchmark...")
    t0 = time.perf_counter()
    try:
        processor = StreamProcessor(
            mode="benchmark",
            speed=0.0,
            llm_enabled=False,
            source_path=stress_path,
        )
        processor.run()
        crash_free = True
    except Exception as e:
        print(f"\n    CRASH: {e}")
        crash_free = False
    elapsed = time.perf_counter() - t0

    # Report
    print(f"\n{'=' * 60}")
    print("  Stress Replay Results")
    print(f"{'=' * 60}")
    print(f"  Crash-free:        {' PASS' if crash_free else ' FAIL'}")
    print(f"  Total time:        {elapsed:.1f}s")
    if crash_free:
        print(f"  Events processed:  {processor._events_processed:,}")
        eps = processor._events_processed / elapsed if elapsed > 0 else 0
        print(f"  Throughput:        {eps:,.0f} events/sec")
        print(f"  Alerts emitted:    {processor._alerts_emitted}")
        print(f"  Dedupe hits:       {processor._dedupe_hits}")
        print(f"  Late events:       {processor._late_events}")
        print(f"  Scoring failures:  {processor._scoring_failures}")
        print(f"  Audit records:     {processor.alerter.audit_count}")

    # Write results to JSON for streaming_results.md consumption
    results = {
        "crash_free": crash_free,
        "total_events_in_stream": total_stressed,
        "events_processed": processor._events_processed if crash_free else 0,
        "throughput_eps": round(eps, 1) if crash_free else 0,
        "elapsed_s": round(elapsed, 1),
        "alerts_emitted": processor._alerts_emitted if crash_free else 0,
        "dedupe_hits": processor._dedupe_hits if crash_free else 0,
        "late_events": processor._late_events if crash_free else 0,
        "scoring_failures": processor._scoring_failures if crash_free else 0,
        "audit_records": processor.alerter.audit_count if crash_free else 0,
    }
    results_path = os.path.join(STREAM_OUTPUT, "stress_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved to: {results_path}")


if __name__ == "__main__":
    run_stress_replay()
