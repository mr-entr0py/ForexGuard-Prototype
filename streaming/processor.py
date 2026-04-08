"""
ForexGuard: Stream Processor.

Async event loop: read events  validate  features  score  alert  update state.
"""

from __future__ import annotations

import asyncio
import json
import time
import os
import csv
from datetime import datetime
from collections import deque


from .config import (
    STREAM_SOURCE,
    STREAM_OUTPUT,
    METRICS_LOG_INTERVAL,
    SHARED_STATE_EVICT_INTERVAL,
    NEWS_CALENDAR,
    LSTM_MIN_EVENTS,
    ALERT_COOLDOWN_S,
)
from .state import StateManager
from .online_features import compute_features, update_state
from .scorer import ModelRuntime
from .alerter import Alerter


class StreamProcessor:
    """
    Main streaming pipeline.

    Processes events one-at-a-time with:
    1. Schema validation + dedupe
    2. Feature computation (read-only state)
    3. Model scoring (IF + LSTM)
    4. Alert emission
    5. State update (write)
    6. Operational metrics
    """

    def __init__(
        self,
        mode: str = "benchmark",
        speed: float = 0.0,
        max_events: int | None = None,
        llm_enabled: bool = True,
        source_path: str | None = None,
    ):
        self.mode = mode
        self.speed = speed
        self.max_events = max_events
        self.source_path = source_path or STREAM_SOURCE

        self.state_mgr = StateManager()
        self.scorer = ModelRuntime()
        self.alerter = Alerter()

        # Load news calendar
        self.news_times = self._load_news_times()

        # Metrics tracking
        self._events_processed = 0
        self._alerts_emitted = 0
        self._dedupe_hits = 0
        self._late_events = 0
        self._scoring_failures = 0
        self._latencies: deque = deque(maxlen=5000)
        self._start_time: float = 0.0
        self._last_event_ts: datetime | None = None

        if not llm_enabled:
            self.alerter._llm_enabled = False

        self.metrics_path = os.path.join(STREAM_OUTPUT, "metrics.jsonl")
        self._metrics_file = open(self.metrics_path, "w")

        print("    Stream processor initialized")

    def _load_news_times(self) -> list[datetime]:
        """Load sorted news calendar for time_to_nearest_news_h feature."""
        if not os.path.exists(NEWS_CALENDAR):
            return []
        try:
            times = []
            with open(NEWS_CALENDAR) as f:
                reader = csv.DictReader(f)
                for row in reader:
                    ts_str = (
                        row.get("timestamp")
                        or row.get("release_time")
                        or row.get("datetime")
                    )
                    if ts_str:
                        try:
                            t = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
                            times.append(t.replace(tzinfo=None))
                        except (ValueError, TypeError):
                            pass
            times.sort()
            print(f"    News calendar loaded: {len(times)} events")
            return times
        except Exception as e:
            print(f"    News calendar not loaded: {e}")
            return []

    def run(self):
        """Run the streaming pipeline (synchronous wrapper)."""
        asyncio.run(self._run_async())

    async def _run_async(self):
        """Async main loop."""
        self._start_time = time.perf_counter()

        print(f"Starting stream processing (Mode: {self.mode}, Speed: {self.speed}x)")
        print(f"Source: {self.source_path}")

        # Create bounded queue
        queue: asyncio.Queue = asyncio.Queue(maxsize=1000)

        # Start producer and consumer
        producer = asyncio.create_task(self._produce(queue))
        consumer = asyncio.create_task(self._consume(queue))

        await producer
        await queue.join()
        consumer.cancel()

        # Final reporting
        self._print_final_report()
        self.alerter.print_sample_alerts(n=10)
        self.alerter.close()
        self._metrics_file.close()

    async def _produce(self, queue: asyncio.Queue):
        """Read events from JSONL, enqueue."""
        prev_ts = None
        count = 0

        with open(self.source_path) as f:
            for line in f:
                if self.max_events and count >= self.max_events:
                    break

                try:
                    event = json.loads(line.strip())
                except json.JSONDecodeError:
                    continue

                # Parse timestamp once
                ts_str = event.get("timestamp", "")
                try:
                    ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
                    event["_ts"] = ts.replace(tzinfo=None)
                except (ValueError, TypeError):
                    continue

                # Simulate real-time delay
                if self.mode == "realtime" and self.speed > 0 and prev_ts is not None:
                    gap = (event["_ts"] - prev_ts).total_seconds()
                    if gap > 0:
                        await asyncio.sleep(gap / self.speed)

                prev_ts = event["_ts"]
                await queue.put(event)
                count += 1

        # Sentinel
        await queue.put(None)

    async def _consume(self, queue: asyncio.Queue):
        """Process events from queue."""
        while True:
            event = await queue.get()
            if event is None:
                queue.task_done()
                break

            t0 = time.perf_counter()

            try:
                self._process_event(event)
            except Exception as e:
                self._scoring_failures += 1
                if self._scoring_failures <= 5:
                    print(f"    Scoring error on {event.get('event_id', '?')}: {e}")

            latency_ms = (time.perf_counter() - t0) * 1000
            self._latencies.append(latency_ms)
            self._events_processed += 1

            # Periodic metrics
            if self._events_processed % METRICS_LOG_INTERVAL == 0:
                self._log_metrics()

            # Periodic shared state eviction
            if self._events_processed % SHARED_STATE_EVICT_INTERVAL == 0:
                self.state_mgr.shared.evict_stale(event["_ts"])

            queue.task_done()

    def _process_event(self, event: dict) -> None:
        """
        Process a single event through the full pipeline.

        1. Validate + dedupe
        2. Load state
        3. Compute features (read-only)
        4. Score
        5. Alert?
        6. Update state (write)
        """
        event_id = event.get("event_id", "")
        user_id = event.get("user_id", "")
        ts = event["_ts"]

        # 1. Dedupe
        if self.state_mgr.is_duplicate(event_id):
            self._dedupe_hits += 1
            return

        # 2. Load state
        state = self.state_mgr.get_or_create(user_id)

        # Check for late/out-of-order
        if state.last_event_ts is not None and ts < state.last_event_ts:
            self._late_events += 1

        # Day rollover + session timeout (pre-compute checks)
        state.check_day_rollover(ts.date())
        state.check_session_timeout(ts)

        # Evict expired entries before feature computation
        state.evict_all(ts)

        # 3. Compute features (pure read, no mutation)
        features = compute_features(
            event, state, self.state_mgr.shared, self.news_times
        )

        # 4. Score with IF (always available)
        if_score, if_top = self.scorer.score_if(features)

        # Score with LSTM (if buffer full)
        lstm_score = None
        lstm_top = []
        fused_score = None
        if len(state.lstm_feature_buffer) >= LSTM_MIN_EVENTS:
            lstm_score, lstm_top = self.scorer.score_lstm(
                list(state.lstm_feature_buffer)
            )
            fused_score = self.scorer.score_fused(if_score, lstm_score)

        # 5. Alert decision
        is_alert, threshold_used = self.scorer.is_alert(
            if_score, lstm_score, fused_score
        )
        if is_alert:
            cooldown_ok = (
                state.last_alert_ts is None
                or (ts - state.last_alert_ts).total_seconds() > ALERT_COOLDOWN_S
            )
            if cooldown_ok:
                severity = self.scorer.get_severity(if_score, lstm_score, fused_score)
                self.alerter.emit(
                    event=event,
                    if_score=if_score,
                    lstm_score=lstm_score,
                    fused_score=fused_score,
                    severity=severity,
                    threshold_used=threshold_used,
                    if_top_features=if_top,
                    lstm_top_features=lstm_top,
                )
                self._alerts_emitted += 1
                state.last_alert_ts = ts
            else:
                # Cooldown-suppressed  audit stream
                self.alerter.emit_audit(
                    event=event,
                    if_score=if_score,
                    lstm_score=lstm_score,
                    fused_score=fused_score,
                    reason="cooldown_suppressed",
                )

        # 6. Update state (write phase)
        update_state(event, state, self.state_mgr.shared)

        # Add to LSTM buffer (after state update, using computed features)
        lstm_vec = self.scorer.build_lstm_vector(features)
        state.lstm_feature_buffer.append(lstm_vec)
        state.lstm_event_id_buffer.append(event_id)

    def _log_metrics(self):
        """Print operational metrics."""
        elapsed = time.perf_counter() - self._start_time
        eps = self._events_processed / elapsed if elapsed > 0 else 0

        lats = list(self._latencies)
        if lats:
            lats_sorted = sorted(lats)
            p50 = lats_sorted[len(lats_sorted) // 2]
            p95 = lats_sorted[int(len(lats_sorted) * 0.95)]
            p99 = lats_sorted[int(len(lats_sorted) * 0.99)]
        else:
            p50 = p95 = p99 = 0.0

        alert_rate = (
            self._alerts_emitted / self._events_processed * 100
            if self._events_processed > 0
            else 0
        )

        print(
            f"  [{self._events_processed:>6,}] "
            f"{eps:>7,.0f} evt/s | "
            f"lat p50={p50:.2f}ms p95={p95:.2f}ms p99={p99:.2f}ms | "
            f"alerts={self._alerts_emitted} ({alert_rate:.1f}%) | "
            f"users={self.state_mgr.active_user_count}"
        )

        # Write to metrics JSONL
        metrics_record = {
            "timestamp": datetime.now().isoformat(),
            "events_processed": self._events_processed,
            "events_per_second": round(eps, 2),
            "latency_p50_ms": round(p50, 4),
            "latency_p95_ms": round(p95, 4),
            "latency_p99_ms": round(p99, 4),
            "alerts_emitted": self._alerts_emitted,
            "alert_rate": round(alert_rate, 4),
            "active_users": self.state_mgr.active_user_count,
            "dedupe_hits": self._dedupe_hits,
            "late_events": self._late_events,
            "scoring_failures": self._scoring_failures,
            "queue_depth": 0,  # To be precise we could pass queue size but leaving 0 as placeholder
        }
        self._metrics_file.write(json.dumps(metrics_record) + "\n")
        self._metrics_file.flush()

    def _print_final_report(self):
        """Print summary at end of processing."""
        elapsed = time.perf_counter() - self._start_time
        eps = self._events_processed / elapsed if elapsed > 0 else 0

        lats = sorted(self._latencies) if self._latencies else [0.0]
        p50 = lats[len(lats) // 2]
        p95 = lats[int(len(lats) * 0.95)]
        p99 = lats[min(int(len(lats) * 0.99), len(lats) - 1)]

        print(f"\n{'=' * 60}")
        print("  Stream Processing Complete")
        print(f"{'=' * 60}")
        print(f"  Events processed:  {self._events_processed:,}")
        print(f"  Total time:        {elapsed:.1f}s")
        print(f"  Throughput:        {eps:,.0f} events/sec")
        print(f"  Latency p50:       {p50:.2f} ms")
        print(f"  Latency p95:       {p95:.2f} ms")
        print(f"  Latency p99:       {p99:.2f} ms")
        print(f"  Alerts emitted:    {self._alerts_emitted}")
        print(
            f"  Alert rate:        {self._alerts_emitted / max(self._events_processed, 1) * 100:.1f}%"
        )
        print(f"  Active users:      {self.state_mgr.active_user_count}")
        print(f"  Dedupe hits:       {self._dedupe_hits}")
        print(f"  Late events:       {self._late_events}")
        print(f"  Scoring failures:  {self._scoring_failures}")
        print(f"  LLM calls made:    {self.alerter.llm_calls_made}")
        print(f"  Audit records:     {self.alerter.audit_count}")
        print(f"  Alerts saved to:   {self.alerter.alerts_path}")
        print(f"  Audit saved to:    {self.alerter.audit_path}")
