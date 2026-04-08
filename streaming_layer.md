# ForexGuard: Streaming Layer (Phase 4) Locked Design

## Scope

This document defines the locked design and implementation decisions for the **real-time streaming system only**.
It does not cover data generation, offline feature engineering, or offline model training details beyond required artifacts consumed by streaming.

Core objective:

1. Consume events one-by-one from `events_stream.jsonl`.
2. Compute online features incrementally and deterministically.
3. Score with trained models in near real-time.
4. Emit actionable, explainable alerts.
5. Preserve replay determinism and measurable parity with offline outputs.

---

## Design Principles (Locked)

1. Event-time is source of truth:
All windows, rollovers, session timeouts, and cross-user buckets are based on event timestamps, never wall-clock.

2. Read-then-write separation:
`compute_features(event, state)` is a pure read step.
`update_state(event, state)` is the write step executed after scoring.

3. Deterministic replay:
Same ordered input stream must produce identical features, scores, and alerts.

4. Incremental state over batch recomputation:
Use in-memory structures (deques, counters, trackers) for O(1) or bounded-cost updates.

5. Alert quality over alert volume:
The goal is operationally useful alerts, not maximum trigger count.

---

## Package Layout

```text
streaming/
 config.py
 state.py
 online_features.py
 scorer.py
 alerter.py
 processor.py
 run.py
 output/
```

Responsibilities:

1. `config.py`: paths, window constants, thresholds, operational knobs.
2. `state.py`: `TimeWindowDeque`, `DistinctWindowTracker`, `UserState`, `SharedState`, `StateManager`.
3. `online_features.py`: online feature computation (read-only) + state mutation logic (write phase).
4. `scorer.py`: artifact loading, IF/LSTM/fused scoring, severity classification, explainability ranking.
5. `alerter.py`: alert contract, severity filtering, template summaries, optional LLM enrichment.
6. `processor.py`: async producer-consumer pipeline and operational metrics.
7. `run.py`: CLI entrypoint for benchmark and realtime modes.

---

## Event Lifecycle

Per event:

1. Parse + basic schema validation.
2. Dedupe check by `event_id`.
3. Get/create `UserState`.
4. Detect late event and apply configured policy.
5. Evict expired rolling-window entries using current event timestamp.
6. Compute online features (pure read).
7. Score IF (always).
8. Score LSTM when sequence buffer is warm (`>= 32`).
9. Compute fused score when both IF and LSTM are available.
10. Decide alert eligibility and severity.
11. Emit alert (or audit-only record for suppressed low-severity/cooldown cases).
12. Update state (write step).
13. Append current LSTM feature vector.

---

## State Model

### Per-user state (`UserState`)

Fields include:

1. Lifecycle timestamps:
`first_seen`, `last_event_ts`, `last_trade_ts`, `last_deposit_ts`, `last_login_ts`.

2. Network/device context:
`home_geo`, `last_ip`, `last_device`, `last_login_geo`, `known_devices`.

3. Session context:
`current_session_id`, `session_start_ts`, session counters, event-type buffers, per-session IP set,
completed durations, max session stats.

4. Rolling windows:
event counts, trade volumes, deposits, withdrawals, pnl, failed logins, distinct IP/geo, inter-event gaps.

5. All-time counters:
instrument frequency map, `total_events`, `total_trades`.

6. Activity pattern stats:
Welford online mean/variance for hour-of-day behavior.

7. Multi-day behavior:
active-day set, last-active date, day rollover marker.

8. LSTM buffers:
feature deque and event-id deque with fixed max length.

9. Alerting control:
`last_alert_ts` for per-user cooldown enforcement.

### Cross-user state (`SharedState`)

1. IP+time-bucket trade coordination map.
2. IP+time-bucket withdrawal synchronization map.
3. Periodic stale-bucket eviction with TTL.

---

## TimeWindowDeque Performance Contract

`TimeWindowDeque` maintains:

1. `_count`
2. `_sum`
3. `_sq_sum`

Standard deviation must use incremental variance:

$$
\sigma = \sqrt{\max\left(\frac{\text{sq\_sum}}{n} - \left(\frac{\text{sum}}{n}\right)^2, 0\right)}
$$

The `max(..., 0)` clamp is mandatory to prevent floating-point underflow artifacts from producing negative variance.

Median/IQR may remain bounded-sort computations for this scope.

---

## Scoring Strategy (Locked)

### IF and LSTM

1. IF scored for every event from online feature dict.
2. LSTM scored only when feature buffer is warm.
3. Cold start behavior: IF-only scoring until LSTM warm-up completes.

### Fusion in streaming (required)

Batch rank-based fusion is not directly streamable, so streaming uses deterministic min-max normalization from training ranges.

For warmed events:

$$
if_{norm} = \operatorname{clip}\left(\frac{s_{if}-if_{min}}{if_{max}-if_{min}}, 0, 1\right)
$$

$$
lstm_{norm} = \operatorname{clip}\left(\frac{s_{lstm}-lstm_{min}}{lstm_{max}-lstm_{min}}, 0, 1\right)
$$

$$
s_{fused} = 0.5 \cdot if_{norm} + 0.5 \cdot lstm_{norm}
$$

Alert decision uses:

1. IF-only threshold path when LSTM unavailable.
2. Ensemble fused threshold once LSTM is available.

---

## Training Artifacts Required by Streaming

`modeling/train.py` must export:

1. `thresholds.json` with:
2. `tau_bench` and `tau_ops` for IF/LSTM/ensemble.
3. true severity cutpoints: `p95`, `p99`, `p995` for IF and LSTM.
4. score ranges for online fusion normalization: `score_min`, `score_max`.

5. `training_stats.json` with per-feature training distribution stats:
6. mean and std for IF features.
7. optional mean/std for LSTM features (for diagnostics).

---

## Explainability Policy

### IF explanations (fixed)

Do not rank by absolute raw feature value.

Rank by training-relative z-score magnitude:

$$
z_f = \frac{x_f - \mu_f}{\sigma_f}
$$

Top features are selected by $|z_f|$.

### LSTM explanations

Keep per-feature reconstruction residual ranking (already valid):

$$
r_f = |x_f - \hat{x}_f|
$$

---

## Alerting Policy (Locked)

### Emission gate

1. Only `medium`, `high`, `critical` enter compliance alert stream.
2. `low` severity is written to audit log only.

### Cooldown

Per-user cooldown is enforced (default 5 minutes):

1. First eligible alert emits immediately.
2. Subsequent alerts for same user inside cooldown window are suppressed (audit-log only).

### Risk summaries

Two-layer strategy:

1. Template summary (always available, zero external dependency).
2. LLM enrichment for `high` and `critical` only, capped by run budget.

No hardcoded API keys in source code. Environment variable only.

---

## Idempotency and Ordering Rules

1. Dedupe by `event_id` with bounded memory (`DEDUPE_BUFFER_SIZE`).
2. Out-of-order events are counted and processed under defined policy.
3. Missing fields are defaulted and logged.
4. Session timeout and day rollover are event-time driven.

---

## Parity Validation Protocol

Parity is validation-driven and documented in results.

### Feature tiers

1. Exact:
counters, booleans, categoricals (`atol = 0`).

2. Tight:
z-scores, ratios, normalized features (`atol <= 0.01`).

3. Loose:
rolling std, entropy, CV (`atol <= 0.1`).

Feature parity failure condition:

1. Any feature exceeds its tolerance in more than 5% of sampled events.

### Score-level gates

1. IF score median absolute delta <= 0.01.
2. LSTM score median absolute delta <= 0.5.
3. Fused score Spearman rank correlation >= 0.85.

If score-level parity fails, streaming build is not considered release-ready.

### Parity test procedure

1. Replay ordered stream.
2. Sample every 100th event (deterministic seed).
3. Join with offline features/scores for same events.
4. Produce per-feature deviation table and score parity summary.

---

## Operational Metrics and Logs

Console metrics every 1,000 events and persisted JSONL metrics log:

1. events processed
2. throughput (events/sec)
3. latency p50/p95/p99
4. active users
5. alerts emitted
6. alert rate
7. dedupe hits
8. late events
9. scoring failures
10. queue depth

Artifacts written by streaming run:

1. `streaming/output/alerts.jsonl`
2. `streaming/output/metrics.jsonl`

---

## Stress Replay Requirements

Before phase closure, run stress replay with:

1. synthetic duplicates
2. controlled out-of-order injection
3. burst traffic periods

Report crash-free execution, metric stability, and parity impact in `streaming_results.md`.

---

## Implementation Sequence (Locked)

1. Update `modeling/train.py` to write `training_stats.json` and enriched `thresholds.json`.
2. Re-run training to regenerate artifacts.
3. Update `streaming/scorer.py` for:
4. z-score IF explanations
5. true severity cutpoints
6. fused score path via min-max normalization
7. Update `streaming/state.py`:
8. incremental std with `_sq_sum`
9. `last_alert_ts` field
10. Update `streaming/processor.py`:
11. cooldown checks
12. metrics JSONL persistence
13. Update `streaming/alerter.py`:
14. template summaries always
15. LLM enrichment as optional high/critical enhancement only
16. Remove hardcoded secrets from config.
17. Run benchmark + realtime test runs.
18. Run parity and stress replay validation.
19. Write `streaming_results.md`.

---

## Out of Scope (for this phase)

1. Kafka integration.
2. Redis backend implementation (interface remains swappable).
3. Distributed checkpointing and exactly-once guarantees.
4. Complex episode aggregation logic beyond cooldown/audit split.

---

## Phase 4 Completion Criteria

Phase 4 is complete when all are true:

1. Stream runs deterministically end-to-end.
2. IF/LSTM/fused scoring path works as designed.
3. Explainability uses defensible ranking logic.
4. Alert volume is operationally constrained (cooldown + severity gate).
5. No secrets are hardcoded in code.
6. Feature and score parity checks are reported and within accepted thresholds.
7. `streaming_results.md` is produced with latency, throughput, parity, and sample alerts.
