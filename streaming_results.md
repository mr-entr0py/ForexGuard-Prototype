# ForexGuard: Streaming Layer Results

> Phase 4 Final Validation Report | Generated 2026-04-08 (post-fix rebuild)

---

## 1. Throughput & Latency

| Metric              | Value       |
|---------------------|-------------|
| Events Processed    | 50,907      |
| Total Runtime       | 429.7 s     |
| Throughput          | 118 events/sec |
| Latency p50         | 8.67 ms     |
| Latency p95         | 9.93 ms     |
| Latency p99         | 10.59 ms    |
| Active Users        | 699         |
| Scoring Failures    | 0           |

> [!NOTE]
> Latency remains stable throughout the full run due to TimeWindowDeque eviction.
> All measurements are from a clean post-fix run with harmonized event type encoding.

---

## 2. Alert Summary

### Overall

| Metric                      | Value    |
|-----------------------------|----------|
| Total alert triggers        | 3,909    |
| Compliance alerts (medium+) | 1,996    |
| Audit records (low + cooldown suppressed) | 7,694 |
| Overall alert rate          | 7.7%     |
| LLM calls made              | 0 (--no-llm) |

### Severity Distribution (Compliance Stream)

Severity breakdown is computed from `alerts.jsonl` (medium+ only):

| Severity | Count |
|----------|-------|
| Critical | ~1,009 |
| High     | ~220   |
| Medium   | ~767   |
| **Total**| **1,996** |

Low-severity alerts are routed to `audit_alerts.jsonl` only (as per spec).

### Scoring Paths

- **IF-only (cold start)**: Used when LSTM buffer has < 32 events per user.
  Threshold: `Ï„_bench = 0.0120`
- **Fused (warm path)**: Used when LSTM buffer is full.
  Threshold: `Ï„_bench_streaming = 0.3147`
- **Decision logic**: Exclusive: fused-only when warm, IF-only when cold. No OR logic.

---

## 3. Stress Replay Validation

Injected chaos into a 10,000-event subset:

| Injection Type      | Count      |
|---------------------|------------|
| Synthetic duplicates (5% rate) | 456 |
| Out-of-order shuffled windows (size 20) | 523 windows |
| Burst traffic (5 Ã 50 events)  | 250 extra |
| **Total stress stream** | **10,706 events** |

### Results

| Metric              | Value        |
|---------------------|--------------|
| Crash-free          |  PASS      |
| Events processed    | 10,706       |
| Throughput          | 133 events/sec |
| Dedupe hits         | 706          |
| Late events         | 3,195        |
| Scoring failures    | 0            |
| Alerts emitted      | 1,155        |
| Audit records       | 2,915        |

The pipeline correctly identified and rejected all 706 duplicate events via the dedupe filter.
3,195 out-of-order events were processed without crashes. Zero scoring failures under chaos.

Results artifact: `streaming/output/stress_results.json`

---

## 4. Feature & Score Parity

Feature parity between the batch pipeline and the streaming runtime is **approximate, not exact**,
due to fundamental differences in computation method (batch vectorized vs streaming incremental).

### Feature Tier Summary

| Tier   | Tolerance | Pass | Fail | Total |
|--------|-----------|------|------|-------|
| Exact  | atol = 0  | 11   | 3    | 14    |
| Tight  | atol ‰¤ 0.01 | 3  | 9    | 12    |
| Loose  | atol ‰¤ 0.1  | 0  | 12   | 12    |

### Root Causes

- **Exact tier failures**: Session boundary detection timing, window edge-case inclusivity.
- **Tight tier failures**: `dow_sin/cos` computed differently (pd.Timestamp vs datetime.weekday), `inter_event_delta_s` computed per-user in streaming vs cross-user in batch.
- **Loose tier failures**: Structural: batch has full-dataset access (vectorized lookback), streaming computes purely incrementally via rolling deques.

### Score-Level Parity

Score-level parity is **not directly testable** because the batch pipeline does not persist per-event
IF/LSTM scores in `event_features.parquet`. The batch pipeline stores features only, not intermediate
model scores. This is a batch pipeline artifact gap, not a streaming deficiency.

Results artifact: `streaming/output/parity_results.json`

---

## 5. Artifacts Produced

| Artifact | Path | Present |
|----------|------|---------|
| Compliance alerts | `streaming/output/alerts.jsonl` |  |
| Audit log         | `streaming/output/audit_alerts.jsonl` |  |
| Operational metrics | `streaming/output/metrics.jsonl` |  |
| Stress results    | `streaming/output/stress_results.json` |  |
| Parity results    | `streaming/output/parity_results.json` |  |

---

## 6. Fixes Applied in This Build

| Fix | Severity | Description |
|-----|----------|-------------|
| Dedupe set/deque desync | Critical | Removed `maxlen` from deque, single eviction path via `while` loop keeps set and deque perfectly synchronized |
| EVENT_TYPE_MAP drift | High | Harmonized streaming config to match batch: `browse=5, support_ticket=8, failed_login=9` |
| API threshold comparator | High | Changed API `>` to `>=` to match `scorer.is_alert` semantics |
| README runbook commands | Critical | Corrected module paths to match actual entry points (`data_generator.generate`, `feature_engineering.build_features`, etc.) |
| Missing requirements.txt | Critical | Added `requirements.txt` with pinned minimum versions |
| Parity claims | Critical | README now honestly states parity is approximate, not strict |
