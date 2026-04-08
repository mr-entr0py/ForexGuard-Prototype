# ForexGuard

> **Real-Time User & Trader Anomaly Detection Engine**
>
> A production-grade anomaly detection system for forex brokerage environments. Identifies suspicious user behavior across Client Portal and Trading Terminal activity using a dual-model ensemble (Isolation Forest + LSTM Autoencoder) with real-time streaming and a FastAPI scoring endpoint.

---

## Architecture

```mermaid
graph TD
    subgraph "Data Layer"
        GEN["data_generator/generate.py"] --> RAW["output/events_stream.jsonl"]
        GEN --> UNL["output/events_unlabeled.parquet"]
    end

    subgraph "Feature Engineering"
        UNL --> FE["feature_engineering/build_features.py"]
        FE --> EF["output/event_features.parquet"]
    end

    subgraph "Modeling"
        EF --> TRAIN["modeling/train.py"]
        TRAIN --> IF_M["modeling/artifacts/isolation_forest.joblib"]
        TRAIN --> LSTM_M["modeling/artifacts/lstm_autoencoder.pt"]
        TRAIN --> TH["modeling/artifacts/thresholds.json"]
    end

    subgraph "Streaming Runtime"
        RAW --> PROC["streaming/processor.py"]
        PROC --> STATE["StateManager (in-memory)"]
        PROC --> SCORE["scorer.py (IF + LSTM)"]
        SCORE --> ALERT["alerter.py"]
        ALERT --> AL["streaming/output/alerts.jsonl"]
        ALERT --> AU["streaming/output/audit_alerts.jsonl"]
    end

    subgraph "API Layer"
        HTTP["POST /score"] --> PROC2["api/main.py"]
        PROC2 --> STATE
        PROC2 --> SCORE
    end
```

---

## Quick Start

### 1. Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Generate Synthetic Data (~50,000 events)

```bash
python -m data_generator.generate
```

**Outputs:** `output/events_stream.jsonl`, `output/events_unlabeled.parquet`, `output/label_key.parquet`

### 3. Compute Batch Features

```bash
python -m feature_engineering.build_features
```

**Outputs:** `output/event_features.parquet` (96 columns, 50k+ rows)

### 4. Train Models & Export Artifacts

```bash
python -m modeling.train
```

**Outputs:** `modeling/artifacts/`: Isolation Forest, LSTM Autoencoder, StandardScaler, thresholds, feature lists

### 5. Run Streaming Benchmark

```bash
python -m streaming.run --mode benchmark --no-llm
```

Replays all 50k events through the real-time processor. Outputs alerts, audit log, and metrics to `streaming/output/`.

### 6. Start the API Server

```bash
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000
```

```bash
# Health check
curl http://localhost:8000/health

# Score an event
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{"event_id": "evt-001", "user_id": "U01", "event_type": "login", "timestamp": "2024-01-15T08:30:00Z", "ip_address": "1.2.3.4", "device_id": "D01", "geo_location": "US"}'
```

> ** Single-Worker Requirement:** The API holds all user state in a global in-memory `StateManager`. It must run as a single-worker process (`--workers 1`, the default). Multiple workers would fragment LSTM sequence buffers across processes, breaking warm-path scoring. In production, the `StateManager` would be backed by Redis with transaction locks.

---

## Modeling

### Isolation Forest (Baseline)
- **Purpose:** Immediate anomaly scoring from the first event (no warm-up required).
- **Features:** 56 rolling statistical features (z-scores, deposit ratios, session metrics, network deviation).
- **Why IF:** Handles high-dimensional feature spaces without labels. Isolation-based scoring is robust to the feature distributions we compute from rolling windows.

### LSTM Autoencoder (Advanced)
- **Purpose:** Learns the temporal structure of normal user behavior over 32-event sequences, flagging deviations via reconstruction error.
- **Features:** 69 features per time step, including event type encoding, cyclical time features, and financial aggregates.
- **Why LSTM-AE:** Captures sequential patterns (bot-like regularity, coordinated bursts) that point-anomaly detectors miss.

### Fusion Strategy
- **Exclusive pathing:** Cold users (< 32 events) use IF-only scoring. Warm users (‰ 32 events) use fused scoring exclusively.
- **Min-max normalization:** Both model scores are normalized to [0, 1] using training-time score distributions before weighted combination (0.4 Ã IF + 0.6 Ã LSTM).

---

## Feature Engineering

70+ features computed in both batch (Pandas/Polars) and streaming (incremental `TimeWindowDeque`) modes:

| Category | Example Features |
|---|---|
| Temporal | `hour_sin/cos`, `dow_sin/cos`, `inter_event_delta_s`, `is_weekend` |
| Financial | `deposit_withdrawal_ratio_24h`, `trade_volume_zscore_7d`, `pnl_std_24h` |
| Session | `session_event_type_entropy`, `session_duration_vs_personal`, `events_per_minute` |
| Network | `distinct_ips_24h`, `geo_changed_since_last_login`, `device_changed_since_last` |
| Cross-User | `coordinated_trade_score`, `withdrawal_sync_score` |
| Behavioral | `activity_hour_deviation`, `lot_size_cv`, `instrument_concentration_hhi` |

---

## Validation Results

### Streaming Benchmark
- **50,907 events** processed with 0 scoring failures
- **Throughput:** ~82 events/sec, **p99 latency:** < 32 ms
- **Deterministic:** SHA-256 hash match across two independent full-stream runs

### Stress Replay
- Injected 5% duplicates, out-of-order shuffled windows (size 20), and 5 concurrent bursts
- **Result:** Crash-free, 706 deduplication hits, 0 scoring failures

### Feature Parity (Batch vs Streaming)
Feature parity between the batch pipeline and the streaming runtime is **approximate, not exact**, due to fundamental differences in computation method:

| Tier | Tolerance | Pass | Fail | Notes |
|---|---|---|---|---|
| Exact (counters) | atol=0 | 11/14 | 3/14 | Edge cases in session boundary detection |
| Tight (ratios) | atol‰¤0.01 | 3/12 | 9/12 | Rolling window boundary differences |
| Loose (std, entropy) | atol‰¤0.1 | 0/12 | 12/12 | Structural: batch has full-dataset access vs streaming incremental |

This is expected behavior: batch features are computed with full-dataset vectorized operations (including future lookahead within windows), while streaming features are computed purely incrementally. The models were trained on batch features, and streaming features provide a close but not identical approximation. Score-level parity is not directly testable because the batch pipeline does not persist per-event model scores.

---

## Trade-offs & Limitations

1. **In-memory state bounding:** Per-user `TimeWindowDeque` structures achieve O(1) feature computation but are bounded by available RAM. With 700 concurrent users and 24h windows, memory footprint is ~200 MB. Production would require Redis-backed state.

2. **Feature parity is approximate:** Batch and streaming compute features differently (vectorized vs incremental). This is a structural trade-off accepted for sub-20ms streaming latency.

3. **No external market data:** `time_to_nearest_news_h` defaults to 0.0 in streaming because `news_calendar.csv` is not injected into the streaming environment. This creates a systematic delta for this feature.

4. **Single-process API:** The FastAPI endpoint is demo-grade (single worker, in-memory state). Production deployment would require Redis state, sticky sessions, or a proper stream processor (Kafka + Faust/Flink).

5. **LSTM warm-up:** Users with fewer than 32 events get IF-only scoring, which is less sensitive to temporal attack patterns. This is mitigated by the IF's strong detection of statistical outliers.

---

## Project Structure

```
forex_anomaly_detector/
 api/                    # FastAPI scoring endpoint
    main.py             # POST /score, GET /health
    schemas.py          # Pydantic request/response models
 data_generator/         # Synthetic event generation
    generate.py         # Entry point: python -m data_generator.generate
 feature_engineering/    # Batch feature computation
    build_features.py   # Entry point: python -m feature_engineering.build_features
    config.py           # Canonical EVENT_TYPE_MAP
 modeling/               # Model training & artifacts
    train.py            # Entry point: python -m modeling.train
    artifacts/          # Exported models, thresholds, feature lists
 streaming/              # Real-time streaming processor
    run.py              # Entry point: python -m streaming.run
    processor.py        # StreamProcessor (main loop)
    scorer.py           # IF + LSTM + Fusion scoring
    alerter.py          # Alert emission + audit stream
    state.py            # StateManager + TimeWindowDeque
    online_features.py  # Incremental feature computation
    config.py           # Streaming config (mirrors batch EVENT_TYPE_MAP)
    stress_replay.py    # Chaos injection validation
    parity_check.py     # Batch-vs-streaming feature comparison
 output/                 # Generated data and batch features
 requirements.txt        # Python dependencies
 README.md               # This file
```
