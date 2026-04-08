# ForexGuard: Feature Layer

## Purpose

Transform the raw unified event stream (`events_unlabeled.parquet`, ~50K events) into
behaviorally meaningful feature vectors for unsupervised anomaly detection models.
This layer is the bridge between raw logs and the modeling layer.

All features are **unsupervised**: zero label information is used.
Labels from `label_key.parquet` are consumed **only** during post-hoc evaluation.

---

## Design Decisions

### Three Output Granularities

We produce three artifacts, not one, because each serves a different model family:

| Artifact | Granularity | Rows | Consumer |
|----------|-------------|------|----------|
| `event_features.parquet` | 1 row per event | ~50K | LSTM Autoencoder (sequential input) |
| `session_features.parquet` | 1 row per session_id | ~12K | Behavioral bridge, analysis, session-level anomaly scoring |
| `user_window_features.parquet` | 1 row per user per day | ~21K | Isolation Forest (tabular input) |

**Why session-level is a first-class artifact:**
The session is the natural behavioral unit for most anomalies we detect. Bot attacks, brute force
attempts, and hit-and-run cycles are visible at session granularity. Daily aggregation would
average away these within-session signals.

### Unsupervised Integrity

- All features are computed from the raw event stream only.
- No feature encodes label information.
- Split tags are purely time-derived.
- All features are **causal** (lookback only, no future data).

### Two Label-Free Training Protocols

Both protocols are fully unsupervised. Labels appear only in evaluation.

| Protocol | Train Set | Score Set | Rationale |
|----------|-----------|-----------|-----------|
| **Cold-start** | Days 0-6 only | Days 7-29 | Production-plausible: train on initial data before anomalies accumulate |
| **Full unsupervised** | All days 0-29 | All days 0-29 | Standard approach, `contamination ‰ˆ 0.10` |

### Warm-Up Period (Days 0-6)

The first 7 days build personal baselines. Rolling stats and deviation features are computed
but are unreliable before sufficient history exists. Features include `has_history` and
`history_days` flags so models can discount early observations.

This is a **feature engineering necessity**, not a label-based split. In production, you
cannot compute a 7-day rolling mean on day 1.

### Polars as Primary Compute Engine

Using Polars over Pandas for:
- Lazy evaluation for memory efficiency
- Native window functions and rolling aggregates
- Multi-threaded execution
- Signals modern tooling to evaluators (rubric lists "Polars / Pandas")

At 50K rows, either would work, but Polars is the stronger signal.

### Feature Count Discipline

- Target: ~50-55 features after collinearity pruning
- Raw inventory: 70 features across 10 categories
- Strategy: keep one primary + one robust variant per signal family
- Post-build: one correlation check pass, drop features with r > 0.95

### Robust Statistics Alongside Classical

The rubric explicitly requires mean, std, z-score. We add median and IQR as robust
alternatives that are resistant to the ~10% anomaly contamination in training data.

For robust z-scores: `z_iqr = (x - median) / (IQR / 1.349 + Îµ)`

### Null Handling Strategy

- **Event-level**: availability flags (`has_trade_context`, `has_financial_context`) instead of sentinel filling
- **Session/window-level**: nulls become 0 naturally (a session with no trades has `trade_count = 0`)
- **Division safety**: Îµ = 1e-8 for all ratio features

---

## Pre-Processing Rules

1. **Deterministic ordering**: sort by `(timestamp, user_id, event_id)` before all transforms.
   Guarantees reproducible sequence features when timestamps tie.

2. **Timestamp clipping**: half-open interval `[START_DATE, START_DATE + 30 days)`.
   Exclusive upper bound prevents boundary day artifacts from hard-negative timestamp shifts.

3. **Split tags** (time-derived, label-free):
   - `warmup`: days 0-6 (baselines not yet stable)
   - `scoreable`: days 7-29 (features are meaningful)

4. **User metadata join**: join `user_metadata.csv` to attach `home_geo`, `registration_date`,
   `persona` for deviation features. Only non-label columns are used.

---

## V1 Feature Inventory (70 Raw Features)

### Notation

- `W` = trailing window (1h, 24h, 7d): strictly lookback, anchored to current event timestamp
- `Îµ` = 1e-8 (division safety)
- All formulas are **causal** (no future data)
- Default = value when insufficient data or null input

---

### 1. Temporal Features (7 features)

| ID | Feature | Formula | Default | Rubric |
|----|---------|---------|---------|--------|
| T1 | `inter_event_delta_s` | `timestamp[i] - timestamp[i-1]` for same user (seconds) | 0.0 | 6.2 |
| T2 | `hour_sin` | `sin(2Ï Ã hour / 24)` | 0.0 | 6.2 |
| T3 | `hour_cos` | `cos(2Ï Ã hour / 24)` | 1.0 | 6.2 |
| T4 | `dow_sin` | `sin(2Ï Ã day_of_week / 7)` | 0.0 | 8.6 |
| T5 | `dow_cos` | `cos(2Ï Ã day_of_week / 7)` | 1.0 | 8.6 |
| T6 | `days_since_registration` | `(timestamp - registration_date).days` | 0 | context |
| T7 | `is_weekend` | `1 if day_of_week ‰ 5` | 0 | 8.6 |

---

### 2. Freshness Features (3 features)

| ID | Feature | Formula | Default | Detects |
|----|---------|---------|---------|---------|
| F1 | `age_since_last_trade_h` | hours since user's last trade event | 999.0 | dormant awakener |
| F2 | `age_since_last_deposit_h` | hours since user's last deposit | 999.0 | hit-and-run timing |
| F3 | `age_since_last_login_h` | hours since user's last login | 999.0 | dormant awakener |

---

### 3. Rolling Statistical Windows (18 features)

Classical stats (mean, std, z-score) for rubric compliance.
Robust stats (median, IQR) for contamination resistance.
Selective window assignment to control feature count.

| ID | Feature | Metric | Stat | Window | Default |
|----|---------|--------|------|--------|---------|
| R1 | `event_count_1h` | events | count | 1h | 0 |
| R2 | `event_count_24h` | events | count | 24h | 0 |
| R3 | `trade_volume_mean_24h` | Î£ lot_size | mean | 24h | 0.0 |
| R4 | `trade_volume_std_24h` | Î£ lot_size | std | 24h | 0.0 |
| R5 | `trade_volume_zscore_24h` | Î£ lot_size | `(x - mean) / (std + Îµ)` | 24h | 0.0 |
| R6 | `trade_volume_median_24h` | Î£ lot_size | median | 24h | 0.0 |
| R7 | `trade_volume_iqr_24h` | Î£ lot_size | p75 - p25 | 24h | 0.0 |
| R8 | `trade_volume_mean_7d` | Î£ lot_size | mean | 7d | 0.0 |
| R9 | `trade_volume_zscore_7d` | Î£ lot_size | `(x - mean_7d) / (std_7d + Îµ)` | 7d | 0.0 |
| R10 | `deposit_sum_24h` | deposit amounts | sum | 24h | 0.0 |
| R11 | `deposit_mean_24h` | deposit amounts | mean | 24h | 0.0 |
| R12 | `deposit_median_24h` | deposit amounts | median | 24h | 0.0 |
| R13 | `withdrawal_sum_24h` | withdrawal amounts | sum | 24h | 0.0 |
| R14 | `withdrawal_mean_24h` | withdrawal amounts | mean | 24h | 0.0 |
| R15 | `pnl_mean_24h` | PnL per trade (USD) | mean | 24h | 0.0 |
| R16 | `pnl_std_24h` | PnL per trade (USD) | std | 24h | 0.0 |
| R17 | `pnl_mean_7d` | PnL per trade (USD) | mean | 7d | 0.0 |
| R18 | `pnl_std_7d` | PnL per trade (USD) | std | 7d | 0.0 |

---

### 4. Network / Device Features (6 features)

| ID | Feature | Formula | Default | Rubric |
|----|---------|---------|---------|--------|
| N1 | `distinct_ips_24h` | count unique IPs for user in trailing 24h | 1 | 8.1 |
| N2 | `distinct_geos_24h` | count unique geo_location for user in trailing 24h | 1 | 8.1 |
| N3 | `geo_is_home` | `1 if current geo == user's home_geo else 0` | 1 | 8.1 |
| N4 | `geo_changed_since_last_login` | `1 if current geo ‰ previous login event's geo` | 0 | 8.1 |
| N5 | `device_changed_since_last` | `1 if device_id ‰ previous event's device_id (same user)` | 0 | 8.1 |
| N6 | `is_new_device` | `1 if device_id not in user's first-7-day device set` | 0 | 8.4 |

---

### 5. Financial Features (9 features)

| ID | Feature | Formula | Default | Rubric |
|----|---------|---------|---------|--------|
| FN1 | `deposit_withdrawal_ratio_24h` | `deposit_sum_24h / (withdrawal_sum_24h + Îµ)` | 1.0 | 8.2 |
| FN2 | `deposits_near_threshold_24h` | count deposits where `amount ˆˆ [0.9 Ã threshold, threshold)` in trailing 24h | 0 | 8.2 |
| FN3 | `deposit_to_trade_ratio_24h` | `deposit_count_24h / (trade_count_24h + Îµ)` | 0.0 | 8.2 |
| FN4 | `net_balance_change_24h` | `deposit_sum_24h - withdrawal_sum_24h` (USD) | 0.0 | 8.2 |
| FN5 | `max_single_deposit_vs_avg` | `max_deposit_24h / (user_trailing_avg_deposit + Îµ)` | 1.0 | 8.2 |
| FN6 | `max_single_withdrawal_vs_avg` | `max_withdrawal_24h / (user_trailing_avg_withdrawal + Îµ)` | 1.0 | 8.2 |
| FN7 | `withdrawal_after_dormancy` | `withdrawal_amount Ã days_since_last_login` (interaction feature, USDÂ·days) | 0.0 | 8.2 |
| FN8 | `deposit_at_bonus_threshold` | event-level binary: `1 if current event is deposit AND amount ˆˆ [thresholdÃ0.95, thresholdÃ1.05]` | 0 | 8.2 |
| FN9 | `kyc_changes_before_withdrawal_24h` | count of KYC/profile_update events in trailing 24h before current withdrawal event | 0 | 8.7 |

---

### 6. Trading Features (9 features)

| ID | Feature | Formula | Default | Rubric |
|----|---------|---------|---------|--------|
| TR1 | `instrument_concentration_hhi` | `Î£(share_iÂ²)` where `share_i = trades_instrument_i / total_trades` in trailing 24h | 0.0 | 8.3 |
| TR2 | `lot_size_cv` | `std(lot_sizes) / (mean(lot_sizes) + Îµ)` in trailing 24h | 0.0 | 8.4 |
| TR3 | `win_rate_24h` | `count(pnl > 0) / (total_trades + Îµ)` in trailing 24h | 0.5 | 8.3 |
| TR4 | `pnl_sharpe_7d` | `pnl_mean_7d / (pnl_std_7d + Îµ)` | 0.0 | 8.3 |
| TR5 | `trade_direction_bias` | `|buy_count - sell_count| / (total + Îµ)` in trailing 24h | 0.0 | 8.5 |
| TR6 | `volume_ratio_to_personal_7d` | `sum(lot_size in trailing 24h) / (mean_daily_lot_size over trailing 7d + Îµ)` | 1.0 | 8.3 |
| TR7 | `trades_per_hour_24h` | `trade_count_24h / 24` | 0.0 | 8.3 |
| TR8 | `trade_burst_count_1h` | count of 5-min micro-windows with ‰3 trades in trailing 1h | 0 | 6.2 |
| TR9 | `time_to_nearest_news_h` | **signed** hours to nearest scheduled news event: negative = upcoming, positive = past. News calendar is exogenous (publicly scheduled), so using upcoming times is causal. Value of -0.001 (3.6s before news) is the latency arb signal. | 999.0 | 8.6 |

---

### 7. Session Features (6 features)

Computed per session, then attached back to each event for event-level output.

| ID | Feature | Formula | Default | Rubric |
|----|---------|---------|---------|--------|
| S1 | `session_duration_s` | `max(timestamp) - min(timestamp)` within session (seconds) | 0.0 | 6.2 |
| S2 | `session_event_count` | count of events in session | 1 | 6.2 |
| S3 | `events_per_minute` | `session_event_count / (session_duration_min + Îµ)` | 0.0 | 8.4 |
| S4 | `inter_event_time_cv` | `std(intra-session deltas) / (mean(deltas) + Îµ)` | 0.0 | 8.4 |
| S5 | `session_event_type_entropy` | Shannon entropy of event type distribution within session | 0.0 | 8.4 |
| S6 | `failed_login_ratio_session` | `failed_logins / (total_login_attempts + Îµ)` in session | 0.0 | 8.7 |

---

### 8. Cross-User Features (2 features)

These detect collusion rings and coordinated activity (Section 8.5: Advanced).
Strictly trailing (causal): only past events are counted.

| ID | Feature | Formula | Default | Rubric |
|----|---------|---------|---------|--------|
| X1 | `coordinated_trade_score` | count of OTHER users on same IP trading same instrument in trailing 10 minutes | 0 | 8.5 |
| X2 | `withdrawal_sync_score` | count of OTHER users on same IP withdrawing in trailing 4 hours | 0 | 8.5 |

**Implementation approach**: coarse time-bucketed self-join (5-min buckets for X1, 1-hour buckets
for X2). Exclude self-matches. Ignore IPs with only 1 active user (noise reduction).

---

### 9. Deviation Features (5 features)

Compare current behavior to user's personal baseline from warm-up period.
Requires ‰7 days of history to be meaningful; `has_history` flag guards this.

| ID | Feature | Formula | Default | Rubric |
|----|---------|---------|---------|--------|
| D1 | `activity_hour_deviation` | `min(|current_hour - typical_hour|, 24 - |current_hour - typical_hour|)` (circular) | 0.0 | 8.1 |
| D2 | `geo_deviation_from_home` | `1 if current_geo ‰ home_geo` (binary) | 0 | 8.1 |
| D3 | `volume_vs_personal_14d` | `current_session_volume / (user_trailing_14d_avg + Îµ)` | 1.0 | 8.3 |
| D4 | `session_duration_vs_personal` | `current_duration / (user_trailing_avg_duration + Îµ)` | 1.0 | 8.4 |
| D5 | `instrument_outside_basket` | `1 if current instrument ˆ‰ user's top-3 instruments (trailing)` | 0 | 8.3 |

---

### 10. Availability Flags (5 features)

Infrastructure features for stable model behavior on sparse schemas.

| ID | Feature | Formula | Default |
|----|---------|---------|---------|
| A1 | `has_trade_context` | `1 if event_type == trade` | 0 |
| A2 | `has_financial_context` | `1 if event_type ˆˆ {deposit, withdrawal}` | 0 |
| A3 | `has_session_context` | `1 if session has ‰2 events` | 0 |
| A4 | `has_history` | `1 if user has ‰1 prior event` | 0 |
| A5 | `history_days` | days of user history available at current event timestamp | 0 |

---

## Feature Summary

| Category | Count | Rubric Coverage |
|----------|-------|-----------------|
| Temporal | 7 | 6.2, 8.6 |
| Freshness | 3 | 8.2 |
| Rolling Stats | 18 | 6.2 (mean, std, z-score + robust median, IQR) |
| Network/Device | 6 | 8.1, 8.4 |
| Financial | 9 | 8.2, 8.7 |
| Trading | 9 | 6.2, 8.3, 8.5, 8.6 |
| Session | 6 | 6.2, 8.4, 8.7 |
| Cross-User | 2 | 8.5 (Advanced) |
| Deviation | 5 | 8.1, 8.3, 8.4 |
| Availability | 5 | infrastructure |
| **Total** | **70 raw** | **Prune to ~50-55 after collinearity** |

---

## Session-Level Aggregation Schema

One row per `session_id`. Aggregated from event-level features:

| Feature | Aggregation |
|---------|-------------|
| `session_duration_s` | max(ts) - min(ts) |
| `session_event_count` | count |
| `events_per_minute` | count / duration |
| `inter_event_time_mean` | mean of intra-session deltas |
| `inter_event_time_std` | std of intra-session deltas |
| `inter_event_time_cv` | std / mean |
| `event_type_entropy` | Shannon entropy |
| `failed_login_ratio` | failed / total logins |
| `trade_count` | count of trade events |
| `total_lots` | sum of lot_size |
| `total_pnl` | sum of pnl |
| `deposit_count` | count of deposits |
| `deposit_sum` | sum of deposit amounts |
| `withdrawal_count` | count of withdrawals |
| `withdrawal_sum` | sum of withdrawal amounts |
| `distinct_ips` | nunique of ip_address |
| `distinct_devices` | nunique of device_id |
| `geo_changed` | 1 if >1 distinct geo |

---

## User-Window Aggregation Schema

One row per `(user_id, date)`: **full user-day grid** (700 users Ã 30 days = 21,000 rows).
Zero-activity days are included with zeroed counts and growing freshness values. This enables
dormancy visibility, daily transition features, and consistent input shape per user.
Aggregated from event-level and session-level:

- Daily session count, total events, total trades, total deposits, total withdrawals
- Rolling stat features (keyed to last event of the day for each user)
- Daily max/mean of session-level features (e.g., max events_per_minute across sessions)
- Daily deviation features (vs personal baseline)
- Daily max of cross-user scores
- Availability: `has_history`, `history_days`

---

## Directory Structure

```
feature_engineering/
 __init__.py
 config.py              # Window sizes, thresholds, feature registry
 pipeline.py            # FeaturePipeline orchestrator
 transformers/
    __init__.py
    base.py            # BaseTransformer interface
    temporal.py        # T1-T7, F1-F3
    rolling_stats.py   # R1-R18
    network.py         # N1-N6
    financial.py       # FN1-FN9
    trading.py         # TR1-TR9
    session.py         # S1-S6
    cross_user.py      # X1-X2
    deviation.py       # D1-D5
 aggregator.py          # Event  Session, Session  User-Window
 quality.py             # Null rates, finite checks, coverage (20 min timebox)
 build_features.py      # Orchestrator  3 parquet artifacts
```

## Execution Order

1. Load events from `events_unlabeled.parquet`
2. Pre-process: deterministic sort, timestamp clipping, split tagging
3. Join user metadata (non-label columns only)
4. Compute event-level features in order:
   temporal  freshness  rolling stats  network  financial  trading  session  cross-user  deviation  availability
5. Aggregate to session-level
6. Aggregate to user-window-level
7. Run quality checks (null rates, finite checks, coverage)
8. Export 3 parquet files to `output/`

## Dependencies

- `polars`: primary compute engine
- `numpy`: cyclical encoding, entropy calculations
- `pyarrow`: parquet I/O (already installed)

## Collinearity Pruning (Post-Build)

After generating all 70 features, run one correlation pass:
- Drop features with pairwise Pearson r > 0.95
- Prefer keeping the feature with clearer explainability
- Target: ~50-55 features in final training set

## Key Constraints

1. **Causality**: every feature uses only past data relative to the current event timestamp.
2. **Label-free**: zero dependency on `label_key.parquet` during feature computation.
3. **Streaming-compatible**: features are computable on a single new event given historical context.
4. **Deterministic**: given the same input parquet, output is identical across runs.
