# Data Layer: ForexGuard Prototype

## 1. Purpose

Generate ~50,000 synthetic events simulating 30 days of activity on a forex brokerage platform.
The dataset must be realistic enough for unsupervised anomaly detection models to learn
meaningful behavioral baselines, and must contain deliberately injected anomalies aligned
to the assessment rubric's evaluation scope.

---

## 2. Design Decisions

### 2.1 Unified Event Schema (not split tables)

**Decision**: One canonical event table with a discriminator (`event_type`) and nullable
domain-specific columns, instead of separate Client Portal and Trading Terminal tables.

**Rationale**:
- Cross-domain anomalies (deposit  minimal trade  withdrawal) require a single
  chronological sequence per user.
- Avoids expensive joins in the feature engineering layer.
- A `payload_json` column handles rare fields without schema churn.

### 2.2 Multi-Entity User Profiles (in-memory, not persisted)

**Decision**: Four profile dataclasses (`UserProfile`, `AccountProfile`, `DeviceProfile`,
`NetworkProfile`) composed into a single `UserAgent` runtime object.

**Rationale**:
- Fraud signals are deviations from personal + device + network baselines combined.
- Profiles exist to parameterize the simulator; post-generation, a flat user metadata
  file is exported for audit.
- No relational joins needed: avoids unnecessary infra for a 2-day timeline.

### 2.3 Hierarchical Semi-Markov Simulation

**Decision**: Three-level decomposition instead of a flat or pure semi-Markov chain.

```
Day Level     What regime is this user in today? (active / light / dormant)
Session Level  How many sessions? When do they start?
Event Level   What events happen within each session? How fast?
```

**Rationale**:
- Produces realistic bursts, dormancy, and time-of-day patterns.
- Reduces parameterization from O(users Ã states) to O(personas Ã states) + O(users).
- Shared transition matrix per persona family + user-specific scaling factors.
- 1015 total calibration knobs, not dozens of independent distributions.

### 2.4 Event-Share-First Contamination Calibration

**Decision**: Target anomaly *event* rate (57%) first, then back-calculate anomalous user count.

**Rationale**:
- A small number of high-activity anomalous users can dominate event-level contamination
  and distort unsupervised learning if you only calibrate by user count.

### 2.5 Separate Label Key File

**Decision**: Ground truth labels live in `label_key.parquet`, never in the model-facing
event stream.

**Rationale**:
- Prevents accidental label leakage during demos and model training.
- Enables clean offline evaluation separate from the streaming pipeline.

### 2.6 Seeded Reproducibility

**Decision**: Independent RNG streams per subsystem via `np.random.SeedSequence.spawn()`.
Never use global random state.

**Rationale**:
- Exact dataset reruns for defense walkthroughs.
- Changing one subsystem (e.g., adding an injector) doesn't shift randomness in others.

---

## 3. Population Design

### 3.1 Target Metrics

| Metric | Target |
|--------|--------|
| Total users | ~700 |
| Simulation window | 30 days |
| Total events | ~50,000 |
| Weighted avg events/user/day | ~2.4 |
| Anomalous users | ~55 (~8%) |
| Noisy-normal users | ~35 (~5%) |
| Clean-normal users | ~610 (~87%) |
| Anomaly event rate | 57% |

### 3.2 Persona Mix

| Persona | Share | Daily Rate | Typical Hours (UTC) | Style |
|---------|-------|------------|---------------------|-------|
| Retail | 35% (~245 users) | 3.0 | 0820 | Moderate activity, varied instruments |
| Institutional | 10% (~70 users) | 4.0 | 0718 | High volume, large lots, narrow instruments |
| Casual | 30% (~210 users) | 1.0 | 1723 | Low activity, small amounts |
| Scalper | 10% (~70 users) | 5.0 | 0822 | Very high frequency, small lots, tight sessions |
| Swing | 15% (~105 users) | 1.5 | 0917 | Low frequency, large positions |

**Verification**: 245Ã3 + 70Ã4 + 210Ã1 + 70Ã5 + 105Ã1.5 = 735+280+210+350+157.5 = **1732.5 events/day Ã 30 = ~51,975** 

### 3.3 Regime Multipliers

Rather than fully separate distributions per regime:

| Regime | Frequency | Multiplier on daily rate |
|--------|-----------|--------------------------|
| Active | 60% of days | 1.2Ã |
| Light | 30% of days | 0.7Ã |
| Dormant | 10% of days | 0.0Ã (no events) |

---

## 4. Anomaly Archetypes

### 4.1 Allocation (calibrated by event share)

| # | Archetype | Users | Activation Window | Severity Mix |
|---|-----------|-------|-------------------|--------------|
| 1 | IP Hopper | 8 | Days 1025 | 4 mild, 4 severe |
| 2 | Hit-and-Run | 7 | Days 1520 | 3 mild, 4 severe |
| 3 | Volume Spiker | 7 | Days 1822 | 3 mild, 4 severe |
| 4 | Structurer | 5 | Days 828 | 2 mild, 3 severe |
| 5 | Bot Behavior | 4 | Days 1220 | 1 mild, 3 severe |
| 6 | Collusion Ring | 2 rings Ã 3 = 6 | Days 1424 | 1 ring mild, 1 severe |
| 7 | Brute Forcer | 5 | Days 1018 | 2 mild, 3 severe |
| 8 | Dormant Awakener | 5 | Days 124 dormant, 2528 active | 2 mild, 3 severe |
| 9 | Bonus Abuser | 4 | Days 1222 | 1 mild, 3 severe |
| 10 | Latency Arb | 4 | Days 1028 | 1 mild, 3 severe |

**Total**: 55 anomalous users (~7.9% of 700)

### 4.2 Archetype Behavior Specifications

**IP Hopper**: During activation, login from 5+ different geos in a day. Rapid IP switching
within sessions. Severe: >10 geos, some simultaneous sessions from different IPs.

**Hit-and-Run**: Deposit (large)  12 minimum-size trades  full withdrawal within 48h.
Mild: slightly above minimum trades. Severe: deposit-to-withdrawal in <24h.

**Volume Spiker**: Trade volume spikes to 1015Ã personal baseline for 23 days.
Mild: 58Ã spike. Severe: 1220Ã spike.

**Structurer**: Multiple deposits just under reporting threshold ($900$999 for $1000 threshold).
Mild: 35 structured deposits. Severe: 815 structured deposits.

**Bot Behavior**: Inhuman session patterns: 200+ navigations in 5 min, near-zero idle time,
impossible click speeds. Mild: 50100 rapid events. Severe: 200+ with zero idle.

**Collusion Ring**: 3 accounts share IP/device. Mirror trades (same instrument, same time,
opposite direction). Coordinated withdrawals. Deterministic template first, then randomized
(Â±30min time jitter, Â±10% lot size variation).

**Brute Forcer**: 510 failed login attempts  success  immediate KYC/profile change 
large withdrawal. Mild: 35 failures. Severe: 815 failures.

**Dormant Awakener**: No events for 2025 days  sudden burst of large withdrawals.
Mild: partial withdrawal. Severe: full account drain.

**Bonus Abuser**: Deposit at exact bonus threshold  minimum lot trades (just enough to
Meet requirements)  withdraw deposit + bonus. Mild: slightly above minimum. Severe: exact minimum.

**Latency Arb**: Trades clustered in 0.52s windows before news events on synthetic calendar.
>70% win rate on news-aligned trades. Mild: 60% win rate, 5s before. Severe: 80% win rate, <1s before.

### 4.3 Episode IDs

Each anomaly "campaign" gets a unique `episode_id` in the label key. A hit-and-run spanning
3 events over 48h shares one episode_id. Enables both event-level and episode-level evaluation.

### 4.4 Severity

Two tiers:
- **Mild**: borderline anomaly, harder to detect
- **Severe**: obvious deviation, should be clearly flagged

Plus a continuous `severity_score` (0.01.0) for threshold experiments.

---

## 5. Hard Negatives

### 5.1 Purpose
~35 users (~5%) exhibit occasional anomaly-like behavior that is actually benign.
Tests the model's false positive rate.

### 5.2 Perturbation Operators

| Operator | Simulates |
|----------|-----------|
| `shift_login_hour` | User traveled to different timezone |
| `inflate_single_trade` | One-off larger trade (received bonus at work) |
| `add_device_change` | Temporary new device (new phone) |
| `add_inactivity_gap` | Vacation, then catch-up session |
| `add_unusual_instrument` | Curiosity trade outside normal basket |

Each noisy-normal user gets 13 perturbation operators applied to 25 events maximum.

---

## 6. Shared Resources

### 6.1 News Calendar

~1520 major economic events across the 30-day window (NFP, FOMC, ECB, etc.).
Used by the latency arb injector AND available to the feature engineering layer
as a "proximity to news event" signal.

### 6.2 IP/Geo Pool

Realistic IP-range-to-country mapping pool. Each user gets a "home" IP range.
Anomalous users (IP hoppers, collusion rings) draw from foreign ranges.

---

## 7. Output Artifacts

| File | Format | Contains Labels | Purpose |
|------|--------|-----------------|---------|
| `events_unlabeled.parquet` | Parquet | No | Model training & feature engineering |
| `label_key.parquet` | Parquet | Yes | Offline evaluation |
| `events_stream.jsonl` | JSONL | No | Streaming layer replay |
| `user_metadata.csv` | CSV | Partial (persona, archetype) | Audit & explainability |
| `run_manifest.json` | JSON | N/A | Seed, config hash, artifact hashes |

---

## 8. Validation Checks (1-hour timebox)

### 8.1 Structural
- Unique `event_id` across all events
- Null-rate below threshold per column
- Enum values valid (event_type, trade_action, etc.)
- Key integrity (every event.user_id exists in user metadata)

### 8.2 Temporal
- Per-user monotonically increasing timestamps
- Session boundaries sane (no overlapping sessions per user)
- Events fall within simulation window

### 8.3 Contamination
- Anomaly event rate within 57% target
- All 10 archetypes represented in label key
- Episode count reasonable per archetype

### 8.4 Realism
- Hourly activity curve shows expected peaks
- Persona groups separable on key metrics (trade volume, session length)

### 8.5 Leakage
- Labels absent from model input artifacts (events_unlabeled, events_stream)

---

## 9. Implementation Architecture

```
data_generator/
 __init__.py
 config.py                 # Seed, counts, persona mix, anomaly targets, calibration knobs
 schemas.py                # Event, UserProfile, AccountProfile, DeviceProfile,
                             # NetworkProfile, UserAgent, LabelEntry, AnomalyConfig
 ip_geo_pool.py            # Realistic IP  geo mapping pool
 news_calendar.py          # Synthetic economic events calendar
 user_factory.py           # Population synthesis  list[UserAgent]
 simulation/
    __init__.py
    clock.py              # 30-day simulation clock
    regime_sampler.py     # Day-level regime selection
    session_engine.py     # Session count + start times
    markov_engine.py      # Within-session event generation
 anomaly_injectors/
    __init__.py           # Registry of all injectors
    base.py               # Abstract injector with activation window
    ip_hopper.py
    hit_and_run.py
    volume_spiker.py
    structurer.py
    bot_behavior.py
    collusion_ring.py
    brute_forcer.py
    dormant_awakener.py
    bonus_abuser.py
    latency_arb.py
 hard_negatives.py         # Benign perturbation operators
 export.py                 #  parquet + JSONL + CSV + manifest
 validate.py               # Quality gates & distribution checks
 generate.py               # Orchestrator: runs full pipeline
```

---

## 10. Build Order

1. **Freeze contracts**: `config.py` + `schemas.py`
2. **Shared resources**: `ip_geo_pool.py` + `news_calendar.py`
3. **Population synthesis**: `user_factory.py`
4. **Normal simulator**: `simulation/`: validate realism before proceeding
5. **Fraud injectors**: Core 6 archetypes first, then remaining 4
6. **Hard negatives**: Perturbation operators (add one temporary early for sanity checks)
7. **Export**: Parquet + JSONL + metadata
8. **Validation**: Quality gates within 1-hour timebox
9. **Calibration**: Iterate until contamination and realism targets met
