# ForexGuard: Modeling Layer Results

## Overview

This document presents the results of the ForexGuard anomaly detection modeling layer. Two complementary models were trained under strict unsupervised discipline and evaluated against hidden ground-truth labels.

| Property | Value |
|----------|-------|
| Total events | 50,889 |
| Total users | 700 |
| Anomalous users | 55 (7.9%) |
| Anomalous events | 4,990 (9.8%) |
| Anomaly archetypes | 10 distinct types |
| Training time | 10.3 seconds |

---

## Temporal Split Protocol

All splits are by calendar day offset from simulation start (2024-01-01). No label information determines any split boundary.

| Split | Days | IF Rows | LSTM Events | LSTM Sequences | Purpose |
|-------|------|---------|-------------|----------------|---------|
| Warmup | 06 | included in IF train | excluded |: | Feature baselines stabilize |
| Train | 722 | included in IF train | 28,756 | 1,320 | Unsupervised model fitting |
| Validation | 2326 | 2,800 | 6,668 | 547 | Threshold tuning (labels used) |
| Test | 2729 | 2,100 | 4,641 | 500 | Final reported metrics |

**IF trains on days 022** (16,100 user-day rows). Validation and test are temporally unseen.
**LSTM trains on days 722** only (warmup features are unreliable for sequence learning).

### Anomaly Distribution Across Splits

| Split | Anomalous Events | Rate | Archetypes Present |
|-------|-------------------|------|--------------------|
| Warmup (06) | 10 | 0.1% | 1 (structurer) |
| Train (722) | 4,218 | 14.7% | 9 / 10 |
| Validation (2326) | 624 | 9.4% | 7 / 10 |
| Test (2729) | 138 | 3.0% | 3 / 10 |

> [!NOTE]
> The test set contains only 3 archetypes (dormant_awakener, ip_hopper, structurer) because most anomaly activation windows end before day 27. The combined val+test evaluation below provides full archetype coverage.

---

## Model 1: Isolation Forest (Baseline)

### What It Does

Isolation Forest detects anomalies by randomly partitioning feature space with binary trees. Points that are **easier to isolate** (require fewer random splits to separate from the rest) receive higher anomaly scores. It works on tabular user-day feature vectors: each row represents one user's behavioral profile for one day.

### Configuration

| Parameter | Value |
|-----------|-------|
| Input | user-window features (56 numeric columns) |
| Training rows | 16,100 (700 users � 23 days) |
| `n_estimators` | 300 |
| `max_features` | 0.8 |
| `contamination` | auto |
| Scaling | None (tree-based, scaling not required) |

### Thresholds

| Threshold | Value | How Computed |
|-----------|-------|--------------|
| τ_ops | 0.1011 | 99th percentile of training scores (label-free) |
| τ_bench | 0.0120 | F1-maximizing on validation labels |

> [!IMPORTANT]
> **τ_ops produces zero detections on the test set.** This is because the 99th percentile threshold is too aggressive for the test set's 3% anomaly rate. The operational threshold would need calibration with deployment-specific alert budgets. τ_bench (F1-optimal) is used for all reported metrics below.

### Test Set Results (τ_bench)

| Metric | Value |
|--------|-------|
| Precision | 0.112 |
| Recall | 0.538 |
| F1 | 0.185 |
| AUPRC | 0.092 |
| Alert Rate | 6.0% (125 / 2,100) |
| Episode Recall | 68.8% (11 / 16 episodes) |

**Confusion Matrix:**

|  | Predicted Normal | Predicted Anomaly |
|--|-----------------|-------------------|
| **Actually Normal** | 1,963 (TN) | 111 (FP) |
| **Actually Anomaly** | 12 (FN) | 14 (TP) |

---

## Model 2: LSTM Autoencoder (Advanced)

### What It Does

The LSTM Autoencoder learns to **reconstruct normal behavioral sequences**. It encodes a sequence of 32 consecutive events into a compressed latent representation, then decodes it back. Normal sequences are reconstructed well (low error); anomalous sequences produce high reconstruction error because the model has never seen those patterns during training.

The **Mean Squared Error (MSE)** between input and reconstruction serves as the anomaly score:

$$
\text{MSE} = \frac{1}{T \times F}\sum_{t=1}^{T}\sum_{f=1}^{F}(x_{t,f} - \hat{x}_{t,f})^2
$$

Where T = sequence length (32), F = feature dimension (69).

### Configuration

| Parameter | Value |
|-----------|-------|
| Input | event features (69 numeric columns after MODEL_FEATURE_COLUMNS filter) |
| Sequence length | 32 events |
| Stride | 16 (50% overlap) |
| Architecture | 69  64  LSTM(32, 2 layers)  LSTM(64, 2 layers)  69 |
| Training sequences | 1,320 |
| Optimizer | Adam (lr=1e-3, weight_decay=1e-5) |
| Epochs | 50 (early stopped at 50, best val_loss=0.3738) |
| Scaling | StandardScaler fitted on train split only |
| Device | Apple MPS (Metal Performance Shaders) |

### Thresholds

| Threshold | Value | How Computed |
|-----------|-------|--------------|
| τ_ops | 6.419 | 99th percentile of training event scores (label-free) |
| τ_bench | 1.006 | F1-maximizing on validation labels |

### Test Set Results (τ_bench)

| Metric | Value |
|--------|-------|
| Precision | 0.101 |
| Recall | 0.543 |
| F1 | 0.170 |
| AUPRC | 0.072 |
| Alert Rate | 16.2% (746 / 4,619) |
| Episode Recall | **93.8%** (15 / 16 episodes) |

**Confusion Matrix:**

|  | Predicted Normal | Predicted Anomaly |
|--|-----------------|-------------------|
| **Actually Normal** | 3,810 (TN) | 671 (FP) |
| **Actually Anomaly** | 63 (FN) | 75 (TP) |

---

## Model 3: Ensemble (Score Fusion)

### What It Does

The ensemble combines both models by normalizing each model's raw scores to [0, 1] using percentile rank, then taking a weighted average:

$$
s_{\text{final}} = 0.5 \times \text{rank}(s_{\text{IF}}) + 0.5 \times \text{rank}(s_{\text{LSTM}})
$$

This captures both **statistical outliers** (IF strength) and **temporal anomalies** (LSTM strength). The threshold was tuned on **validation** fused scores and applied to **test**: no test-set leakage.

### Test Set Results (τ_bench from val)

| Metric | Value |
|--------|-------|
| Precision | 0.086 |
| Recall | 0.486 |
| F1 | 0.146 |
| AUPRC | 0.073 |
| Alert Rate | 16.9% (782 / 4,619) |
| Episode Recall | 62.5% (10 / 16) |

---

## Head-to-Head: Per-Archetype Comparison

The test set only contains 3 archetypes. The combined val+test evaluation (days 2329) covers all 7 archetypes active in that window.

### Combined Val+Test Results (τ_bench)

| Metric | Isolation Forest | LSTM Autoencoder |
|--------|:----------------:|:----------------:|
| Precision | **0.242** | 0.214 |
| Recall | **0.692** | 0.589 |
| F1 | **0.358** | 0.313 |
| AUPRC | **0.233** | 0.188 |
| Episode Recall | 0.902 (37/41) | **0.951** (39/41) |

### Per-Archetype Breakdown

| Archetype | IF F1 | IF Recall | LSTM F1 | LSTM Recall | Winner |
|-----------|:-----:|:---------:|:-------:|:-----------:|:------:|
| bonus_abuser | **0.389** | **1.000** | 0.090 | 0.057 | **IF** |
| collusion_ring | **0.389** | **1.000** | 0.349 | 0.958 | **IF** |
| dormant_awakener | 0.219 | 0.200 | **0.317** | **0.613** | **LSTM** |
| ip_hopper | **0.345** | 0.600 | 0.329 | **0.715** | **IF** |
| latency_arb | **0.389** | **1.000** | 0.254 | 0.312 | **IF** |
| structurer | **0.363** | **0.727** | 0.297 | 0.486 | **IF** |
| volume_spiker | **0.371** | **0.800** | 0.264 | 0.347 | **IF** |

> [!IMPORTANT]
> Three archetypes not shown (bot_behavior, brute_forcer, hit_and_run) have activation windows that end before the val/test boundary (day 23). They are fully present in the training data and contribute to model learning, but cannot be evaluated in temporal holdout.

### Why IF Wins Most Archetypes

Isolation Forest excels at detecting **value-level statistical outliers**: users whose daily feature vectors sit far from the normal cluster:
- **bonus_abuser**: extreme deposit-to-trade ratios and deposit thresholds
- **collusion_ring**: elevated cross-user coordination scores
- **latency_arb**: distinctive pre-news trading patterns
- **structurer**: high deposits-near-threshold counts

### Where LSTM Excels

The LSTM Autoencoder catches **temporal/behavioral anomalies**: patterns that are unusual in their **sequence**, not just their magnitude:
- **dormant_awakener**: the model learns normal activity rhythms; a sudden spike after prolonged inactivity produces high reconstruction error because the model expects continued dormancy

LSTM achieves **95.1% episode recall** vs IF's 90.2%: it catches more distinct anomaly episodes, even if individual event precision is lower.

---

## Metric Definitions

| Metric | What It Measures | Why It Matters |
|--------|------------------|----------------|
| **Precision** | Of all alerts raised, what fraction are true anomalies | Controls false alarm rate: compliance teams need manageable queue sizes |
| **Recall** | Of all actual anomalies, what fraction were caught | Measures detection coverage: missed anomalies are operational risk |
| **F1** | Harmonic mean of precision and recall | Single balanced metric; useful for threshold selection |
| **AUPRC** | Area under the precision-recall curve | Threshold-agnostic measure of ranking quality; better than ROC-AUC for imbalanced data |
| **Episode Recall** | Fraction of distinct anomaly episodes where �1 event was flagged | Operational relevance: even one alert per episode can trigger investigation |
| **Alert Rate** | Fraction of total samples flagged as anomalous | Direct measure of analyst workload |

### Why Precision Is Low

Precision across all models is in the 0.090.24 range. This is expected and normal for unsupervised anomaly detection at ~310% base rate:
1. **Unsupervised models have no label signal** to learn precise decision boundaries
2. **The test set has only 3% anomaly rate**: even a good model that captures most anomalies will flag some normal edge cases
3. **Precision improves with narrower thresholds** at the cost of recall: this is a calibration choice, not a model deficiency

### Why AUPRC Looks Low

AUPRC is penalized heavily by false positives on imbalanced datasets. A random classifier would achieve AUPRC �� base_rate = 0.03. Our models achieve 0.070.23, which represents **28x improvement over random**.

---

## Threshold Analysis

### Dual Threshold Strategy

| Threshold | Purpose | IF Value | LSTM Value | Ensemble Value |
|-----------|---------|----------|------------|----------------|
| **τ_ops** | Label-free production threshold (99th percentile of train scores) | 0.1011 | 6.419 | 0.973 |
| **τ_bench** | F1-maximizing benchmark (tuned on val labels) | 0.0120 | 1.006 | 0.764 |

**τ_ops** is the production-realistic threshold: it assumes no labels are available and flags the top 1% of scores from the training distribution. It is intentionally conservative.

**τ_bench** is the evaluation benchmark: it represents the best achievable F1 when labels are available for calibration. It provides the upper bound of model performance.

> [!NOTE]
> The gap between τ_ops and τ_bench performance shows that **threshold calibration is the primary lever** for improving operational performance. The underlying model signal (score ranking quality, measured by AUPRC) is the harder problem.

---

## Unsupervised Integrity

| Property | Status |
|----------|--------|
| Labels used in training |  None |
| Labels used in validation threshold tuning |  Yes (τ_bench only) |
| Labels used in test evaluation |  Yes (metrics only) |
| Label columns in feature artifacts |  None (verified by quality.py leakage check) |
| User metadata label columns joined to features |  No (whitelist join excludes is_anomalous, anomaly_archetype) |
| Temporal split prevents data leakage |  IF: days 022 train, 2326 val, 2729 test |
| LSTM windows constructed within splits only |  No window spans a split boundary |
| Ensemble threshold tuned on val, evaluated on test |  Fixed in current version |

---

## Saved Artifacts

| Artifact | Size | Consumer |
|----------|------|----------|
| `isolation_forest.joblib` | 2.1 MB | API /score endpoint |
| `lstm_autoencoder.pt` | 360 KB | API /score endpoint |
| `scaler.joblib` | 2.2 KB | LSTM inference preprocessing |
| `if_features.json` | 1.4 KB | Schema freeze (56 features) |
| `lstm_features.json` | 1.7 KB | Schema freeze (69 features) |
| `thresholds.json` | 297 B | API alerting thresholds |
| `eval_report_if.json` | 1.0 KB | Documentation / defense |
| `eval_report_lstm.json` | 1.0 KB | Documentation / defense |

All artifacts are tracked via MLflow (experiment: `forexguard_anomaly_detection`).

---

## Explainability

### Isolation Forest

Primary: **SHAP TreeExplainer**: computes per-feature Shapley values for each prediction.
Fallback: **z-score deviation**: if SHAP fails, shows the top features that deviate most from training mean/std.

Output: top-5 contributing features per flagged user-day.

### LSTM Autoencoder

Method: **Per-feature reconstruction residual**: for each flagged event, rank features by |x_f � x�_f| (reconstruction error magnitude).

Output: top-5 features with highest reconstruction error per flagged event.

Both methods produce human-readable explanations suitable for compliance reports:
> *"User U0142 flagged on 2024-01-25: deposits_near_threshold_24h=12 (z=8.3), deposit_to_trade_ratio_24h=47.2 (z=6.1), trade_burst_count_1h=0 (z=2.4)"*

---

## Key Takeaways

1. **IF is the stronger model overall**: higher F1, higher precision, lower false alarm rate. It wins 6/7 archetypes on F1. This is expected: most anomaly archetypes create feature-level statistical outliers that tree-based isolation detects efficiently.

2. **LSTM catches what IF misses**: dormant_awakener (behavioral reactivation after silence) is inherently temporal and only the sequence model detects it reliably. LSTM also achieves higher episode recall (95.1% vs 90.2%), meaning it catches more distinct anomaly episodes.

3. **Ensemble underperforms individual models on F1**: the 50/50 weighted average dilutes IF's stronger signal with LSTM's noisier scores. A production deployment would benefit from archetype-aware routing or learned fusion weights rather than uniform averaging.

4. **Threshold calibration matters more than model tuning**: the gap between τ_ops (zero detections) and τ_bench (reasonable F1) shows that having even a small validation sample for threshold selection dramatically improves operational performance.

5. **3 archetypes (bot_behavior, brute_forcer, hit_and_run) cannot be evaluated** in temporal holdout because their activation windows end before the val/test boundary. A full evaluation would require either a different generator seed with later activation windows or a cross-validation approach.
