# ForexGuard: Modeling Layer

## Purpose

Train, evaluate, and export two complementary anomaly detection models:
1. **Isolation Forest** (baseline): tabular outlier detection on user-day vectors
2. **LSTM Autoencoder** (advanced): temporal sequence reconstruction on event streams

Both models are **unsupervised**: no labels are used during training.
Labels from `label_key.parquet` are consumed only for validation threshold tuning and final test metrics.

---

## Data Inputs

| Model | Input Artifact | Granularity | Shape |
|-------|---------------|-------------|-------|
| Isolation Forest | `user_window_features.parquet` | 1 row per (user_id, date) | 21,000 Ã 56 |
| LSTM Autoencoder | `event_features.parquet` | 1 row per event | 50,889 Ã 96 |
| Evaluation | `label_key.parquet` | 1 row per event | 50,907 Ã 7 |

---

## Temporal Split Protocol

All splits are by date. No label information determines any split.

| Split | Days | Rows (approx) | Purpose |
|-------|------|---------------|---------|
| Warmup | 0-6 | ~10,800 events | Features unstable, excluded from LSTM training. IF can use. |
| Train | 7-22 | ~32,000 events | Unsupervised model training |
| Validation | 23-26 | ~8,000 events | Threshold tuning (labels used) |
| Test | 27-29 | ~6,000 events | Final reported metrics (labels used) |

**Rules:**
- LSTM sliding windows are constructed WITHIN each split only: no window spans a split boundary.
- IF trains on days 0-22 (warmup + train) only. Validation (23-26) and test (27-29)
  remain temporally unseen.
- Labels are never visible to training code. Label alignment happens only in `evaluate.py`.

---

## Feature Lists (Frozen)

### IF Features (user-window columns)

All numeric columns from `user_window_features.parquet` except identifiers.
Plus three inactivity-context features added during preprocessing:
- `is_active_day`: `daily_event_count > 0`
- `consecutive_inactive_days`: running count of zero-activity days before this row per user
- `active_days_last_7d`: count of active days in the last 7 rows per user

### LSTM Features (event-level columns)

Use `MODEL_FEATURE_COLUMNS` from `feature_engineering/config.py`: currently 69 numeric features.
Exclude all string/identity/raw columns.

---

## Model 1: Isolation Forest

### Training
- Input: 16,100 user-window rows (days 0-22, unsupervised)
- No scaler (tree-based, scaling can blur outlier structure)
- `contamination="auto"` (single training run)
- Hyperparameters: `n_estimators=300`, `max_samples="auto"`, `max_features=0.8`, `random_state=42`

### Scoring
- `decision_function()` returns raw anomaly scores (lower = more anomalous in sklearn)
- Negate scores so higher = more anomalous (convention alignment)
- Output per (user_id, date)

### Thresholding
- `Ï„_ops` = 99th percentile of training scores (label-free, production-plausible)
- `Ï„_bench` = F1-maximizing threshold on validation split (benchmark only)
- Sweep thresholds externally, not by retraining

### Explainability
- Primary: `shap.TreeExplainer(model).shap_values(X)` for per-prediction feature contributions
- Fallback: if SHAP is unstable, use top z-score deviations from training mean
- Output: top-5 contributing features per flagged row

---

## Model 2: LSTM Autoencoder

### Sequence Construction
- Group events by user_id, sort by timestamp
- Sliding window: length 32, stride 16 (50% overlap)
- Pad shorter sequences with zeros + mask
- Construct windows WITHIN each temporal split only

### Preprocessing
- StandardScaler fitted on TRAIN split event features only
- Applied to val/test consistently
- Feature dimension: ~69 (MODEL_FEATURE_COLUMNS)

### Architecture
```
Encoder:
  Linear(69, 64)  ReLU
  LSTM(64, 32, num_layers=2, batch_first=True, dropout=0.1)
   take last hidden state  (batch, 32)

Decoder:
  RepeatVector(seq_len=32)  (batch, 32, 32)
  LSTM(32, 64, num_layers=2, batch_first=True, dropout=0.1)
  Linear(64, 69)  reconstruction

Loss: MSE(input, reconstruction)
```

### Training
- Train on train-split sequences only (unsupervised)
- Optimizer: Adam, lr=1e-3, weight_decay=1e-5
- Epochs: 50, early stopping on validation reconstruction loss (patience=5)
- Batch size: 64

### Scoring
- Anomaly score = mean MSE per event across its containing windows
- Events appearing in multiple overlapping windows get averaged MSE
- Higher MSE = more anomalous

### Explainability
- Per-feature reconstruction residual: `|x_f - xÌ_f|` for each feature
- Rank features by residual magnitude
- Output: top-5 features with highest reconstruction error per flagged event

---

## Evaluation

### Label Alignment
- **Event-level**: join event_features with label_key on event_id
- **User-day level**: a (user_id, date) is anomalous if ANY event on that day has `is_anomaly=True`
- **Episode-level**: an episode is "detected" if ‰1 event in the episode is flagged

### Metrics
- Event-level: F1, precision, recall, AUPRC, confusion matrix
- Episode-level: episode recall (fraction of episodes where ‰1 event detected)
- Per-archetype: precision, recall, and F1 per anomaly_type for both models
- Alert volume: alerts per day at each threshold

### Per-Archetype Comparison Table
```
| Archetype        | IF F1 | LSTM F1 | Ensemble F1 | Winner   |
|------------------|-------|---------|-------------|----------|
| ip_hopper        | ...   | ...     | ...         | ...      |
| bot_behavior     | ...   | ...     | ...         | ...      |
| ...              |       |         |             |          |
```

---

## Score Fusion (Ensemble)

1. Normalize each model's raw scores to [0, 1] via percentile rank
2. Combined score: `s_final = 0.5 Ã s_IF_rank + 0.5 Ã s_LSTM_rank`
3. `Ï„_ops` is computed from fused TRAIN scores (label-free)
4. `Ï„_bench` is tuned on fused VALIDATION scores (label-informed)
5. Final ensemble metrics are computed on fused TEST scores

---

## MLflow Tracking

### Experiment Structure
- Experiment: `forexguard_anomaly_detection`
- Run per model: `isolation_forest`, `lstm_autoencoder`, `ensemble`

### What to Log
- **Params**: feature count, split sizes, hyperparameters, window_size, stride
- **Metrics**: F1, precision, recall, AUPRC, episode_recall, alert_rate
- **Artifacts**: model weights, scaler, feature lists, threshold config, and JSON eval reports

---

## Saved Artifacts

| Artifact | Format | Consumer |
|----------|--------|----------|
| `isolation_forest.joblib` | joblib | API /score endpoint |
| `lstm_autoencoder.pt` | PyTorch | API /score endpoint |
| `scaler.joblib` | joblib | LSTM preprocessing |
| `if_features.json` | JSON | IF schema freeze for inference |
| `lstm_features.json` | JSON | LSTM schema freeze for inference |
| `thresholds.json` | JSON | API alerting logic |
| `eval_report_if.json` | JSON | IF test metrics and thresholds |
| `eval_report_lstm.json` | JSON | LSTM test metrics and thresholds |

---

## Model Output Contract

Every model produces this standardized output per scored entity:

```python
{
    "entity_id": str,          # user_id + date (IF) or event_id (LSTM)
    "raw_score": float,        # model-native score
    "normalized_score": float, # percentile rank [0, 1]
    "is_alert": bool,          # raw_score > threshold
    "threshold_used": float,
    "top_features": [          # top-5 contributing features
        {"name": str, "value": float, "contribution": float},
    ]
}
```

---

## Directory Structure

```
modeling/
 __init__.py
 config.py              # Hyperparameters, split boundaries, feature lists
 preprocessing.py       # Load, split, scale, sequence build, label alignment
 isolation_forest.py    # Train, score, SHAP/z-score explain
 lstm_autoencoder.py    # Architecture, train loop, score, residual explain
 fusion.py              # Score normalization, weighted combination
 evaluate.py            # Metrics, per-archetype, episode-level, alert volume
 train.py               # Orchestrator with MLflow logging
 artifacts/             # Models, scalers, thresholds, feature lists, eval reports
```

## Execution Order

1. `preprocessing.py`: load data, build splits, scale, construct sequences
2. `isolation_forest.py`: train IF, score all splits
3. `lstm_autoencoder.py`: train LSTM, score val+test
4. `evaluate.py`: metrics for both models
5. `fusion.py`: combine scores, evaluate ensemble
6. `train.py`: orchestrate all above with MLflow
