"""
ForexGuard: Modeling Configuration.

Hyperparameters, split boundaries, and feature lists.
"""

#
# Temporal Splits (by day offset from simulation start)
#
WARMUP_DAYS = (0, 6)  # Features unstable
TRAIN_DAYS = (7, 22)  # Unsupervised training
VAL_DAYS = (23, 26)  # Threshold tuning (labels used)
TEST_DAYS = (27, 29)  # Final metrics (labels used)

#
# Isolation Forest
#
IF_PARAMS = {
    "n_estimators": 300,
    "max_samples": "auto",
    "max_features": 0.8,
    "contamination": "auto",
    "random_state": 42,
    "n_jobs": -1,
}

# Threshold sweep for evaluation
IF_THRESHOLD_PERCENTILES = [90, 95, 97, 99, 99.5]

#
# LSTM Autoencoder
#
LSTM_PARAMS = {
    "seq_len": 32,
    "stride": 16,
    "input_dim": None,  # Set dynamically from feature count
    "encoder_hidden": 64,
    "latent_dim": 32,
    "num_layers": 2,
    "dropout": 0.1,
    "batch_size": 64,
    "lr": 1e-3,
    "weight_decay": 1e-5,
    "epochs": 50,
    "patience": 5,  # Early stopping patience
}

#
# Fusion
#
FUSION_WEIGHTS = (0.5, 0.5)  # (IF_weight, LSTM_weight)

#
# Operational Threshold (label-free)
#
TAU_OPS_PERCENTILE = 99  # 99th percentile of training scores

#
# Feature columns for IF (user-window)
#
UW_IDENTITY_COLS = ["user_id", "window_date", "split_tag"]

# Columns to exclude from IF input (non-numeric or identity)
UW_EXCLUDE_COLS = set(UW_IDENTITY_COLS)

#
# Feature columns for LSTM (event-level)
# Import from feature engineering config
#

#
# Paths
#
ARTIFACTS_DIR = "modeling/artifacts"
OUTPUT_DIR = "output"

#
# MLflow
#
MLFLOW_EXPERIMENT = "forexguard_anomaly_detection"
