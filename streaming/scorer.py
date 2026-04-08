"""
ForexGuard: Model Runtime for Streaming.

Load trained model artifacts and score events in real-time.
Supports IF (always), LSTM (when buffer full), and fusion (min-max).

Exclusive decision: fused-only when LSTM warm, IF-only fallback.
"""

from __future__ import annotations

import json
import os
import numpy as np
import joblib
import torch

from .config import MODEL_ARTIFACTS, LSTM_MIN_EVENTS


class ModelRuntime:
    """Loads trained models and scores feature vectors."""

    def __init__(self, artifacts_dir: str = MODEL_ARTIFACTS):
        self.artifacts_dir = artifacts_dir

        # Load IF model
        self.if_model = joblib.load(
            os.path.join(artifacts_dir, "isolation_forest.joblib")
        )
        self.if_features: list[str] = json.load(
            open(os.path.join(artifacts_dir, "if_features.json"))
        )

        # Load LSTM model
        self.lstm_features: list[str] = json.load(
            open(os.path.join(artifacts_dir, "lstm_features.json"))
        )
        self.scaler = joblib.load(os.path.join(artifacts_dir, "scaler.joblib"))

        # Load LSTM architecture
        from modeling.lstm_autoencoder import LSTMAutoencoder

        input_dim = len(self.lstm_features)
        self.lstm_model = LSTMAutoencoder(input_dim=input_dim)
        state_dict = torch.load(
            os.path.join(artifacts_dir, "lstm_autoencoder.pt"),
            map_location="cpu",
            weights_only=True,
        )
        self.lstm_model.load_state_dict(state_dict)
        self.lstm_model.eval()

        # Load enriched thresholds
        self.thresholds: dict = json.load(
            open(os.path.join(artifacts_dir, "thresholds.json"))
        )

        self._load_thresholds()

        print(
            f"    Models loaded: IF ({len(self.if_features)} features), "
            f"LSTM ({len(self.lstm_features)} features)"
        )
        print(
            f"   IF thresholds: τ_ops={self._if_tau_ops:.4f}, τ_bench={self._if_tau_bench:.4f}"
        )
        print(
            f"   LSTM thresholds: τ_ops={self._lstm_tau_ops:.4f}, τ_bench={self._lstm_tau_bench:.4f}"
        )
        if self._has_fusion:
            print(
                f"   Fusion: τ_bench_streaming={self._fused_tau_bench:.4f}, "
                f"τ_ops_streaming={self._fused_tau_ops:.4f}"
            )

    def _load_thresholds(self) -> None:
        """Load all threshold and distribution data from enriched thresholds.json."""
        if_data = self.thresholds["isolation_forest"]
        lstm_data = self.thresholds["lstm_autoencoder"]

        # IF thresholds
        self._if_tau_ops = if_data["tau_ops"]
        self._if_tau_bench = if_data["tau_bench"]
        self._if_p95 = if_data.get("p95", self._if_tau_bench * 1.5)
        self._if_p99 = if_data.get("p99", self._if_tau_ops)
        self._if_p995 = if_data.get("p995", self._if_tau_ops * 1.2)
        self._if_min = if_data.get("score_min", 0.0)
        self._if_max = if_data.get("score_max", 1.0)

        # LSTM thresholds
        self._lstm_tau_ops = lstm_data["tau_ops"]
        self._lstm_tau_bench = lstm_data["tau_bench"]
        self._lstm_p95 = lstm_data.get("p95", self._lstm_tau_bench * 1.5)
        self._lstm_p99 = lstm_data.get("p99", self._lstm_tau_ops)
        self._lstm_p995 = lstm_data.get("p995", self._lstm_tau_ops * 1.2)
        self._lstm_min = lstm_data.get("score_min", 0.0)
        self._lstm_max = lstm_data.get("score_max", 1.0)

        # Fusion
        ensemble = self.thresholds.get("ensemble", {})
        self._has_fusion = bool(ensemble)
        self._fusion_weights = tuple(self.thresholds.get("fusion_weights", [0.5, 0.5]))
        self._fused_tau_bench = ensemble.get("tau_bench_streaming", 0.5)
        self._fused_tau_ops = ensemble.get("tau_ops_streaming", 0.9)
        self._fused_p95 = ensemble.get("p95", 0.5)
        self._fused_p99 = ensemble.get("p99", 0.7)
        self._fused_p995 = ensemble.get("p995", 0.8)

        # Per-feature IF training stats for z-score explainability
        self._if_feature_stats: dict[str, dict] = if_data.get("feature_stats", {})

    def score_if(self, features: dict[str, float]) -> tuple[float, list[dict]]:
        """
        Score with Isolation Forest.

        Returns:
            (anomaly_score, top_features)
            anomaly_score: higher = more anomalous
        """
        # Build vector in strict feature order
        vec = np.array(
            [features.get(f, 0.0) for f in self.if_features], dtype=np.float32
        ).reshape(1, -1)
        np.nan_to_num(vec, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

        # Score (negate so higher = more anomalous)
        raw = -self.if_model.decision_function(vec)[0]

        # Top contributing features: z-score against training distribution
        top_features = self._explain_if(vec[0])

        return float(raw), top_features

    def _explain_if(self, vec: np.ndarray) -> list[dict]:
        """
        Top-5 IF features by z-score deviation from training distribution.
        Falls back to absolute value if training stats unavailable.
        """
        deviations = np.zeros(len(self.if_features))

        for i, fname in enumerate(self.if_features):
            stats = self._if_feature_stats.get(fname)
            if stats and stats["std"] > 1e-9:
                deviations[i] = abs(vec[i] - stats["mean"]) / stats["std"]
            else:
                deviations[i] = abs(vec[i])

        top_idx = np.argsort(deviations)[::-1][:5]
        return [
            {
                "name": self.if_features[i],
                "value": round(float(vec[i]), 4),
                "deviation": round(float(deviations[i]), 4),
            }
            for i in top_idx
        ]

    def score_lstm(self, feature_buffer: list[np.ndarray]) -> tuple[float, list[dict]]:
        """
        Score a sequence with LSTM Autoencoder.

        Returns:
            (anomaly_score, top_features)
            anomaly_score = mean reconstruction error
        """
        if len(feature_buffer) < LSTM_MIN_EVENTS:
            return 0.0, []

        # Stack into sequence array
        seq = np.array(feature_buffer, dtype=np.float32)  # (32, n_features)

        # Scale using training scaler
        seq_scaled = self.scaler.transform(seq)
        np.nan_to_num(seq_scaled, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

        # Score
        with torch.no_grad():
            x = torch.tensor(seq_scaled, dtype=torch.float32).unsqueeze(0)  # (1, 32, F)
            reconstruction = self.lstm_model(x)
            mse_per_feature = ((x - reconstruction) ** 2).squeeze(0).numpy()  # (32, F)

        # Overall score = mean MSE
        score = float(mse_per_feature.mean())

        # Top features = highest mean reconstruction error across sequence
        feature_mse = mse_per_feature.mean(axis=0)  # (F,)
        top_idx = np.argsort(feature_mse)[::-1][:5]
        top_features = [
            {
                "name": self.lstm_features[i],
                "value": round(float(seq[-1, i]), 4),  # last event value
                "deviation": round(float(feature_mse[i]), 4),
            }
            for i in top_idx
        ]

        return score, top_features

    def score_fused(self, if_score: float, lstm_score: float) -> float:
        """
        Fuse IF + LSTM scores via min-max normalization from training distributions.

        Uses training score ranges for normalization, then weighted average.
        """
        if_norm = np.clip(
            (if_score - self._if_min) / (self._if_max - self._if_min + 1e-9), 0, 1
        )
        lstm_norm = np.clip(
            (lstm_score - self._lstm_min) / (self._lstm_max - self._lstm_min + 1e-9),
            0,
            1,
        )
        w_if, w_lstm = self._fusion_weights
        return float(w_if * if_norm + w_lstm * lstm_norm)

    def build_lstm_vector(self, features: dict[str, float]) -> np.ndarray:
        """Build LSTM feature vector in strict column order."""
        vec = np.array(
            [features.get(f, 0.0) for f in self.lstm_features], dtype=np.float32
        )
        np.nan_to_num(vec, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return vec

    def get_severity(
        self,
        if_score: float,
        lstm_score: float | None = None,
        fused_score: float | None = None,
    ) -> str:
        """
        Determine alert severity from scores.
        Exclusive: fused percentiles when warm, IF percentiles when cold.
        """
        if fused_score is not None:
            if fused_score >= self._fused_p995:
                return "critical"
            if fused_score >= self._fused_p99:
                return "high"
            if fused_score >= self._fused_p95:
                return "medium"
            return "low"

        # IF-only fallback
        if if_score >= self._if_p995:
            return "critical"
        if if_score >= self._if_p99:
            return "high"
        if if_score >= self._if_p95:
            return "medium"
        return "low"

    def is_alert(
        self,
        if_score: float,
        lstm_score: float | None = None,
        fused_score: float | None = None,
    ) -> tuple[bool, float]:
        """
        Check if scores exceed alerting thresholds.

        Exclusive decision: fused-only when warm, IF-only fallback.

        Returns:
            (is_alert, threshold_used)
        """
        if fused_score is not None:
            return fused_score >= self._fused_tau_bench, self._fused_tau_bench
        return if_score >= self._if_tau_bench, self._if_tau_bench
