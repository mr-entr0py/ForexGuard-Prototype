"""
ForexGuard: Isolation Forest Model.

Train, score, and explain with Isolation Forest.
Single training run, external threshold sweep.
"""

import os
import numpy as np
from sklearn.ensemble import IsolationForest
import joblib

from .config import IF_PARAMS, ARTIFACTS_DIR


def train_isolation_forest(X_train: np.ndarray) -> IsolationForest:
    """
    Train Isolation Forest on user-window features.

    Single training run. Thresholds applied externally during evaluation.
    """
    print(
        f"   Training IF on {X_train.shape[0]:,} samples  {X_train.shape[1]} features..."
    )

    model = IsolationForest(**IF_PARAMS)
    model.fit(X_train)

    print("    IF training complete")
    return model


def score_isolation_forest(model: IsolationForest, X: np.ndarray) -> np.ndarray:
    """
    Score samples with IF.

    Returns anomaly scores where HIGHER = more anomalous.
    (sklearn convention: decision_function returns lower = more anomalous,
     so we negate)
    """
    raw_scores = model.decision_function(X)
    # Negate so higher = more anomalous
    return -raw_scores


def explain_isolation_forest(
    model: IsolationForest,
    X: np.ndarray,
    feature_names: list[str],
    X_train: np.ndarray | None = None,
    top_k: int = 5,
) -> list[list[dict]]:
    """
    Explain IF predictions using SHAP or z-score fallback.

    Args:
        X_train: training data for stable z-score fallback statistics.
                 If None, falls back to batch statistics (less stable).

    Returns list of explanations, one per sample.
    Each explanation is a list of top-k {name, value, contribution} dicts.
    """
    try:
        import shap

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X)

        explanations = []
        for i in range(X.shape[0]):
            # Get top-k features by absolute SHAP value
            abs_shap = np.abs(shap_values[i])
            top_idx = np.argsort(abs_shap)[::-1][:top_k]
            explanation = [
                {
                    "name": feature_names[j],
                    "value": float(X[i, j]),
                    "contribution": float(shap_values[i, j]),
                }
                for j in top_idx
            ]
            explanations.append(explanation)

        return explanations

    except Exception as e:
        print(f"    SHAP failed ({e}), using z-score fallback")
        return _zscore_fallback(X, feature_names, X_train, top_k)


def _zscore_fallback(
    X: np.ndarray,
    feature_names: list[str],
    X_train: np.ndarray | None = None,
    top_k: int = 5,
) -> list[list[dict]]:
    """
    Fallback explainability: top z-score deviations from training mean/std.

    Uses training statistics if provided, otherwise falls back to batch stats.
    """
    ref = X_train if X_train is not None else X
    mean = np.mean(ref, axis=0)
    std = np.std(ref, axis=0) + 1e-8

    explanations = []
    for i in range(X.shape[0]):
        z = np.abs((X[i] - mean) / std)
        top_idx = np.argsort(z)[::-1][:top_k]
        explanation = [
            {
                "name": feature_names[j],
                "value": float(X[i, j]),
                "contribution": float(z[j]),
            }
            for j in top_idx
        ]
        explanations.append(explanation)

    return explanations


def save_if_model(model: IsolationForest) -> str:
    """Save trained IF model."""
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    path = os.path.join(ARTIFACTS_DIR, "isolation_forest.joblib")
    joblib.dump(model, path)
    return path
