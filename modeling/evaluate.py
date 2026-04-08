"""
ForexGuard: Model Evaluation.

Metrics: F1, precision, recall, AUPRC, confusion matrix.
Per-archetype breakdown. Episode-level recall. Alert volume.
"""

import numpy as np
from collections import defaultdict
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    precision_recall_curve,
    auc,
)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray) -> dict:
    """
    Compute full metric suite.

    Args:
        y_true: binary labels (1 = anomalous)
        y_pred: binary predictions (1 = flagged)
        scores: continuous anomaly scores (higher = more anomalous)

    Returns:
        dict of metric name -> value
    """
    metrics = {}

    metrics["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
    metrics["recall"] = float(recall_score(y_true, y_pred, zero_division=0))
    metrics["f1"] = float(f1_score(y_true, y_pred, zero_division=0))

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    metrics["tn"] = int(cm[0, 0]) if cm.shape == (2, 2) else 0
    metrics["fp"] = int(cm[0, 1]) if cm.shape == (2, 2) else 0
    metrics["fn"] = int(cm[1, 0]) if cm.shape == (2, 2) else 0
    metrics["tp"] = int(cm[1, 1]) if cm.shape == (2, 2) else 0

    # AUPRC
    try:
        prec_curve, rec_curve, _ = precision_recall_curve(y_true, scores)
        metrics["auprc"] = float(auc(rec_curve, prec_curve))
    except Exception:
        metrics["auprc"] = 0.0

    # Alert rate
    metrics["alert_rate"] = float(np.mean(y_pred))
    metrics["total_alerts"] = int(np.sum(y_pred))
    metrics["total_samples"] = int(len(y_true))
    metrics["total_anomalies"] = int(np.sum(y_true))

    return metrics


def find_optimal_threshold(
    y_true: np.ndarray, scores: np.ndarray
) -> tuple[float, float]:
    """
    Find F1-maximizing threshold.

    Returns:
        (optimal_threshold, best_f1)
    """
    thresholds = np.percentile(scores, np.arange(80, 100, 0.5))
    best_f1 = 0.0
    best_thresh = thresholds[0]

    for t in thresholds:
        preds = (scores >= t).astype(int)
        f1 = f1_score(y_true, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = t

    return float(best_thresh), float(best_f1)


def per_archetype_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    anomaly_types: list[str | None],
) -> dict[str, dict]:
    """
    Compute F1/precision/recall per anomaly archetype.

    Args:
        y_true: binary labels
        y_pred: binary predictions
        anomaly_types: anomaly type per sample (None for normal)

    Returns:
        dict: archetype -> {f1, precision, recall, tp, fn, fp, total}
    """
    archetype_tp = defaultdict(int)  # true anomaly, predicted anomaly
    archetype_fn = defaultdict(int)  # true anomaly, predicted normal
    archetype_total = defaultdict(int)

    # Build reverse map: which archetype did each FP get attributed to?
    # For FP we track which anomaly types the model confused them with
    # by looking at what archetype the prediction aligns with.
    # Since FPs are normal samples predicted as anomalous, they don't
    # belong to any archetype. We track FP globally and allocate
    # per-archetype precision as: tp / (tp + fp_share)

    total_fp = 0
    n_archetypes_present = set()

    for i in range(len(y_true)):
        atype = anomaly_types[i]
        if y_true[i] == 1 and atype is not None:
            n_archetypes_present.add(atype)
            archetype_total[atype] += 1
            if y_pred[i] == 1:
                archetype_tp[atype] += 1
            else:
                archetype_fn[atype] += 1
        elif y_true[i] == 0 and y_pred[i] == 1:
            total_fp += 1

    # Compute per-archetype metrics
    # Precision uses proportional FP allocation:
    # each archetype's FP share = total_fp * (archetype_tp / sum_all_tp)
    sum_tp = sum(archetype_tp.values())

    results = {}
    for atype in sorted(n_archetypes_present):
        tp = archetype_tp[atype]
        total = archetype_total[atype]
        recall = tp / total if total > 0 else 0.0

        # Proportional FP allocation for precision
        if sum_tp > 0 and tp > 0:
            fp_share = total_fp * (tp / sum_tp)
            precision = tp / (tp + fp_share) if (tp + fp_share) > 0 else 0.0
        else:
            precision = 0.0

        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        results[atype] = {
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3),
            "detected": tp,
            "total": total,
        }

    return results


def episode_recall(
    y_pred: np.ndarray,
    episode_ids: list[str | None],
) -> dict:
    """
    Compute episode-level recall.

    An episode is "detected" if at least 1 event in the episode is flagged.

    Returns:
        dict: {total_episodes, detected_episodes, episode_recall}
    """
    episodes = defaultdict(lambda: {"detected": False, "total_events": 0})

    for i in range(len(y_pred)):
        eid = episode_ids[i]
        if eid is not None and eid != "":
            episodes[eid]["total_events"] += 1
            if y_pred[i] == 1:
                episodes[eid]["detected"] = True

    total = len(episodes)
    detected = sum(1 for e in episodes.values() if e["detected"])

    return {
        "total_episodes": total,
        "detected_episodes": detected,
        "episode_recall": round(detected / total, 3) if total > 0 else 0.0,
    }


def alert_volume_at_thresholds(
    scores: np.ndarray,
    percentiles: list[float],
    n_days: int,
) -> dict[str, dict]:
    """
    Compute alert volume at different threshold percentiles.

    Returns:
        dict: percentile -> {threshold, total_alerts, alerts_per_day}
    """
    results = {}
    for p in percentiles:
        threshold = float(np.percentile(scores, p))
        alerts = int(np.sum(scores >= threshold))
        results[f"p{p}"] = {
            "threshold": round(threshold, 6),
            "total_alerts": alerts,
            "alerts_per_day": round(alerts / max(n_days, 1), 1),
        }
    return results


def print_metrics_table(
    name: str,
    metrics: dict,
    archetype_metrics: dict | None = None,
    episode_metrics: dict | None = None,
):
    """Print a formatted metrics summary."""
    print(f"\n{'=' * 50}")
    print(f"  {name}")
    print(f"{'=' * 50}")
    print(f"  Precision:  {metrics['precision']:.3f}")
    print(f"  Recall:     {metrics['recall']:.3f}")
    print(f"  F1:         {metrics['f1']:.3f}")
    print(f"  AUPRC:      {metrics['auprc']:.3f}")
    print(
        f"  Alerts:     {metrics['total_alerts']} / {metrics['total_samples']} "
        f"({metrics['alert_rate']:.1%})"
    )
    print(
        f"  Confusion:  TP={metrics['tp']}, FP={metrics['fp']}, "
        f"FN={metrics['fn']}, TN={metrics['tn']}"
    )

    if episode_metrics:
        print(
            f"\n  Episode Recall: {episode_metrics['episode_recall']:.3f} "
            f"({episode_metrics['detected_episodes']}/{episode_metrics['total_episodes']})"
        )

    if archetype_metrics:
        print("\n  Per-Archetype Metrics:")
        print(
            f"  {'Archetype':<20} {'Prec':>6} {'Recall':>8} {'F1':>6} {'Det':>5} {'Tot':>5}"
        )
        print(f"  {'-' * 50}")
        for atype, m in sorted(archetype_metrics.items()):
            print(
                f"  {atype:<20} {m['precision']:>6.3f} {m['recall']:>8.3f} "
                f"{m['f1']:>6.3f} {m['detected']:>5} {m['total']:>5}"
            )
