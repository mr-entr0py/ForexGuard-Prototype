"""
ForexGuard: Score Fusion.

Normalize and combine Isolation Forest and LSTM Autoencoder scores.
"""

import numpy as np
from scipy.stats import rankdata

from .config import FUSION_WEIGHTS


def percentile_normalize(scores: np.ndarray) -> np.ndarray:
    """
    Normalize scores to [0, 1] using percentile rank.

    Higher value = more anomalous.
    """
    ranks = rankdata(scores, method="average")
    return (ranks - 1) / max(len(ranks) - 1, 1)


def fuse_scores(
    if_scores: np.ndarray,
    lstm_scores: np.ndarray,
    weights: tuple[float, float] | None = None,
) -> np.ndarray:
    """
    Combine normalized IF and LSTM scores via weighted average.

    Args:
        if_scores: raw IF anomaly scores
        lstm_scores: raw LSTM anomaly scores (must be same length and aligned)
        weights: (if_weight, lstm_weight), defaults to config

    Returns:
        fused scores in [0, 1]
    """
    w_if, w_lstm = weights or FUSION_WEIGHTS

    if_norm = percentile_normalize(if_scores)
    lstm_norm = percentile_normalize(lstm_scores)

    fused = w_if * if_norm + w_lstm * lstm_norm
    return fused


def align_scores_for_fusion(
    if_scores_dict: dict[tuple[str, str], float],
    lstm_scores_dict: dict[str, float],
    events_meta: list[dict],
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """
    Align IF and LSTM scores to the same set of events.

    IF scores are per (user_id, date). LSTM scores are per event_id.
    We map IF scores to events using their user_id + date.

    Args:
        if_scores_dict: {(user_id, date_str): score}
        lstm_scores_dict: {event_id: score}
        events_meta: list of {event_id, user_id, date} dicts

    Returns:
        (if_scores, lstm_scores, aligned_meta): only for events in both
    """
    aligned_if = []
    aligned_lstm = []
    aligned_meta = []

    for meta in events_meta:
        eid = meta["event_id"]
        uid = meta["user_id"]
        dt = meta["date"]
        key = (uid, str(dt))

        if eid in lstm_scores_dict and key in if_scores_dict:
            aligned_if.append(if_scores_dict[key])
            aligned_lstm.append(lstm_scores_dict[eid])
            aligned_meta.append(meta)

    return np.array(aligned_if), np.array(aligned_lstm), aligned_meta
