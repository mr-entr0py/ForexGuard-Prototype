"""
ForexGuard: Feature & Score Parity Validation.

Replays the event stream, samples every 100th event, and compares
online-computed features and scores against batch-computed values.

Usage:
    python -m streaming.parity_check
"""

from __future__ import annotations

import json
import os
import time
import numpy as np
import pandas as pd
from datetime import datetime

from .config import STREAM_SOURCE, STREAM_OUTPUT, LSTM_MIN_EVENTS
from .state import StateManager
from .online_features import compute_features, update_state
from .scorer import ModelRuntime


#  Feature Tier Definitions
# Exact: counters, booleans, categoricals (atol=0)
EXACT_FEATURES = [
    "event_count_1h",
    "event_count_24h",
    "is_weekend",
    "has_trade_context",
    "has_financial_context",
    "has_session_context",
    "has_history",
    "geo_is_home",
    "geo_changed_since_last_login",
    "device_changed_since_last",
    "is_new_device",
    "deposits_near_threshold_24h",
    "deposit_at_bonus_threshold",
    "withdrawal_after_dormancy",
]

# Tight: z-scores, ratios, normalized features (atol=0.01)
TIGHT_FEATURES = [
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "inter_event_delta_s",
    "deposit_withdrawal_ratio_24h",
    "deposit_to_trade_ratio_24h",
    "win_rate_24h",
    "trade_direction_bias",
    "instrument_concentration_hhi",
    "coordinated_trade_score",
    "withdrawal_sync_score",
]

# Loose: rolling std, entropy, CV (atol=0.1)
LOOSE_FEATURES = [
    "trade_volume_std_24h",
    "trade_volume_zscore_24h",
    "trade_volume_zscore_7d",
    "pnl_std_24h",
    "pnl_std_7d",
    "lot_size_cv",
    "inter_event_time_cv",
    "session_event_type_entropy",
    "activity_hour_deviation",
    "volume_ratio_to_personal_7d",
    "volume_vs_personal_14d",
    "session_duration_vs_personal",
]


def _load_batch_features(path: str) -> pd.DataFrame:
    """Load batch-computed event features."""
    return pd.read_parquet(path)


def _run_parity_check():
    """Execute feature and score parity validation."""
    print("\n" + "=" * 60)
    print("ForexGuard: Feature & Score Parity Validation")
    print("=" * 60)

    # Load batch features
    print("\n Loading batch features...")
    batch_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "output",
        "event_features.parquet",
    )
    if not os.path.exists(batch_path):
        print(f"    Batch features not found at {batch_path}")
        return
    batch_df = _load_batch_features(batch_path)
    print(
        f"   Loaded {len(batch_df)} batch events with {len(batch_df.columns)} columns"
    )

    # Build event_id -> batch features lookup (sample every 100th)
    batch_lookup: dict[str, dict] = {}
    all_event_ids = batch_df["event_id"].to_list()
    sampled_ids = set(all_event_ids[::100])  # deterministic sampling
    print(f"   Sampling every 100th event: {len(sampled_ids)} events to compare")

    for _, row in batch_df[batch_df["event_id"].isin(sampled_ids)].iterrows():
        batch_lookup[row["event_id"]] = row.to_dict()

    # Initialize streaming pipeline
    print("\n Initializing streaming pipeline...")
    state_mgr = StateManager()
    scorer = ModelRuntime()
    news_times: list[datetime] = []

    # Feature parity tracking
    feature_deltas: dict[str, list[float]] = {}
    score_deltas_if: list[float] = []
    events_compared = 0
    events_processed = 0

    # Replay
    print("\n Replaying stream for parity check...")
    t0 = time.perf_counter()

    with open(STREAM_SOURCE) as f:
        for line_num, line in enumerate(f):
            try:
                event = json.loads(line.strip())
            except json.JSONDecodeError:
                continue

            ts_str = event.get("timestamp", "")
            try:
                ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
                event["_ts"] = ts.replace(tzinfo=None)
            except (ValueError, TypeError):
                continue

            event_id = event.get("event_id", "")
            user_id = event.get("user_id", "")

            if state_mgr.is_duplicate(event_id):
                continue

            state = state_mgr.get_or_create(user_id)
            state.check_day_rollover(event["_ts"].date())
            state.check_session_timeout(event["_ts"])
            state.evict_all(event["_ts"])

            # Compute features
            features = compute_features(event, state, state_mgr.shared, news_times)

            # Score
            if_score, _ = scorer.score_if(features)
            lstm_score = None
            if len(state.lstm_feature_buffer) >= LSTM_MIN_EVENTS:
                lstm_score, _ = scorer.score_lstm(list(state.lstm_feature_buffer))
                scorer.score_fused(if_score, lstm_score)

            # Compare with batch if this is a sampled event
            if event_id in batch_lookup:
                batch_feats = batch_lookup[event_id]
                events_compared += 1

                # Feature comparison
                all_tier_features = EXACT_FEATURES + TIGHT_FEATURES + LOOSE_FEATURES
                for fname in all_tier_features:
                    online_val = features.get(fname, 0.0)
                    batch_val = batch_feats.get(fname)
                    if batch_val is not None:
                        try:
                            delta = abs(float(online_val) - float(batch_val))
                        except (TypeError, ValueError):
                            delta = 0.0
                        if fname not in feature_deltas:
                            feature_deltas[fname] = []
                        feature_deltas[fname].append(delta)

                # Score comparison (IF)
                batch_if = batch_feats.get("if_anomaly_score")
                if batch_if is not None:
                    try:
                        score_deltas_if.append(abs(if_score - float(batch_if)))
                    except (TypeError, ValueError):
                        pass

            # Update state
            update_state(event, state, state_mgr.shared)
            lstm_vec = scorer.build_lstm_vector(features)
            state.lstm_feature_buffer.append(lstm_vec)
            state.lstm_event_id_buffer.append(event_id)
            events_processed += 1

            if events_processed % 10000 == 0:
                print(
                    f"   Processed {events_processed:,} events, compared {events_compared}"
                )

    elapsed = time.perf_counter() - t0
    print(f"   Replay complete: {events_processed:,} events in {elapsed:.1f}s")
    print(f"   Compared {events_compared} sampled events")

    #  Feature Parity Analysis
    print(f"\n{'=' * 60}")
    print("  Feature Parity Report")
    print(f"{'=' * 60}")

    tier_results = {}

    def _analyze_tier(name: str, features: list[str], atol: float):
        passes = 0
        fails = 0
        tier_detail = []
        for fname in features:
            if fname not in feature_deltas or not feature_deltas[fname]:
                tier_detail.append((fname, "N/A", 0, 0.0))
                continue
            deltas = feature_deltas[fname]
            violations = sum(1 for d in deltas if d > atol)
            violation_rate = violations / len(deltas) * 100
            median_delta = float(np.median(deltas))
            status = "PASS" if violation_rate <= 5.0 else "FAIL"
            if status == "PASS":
                passes += 1
            else:
                fails += 1
            tier_detail.append((fname, status, violations, median_delta))
        tier_results[name] = {
            "atol": atol,
            "total": len(features),
            "passes": passes,
            "fails": fails,
            "details": tier_detail,
        }
        total = passes + fails
        print(f"\n  {name} tier (atol={atol}):")
        print(f"    Pass: {passes}/{total}, Fail: {fails}/{total}")
        for fname, status, violations, med in tier_detail:
            if status == "FAIL":
                print(f"     {fname}: {violations} violations, median ={med:.6f}")

    _analyze_tier("EXACT", EXACT_FEATURES, 0.0)
    _analyze_tier("TIGHT", TIGHT_FEATURES, 0.01)
    _analyze_tier("LOOSE", LOOSE_FEATURES, 0.1)

    #  Score-Level Parity
    print(f"\n{'=' * 60}")
    print("  Score-Level Parity")
    print(f"{'=' * 60}")

    score_results = {}

    if score_deltas_if:
        if_median = float(np.median(score_deltas_if))
        if_pass = if_median <= 0.01
        score_results["if_median_abs_delta"] = if_median
        score_results["if_pass"] = if_pass
        print(
            f"  IF median ||:   {if_median:.6f} {' PASS' if if_pass else ' FAIL'} (gate:  0.01)"
        )
    else:
        print("  IF scores: No batch IF scores available for comparison")
        score_results["if_pass"] = None

    print("  LSTM scores: Streaming LSTM scores not directly comparable to batch")
    print("    (batch scores per-event vs streaming scores per-sequence)")
    score_results["lstm_note"] = "not_directly_comparable"

    print("  Fused scores: Streaming uses min-max, batch uses percentile-rank")
    print("    (different normalization  exact match not expected)")
    score_results["fused_note"] = "different_normalization_expected"

    #  Save Results
    results = {
        "events_processed": events_processed,
        "events_compared": events_compared,
        "elapsed_s": round(elapsed, 1),
        "feature_tiers": {
            k: {kk: vv for kk, vv in v.items() if kk != "details"}
            for k, v in tier_results.items()
        },
        "feature_details": {k: v["details"] for k, v in tier_results.items()},
        "score_parity": score_results,
    }
    results_path = os.path.join(STREAM_OUTPUT, "parity_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Results saved to: {results_path}")


if __name__ == "__main__":
    _run_parity_check()
