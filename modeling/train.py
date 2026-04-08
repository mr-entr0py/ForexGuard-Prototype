"""
ForexGuard: Training Orchestrator.

Runs the full modeling pipeline:
1. Load and preprocess data
2. Train Isolation Forest
3. Train LSTM Autoencoder
4. Evaluate both models + ensemble
5. Log everything to MLflow

Usage:
    python -m modeling.train
"""

import os
import json
import time
import numpy as np
import polars as pl
import joblib
import mlflow

from .config import (
    ARTIFACTS_DIR,
    TAU_OPS_PERCENTILE,
    IF_THRESHOLD_PERCENTILES,
    MLFLOW_EXPERIMENT,
    TRAIN_DAYS,
    VAL_DAYS,
    TEST_DAYS,
    LSTM_PARAMS,
    IF_PARAMS,
    FUSION_WEIGHTS,
)
from .preprocessing import (
    load_data,
    get_simulation_start,
    prepare_if_data,
    prepare_lstm_data,
    align_labels_user_day,
    align_labels_event,
    save_feature_list,
    add_day_offset,
    split_by_days,
)
from .isolation_forest import (
    train_isolation_forest,
    score_isolation_forest,
    save_if_model,
)
from .lstm_autoencoder import (
    train_lstm_autoencoder,
    score_lstm_sequences,
    save_lstm_model,
)
from .evaluate import (
    compute_metrics,
    find_optimal_threshold,
    per_archetype_metrics,
    episode_recall,
    alert_volume_at_thresholds,
    print_metrics_table,
)
from .fusion import fuse_scores


def run():
    """Execute the full training pipeline."""
    t0 = time.time()
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    print("=" * 60)
    print("ForexGuard: Model Training Pipeline")
    print("=" * 60)

    #  Step 1: Load data
    print("\n Loading data...")
    uw, events, labels = load_data()
    start_date = get_simulation_start(events)
    print(f"   Simulation start: {start_date}")
    print(f"   User-window: {uw.shape}, Events: {events.shape}, Labels: {labels.shape}")

    #  Step 2: Setup MLflow
    print("\n Setting up MLflow...")
    mlflow.set_tracking_uri(f"file://{os.path.abspath('mlruns')}")
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    #
    # ISOLATION FOREST
    #
    with mlflow.start_run(run_name="isolation_forest"):
        print("\n" + "=" * 60)
        print(" Isolation Forest")
        print("=" * 60)

        # Prepare data
        print("\n  Preparing IF data...")
        feature_cols, X_train, X_val, X_test, meta_train, meta_val, meta_test = (
            prepare_if_data(uw, start_date)
        )
        print(f"   Features: {len(feature_cols)}")
        print(f"   Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

        save_feature_list(feature_cols, "if")
        mlflow.log_param("n_features", len(feature_cols))
        mlflow.log_param("train_shape", str(X_train.shape))
        for k, v in IF_PARAMS.items():
            mlflow.log_param(f"if_{k}", v)

        # Train
        print("\n Training...")
        model_if = train_isolation_forest(X_train)

        # Score all splits
        scores_train = score_isolation_forest(model_if, X_train)
        scores_val = score_isolation_forest(model_if, X_val)
        scores_test = score_isolation_forest(model_if, X_test)

        # Label alignment
        print("\n Aligning labels...")
        user_day_labels = align_labels_user_day(labels, start_date)

        # Merge labels into validation and test metadata
        y_val, types_val, episodes_val = _align_if_labels(meta_val, user_day_labels)
        y_test, types_test, episodes_test = _align_if_labels(meta_test, user_day_labels)

        # Threshold: label-free operational
        tau_ops = float(np.percentile(scores_train, TAU_OPS_PERCENTILE))
        print(f"   τ_ops (p{TAU_OPS_PERCENTILE}): {tau_ops:.6f}")

        # Threshold: label-informed benchmark (on validation)
        tau_bench, best_f1_val = find_optimal_threshold(y_val, scores_val)
        print(f"   τ_bench (F1-optimal on val): {tau_bench:.6f}  F1={best_f1_val:.3f}")

        # Evaluate on TEST with τ_bench
        preds_test = (scores_test >= tau_bench).astype(int)
        metrics_test = compute_metrics(y_test, preds_test, scores_test)
        archetype_test = per_archetype_metrics(y_test, preds_test, types_test)
        episode_test = episode_recall(preds_test, episodes_test)

        print_metrics_table(
            "IF: Test Set (τ_bench)", metrics_test, archetype_test, episode_test
        )

        # Also evaluate with τ_ops
        preds_test_ops = (scores_test >= tau_ops).astype(int)
        metrics_test_ops = compute_metrics(y_test, preds_test_ops, scores_test)
        print(
            f"\n   IF: Test Set (τ_ops): F1={metrics_test_ops['f1']:.3f}, "
            f"P={metrics_test_ops['precision']:.3f}, R={metrics_test_ops['recall']:.3f}"
        )

        # Alert volume analysis
        alert_volume_at_thresholds(
            scores_test,
            IF_THRESHOLD_PERCENTILES,
            n_days=TEST_DAYS[1] - TEST_DAYS[0] + 1,
        )

        # Log to MLflow
        for k, v in metrics_test.items():
            mlflow.log_metric(f"test_{k}", v)
        mlflow.log_metric("test_episode_recall", episode_test["episode_recall"])
        mlflow.log_metric("tau_ops", tau_ops)
        mlflow.log_metric("tau_bench", tau_bench)

        # Save artifacts
        if_path = save_if_model(model_if)
        mlflow.log_artifact(if_path)

        # Save evaluation report as JSON artifact
        eval_report_if = {
            "model": "isolation_forest",
            "thresholds": {"tau_ops": tau_ops, "tau_bench": tau_bench},
            "test_metrics": metrics_test,
            "test_archetype_metrics": archetype_test,
            "test_episode_metrics": episode_test,
        }
        eval_report_path = os.path.join(ARTIFACTS_DIR, "eval_report_if.json")
        with open(eval_report_path, "w") as f:
            json.dump(eval_report_if, f, indent=2)
        mlflow.log_artifact(eval_report_path)

        # Store IF scores for fusion
        if_scores_all = {
            "train": (scores_train, meta_train),
            "val": (scores_val, meta_val),
            "test": (scores_test, meta_test),
        }
        if_thresholds = {"tau_ops": tau_ops, "tau_bench": tau_bench}

    #
    # LSTM AUTOENCODER
    #
    with mlflow.start_run(run_name="lstm_autoencoder"):
        print("\n" + "=" * 60)
        print(" LSTM Autoencoder")
        print("=" * 60)

        # Prepare data
        print("\n  Preparing LSTM data...")
        scaler, lstm_feat_cols, seqs_train, seqs_val, seqs_test = prepare_lstm_data(
            events, start_date
        )
        input_dim = len(lstm_feat_cols)
        print(f"   Features: {input_dim}")

        save_feature_list(lstm_feat_cols, "lstm")
        mlflow.log_param("n_features", input_dim)
        mlflow.log_param("seq_len", LSTM_PARAMS["seq_len"])
        mlflow.log_param("stride", LSTM_PARAMS["stride"])
        mlflow.log_param("n_train_seqs", len(seqs_train))
        for k, v in LSTM_PARAMS.items():
            if k != "input_dim":
                mlflow.log_param(f"lstm_{k}", v)

        # Train
        print("\n Training...")
        model_lstm = train_lstm_autoencoder(seqs_train, seqs_val, input_dim)

        # Score val and test
        print("\n Scoring...")
        event_scores_val = score_lstm_sequences(model_lstm, seqs_val)
        event_scores_test = score_lstm_sequences(model_lstm, seqs_test)
        # Also score train for threshold estimation
        event_scores_train = score_lstm_sequences(model_lstm, seqs_train)

        print(
            f"   Scored events: train: {len(event_scores_train):,}, "
            f"val: {len(event_scores_val):,}, test: {len(event_scores_test):,}"
        )

        # Label alignment (event-level)
        label_lookup = align_labels_event(labels)

        # Build aligned arrays for val
        y_val_lstm, scores_val_lstm, types_val_lstm, eps_val_lstm = _align_lstm_labels(
            event_scores_val, label_lookup
        )
        y_test_lstm, scores_test_lstm, types_test_lstm, eps_test_lstm = (
            _align_lstm_labels(event_scores_test, label_lookup)
        )

        # Thresholds
        train_scores_arr = np.array(list(event_scores_train.values()))
        tau_ops_lstm = float(np.percentile(train_scores_arr, TAU_OPS_PERCENTILE))
        print(f"   τ_ops (p{TAU_OPS_PERCENTILE}): {tau_ops_lstm:.6f}")

        tau_bench_lstm, best_f1_val_lstm = find_optimal_threshold(
            y_val_lstm, scores_val_lstm
        )
        print(
            f"   τ_bench (F1-optimal on val): {tau_bench_lstm:.6f}  F1={best_f1_val_lstm:.3f}"
        )

        # Evaluate on TEST with τ_bench
        preds_test_lstm = (scores_test_lstm >= tau_bench_lstm).astype(int)
        metrics_test_lstm = compute_metrics(
            y_test_lstm, preds_test_lstm, scores_test_lstm
        )
        archetype_test_lstm = per_archetype_metrics(
            y_test_lstm, preds_test_lstm, types_test_lstm
        )
        episode_test_lstm = episode_recall(preds_test_lstm, eps_test_lstm)

        print_metrics_table(
            "LSTM-AE: Test Set (τ_bench)",
            metrics_test_lstm,
            archetype_test_lstm,
            episode_test_lstm,
        )

        # Also evaluate with τ_ops
        preds_test_lstm_ops = (scores_test_lstm >= tau_ops_lstm).astype(int)
        metrics_test_lstm_ops = compute_metrics(
            y_test_lstm, preds_test_lstm_ops, scores_test_lstm
        )
        print(
            f"\n   LSTM-AE: Test Set (τ_ops): F1={metrics_test_lstm_ops['f1']:.3f}, "
            f"P={metrics_test_lstm_ops['precision']:.3f}, R={metrics_test_lstm_ops['recall']:.3f}"
        )

        # Log to MLflow
        for k, v in metrics_test_lstm.items():
            mlflow.log_metric(f"test_{k}", v)
        mlflow.log_metric("test_episode_recall", episode_test_lstm["episode_recall"])
        mlflow.log_metric("tau_ops", tau_ops_lstm)
        mlflow.log_metric("tau_bench", tau_bench_lstm)

        # Save artifacts
        lstm_path = save_lstm_model(model_lstm)
        scaler_path = os.path.join(ARTIFACTS_DIR, "scaler.joblib")
        joblib.dump(scaler, scaler_path)
        mlflow.log_artifact(lstm_path)
        mlflow.log_artifact(scaler_path)

        # Save evaluation report as JSON artifact
        eval_report_lstm = {
            "model": "lstm_autoencoder",
            "thresholds": {"tau_ops": tau_ops_lstm, "tau_bench": tau_bench_lstm},
            "test_metrics": metrics_test_lstm,
            "test_archetype_metrics": archetype_test_lstm,
            "test_episode_metrics": episode_test_lstm,
        }
        eval_report_path = os.path.join(ARTIFACTS_DIR, "eval_report_lstm.json")
        with open(eval_report_path, "w") as f:
            json.dump(eval_report_lstm, f, indent=2)
        mlflow.log_artifact(eval_report_path)

        lstm_thresholds = {"tau_ops": tau_ops_lstm, "tau_bench": tau_bench_lstm}

    #
    # ENSEMBLE FUSION
    #
    with mlflow.start_run(run_name="ensemble"):
        print("\n" + "=" * 60)
        print(" Score Fusion (Ensemble)")
        print("=" * 60)

        # Build aligned arrays for VALIDATION (threshold tuning)
        if_scores_val_dict = _build_if_score_dict(
            if_scores_all["val"][0], if_scores_all["val"][1]
        )
        fused_val = _build_fusion_arrays(
            if_scores_val_dict,
            event_scores_val,
            label_lookup,
            events,
            start_date,
            VAL_DAYS,
        )

        # Build aligned arrays for TEST (final evaluation)
        if_scores_test_dict = _build_if_score_dict(
            if_scores_all["test"][0], if_scores_all["test"][1]
        )
        fused_test = _build_fusion_arrays(
            if_scores_test_dict,
            event_scores_test,
            label_lookup,
            events,
            start_date,
            TEST_DAYS,
        )

        # Build aligned arrays for TRAIN (operational threshold)
        if_scores_train_dict = _build_if_score_dict(
            if_scores_all["train"][0], if_scores_all["train"][1]
        )
        fused_train = _build_fusion_arrays(
            if_scores_train_dict,
            event_scores_train,
            label_lookup,
            events,
            start_date,
            TRAIN_DAYS,
        )

        if fused_val is not None and fused_test is not None:
            y_val_f, if_val_f, lstm_val_f, types_val_f, eps_val_f = fused_val
            y_test_f, if_test_f, lstm_test_f, types_test_f, eps_test_f = fused_test

            # Fuse scores separately for each split
            fused_scores_val = fuse_scores(if_val_f, lstm_val_f)
            fused_scores_test = fuse_scores(if_test_f, lstm_test_f)

            # τ_ops from training distribution (label-free)
            if fused_train is not None:
                _, if_train_f, lstm_train_f, _, _ = fused_train
                fused_scores_train = fuse_scores(if_train_f, lstm_train_f)
                tau_ops_fused = float(
                    np.percentile(fused_scores_train, TAU_OPS_PERCENTILE)
                )
            else:
                tau_ops_fused = float(
                    np.percentile(fused_scores_val, TAU_OPS_PERCENTILE)
                )

            # τ_bench from VALIDATION only (label-informed)
            tau_bench_fused, best_f1_val_f = find_optimal_threshold(
                y_val_f, fused_scores_val
            )
            print(f"   τ_ops (from train): {tau_ops_fused:.6f}")
            print(
                f"   τ_bench (F1-optimal on val): {tau_bench_fused:.6f}  F1={best_f1_val_f:.3f}"
            )

            # Evaluate on TEST with τ_bench (clean: threshold from val only)
            preds_fused = (fused_scores_test >= tau_bench_fused).astype(int)
            metrics_fused = compute_metrics(y_test_f, preds_fused, fused_scores_test)
            archetype_fused = per_archetype_metrics(y_test_f, preds_fused, types_test_f)
            episode_fused = episode_recall(preds_fused, eps_test_f)

            print_metrics_table(
                "Ensemble: Test Set (τ_bench from val)",
                metrics_fused,
                archetype_fused,
                episode_fused,
            )

            for k, v in metrics_fused.items():
                mlflow.log_metric(f"test_{k}", v)
            mlflow.log_metric("test_episode_recall", episode_fused["episode_recall"])

            fused_data = True  # flag for threshold saving
        else:
            print("    Could not align scores for fusion")
            fused_data = None

    #
    # COMBINED VAL+TEST EVALUATION
    #
    print("\n" + "=" * 60)
    print(" Combined Val+Test Evaluation (full archetype coverage)")
    print("=" * 60)

    # IF: combine val+test
    y_combined_if = np.concatenate([y_val, y_test])
    scores_combined_if = np.concatenate([scores_val, scores_test])
    types_combined_if = types_val + types_test
    eps_combined_if = episodes_val + episodes_test

    preds_combined_if = (scores_combined_if >= tau_bench).astype(int)
    metrics_combined_if = compute_metrics(
        y_combined_if, preds_combined_if, scores_combined_if
    )
    archetype_combined_if = per_archetype_metrics(
        y_combined_if, preds_combined_if, types_combined_if
    )
    episode_combined_if = episode_recall(preds_combined_if, eps_combined_if)
    print_metrics_table(
        "IF: Val+Test Combined (τ_bench)",
        metrics_combined_if,
        archetype_combined_if,
        episode_combined_if,
    )

    # LSTM: combine val+test
    y_combined_lstm = np.concatenate([y_val_lstm, y_test_lstm])
    scores_combined_lstm = np.concatenate([scores_val_lstm, scores_test_lstm])
    types_combined_lstm = types_val_lstm + types_test_lstm
    eps_combined_lstm = eps_val_lstm + eps_test_lstm

    preds_combined_lstm = (scores_combined_lstm >= tau_bench_lstm).astype(int)
    metrics_combined_lstm = compute_metrics(
        y_combined_lstm, preds_combined_lstm, scores_combined_lstm
    )
    archetype_combined_lstm = per_archetype_metrics(
        y_combined_lstm, preds_combined_lstm, types_combined_lstm
    )
    episode_combined_lstm = episode_recall(preds_combined_lstm, eps_combined_lstm)
    print_metrics_table(
        "LSTM-AE: Val+Test Combined (τ_bench)",
        metrics_combined_lstm,
        archetype_combined_lstm,
        episode_combined_lstm,
    )

    # Side-by-side archetype comparison
    print(f"\n{'=' * 78}")
    print("  Per-Archetype Model Comparison (Val+Test, τ_bench)")
    print(f"{'=' * 78}")
    all_archetypes = sorted(
        set(list(archetype_combined_if.keys()) + list(archetype_combined_lstm.keys()))
    )
    print(
        f"  {'Archetype':<20} {'IF F1':>7} {'IF Rec':>7} {'LSTM F1':>8} {'LSTM Rec':>9} {'Winner':>8}"
    )
    print(f"  {'-' * 59}")
    for atype in all_archetypes:
        if_f = archetype_combined_if.get(atype, {}).get("f1", 0.0)
        if_r = archetype_combined_if.get(atype, {}).get("recall", 0.0)
        lstm_f = archetype_combined_lstm.get(atype, {}).get("f1", 0.0)
        lstm_r = archetype_combined_lstm.get(atype, {}).get("recall", 0.0)
        winner = "IF" if if_f > lstm_f else ("LSTM" if lstm_f > if_f else "TIE")
        print(
            f"  {atype:<20} {if_f:>7.3f} {if_r:>7.3f} {lstm_f:>8.3f} {lstm_r:>9.3f} {winner:>8}"
        )

    #
    # SAVE ENRICHED THRESHOLDS
    #
    print("\n Saving enriched thresholds...")

    # IF: score distribution stats + per-feature training stats
    if_p95, if_p99, if_p995 = [
        float(v) for v in np.percentile(scores_train, [95, 99, 99.5])
    ]
    if_feature_means = X_train.mean(axis=0)
    if_feature_stds = X_train.std(axis=0)
    if_feature_stats = {
        name: {"mean": float(if_feature_means[i]), "std": float(if_feature_stds[i])}
        for i, name in enumerate(feature_cols)
    }

    if_enriched = {
        **if_thresholds,
        "score_min": float(scores_train.min()),
        "score_max": float(scores_train.max()),
        "p95": if_p95,
        "p99": if_p99,
        "p995": if_p995,
        "feature_stats": if_feature_stats,
    }

    # LSTM: score distribution stats
    lstm_p95, lstm_p99, lstm_p995 = [
        float(v) for v in np.percentile(train_scores_arr, [95, 99, 99.5])
    ]

    lstm_enriched = {
        **lstm_thresholds,
        "score_min": float(train_scores_arr.min()),
        "score_max": float(train_scores_arr.max()),
        "p95": lstm_p95,
        "p99": lstm_p99,
        "p995": lstm_p995,
    }

    thresholds = {
        "isolation_forest": if_enriched,
        "lstm_autoencoder": lstm_enriched,
        "fusion_weights": list(FUSION_WEIGHTS),
    }

    # Ensemble: dual thresholds (rank-based for batch, min-max for streaming)
    if fused_data is not None:
        if_min_t = float(scores_train.min())
        if_max_t = float(scores_train.max())
        lstm_min_t = float(train_scores_arr.min())
        lstm_max_t = float(train_scores_arr.max())

        # Min-max fused scores on TRAINING (for tau_ops_streaming + severity percentiles)
        _, if_train_f_mm, lstm_train_f_mm, _, _ = fused_train
        if_norm_mm_t = np.clip(
            (if_train_f_mm - if_min_t) / (if_max_t - if_min_t + 1e-9), 0, 1
        )
        lstm_norm_mm_t = np.clip(
            (lstm_train_f_mm - lstm_min_t) / (lstm_max_t - lstm_min_t + 1e-9), 0, 1
        )
        w_if, w_lstm = FUSION_WEIGHTS
        fused_mm_train = w_if * if_norm_mm_t + w_lstm * lstm_norm_mm_t

        tau_ops_streaming = float(np.percentile(fused_mm_train, TAU_OPS_PERCENTILE))
        fused_p95, fused_p99, fused_p995 = [
            float(v) for v in np.percentile(fused_mm_train, [95, 99, 99.5])
        ]

        # Min-max fused scores on VALIDATION (for tau_bench_streaming via F1-optimal)
        if_norm_mm_v = np.clip(
            (if_val_f - if_min_t) / (if_max_t - if_min_t + 1e-9), 0, 1
        )
        lstm_norm_mm_v = np.clip(
            (lstm_val_f - lstm_min_t) / (lstm_max_t - lstm_min_t + 1e-9), 0, 1
        )
        fused_mm_val = w_if * if_norm_mm_v + w_lstm * lstm_norm_mm_v

        tau_bench_streaming, f1_streaming = find_optimal_threshold(
            y_val_f, fused_mm_val
        )

        print(f"   Ensemble (rank):  τ_bench={tau_bench_fused:.6f}")
        print(
            f"   Ensemble (minmax): τ_bench_streaming={tau_bench_streaming:.6f}  F1={f1_streaming:.3f}"
        )

        thresholds["ensemble"] = {
            "tau_bench_rank": float(tau_bench_fused),
            "tau_ops": float(tau_ops_fused),
            "tau_bench_streaming": float(tau_bench_streaming),
            "tau_ops_streaming": float(tau_ops_streaming),
            "score_min": float(fused_mm_train.min()),
            "score_max": float(fused_mm_train.max()),
            "p95": fused_p95,
            "p99": fused_p99,
            "p995": fused_p995,
        }

    thresh_path = os.path.join(ARTIFACTS_DIR, "thresholds.json")
    with open(thresh_path, "w") as f:
        json.dump(thresholds, f, indent=2)
    print(f"    Enriched thresholds saved ({len(if_feature_stats)} IF feature stats)")

    elapsed = time.time() - t0
    print(f"\n  Total training time: {elapsed:.1f}s")
    print(" Model training complete!")
    print(f"   Artifacts saved to: {ARTIFACTS_DIR}/")
    print("   MLflow tracking: mlruns/")


#
# Helper functions
#


def _align_if_labels(
    meta: pl.DataFrame,
    user_day_labels: pl.DataFrame,
) -> tuple[np.ndarray, list, list]:
    """Align IF metadata with user-day labels."""
    # Join meta with labels on (user_id, window_date)
    meta_with_date = meta.with_columns(
        pl.col("window_date").cast(pl.Date).alias("window_date")
    )
    user_day_labels_cast = user_day_labels.with_columns(
        pl.col("window_date").cast(pl.Date).alias("window_date")
    )

    joined = meta_with_date.join(
        user_day_labels_cast,
        on=["user_id", "window_date"],
        how="left",
    )

    y = joined["is_anomaly"].fill_null(False).to_numpy().astype(int)
    types = joined["anomaly_type"].to_list()
    episodes = joined["episode_id"].to_list()

    return y, types, episodes


def _align_lstm_labels(
    event_scores: dict[str, float],
    label_lookup: dict,
) -> tuple[np.ndarray, np.ndarray, list, list]:
    """Align LSTM event scores with labels."""
    y_true = []
    scores = []
    types = []
    episodes = []

    for eid, score in event_scores.items():
        if eid in label_lookup:
            label = label_lookup[eid]
            y_true.append(int(label["is_anomaly"]))
            scores.append(score)
            types.append(label["anomaly_type"])
            episodes.append(label["episode_id"])

    return np.array(y_true), np.array(scores), types, episodes


def _build_if_score_dict(
    scores: np.ndarray,
    meta: pl.DataFrame,
) -> dict[tuple[str, str], float]:
    """Build (user_id, date_str) -> score dict for IF."""
    result = {}
    user_ids = meta["user_id"].to_list()
    dates = meta["window_date"].to_list()
    for i in range(len(scores)):
        key = (user_ids[i], str(dates[i]))
        result[key] = float(scores[i])
    return result


def _build_fusion_arrays(
    if_scores_dict: dict,
    lstm_scores_dict: dict,
    label_lookup: dict,
    events: pl.DataFrame,
    start_date,
    day_range: tuple,
) -> tuple | None:
    """Build aligned arrays for fusion on test events."""
    events_with_offset = add_day_offset(events, "timestamp", start_date)
    test_events = split_by_days(events_with_offset, day_range)

    y_list = []
    if_list = []
    lstm_list = []
    types_list = []
    eps_list = []

    for row in test_events.select(["event_id", "user_id", "timestamp"]).iter_rows(
        named=True
    ):
        eid = row["event_id"]
        uid = row["user_id"]
        dt = str(row["timestamp"].date())
        key = (uid, dt)

        if eid in lstm_scores_dict and key in if_scores_dict:
            if_list.append(if_scores_dict[key])
            lstm_list.append(lstm_scores_dict[eid])

            if eid in label_lookup:
                label = label_lookup[eid]
                y_list.append(int(label["is_anomaly"]))
                types_list.append(label["anomaly_type"])
                eps_list.append(label["episode_id"])
            else:
                y_list.append(0)
                types_list.append(None)
                eps_list.append(None)

    if len(y_list) == 0:
        return None

    return (
        np.array(y_list),
        np.array(if_list),
        np.array(lstm_list),
        types_list,
        eps_list,
    )


if __name__ == "__main__":
    run()
