import os
from fastapi import FastAPI, HTTPException
from datetime import datetime
from typing import Dict, Any

from .schemas import ScoreResponse, HealthResponse
from streaming.state import StateManager
from streaming.scorer import ModelRuntime
from streaming.online_features import compute_features, update_state
from streaming.config import LSTM_MIN_EVENTS, EVENT_TYPE_MAP
from streaming.alerter import Alerter

app = FastAPI(
    title="ForexGuard Real-Time Anomaly API",
    description="Scores trading and portal events in real-time.",
    version="1.0.0",
)

state_mgr = None
scorer = None
alerter = None
news_times = []


@app.on_event("startup")
def startup_event():
    global state_mgr, scorer, alerter
    state_mgr = StateManager()
    scorer = ModelRuntime()
    alerter = Alerter()  # Used for severity gating and templates

    # Pre-load news context if available
    try:
        import pandas as pd

        # Resolve path relative to streaming artifacts or project root
        news_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "output", "news_calendar.csv"
        )
        if os.path.exists(news_path):
            df = pd.read_csv(news_path)
            df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
            news_times.extend(df["timestamp"].tolist())
    except Exception as e:
        print(f"News calendar not loaded: {e}")


@app.get("/health", response_model=HealthResponse)
def health_check():
    return HealthResponse(
        status="ok",
        models_loaded=scorer is not None,
        state_manager_initialized=state_mgr is not None,
    )


@app.post("/score", response_model=ScoreResponse)
def score_event(event: Dict[str, Any]):
    global state_mgr, scorer, alerter

    # 1. Parsing & Validation
    event_id = event.get("event_id")
    user_id = event.get("user_id")
    if not event_id or not user_id:
        raise HTTPException(status_code=400, detail="Missing event_id or user_id")

    ts_str = event.get("timestamp", "")
    try:
        ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
        event["_ts"] = ts.replace(tzinfo=None)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid ISO timestamp format")

    if event.get("event_type") not in EVENT_TYPE_MAP:
        raise HTTPException(
            status_code=400, detail=f"Unknown event_type {event.get('event_type')}"
        )

    # 2. Duplicate Check
    if state_mgr.is_duplicate(event_id):
        return ScoreResponse(
            event_id=event_id,
            user_id=user_id,
            is_alert=False,
            severity="none",
            decision_path="none",
            if_score=0.0,
            threshold_used=0.0,
            status="duplicate_dropped",
            message="Event ID already processed",
        )

    # 3. State Setup
    state = state_mgr.get_or_create(user_id)
    state.check_day_rollover(event["_ts"].date())
    state.check_session_timeout(event["_ts"])
    state.evict_all(event["_ts"])

    # 4. Compute Features
    features = compute_features(event, state, state_mgr.shared, news_times)

    # 5. Score
    if_score, top_if = scorer.score_if(features)

    lstm_score = None
    fused_score = None
    lstm_top = None

    # Warm path?
    if len(state.lstm_feature_buffer) >= LSTM_MIN_EVENTS:
        lstm_score, lstm_top = scorer.score_lstm(list(state.lstm_feature_buffer))
        fused_score = scorer.score_fused(if_score, lstm_score)

    # Thresholds
    threshold_used = (
        scorer._fused_tau_bench if fused_score is not None else scorer._if_tau_bench
    )
    final_score = fused_score if fused_score is not None else if_score
    decision_path = "warm_fused" if fused_score is not None else "cold_if"

    # 6. Severity & Alert checks
    severity = scorer.get_severity(if_score, lstm_score, fused_score)
    is_alert = final_score >= threshold_used

    risk_summary = ""
    top_features_clean = []

    if is_alert:
        # Get top features based on decision path
        top_features = lstm_top if fused_score is not None else top_if
        # Convert np.float32 to python float for pydantic
        top_features_clean = [
            {"name": f["name"], "value": float(f["value"])} for f in top_features
        ]
        risk_summary = alerter._template_summary(event, severity, top_if, lstm_top)

    # 7. Update State
    update_state(event, state, state_mgr.shared)
    lstm_vec = scorer.build_lstm_vector(features)
    state.lstm_feature_buffer.append(lstm_vec)
    state.lstm_event_id_buffer.append(event_id)

    # 8. Return
    return ScoreResponse(
        event_id=event_id,
        user_id=user_id,
        is_alert=is_alert,
        severity=severity,
        decision_path=decision_path,
        if_score=float(if_score),
        lstm_score=float(lstm_score) if lstm_score is not None else None,
        fused_score=float(fused_score) if fused_score is not None else None,
        threshold_used=float(threshold_used),
        top_features=top_features_clean,
        risk_summary=risk_summary,
        status="success",
    )
