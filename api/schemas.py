from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ScoreResponse(BaseModel):
    event_id: str = Field(..., description="ID of the processed event")
    user_id: str = Field(..., description="User ID associated with the event")
    is_alert: bool = Field(
        ..., description="Whether this event triggered an anomaly alert"
    )
    severity: str = Field(
        ..., description="Severity level: none, low, medium, high, critical"
    )
    decision_path: str = Field(
        ...,
        description="Which model path triggered the decision: 'cold_if' or 'warm_fused'",
    )

    # Scores
    if_score: float = Field(..., description="Isolation Forest anomaly score")
    lstm_score: Optional[float] = Field(
        None, description="LSTM Autoencoder reconstruction error (if warm)"
    )
    fused_score: Optional[float] = Field(
        None, description="Min-max fused score (if warm)"
    )
    threshold_used: float = Field(
        ..., description="The decision threshold applied to determine alertness"
    )

    # Explainability
    top_features: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Top contributing features causing the anomaly (z-score ranking)",
    )
    risk_summary: str = Field(..., description="Human-readable risk summary")

    # System metadata
    status: str = Field("success", description="Status of the request")
    message: Optional[str] = Field(
        None,
        description="Additional system message (e.g., 'event is late', 'duplicate')",
    )


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    state_manager_initialized: bool
