"""
ForexGuard: Alert Generator.

Produces structured alerts with explainability.
Template summaries always generated. LLM enrichment for critical/high only.
"""

from __future__ import annotations

import json
import os

from .config import (
    STREAM_OUTPUT,
    GEMINI_API_KEY,
    LLM_ENABLED_SEVERITIES,
    LLM_MAX_CALLS,
)


class Alerter:
    """Generate and emit alerts."""

    def __init__(self, output_dir: str = STREAM_OUTPUT):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.alerts_path = os.path.join(output_dir, "alerts.jsonl")
        self.audit_path = os.path.join(output_dir, "audit_alerts.jsonl")
        self._alert_file = open(self.alerts_path, "w")
        self._audit_file = open(self.audit_path, "w")
        self._alert_counter = 0
        self._audit_counter = 0
        self._llm_calls = 0
        self._llm_enabled = bool(GEMINI_API_KEY)

    def emit(
        self,
        event: dict,
        if_score: float,
        lstm_score: float | None,
        fused_score: float | None,
        severity: str,
        threshold_used: float,
        if_top_features: list[dict],
        lstm_top_features: list[dict],
    ) -> dict:
        """Generate and write an alert matching the spec contract."""
        self._alert_counter += 1
        ts = event["_ts"]
        user_id = event.get("user_id", "unknown")

        alert = {
            "alert_id": f"ALT-{ts.strftime('%Y%m%d')}-{user_id}-{self._alert_counter:04d}",
            "timestamp": ts.isoformat(),
            "user_id": user_id,
            "severity": severity,
            "scores": {
                "isolation_forest": round(if_score, 6),
                "lstm_autoencoder": round(lstm_score, 6)
                if lstm_score is not None
                else None,
                "fused": round(fused_score, 6) if fused_score is not None else None,
            },
            "threshold_used": round(threshold_used, 6),
            "is_alert": True,
            "trigger_event": {
                "event_id": event.get("event_id", ""),
                "event_type": event.get("event_type", ""),
                "amount": float(event.get("amount", 0) or 0),
                "lot_size": float(event.get("lot_size", 0) or 0),
                "instrument": event.get("instrument", ""),
                "ip_address": event.get("ip_address", ""),
            },
            "top_features": (lstm_top_features or if_top_features)[:5],
            "risk_summary": self._template_summary(
                event, severity, if_top_features, lstm_top_features
            ),
        }

        # LLM enrichment for critical/high (overlays template)
        if (
            severity in LLM_ENABLED_SEVERITIES
            and self._llm_enabled
            and self._llm_calls < LLM_MAX_CALLS
        ):
            llm_summary = self._generate_risk_summary(alert)
            if llm_summary:
                alert["risk_summary"] = llm_summary

        # Route: compliance stream (medium+) vs audit stream (low)
        if severity in ("medium", "high", "critical"):
            self._alert_file.write(json.dumps(alert) + "\n")
            self._alert_file.flush()
        else:
            self._audit_file.write(json.dumps(alert) + "\n")
            self._audit_file.flush()
            self._audit_counter += 1

        return alert

    @staticmethod
    def _template_summary(
        event: dict,
        severity: str,
        if_top: list[dict],
        lstm_top: list[dict],
    ) -> str:
        """Rule-based template summary. Always generated."""
        etype = event.get("event_type", "unknown")
        user_id = event.get("user_id", "unknown")
        top = (lstm_top or if_top)[:2]
        feat_str = ", ".join(f"{f['name']}" for f in top) if top else "multiple signals"
        return f"Anomalous {etype} by {user_id} ({severity}): elevated {feat_str}"

    def _generate_risk_summary(self, alert: dict) -> str | None:
        """Generate LLM risk summary using Gemini API."""
        try:
            import google.generativeai as genai

            self._llm_calls += 1
            genai.configure(api_key=GEMINI_API_KEY)
            model = genai.GenerativeModel("gemini-2.0-flash")

            features_str = ", ".join(
                f"{f['name']}={f['value']}" for f in alert["top_features"][:3]
            )
            prompt = (
                f"You are a forex compliance analyst. Generate ONE concise sentence "
                f"describing the risk for this alert.\n"
                f"User: {alert['user_id']}\n"
                f"Event: {alert['trigger_event']['event_type']}\n"
                f"Severity: {alert['severity']}\n"
                f"Top anomalous features: {features_str}\n"
                f"Respond with ONLY the risk summary sentence, nothing else."
            )

            response = model.generate_content(prompt)
            return response.text.strip()

        except Exception:
            return None  # Template summary already in place

    @property
    def total_alerts(self) -> int:
        return self._alert_counter

    @property
    def audit_count(self) -> int:
        return self._audit_counter

    @property
    def llm_calls_made(self) -> int:
        return self._llm_calls

    def emit_audit(
        self,
        event: dict,
        if_score: float,
        lstm_score: float | None,
        fused_score: float | None,
        reason: str,
    ) -> None:
        """Write a suppressed/cooldown event to the audit stream."""
        ts = event["_ts"]
        record = {
            "timestamp": ts.isoformat(),
            "user_id": event.get("user_id", "unknown"),
            "event_id": event.get("event_id", ""),
            "event_type": event.get("event_type", ""),
            "reason": reason,
            "scores": {
                "isolation_forest": round(if_score, 6),
                "lstm_autoencoder": round(lstm_score, 6)
                if lstm_score is not None
                else None,
                "fused": round(fused_score, 6) if fused_score is not None else None,
            },
            "is_alert": False,
        }
        self._audit_file.write(json.dumps(record) + "\n")
        self._audit_file.flush()
        self._audit_counter += 1

    def close(self):
        self._alert_file.close()
        self._audit_file.close()

    def print_sample_alerts(self, n: int = 5):
        """Print last N alerts from file."""
        self._alert_file.flush()
        try:
            with open(self.alerts_path) as f:
                lines = f.readlines()
            print(f"\n Sample Alerts (last {min(n, len(lines))} of {len(lines)}):")
            for line in lines[-n:]:
                alert = json.loads(line)
                score_str = f"IF={alert['scores']['isolation_forest']:.4f}"
                if alert["scores"]["lstm_autoencoder"] is not None:
                    score_str += f", LSTM={alert['scores']['lstm_autoencoder']:.4f}"
                if alert["scores"]["fused"] is not None:
                    score_str += f", Fused={alert['scores']['fused']:.4f}"
                print(
                    f"  [{alert['severity'].upper():>8}] {alert['user_id']} "
                    f"| {alert['trigger_event']['event_type']:>12} "
                    f"| {score_str}"
                )
                if alert.get("risk_summary"):
                    print(f"            {alert['risk_summary'][:100]}")
                top = alert.get("top_features", [])[:2]
                if top:
                    feat_str = ", ".join(f"{f['name']}={f['value']}" for f in top)
                    print(f"           Features: {feat_str}")
        except Exception:
            pass
