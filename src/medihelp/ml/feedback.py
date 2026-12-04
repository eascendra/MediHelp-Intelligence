"""FeedbackEngine: logs predictions made in the app and staff feedback; exposes validated corrections for
retraining and summary statistics for monitoring."""
from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ..schema import columns, rel_path


class FeedbackEngine:
    def __init__(self, data_dir: str | Path):
        self.d = Path(data_dir)
        self.pred_path = self.d / rel_path("prediction_snapshots")
        self.fb_path = self.d / rel_path("feedback")
        self.alert_path = self.d / rel_path("alerts")

    @staticmethod
    def _now() -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def _append(self, path: Path, table: str, row: dict) -> None:
        df = pd.DataFrame([row], columns=columns(table))
        df.to_csv(path, mode="a", header=not path.exists(), index=False, encoding="utf-8")

    # ------------------------------------------------------------------ predictions
    def log_prediction(self, admission_id: str, patient_id: str, target: str, value, proba=None, lower=None, upper=None,
                       model_name: str = "", model_version: str = "", context: dict | None = None) -> str:
        pid = f"APP-{datetime.now():%Y%m%d%H%M%S}-{uuid.uuid4().hex[:6]}"
        self._append(self.pred_path, "prediction_snapshots", {
            "prediction_id": pid, "admission_id": admission_id, "patient_id": patient_id, "predicted_at": self._now(),
            "model_name": model_name or target, "model_version": model_version, "target": target, "predicted_value": value,
            "predicted_proba": "" if proba is None else round(float(proba), 4),
            "lower_bound": "" if lower is None else round(float(lower), 2),
            "upper_bound": "" if upper is None else round(float(upper), 2), "source": "app",
            "context": json.dumps(context or {}, ensure_ascii=False, default=str)})
        return pid

    def predictions(self, source: str | None = None) -> pd.DataFrame:
        if not self.pred_path.exists():
            return pd.DataFrame(columns=columns("prediction_snapshots"))
        df = pd.read_csv(self.pred_path, low_memory=False)
        return df if source is None else df[df["source"] == source]

    # ------------------------------------------------------------------ feedback
    def record(self, prediction_id: str, admission_id: str, target: str, predicted_value, actual_value, feedback_type: str,
               user_role: str, rating: int, comment: str = "", validated: bool = True) -> str:
        if feedback_type not in ("correcta", "incorrecta", "parcialmente_correcta"):
            raise ValueError("feedback_type inválido")
        if not 1 <= int(rating) <= 5:
            raise ValueError("rating debe estar entre 1 y 5")
        fid = f"FBK-APP-{uuid.uuid4().hex[:8]}"
        self._append(self.fb_path, "feedback", {
            "feedback_id": fid, "prediction_id": prediction_id, "admission_id": admission_id, "created_at": self._now(),
            "user_role": user_role, "feedback_type": feedback_type, "target": target, "predicted_value": predicted_value,
            "actual_value": actual_value, "rating": int(rating), "comment": comment, "validated": bool(validated),
            "source": "app"})
        return fid

    def load(self) -> pd.DataFrame:
        if not self.fb_path.exists():
            return pd.DataFrame(columns=columns("feedback"))
        return pd.read_csv(self.fb_path, low_memory=False)

    def summary(self) -> pd.DataFrame:
        fb = self.load()
        if fb.empty:
            return pd.DataFrame()
        fb["is_correct"] = (fb["feedback_type"] == "correcta").astype(float)
        num = pd.to_numeric(fb["actual_value"], errors="coerce") - pd.to_numeric(fb["predicted_value"], errors="coerce")
        fb["abs_error"] = num.abs()
        g = fb.groupby(["source", "target"]).agg(n=("feedback_id", "count"), pct_correct=("is_correct", "mean"),
                                                 rating_mean=("rating", "mean"), abs_error_mean=("abs_error", "mean"),
                                                 validated=("validated", "sum"))
        return g.reset_index()

    def validated_corrections(self, target: str) -> pd.DataFrame:
        """Validated staff-reported actual values usable as label corrections (latest per admission)."""
        fb = self.load()
        if fb.empty:
            return pd.DataFrame(columns=["admission_id", "actual_value"])
        fb = fb[(fb["target"] == target) & (fb["validated"].astype(str).str.lower() == "true")]
        fb = fb.sort_values("created_at").drop_duplicates("admission_id", keep="last")
        return fb[["admission_id", "actual_value", "created_at"]]

    # ------------------------------------------------------------------ alerts acknowledgement
    def update_alert(self, alert_id: str, status: str) -> bool:
        if status not in ("activa", "atendida", "descartada"):
            raise ValueError("estado inválido")
        df = pd.read_csv(self.alert_path, low_memory=False)
        m = df["alert_id"] == alert_id
        if not m.any():
            return False
        df.loc[m, "status"] = status
        df.loc[m, "resolved_at"] = self._now() if status != "activa" else ""
        df.to_csv(self.alert_path, index=False, encoding="utf-8")
        return True

    def add_alert(self, admission_id: str, unit: str, alert_type: str, severity: str, message: str) -> str:
        aid = f"ALR-APP-{uuid.uuid4().hex[:8]}"
        self._append(self.alert_path, "alerts", {"alert_id": aid, "created_at": self._now(), "admission_id": admission_id,
                                                 "unit": unit, "alert_type": alert_type, "severity": severity,
                                                 "message": message, "source": "app", "status": "activa", "resolved_at": ""})
        return aid
