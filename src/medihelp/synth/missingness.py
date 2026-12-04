"""MissingnessEngine: turns ground-truth measurements into *observed* measurements.

Mechanisms (each observed row records which one produced the gap):
  * MCAR  - random loss (equipment / transcription / rejected sample), independent of everything.
  * MAR   - depends on observed covariates: night shift, weekend, low acuity ward patient, ED boarding,
            and clinical ordering criteria (labs not ordered for low-severity / unrelated families).
  * MNAR  - depends on the (unobserved) true value itself: normal temperature / GCS 15 / low pain are
            less often charted; lactate and troponin are ordered preferentially when truly abnormal;
            weight is less often measured in severe obesity.

Columns produced: is_missing, missing_reason, ordered, available_at, measurement_status.
Ground truth values are written separately (data/ground_truth) and never mixed with observed tables.
"""
from __future__ import annotations

import numpy as np

from ..catalogs.clinical import BASE_LAB_PANEL, LABS

VITAL_MNAR = {
    "temp": lambda x: ((x >= 36.0) & (x <= 37.4)) * 0.10,
    "glasgow": lambda x: (x >= 15) * 0.15,
    "dolor": lambda x: (x <= 2) * 0.12,
    "spo2": lambda x: (x >= 96) * 0.05,
}


class MissingnessEngine:
    def __init__(self, cfg: dict, rng: np.random.Generator):
        self.m = cfg["missingness"]
        self.enabled = bool(self.m.get("enabled", True))
        self.rng = rng
        self.mcar = float(self.m.get("mcar_rate", 0.03))
        self.mar = float(self.m.get("mar_strength", 1.0))
        self.mnar = float(self.m.get("mnar_strength", 1.0))
        self.turn = self.m.get("lab_turnaround_hours", {"default": 1.5})

    # ------------------------------------------------------------------ vitals
    def vitals(self, var: str, values: np.ndarray, hours_of_day: np.ndarray, weekend: np.ndarray,
               low_acuity_ward: np.ndarray, boarding: np.ndarray, severity: np.ndarray):
        n = len(values)
        if not self.enabled:
            z = np.zeros(n, dtype=bool)
            return z, np.array([""] * n, dtype=object), np.ones(n, dtype=bool)
        p_mcar = np.full(n, self.mcar)
        night = (hours_of_day < 5) | (hours_of_day >= 23)
        p_mar = self.mar * (0.06 * night + 0.04 * weekend + 0.07 * low_acuity_ward + 0.08 * boarding)
        if var == "dolor":
            p_mar = p_mar + self.mar * 0.25 * (severity > 0.75)  # not assessable in critically ill
        p_mnar = self.mnar * VITAL_MNAR[var](values) if var in VITAL_MNAR else np.zeros(n)
        p_total = 1 - (1 - p_mcar) * (1 - np.clip(p_mar, 0, 0.9)) * (1 - np.clip(p_mnar, 0, 0.9))
        miss = self.rng.uniform(size=n) < p_total
        reasons = np.array([""] * n, dtype=object)
        if miss.any():
            comp = np.vstack([p_mcar, p_mar, p_mnar]).T[miss] + 1e-12
            comp = comp / comp.sum(axis=1, keepdims=True)
            u = self.rng.uniform(size=miss.sum())
            pick = (u[:, None] > np.cumsum(comp, axis=1)).sum(axis=1)
            labels = np.array(["MCAR_perdida_aleatoria", "MAR_turno_o_baja_agudeza", "MNAR_valor_normal_no_registrado"],
                              dtype=object)
            reasons[miss] = labels[np.minimum(pick, 2)]
        ordered = np.ones(n, dtype=bool)
        return miss, reasons, ordered

    # ------------------------------------------------------------------ labs
    def lab_order(self, lab: str, true_values: np.ndarray, in_panel: bool, severity: np.ndarray,
                  is_admission_panel: np.ndarray, hospitalized: bool):
        """Returns ordered (bool), missing_reason for non-ordered rows."""
        n = len(true_values)
        reasons = np.array([""] * n, dtype=object)
        if not self.enabled:
            return np.ones(n, dtype=bool), reasons
        if in_panel:
            base = np.where(is_admission_panel, 0.97 if hospitalized else 0.78, 0.55 + 0.4 * severity)
            if lab not in BASE_LAB_PANEL:
                base = base * 0.88
        else:
            base = 0.04 + 0.25 * severity
        p_mar = np.clip(base, 0.01, 0.99)
        boost = np.zeros(n)
        if lab == "lactato":
            boost = self.mnar * 0.35 * (true_values > 2.0)
        elif lab == "troponina":
            boost = self.mnar * 0.40 * (true_values > 20)
        elif lab == "procalcitonina":
            boost = self.mnar * 0.25 * (true_values > 0.5)
        p_order = np.clip(p_mar + boost, 0, 0.995)
        if self.mar != 1.0:
            p_order = np.clip(1 - (1 - p_order) * self.mar, 0, 0.995)
        ordered = self.rng.uniform(size=n) < p_order
        not_ord = ~ordered
        if not_ord.any():
            mnar_share = np.where(boost > 0, 0.5, 0.0)
            u = self.rng.uniform(size=n)
            reasons[not_ord & (u < mnar_share)] = "MNAR_orden_dependiente_del_valor"
            reasons[not_ord & ~(u < mnar_share)] = "MAR_no_ordenado_por_criterio_clinico"
        return ordered, reasons

    def lab_result(self, lab: str, ordered: np.ndarray):
        """For ordered labs: rejection (MCAR) and turnaround time (hours)."""
        n = len(ordered)
        rej = ordered & (self.rng.uniform(size=n) < float(self.m.get("lab_rejection_rate", 0.02))) if self.enabled else \
            np.zeros(n, dtype=bool)
        med = float(self.turn.get(lab, self.turn.get("default", 1.5)))
        tat = self.rng.lognormal(np.log(med), 0.4, size=n)
        return rej, tat

    # ------------------------------------------------------------------ anthropometry
    def anthropometry(self, bmi: float, severity: float, age: float, icu: bool):
        if not self.enabled:
            return False, False, ""
        if age < 18:
            p = 0.02
            return self.rng.uniform() < p, self.rng.uniform() < p * 1.5, "MCAR_perdida_aleatoria"
        base = float(self.m.get("anthropometry_missing_base", 0.10))
        p_mar = self.mar * (0.20 * (severity > 0.7) + 0.10 * icu)
        p_mnar = self.mnar * (0.18 * (bmi >= 35))
        p_w = 1 - (1 - base) * (1 - p_mar) * (1 - p_mnar)
        miss_w = self.rng.uniform() < p_w
        miss_h = self.rng.uniform() < (p_w * 1.3)
        comps = np.array([base, p_mar, p_mnar]) + 1e-9
        reason = ["MCAR_perdida_aleatoria", "MAR_paciente_critico", "MNAR_obesidad_no_pesado"][
            self.rng.choice(3, p=comps / comps.sum())]
        return miss_w, miss_h, reason
