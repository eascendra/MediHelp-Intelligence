"""ModelRouter (segment specialists) and MedihelpOrchestrator (single entry point for all predictions)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import DISCLAIMER
from .specialists import SpecialistModel

SEGMENT_LABELS = {"pediatrico": "Pediátrico (<18 años)", "obstetrico": "Obstétrico", "adulto_mayor": "Adulto mayor (≥65)",
                  "adulto": "Adulto (18-64)"}


def segment_series(df: pd.DataFrame) -> pd.Series:
    age = pd.to_numeric(df.get("age_years"), errors="coerce").fillna(40)
    fam = df.get("clinical_family", pd.Series("", index=df.index)).fillna("")
    seg = np.where(fam == "obstetrico", "obstetrico", np.where(age < 18, "pediatrico",
                                                               np.where(age >= 65, "adulto_mayor", "adulto")))
    return pd.Series(seg, index=df.index)


class ModelRouter:
    """Routes each request to a segment specialist when that specialist beat the global model on the segment's
    validation rows; otherwise to the global model. Same interface as SpecialistModel."""

    def __init__(self, global_model: SpecialistModel):
        self.global_model = global_model
        self.specialists: dict[str, SpecialistModel] = {}
        self.routing: dict[str, str] = {}
        self.decisions: dict[str, dict] = {}
        for attr in ("target", "task", "level", "classes", "threshold", "num", "cat"):
            setattr(self, attr, getattr(global_model, attr))

    @property
    def best_name(self):
        return self.global_model.best_name

    def fit_specialists(self, train: pd.DataFrame, valid: pd.DataFrame, min_rows: int = 150, min_pos: int = 15):
        g = self.global_model
        seg_tr, seg_va = segment_series(train), segment_series(valid)
        algo = g.best_name if g.best_name in ("logistic_regression", "random_forest", "xgboost", "lightgbm", "catboost",
                                              "ridge") else None
        for seg in SEGMENT_LABELS:
            tr, va = train[seg_tr == seg], valid[seg_va == seg]
            info = {"train_rows": int(len(tr)), "valid_rows": int(len(va))}
            ok = len(tr) >= min_rows and len(va) >= 20
            if ok and g.task == "binary":
                ok = tr[g.target].sum() >= min_pos and (len(tr) - tr[g.target].sum()) >= min_pos and va[g.target].nunique() == 2
            if not ok:
                info["decision"] = "global (datos insuficientes para especialista)"
                self.routing[seg] = "global"
                self.decisions[seg] = info
                continue
            sp = SpecialistModel(g.target, g.task, g.level, log_target=g.log_target, classes=g.classes, ensembles=False)
            sp.only = [algo] if algo else None
            sp.fit(tr, va)
            s_glob = g._score(g._y(va), self._raw(g, va))
            s_spec = sp._score(sp._y(va), self._raw(sp, va))
            info.update({"valid_score_global": float(s_glob), "valid_score_specialist": float(s_spec),
                         "specialist_algorithm": sp.best_name})
            if s_spec > s_glob:
                self.specialists[seg] = sp
                self.routing[seg] = "specialist"
                info["decision"] = "especialista"
            else:
                self.routing[seg] = "global"
                info["decision"] = "global (especialista no superó al global en validación)"
            self.decisions[seg] = info
        return self

    @staticmethod
    def _raw(m: SpecialistModel, df):
        from .common import prepare_X
        X = prepare_X(df, m.num, m.cat)
        return m._raw_proba(m.model, X) if m.task != "regression" else m.model.predict(X)

    def _apply(self, df, fn):
        seg = segment_series(df)
        out = None
        for s in seg.unique():
            idx = np.flatnonzero(seg.values == s)
            model = self.specialists.get(s, self.global_model) if self.routing.get(s) == "specialist" else self.global_model
            res = fn(model, df.iloc[idx])
            if out is None:
                out = [np.empty((len(df),) + np.shape(r)[1:], dtype=float) for r in (res if isinstance(res, tuple) else (res,))]
            for o, r in zip(out, res if isinstance(res, tuple) else (res,)):
                o[idx] = r
        return tuple(out) if len(out) > 1 else out[0]

    def predict_proba(self, df):
        return self._apply(df, lambda m, d: m.predict_proba(d))

    def predict_regression(self, df):
        return self._apply(df, lambda m, d: m.predict_regression(d))

    def route(self, row: dict) -> tuple[str, str]:
        seg = segment_series(pd.DataFrame([row])).iloc[0]
        return seg, self.routing.get(seg, "global")

    def evaluate(self, df):
        from .common import binary_metrics, multiclass_metrics, regression_metrics
        if self.task == "binary":
            return binary_metrics(df[self.target].astype(int), self.predict_proba(df), self.threshold)
        if self.task == "multiclass":
            d = df[df[self.target].isin(self.classes)]
            return multiclass_metrics(d[self.target].values, self.predict_proba(d), self.classes)
        p, lo, hi = self.predict_regression(df)
        return regression_metrics(df[self.target].astype(float), p, lo, hi)

    def out_of_range(self, row):
        return self.global_model.out_of_range(row)

    def summary(self):
        s = self.global_model.summary()
        s["routing"] = self.routing
        s["routing_decisions"] = self.decisions
        return s


# ======================================================================================================
ADMISSION_TASKS = ["hospitalization_required", "length_of_stay_hours", "clinically_required_unit", "readmission_within_30d"]
SNAPSHOT_TASKS = ["discharge_within_24h", "deterioration_within_24h", "icu_transfer_within_24h", "remaining_stay_hours"]
TASK_LABELS = {
    "hospitalization_required": "Requiere hospitalización", "length_of_stay_hours": "Estancia estimada (h)",
    "clinically_required_unit": "Unidad clínicamente requerida", "readmission_within_30d": "Reingreso ≤30 días",
    "discharge_within_24h": "Egreso en las próximas 24 h", "deterioration_within_24h": "Deterioro en 24 h",
    "icu_transfer_within_24h": "Traslado a UCI en 24 h", "remaining_stay_hours": "Estancia restante (h)",
    "daily_admissions": "Llegadas diarias", "future_bed_occupancy": "Ocupación futura de camas",
}
CRITICAL_VITALS = {"v_spo2": "SpO2", "v_fc": "frecuencia cardiaca", "v_pas": "presión sistólica", "v_fr": "frecuencia respiratoria"}


class MedihelpOrchestrator:
    """Single entry point: loads production models from the registry and returns predictions with uncertainty,
    warnings and model/version metadata. Decision support only - never medical advice."""

    def __init__(self, registry):
        self.registry = registry

    def _model(self, task):
        return self.registry.load(task)

    def available(self) -> dict:
        return {t: self.registry.production_version(t) for t in ADMISSION_TASKS + SNAPSHOT_TASKS}

    def _warnings(self, row: dict, model) -> list[str]:
        w = []
        miss = [lab for k, lab in CRITICAL_VITALS.items() if row.get(k) is None or (isinstance(row.get(k), float) and np.isnan(row[k]))]
        if miss:
            w.append("Faltan signos vitales críticos: " + ", ".join(miss) + " (el modelo imputa; mayor incertidumbre).")
        if not row.get("n_labs_available"):
            w.append("Sin resultados de laboratorio disponibles a la hora de observación.")
        oor = model.out_of_range(row) if model is not None else []
        if oor:
            w.append("Valores fuera del rango visto en entrenamiento: " + ", ".join(oor[:6]) + ".")
        return w

    def _one(self, task: str, df: pd.DataFrame, row: dict) -> dict | None:
        model = self._model(task)
        if model is None:
            return None
        info = self.registry.info(task) or {}
        seg, route = model.route(row) if isinstance(model, ModelRouter) else ("global", "global")
        res = {"task": task, "label": TASK_LABELS[task], "model_version": info.get("version"),
               "algorithm": info.get("algorithm"), "segment": SEGMENT_LABELS.get(seg, seg), "route": route, "warnings": []}
        if model.task == "binary":
            p = float(model.predict_proba(df)[0])
            thr = float(model.threshold)
            res.update(probability=p, threshold=thr, prediction=int(p >= thr),
                       confidence="baja" if abs(p - thr) < 0.1 else ("media" if abs(p - thr) < 0.25 else "alta"))
            if abs(p - thr) < 0.1:
                res["warnings"].append("Probabilidad cercana al umbral de decisión: alta incertidumbre.")
        elif model.task == "multiclass":
            proba = np.asarray(model.predict_proba(df))[0]
            order = np.argsort(proba)[::-1]
            res.update(prediction=model.classes[order[0]], probability=float(proba[order[0]]),
                       distribution={model.classes[i]: float(proba[i]) for i in order},
                       confidence="baja" if proba[order[0]] < 0.5 else ("media" if proba[order[0]] < 0.75 else "alta"))
            if proba[order[0]] - proba[order[1]] < 0.15:
                res["warnings"].append(f"Dos unidades con probabilidad similar: {model.classes[order[0]]} / {model.classes[order[1]]}.")
        else:
            p, lo, hi = model.predict_regression(df)
            res.update(prediction=float(p[0]), lower=float(lo[0]), upper=float(hi[0]), interval="80% (conformal)")
            if hi[0] - lo[0] > 2.5 * max(p[0], 1):
                res["warnings"].append("Intervalo de predicción amplio: estimación muy incierta.")
        return res

    def predict(self, features: dict, level: str = "admission") -> dict:
        tasks = ADMISSION_TASKS if level == "admission" else SNAPSHOT_TASKS
        df = pd.DataFrame([features])
        out = {"level": level, "disclaimer": DISCLAIMER, "results": {}, "warnings": []}
        ref = None
        for t in tasks:
            r = self._one(t, df, features)
            if r is not None:
                out["results"][t] = r
                ref = ref or self._model(t)
        out["warnings"] = self._warnings(features, ref)
        if features.get("is_pediatric"):
            out["warnings"].append("Paciente pediátrico: rangos de referencia y modelo especialista pediátrico si está disponible.")
        if level == "snapshot" and features.get("in_icu_now"):
            out["results"].pop("icu_transfer_within_24h", None)
        return out
