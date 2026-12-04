"""RetrainingEngine (champion/challenger with drift + performance triggers), IncrementalLearner (River when
installed, scikit-learn ``partial_fit`` otherwise) and a month-by-month continuous-learning simulation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import (HAS_RIVER, binary_metrics, clean_float, feature_lists, load_admission_dataset,
                     load_snapshot_dataset, temporal_split)
from .drift import DriftDetector
from .feedback import FeedbackEngine
from .registry import ModelRegistry
from .specialists import SpecialistModel
from .tasks import TASK_SPECS, task_frame


def _time_col(level):
    return "snapshot_time" if level == "snapshot" else "observation_time"


class RetrainingEngine:
    def __init__(self, data_dir, models_dir, registry: ModelRegistry | None = None):
        self.data_dir = Path(data_dir)
        self.registry = registry or ModelRegistry(models_dir, data_dir)
        self.feedback = FeedbackEngine(data_dir)

    def dataset(self, task: str, as_of: pd.Timestamp | None = None) -> pd.DataFrame:
        spec = TASK_SPECS[task]
        df = load_snapshot_dataset(self.data_dir) if spec["level"] == "snapshot" else load_admission_dataset(self.data_dir)
        if spec["level"] == "admission":
            corr = self.feedback.validated_corrections(task)
            corr = corr[corr["admission_id"].isin(df["admission_id"])]
            if len(corr):
                mapping = dict(zip(corr["admission_id"], corr["actual_value"]))
                fix = df["admission_id"].map(mapping)
                if spec["task"] in ("binary",):
                    fix = pd.to_numeric(fix, errors="coerce")
                elif spec["task"] == "regression":
                    fix = pd.to_numeric(fix, errors="coerce")
                df[task] = fix.where(fix.notna(), df[task])
        df = task_frame(task, df)
        if as_of is not None:
            avail = pd.to_datetime(df.get("label_available_at"), errors="coerce")
            df = df[(pd.to_datetime(df[_time_col(spec["level"])]) <= as_of) & (avail.isna() | (avail <= as_of))]
        return df

    def should_retrain(self, drift_summary: dict | None, perf: dict | None, n_new_labels: int,
                       min_new_labels: int = 50) -> tuple[bool, list[str]]:
        reasons = []
        if drift_summary and drift_summary.get("drift_detected"):
            reasons.append(f"deriva de variables ({drift_summary['n_high']} con PSI alto)")
        if perf and perf.get("degraded"):
            reasons.append(f"degradación de desempeño ({perf['delta']:+.3f})")
        if n_new_labels >= min_new_labels:
            reasons.append(f"{n_new_labels} etiquetas nuevas disponibles")
        return bool(reasons), reasons

    def retrain(self, task: str, as_of: pd.Timestamp | None = None, promote_if_better: bool = True,
                fast: bool = False) -> dict:
        spec = TASK_SPECS[task]
        df = self.dataset(task, as_of).copy()
        tc = _time_col(spec["level"])
        df["_rk"] = pd.to_datetime(df[tc]).rank(method="first") / len(df)
        hold = df[df["_rk"] > 0.8]
        rest = df[df["_rk"] <= 0.8].copy()
        rest["_s"] = temporal_split(pd.to_datetime(rest[tc]), 0.85, 0.15).values
        model = SpecialistModel(task, spec["task"], spec["level"], log_target=spec.get("log_target", False),
                                classes=spec.get("classes"), ensembles=not fast)
        if fast:
            model.only = ["logistic_regression", "lightgbm", "ridge"]
        model.fit(rest[rest["_s"] == "train"], rest[rest["_s"] == "valid"])
        chall = model.evaluate(hold)
        champion = self.registry.load(task)
        champ = champion.evaluate(hold) if champion is not None else None
        pm = spec["primary"]
        better = champ is None or ((chall[pm] > champ[pm]) if spec["higher_is_better"] else (chall[pm] < champ[pm]))
        stage = "production" if (better and promote_if_better) else "staging"
        version = self.registry.register(task, model, chall, model.best_name, len(rest), stage=stage, primary_metric=pm,
                                         notes=f"reentrenamiento champion/challenger; holdout reciente n={len(hold)}")
        return clean_float({"task": task, "challenger_version": version, "challenger": chall, "champion": champ,
                            "promoted": stage == "production", "holdout_rows": len(hold), "train_rows": len(rest),
                            "primary_metric": pm})


# ======================================================================================================
class IncrementalLearner:
    """Online logistic model for ``hospitalization_required`` evaluated prequentially (test-then-train)."""

    def __init__(self, backend: str | None = None):
        self.backend = backend or ("river" if HAS_RIVER else "sklearn")
        self.num, self.cat = feature_lists("admission")
        self.cat = ["clinical_family", "admission_type", "arrival_mode", "age_group"]
        if self.backend == "river":
            from river import compose, linear_model, optim, preprocessing
            self.model = compose.Pipeline(preprocessing.StandardScaler(),
                                          linear_model.LogisticRegression(optimizer=optim.SGD(0.02), l2=1e-4))
        else:
            from sklearn.linear_model import SGDClassifier
            from sklearn.preprocessing import StandardScaler
            self.model = SGDClassifier(loss="log_loss", alpha=1e-4, learning_rate="constant", eta0=0.01, random_state=0)
            self.scaler = StandardScaler()
            self.fitted = False

    def _x(self, row: pd.Series) -> dict:
        x = {}
        for c in self.num:
            v = row.get(c)
            v = float(v) if v is not None and not pd.isna(v) else np.nan
            x[c + "_missing"] = float(np.isnan(v))
            x[c] = 0.0 if np.isnan(v) else v
        for c in self.cat:
            x[f"{c}={row.get(c)}"] = 1.0
        return x

    def run(self, df: pd.DataFrame, target: str = "hospitalization_required", period: str = "M") -> pd.DataFrame:
        df = df.sort_values("arrival_time")
        rows = []
        y_all, p_all = [], []
        keys = None
        if self.backend != "river":  # fixed one-hot vocabulary (schema-level, not outcome information)
            keys = sorted({k for _, r in df.iterrows() for k in self._x(r)})
        for per, g in df.groupby(pd.to_datetime(df["arrival_time"]).dt.to_period(period)):
            ys, ps = [], []
            if self.backend == "river":
                for _, r in g.iterrows():
                    x = self._x(r)
                    p = self.model.predict_proba_one(x).get(True, 0.5)
                    y = bool(int(r[target]))
                    self.model.learn_one(x, y)
                    ys.append(int(y))
                    ps.append(p)
            else:
                X = pd.DataFrame([self._x(r) for _, r in g.iterrows()]).reindex(columns=keys).fillna(0.0).values
                y = g[target].astype(int).values
                p = self.model.predict_proba(self.scaler.transform(X))[:, 1] if self.fitted else np.full(len(y), 0.5)
                self.scaler.partial_fit(X)
                for _ in range(3):  # a few passes over the newly labelled window only
                    self.model.partial_fit(self.scaler.transform(X), y, classes=[0, 1])
                self.fitted = True
                ys, ps = list(y), list(p)
            y_all += ys
            p_all += ps
            m = binary_metrics(ys, ps) if len(set(ys)) == 2 else {"roc_auc": np.nan, "brier": np.nan}
            mc = binary_metrics(y_all, p_all) if len(set(y_all)) == 2 else {"roc_auc": np.nan}
            rows.append({"period": str(per), "n": len(ys), "auc_window": m["roc_auc"], "brier_window": m["brier"],
                         "auc_prequential_cumulative": mc["roc_auc"], "backend": self.backend})
        return pd.DataFrame(rows)


# ======================================================================================================
def simulate_continuous_learning(data_dir, out_dir, task: str = "hospitalization_required", initial_periods: int = 2,
                                 period: str = "M", models_dir=None) -> dict:
    """Replays the dataset chronologically: each period the production model predicts the new encounters,
    drift is measured against the training reference, staff feedback is simulated, and the RetrainingEngine
    trains/compares a challenger using only labels already available at the end of the period."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir = Path(models_dir or out_dir / "sim_models")
    if (models_dir / "registry.json").exists():
        (models_dir / "registry.json").unlink()
    reg = ModelRegistry(models_dir, None, use_mlflow=False)
    eng = RetrainingEngine(data_dir, models_dir, reg)
    spec = TASK_SPECS[task]
    full = task_frame(task, load_admission_dataset(data_dir)).copy()
    full["_per"] = pd.to_datetime(full["arrival_time"]).dt.to_period(period)
    periods = sorted(full["_per"].unique())
    if len(periods) <= initial_periods:
        raise ValueError("Dataset demasiado corto para la simulación")
    num, cat = feature_lists("admission")
    timeline = []
    first_end = periods[initial_periods - 1].end_time
    res0 = eng.retrain(task, as_of=first_end, fast=True)
    ref = eng.dataset(task, first_end)
    detector = DriftDetector(ref, num, cat)
    ref_metric = res0["challenger"][spec["primary"]]
    for per in periods[initial_periods:]:
        cur = full[full["_per"] == per]
        champion = reg.load(task)
        live = champion.evaluate(cur) if len(cur) > 10 else {}
        drift = detector.summary(cur)
        perf = DriftDetector.performance_drift(ref_metric, live.get(spec["primary"], np.nan), spec["higher_is_better"])
        prev_rows = len(eng.dataset(task, per.start_time))
        now_rows = len(eng.dataset(task, per.end_time))
        do, reasons = eng.should_retrain(drift, perf, now_rows - prev_rows, min_new_labels=40)
        rec = {"period": str(per), "n_live": int(len(cur)), "champion_version": reg.production_version(task),
               f"live_{spec['primary']}": live.get(spec["primary"]), "live_brier": live.get("brier"),
               "drift_max_psi": drift["max_psi"], "drift_high_features": drift["n_high"],
               "top_drifting": ", ".join(drift["top_drifting"][:4]), "retrain_triggered": do, "reasons": "; ".join(reasons)}
        if do:
            r = eng.retrain(task, as_of=per.end_time, fast=True)
            rec.update({"challenger_version": r["challenger_version"], "challenger_holdout": r["challenger"][spec["primary"]],
                        "champion_holdout": (r["champion"] or {}).get(spec["primary"]), "promoted": r["promoted"],
                        "train_rows": r["train_rows"]})
            if r["promoted"]:
                ref = eng.dataset(task, per.end_time)
                detector = DriftDetector(ref, num, cat)
                ref_metric = r["challenger"][spec["primary"]]
        timeline.append(rec)
    tl = pd.DataFrame(timeline)
    inc = IncrementalLearner().run(full.drop(columns=["_per"]), task, period)
    tl.to_csv(out_dir / "continuous_learning_timeline.csv", index=False, encoding="utf-8")
    inc.to_csv(out_dir / "incremental_learning_prequential.csv", index=False, encoding="utf-8")
    summary = clean_float({"task": task, "periods": len(periods), "initial_training": res0, "timeline": timeline,
                           "incremental_backend": inc["backend"].iloc[0] if len(inc) else None,
                           "incremental_final_auc": inc["auc_prequential_cumulative"].iloc[-1] if len(inc) else None,
                           "registry": reg.table().to_dict(orient="records")})
    (out_dir / "continuous_learning_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str),
                                                              encoding="utf-8")
    return summary
