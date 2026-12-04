"""Trains and evaluates every target, registers production models and writes REAL metrics (no invented values)."""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from ..schema import rel_path
from .common import (HAS_LIFELINES, binary_metrics, clean_float, library_status, load_admission_dataset,
                     load_snapshot_dataset, multiclass_metrics, regression_metrics, resplit)
from .registry import ModelRegistry
from .router import ModelRouter
from .specialists import SpecialistModel
from .survival import CoxPHModel, WeibullAFT
from .tasks import TASK_SPECS, task_frame
from .timeseries import DailyForecaster, load_daily


def permutation_importance(model, df: pd.DataFrame, task: str, n_repeats: int = 2, max_rows: int = 1500,
                           seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    d = df.sample(min(len(df), max_rows), random_state=seed) if len(df) > max_rows else df.copy()
    target = model.target

    def score(frame):
        if model.task == "binary":
            y = frame[target].astype(int)
            return roc_auc_score(y, model.predict_proba(frame)) if y.nunique() == 2 else np.nan
        if model.task == "multiclass":
            f = frame[frame[target].isin(model.classes)]
            pred = np.asarray(model.classes)[np.argmax(model.predict_proba(f), axis=1)]
            return f1_score(f[target], pred, average="macro")
        p = model.predict_regression(frame)[0]
        return -float(np.mean(np.abs(frame[target].astype(float) - p)))

    base = score(d)
    out = []
    for c in model.num + model.cat:
        if c not in d.columns or d[c].nunique(dropna=False) <= 1:
            continue
        drops = []
        for _ in range(n_repeats):
            sh = d.copy()
            sh[c] = rng.permutation(sh[c].values)
            drops.append(base - score(sh))
        out.append({"feature": c, "importance": float(np.mean(drops))})
    return sorted(out, key=lambda r: r["importance"], reverse=True)[:15]


def _heuristic_baselines(data_dir: Path, test: pd.DataFrame, task: str) -> dict:
    ps = pd.read_csv(data_dir / rel_path("prediction_snapshots"), low_memory=False)
    ps = ps[ps["source"] == "simulacion_historica"]
    name = f"heuristica_{task}"
    h = ps[ps["model_name"] == name].drop_duplicates("admission_id").set_index("admission_id")
    t = test[test["admission_id"].isin(h.index)]
    if t.empty:
        return {}
    if task == "hospitalization_required":
        p = h.loc[t["admission_id"], "predicted_proba"].astype(float).values
        return {"heuristic_triage_v0": binary_metrics(t[task].astype(int), p)}
    if task == "clinically_required_unit":
        pred = h.loc[t["admission_id"], "predicted_value"].astype(str).values
        y = t[task].values
        return {"heuristic_triage_v0": {"n": int(len(y)), "accuracy": float(np.mean(pred == y)),
                                        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0))}}
    if task == "length_of_stay_hours":
        pred = h.loc[t["admission_id"], "predicted_value"].astype(float).values
        return {"heuristic_triage_v0": regression_metrics(t[task].astype(float), pred)}
    return {}


def _confusion(model, test: pd.DataFrame) -> dict:
    d = test[test[model.target].isin(model.classes)]
    pred = np.asarray(model.classes)[np.argmax(model.predict_proba(d), axis=1)]
    cm = pd.crosstab(pd.Series(d[model.target].values, name="real"), pd.Series(pred, name="predicha"))
    return {"labels_real": cm.index.tolist(), "labels_pred": cm.columns.tolist(), "matrix": cm.values.tolist()}


def train_all(data_dir, models_dir, reports_dir, verbose: bool = True, fast: bool = False, tasks: list | None = None) -> dict:
    data_dir, models_dir, reports_dir = Path(data_dir), Path(models_dir), Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "predictions").mkdir(exist_ok=True)
    registry = ModelRegistry(models_dir, data_dir)
    t_all = time.time()
    adm = load_admission_dataset(data_dir)
    snap = load_snapshot_dataset(data_dir)
    results = {"generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "data_dir": str(data_dir),
               "libraries": library_status(), "datasets": {"admission_rows": int(len(adm)), "snapshot_rows": int(len(snap))},
               "tasks": {}}
    todo = tasks or list(TASK_SPECS)
    for task in todo:
        spec = TASK_SPECS[task]
        if spec["task"] == "timeseries":
            continue
        t0 = time.time()
        base = adm if spec["level"] == "admission" else snap
        df = resplit(task_frame(task, base), spec["level"])
        tr, va, te = df[df["split"] == "train"], df[df["split"] == "valid"], df[df["split"] == "test"]
        if verbose:
            print(f"  [{task}] train={len(tr)} valid={len(va)} test={len(te)}", flush=True)
        if len(tr) < 30 or len(te) < 10 or (spec["task"] == "binary" and tr[task].nunique() < 2):
            results["tasks"][task] = {"status": "omitido (datos insuficientes)", "rows": int(len(df))}
            continue
        model = SpecialistModel(task, spec["task"], spec["level"], log_target=spec.get("log_target", False),
                                classes=spec.get("classes"), ensembles=not fast)
        if fast:
            model.only = ["logistic_regression", "ridge", "lightgbm", "random_forest"]
        model.fit(tr, va, verbose=verbose)
        final = model
        test_global = model.evaluate(te)
        info = {"definition": spec["definition"], "level": spec["level"], "task_type": spec["task"],
                "rows": {"train": int(len(tr)), "valid": int(len(va)), "test": int(len(te))},
                "selection": model.summary(), "test_metrics_global": test_global}
        if spec.get("router"):
            router = ModelRouter(model).fit_specialists(tr, va)
            routed = router.evaluate(te)
            info["router"] = {"routing": router.routing, "decisions": router.decisions, "test_metrics_routed": routed}
            if any(v == "specialist" for v in router.routing.values()):
                final = router
        test = final.evaluate(te)
        info["test_metrics"] = test
        if spec["task"] == "binary":
            info["baselines"] = {"prevalence_brier": test["brier_baseline_prevalence"]}
        elif spec["task"] == "regression":
            info["baselines"] = {"median_train_mae_h": float(np.mean(np.abs(te[task] - tr[task].median())))}
        else:
            maj = tr[task].mode().iloc[0]
            info["baselines"] = {"majority_class": maj, "majority_accuracy": float((te[task] == maj).mean())}
            info["confusion_matrix"] = _confusion(model, te)
        info["baselines"].update(_heuristic_baselines(data_dir, te, task) if spec["level"] == "admission" else {})
        if spec.get("survival"):
            dur, ev = spec["survival"]
            sframe = base if spec["level"] == "snapshot" else base[base["hospitalization_required"] == 1]
            sframe = resplit(sframe[sframe[dur].notna()], spec["level"])
            s_tr, s_te = sframe[sframe["split"].isin(["train", "valid"])], sframe[sframe["split"] == "test"]
            surv = {}
            try:
                w = WeibullAFT(spec["level"], l2=2.0).fit(s_tr, dur, ev)
                surv["weibull_aft"] = w.evaluate(s_te, dur, ev)
                registry_obj_w = w
            except Exception as exc:
                surv["weibull_aft"] = {"error": str(exc)}
                registry_obj_w = None
            if HAS_LIFELINES:
                try:
                    c = CoxPHModel(spec["level"]).fit(s_tr, dur, ev)
                    surv["cox_ph_lifelines"] = c.evaluate(s_te, dur, ev)
                except Exception as exc:
                    surv["cox_ph_lifelines"] = {"error": f"{type(exc).__name__}: {str(exc)[:120]}"}
            else:
                surv["cox_ph_lifelines"] = {"status": "lifelines no instalado"}
            surv["censoring_rate_test"] = float(1 - s_te[ev].mean()) if len(s_te) else None
            info["survival"] = surv
            if registry_obj_w is not None:
                registry.register(f"{task}_survival", registry_obj_w, surv["weibull_aft"], "weibull_aft", len(s_tr),
                                  primary_metric="c_index", notes="modelo de supervivencia con censura al corte")
        if task in ("hospitalization_required", "length_of_stay_hours", "discharge_within_24h", "clinically_required_unit",
                    "deterioration_within_24h") and not fast:
            try:
                info["permutation_importance_test"] = permutation_importance(model, te, task)
            except Exception as exc:
                info["permutation_importance_test"] = [{"feature": "error", "importance": str(exc)}]
        # save test predictions for UI plots
        if spec["task"] == "binary":
            pd.DataFrame({"y_true": te[task].astype(int).values, "y_proba": final.predict_proba(te)}).to_csv(
                reports_dir / "predictions" / f"{task}_test.csv", index=False)
        elif spec["task"] == "regression":
            p, lo, hi = final.predict_regression(te)
            pd.DataFrame({"y_true": te[task].values, "y_pred": p, "lower": lo, "upper": hi}).to_csv(
                reports_dir / "predictions" / f"{task}_test.csv", index=False)
        pm = spec["primary"]
        alg = model.best_name + (" + router" if final is not model else "")
        info["model_version"] = registry.register(task, final, test, alg, len(tr), primary_metric=pm,
                                                  notes="entrenamiento inicial (split temporal 70/15/15)",
                                                  params={"level": spec["level"], "task": spec["task"]})
        info["seconds"] = round(time.time() - t0, 1)
        results["tasks"][task] = info
        if verbose:
            print(f"    -> best={alg} test {pm}={test.get(pm)}", flush=True)
    # ---------------------------------------------------------------- temporal targets
    if any(t in todo for t in ("daily_admissions", "future_bed_occupancy")):
        daily = load_daily(data_dir)
        f = DailyForecaster("arrivals", 1).fit(daily)
        results["tasks"]["daily_admissions"] = {"definition": TASK_SPECS["daily_admissions"]["definition"],
                                                "rows": {"days": int(len(daily))}, "best_algorithm": f.best_name,
                                                "test_metrics": f.results[f.best_name], "all_models": f.results}
        results["tasks"]["daily_admissions"]["model_version"] = registry.register(
            "daily_admissions", f, f.results[f.best_name], f.best_name, len(daily), primary_metric="mae")
        pd.DataFrame({"date": f.test_dates, "y_true": f.test_true, "y_pred": f.test_pred}).to_csv(
            reports_dir / "predictions" / "daily_admissions_test.csv", index=False)
        occ = {}
        for h in TASK_SPECS["future_bed_occupancy"]["horizons"]:
            fo = DailyForecaster("census_total_00h", h).fit(daily)
            occ[f"h{h}"] = {"best_algorithm": fo.best_name, "test_metrics": fo.results[fo.best_name], "all_models": fo.results}
            occ[f"h{h}"]["model_version"] = registry.register(f"future_bed_occupancy_h{h}", fo, fo.results[fo.best_name],
                                                              fo.best_name, len(daily), primary_metric="mae")
            if h == 1:
                pd.DataFrame({"date": fo.test_dates, "y_true": fo.test_true, "y_pred": fo.test_pred}).to_csv(
                    reports_dir / "predictions" / "future_bed_occupancy_test.csv", index=False)
        results["tasks"]["future_bed_occupancy"] = {"definition": TASK_SPECS["future_bed_occupancy"]["definition"],
                                                    "rows": {"days": int(len(daily))}, "horizons": occ}
    results["total_seconds"] = round(time.time() - t_all, 1)
    results = clean_float(results)
    (reports_dir / "model_metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2, default=str),
                                                    encoding="utf-8")
    return results
