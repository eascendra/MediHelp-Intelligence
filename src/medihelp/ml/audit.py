"""Model performance audit & optimization (independent experiment version).

Does NOT overwrite original ``reports/model_metrics.json`` or promote models into ``models/``.
All artifacts land under ``reports/model_audit/``.

Metrics are computed from real predictions on the held-out temporal test set (or CV folds).
No invented numbers.
"""
from __future__ import annotations

import gc
import json
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    median_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline

from ..features import ADMISSION_CATEGORICAL, ADMISSION_NUMERIC, SNAPSHOT_CATEGORICAL, SNAPSHOT_NUMERIC
from .common import (
    HAS_CATBOOST,
    HAS_XGB,
    best_f1_threshold,
    clean_float,
    feature_lists,
    is_linear,
    load_admission_dataset,
    load_snapshot_dataset,
    make_preprocessor,
    multiclass_metrics,
    prepare_X,
    resplit,
)
from .specialists import PlattCalibrator, SpecialistModel
from .tasks import TASK_SPECS, task_frame
from .timeseries import DailyForecaster, load_daily

warnings.filterwarnings("ignore")

MIN_SUBGROUP_N = 30
AUDIT_ALGOS_CLS = ["logistic_regression", "random_forest", "xgboost", "catboost"]
AUDIT_ALGOS_REG = ["ridge", "random_forest", "xgboost", "catboost"]

# Features that are legitimate at prediction time but can act as strong clinical proxies
PROXY_WATCHLIST = {
    "ews_score", "triage_level", "n_labs_available", "n_vitals_obs", "evolution_status_code",
    "oxygen_support_code", "in_icu_now", "complication_recorded", "max_ews_24h",
    "waiting_for_bed_now", "occupancy_at_arrival", "demand_multiplier",
}

# Columns that must never appear as predictors (outcomes / post-event)
FORBIDDEN_FEATURE_SUBSTRINGS = (
    "length_of_stay", "remaining_stay", "discharge_within", "deterioration_within",
    "icu_transfer", "readmission_within", "hospitalization_required", "clinically_required",
    "los_event", "los_duration", "remaining_duration", "remaining_event", "label_",
    "ground_truth", "was_hospitalized", "discharge_time", "death", "outcome",
)


# --------------------------------------------------------------------------- paths / IO
def _outdir(reports_dir: Path) -> Path:
    out = Path(reports_dir) / "model_audit"
    for sub in ("confusion_matrices", "calibration_reports", "feature_importance"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    return out


def _load_original_metrics(reports_dir: Path) -> dict:
    p = Path(reports_dir) / "model_metrics.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- extended metrics
def extended_binary_metrics(y, p, threshold: float = 0.5) -> dict:
    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out = {
        "n": int(len(y)),
        "prevalence": float(y.mean()),
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else np.nan,
        "pr_auc": float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else np.nan,
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "specificity": float(tn / max(1, tn + fp)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "brier": float(brier_score_loss(y, p)),
        "accuracy": float(accuracy_score(y, pred)),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }
    return out


def extended_regression_metrics(y, pred) -> dict:
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    err = np.abs(y - pred)
    out = {
        "n": int(len(y)),
        "mae": float(mean_absolute_error(y, pred)),
        "rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
        "r2": float(r2_score(y, pred)) if len(y) > 1 else np.nan,
        "median_ae": float(median_absolute_error(y, pred)),
    }
    bins = [(0, 24, "0-24h"), (24, 72, "24-72h"), (72, 168, "72h-7d"), (168, np.inf, ">=7d")]
    for lo, hi, name in bins:
        m = (y >= lo) & (y < hi)
        if m.sum() >= 5:
            out[f"mae_{name}"] = float(np.mean(err[m]))
            out[f"n_{name}"] = int(m.sum())
        else:
            out[f"mae_{name}"] = np.nan
            out[f"n_{name}"] = int(m.sum())
    return out


def timeseries_metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    mae = float(np.mean(np.abs(y - p)))
    rmse = float(np.sqrt(np.mean((y - p) ** 2)))
    wape = float(np.sum(np.abs(y - p)) / max(np.sum(np.abs(y)), 1e-9))
    return {"n": int(len(y)), "mae": mae, "rmse": rmse, "wape": wape}


# --------------------------------------------------------------------------- data audit
def audit_data_leakage(adm: pd.DataFrame, snap: pd.DataFrame) -> list[dict]:
    rows = []
    feat_adm = set(ADMISSION_NUMERIC + ADMISSION_CATEGORICAL)
    feat_snap = set(SNAPSHOT_NUMERIC + SNAPSHOT_CATEGORICAL)
    label_cols = set()
    for t, spec in TASK_SPECS.items():
        if spec["task"] != "timeseries":
            label_cols.add(t)
            if spec.get("survival"):
                label_cols.update(spec["survival"])

    for level, feats, df in (("admission", feat_adm, adm), ("snapshot", feat_snap, snap)):
        overlap = sorted(feats & label_cols)
        rows.append({
            "check": "feature_target_overlap",
            "level": level,
            "status": "FAIL" if overlap else "PASS",
            "detail": f"overlap={overlap}" if overlap else "sin solapamiento features/targets",
            "n": len(overlap),
        })
        forbidden = [c for c in feats if any(s in c.lower() for s in FORBIDDEN_FEATURE_SUBSTRINGS)]
        rows.append({
            "check": "forbidden_feature_names",
            "level": level,
            "status": "FAIL" if forbidden else "PASS",
            "detail": f"forbidden={forbidden}" if forbidden else "sin nombres prohibidos",
            "n": len(forbidden),
        })
        proxies = sorted(feats & PROXY_WATCHLIST)
        rows.append({
            "check": "proxy_watchlist",
            "level": level,
            "status": "WARN",
            "detail": f"proxies_clínicos_legítimos={proxies}",
            "n": len(proxies),
        })

    # temporal availability: observation_time / snapshot_time vs arrival
    if "observation_time" in adm.columns and "arrival_time" in adm.columns:
        bad = (pd.to_datetime(adm["observation_time"]) < pd.to_datetime(adm["arrival_time"])).sum()
        rows.append({
            "check": "observation_after_arrival",
            "level": "admission",
            "status": "FAIL" if bad else "PASS",
            "detail": f"{int(bad)} filas con observation_time < arrival_time",
            "n": int(bad),
        })
    if "snapshot_time" in snap.columns:
        bad = (pd.to_datetime(snap["snapshot_time"]) < pd.to_datetime(snap["arrival_time"])).sum()
        rows.append({
            "check": "snapshot_after_arrival",
            "level": "snapshot",
            "status": "FAIL" if bad else "PASS",
            "detail": f"{int(bad)} snapshots anteriores a arrival",
            "n": int(bad),
        })

    # patient overlap across temporal splits (known design limitation of time-only split)
    for task, spec in TASK_SPECS.items():
        if spec["task"] == "timeseries":
            continue
        base = adm if spec["level"] == "admission" else snap
        df = resplit(task_frame(task, base), spec["level"])
        if "patient_id" not in df.columns:
            rows.append({
                "check": "patient_separation",
                "level": task,
                "status": "WARN",
                "detail": "sin patient_id en frame",
                "n": 0,
            })
            continue
        sets = {s: set(df.loc[df["split"] == s, "patient_id"]) for s in ("train", "valid", "test")}
        ov_tr_te = len(sets["train"] & sets["test"])
        ov_va_te = len(sets["valid"] & sets["test"])
        rows.append({
            "check": "patient_overlap_train_test",
            "level": task,
            "status": "WARN" if ov_tr_te else "PASS",
            "detail": (
                f"pacientes en train∩test={ov_tr_te}, valid∩test={ov_va_te}. "
                "Split actual es temporal por llegada, no por paciente."
            ),
            "n": int(ov_tr_te),
        })
        # duplicates
        key = "admission_id" if spec["level"] == "admission" else "snapshot_id"
        if key in df.columns:
            dup = int(df[key].duplicated().sum())
            rows.append({
                "check": "duplicate_ids",
                "level": task,
                "status": "FAIL" if dup else "PASS",
                "detail": f"duplicados en {key}={dup}",
                "n": dup,
            })
        # class balance / missing
        if spec["task"] == "binary":
            y = df[task].dropna().astype(int)
            rows.append({
                "check": "class_balance",
                "level": task,
                "status": "INFO",
                "detail": f"prevalence={y.mean():.4f} n={len(y)} pos={int(y.sum())} neg={int((1-y).sum())}",
                "n": int(len(y)),
            })
        miss = df[feature_lists(spec["level"])[0]].isna().mean().mean()
        rows.append({
            "check": "feature_missing_rate_mean",
            "level": task,
            "status": "INFO",
            "detail": f"missing_rate_mean_numeric={float(miss):.4f}",
            "n": int(len(df)),
        })
        # target derived from near-perfect feature correlation (proxy leakage signal)
        if spec["task"] == "binary" and len(df) > 50:
            num, _ = feature_lists(spec["level"])
            Xn = df[num].apply(pd.to_numeric, errors="coerce")
            y = df[task].astype(float)
            cors = Xn.corrwith(y).abs().sort_values(ascending=False).dropna()
            top = cors.head(3)
            leak_like = [(c, float(v)) for c, v in top.items() if v >= 0.95]
            rows.append({
                "check": "high_feature_target_corr",
                "level": task,
                "status": "FAIL" if leak_like else "PASS",
                "detail": f"top_abs_corr={ {k: round(v, 3) for k, v in top.items()} }"
                          + (f" LEAK_LIKE={leak_like}" if leak_like else ""),
                "n": len(leak_like),
            })
    return rows


# --------------------------------------------------------------------------- subgroups
def _subgroup_cols(df: pd.DataFrame) -> dict[str, pd.Series]:
    out = {}
    if "age_years" in df.columns:
        age = pd.to_numeric(df["age_years"], errors="coerce")
        out["edad"] = pd.cut(age, bins=[-0.1, 17, 39, 64, 120], labels=["0-17", "18-39", "40-64", "65+"])
    if "sex" in df.columns:
        out["sexo"] = df["sex"].astype(str)
    if "clinical_family" in df.columns:
        out["familia_diagnostica"] = df["clinical_family"].astype(str)
    if "triage_level" in df.columns:
        out["gravedad_triage"] = df["triage_level"].astype(str)
    unit_col = "current_unit" if "current_unit" in df.columns else None
    if unit_col:
        out["unidad"] = df[unit_col].astype(str)
    if "comorbidity_burden" in df.columns:
        bur = pd.to_numeric(df["comorbidity_burden"], errors="coerce")
        out["complejidad_clinica"] = pd.cut(bur, bins=[-0.1, 1, 3, 100], labels=["baja", "media", "alta"])
    time_col = "snapshot_time" if "snapshot_time" in df.columns else "arrival_time"
    if time_col in df.columns:
        t = pd.to_datetime(df[time_col])
        out["periodo_temporal"] = t.dt.to_period("M").astype(str)
    return out


def evaluate_subgroups(task: str, spec: dict, model: SpecialistModel, test: pd.DataFrame,
                       min_n: int = MIN_SUBGROUP_N) -> list[dict]:
    rows = []
    groups = _subgroup_cols(test)
    for gname, series in groups.items():
        for gval, idx in series.groupby(series).groups.items():
            sub = test.loc[idx]
            if len(sub) < min_n:
                rows.append({
                    "task": task, "subgroup": gname, "value": str(gval), "n": int(len(sub)),
                    "reliable": False, "note": f"n<{min_n}; no conclusión fiable",
                    "roc_auc": np.nan, "pr_auc": np.nan, "f1": np.nan, "mae": np.nan, "macro_f1": np.nan,
                })
                continue
            try:
                if spec["task"] == "binary":
                    m = extended_binary_metrics(sub[task].astype(int), model.predict_proba(sub), model.threshold)
                    rows.append({
                        "task": task, "subgroup": gname, "value": str(gval), "n": m["n"], "reliable": True,
                        "note": "", "roc_auc": m["roc_auc"], "pr_auc": m["pr_auc"], "f1": m["f1"],
                        "precision": m["precision"], "recall": m["recall"], "specificity": m["specificity"],
                        "balanced_accuracy": m["balanced_accuracy"], "brier": m["brier"],
                        "mae": np.nan, "macro_f1": np.nan,
                    })
                elif spec["task"] == "regression":
                    pred, _, _ = model.predict_regression(sub)
                    m = extended_regression_metrics(sub[task].astype(float), pred)
                    rows.append({
                        "task": task, "subgroup": gname, "value": str(gval), "n": m["n"], "reliable": True,
                        "note": "", "roc_auc": np.nan, "pr_auc": np.nan, "f1": np.nan,
                        "mae": m["mae"], "rmse": m["rmse"], "r2": m["r2"], "median_ae": m["median_ae"],
                        "macro_f1": np.nan,
                    })
                else:
                    d = sub[sub[task].isin(model.classes)]
                    if len(d) < min_n:
                        rows.append({
                            "task": task, "subgroup": gname, "value": str(gval), "n": int(len(d)),
                            "reliable": False, "note": f"n<{min_n}", "macro_f1": np.nan,
                            "roc_auc": np.nan, "pr_auc": np.nan, "f1": np.nan, "mae": np.nan,
                        })
                        continue
                    m = multiclass_metrics(d[task].values, model.predict_proba(d), model.classes)
                    rows.append({
                        "task": task, "subgroup": gname, "value": str(gval), "n": m["n"], "reliable": True,
                        "note": "", "macro_f1": m["macro_f1"], "accuracy": m["accuracy"],
                        "balanced_accuracy": m["balanced_accuracy"],
                        "roc_auc": np.nan, "pr_auc": np.nan, "f1": np.nan, "mae": np.nan,
                    })
            except Exception as exc:
                rows.append({
                    "task": task, "subgroup": gname, "value": str(gval), "n": int(len(sub)),
                    "reliable": False, "note": f"error:{type(exc).__name__}",
                    "roc_auc": np.nan, "pr_auc": np.nan, "f1": np.nan, "mae": np.nan, "macro_f1": np.nan,
                })
    return rows


# --------------------------------------------------------------------------- plots / artifacts
def save_confusion(y, pred, path: Path, labels=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = confusion_matrix(y, pred, labels=labels)
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(cm, display_labels=labels)
    disp.plot(ax=ax, colorbar=False)
    ax.set_title(path.stem)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return cm


def save_calibration(y, p, path: Path, n_bins: int = 8):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    y = np.asarray(y).astype(int)
    p = np.asarray(p, float)
    if len(np.unique(y)) < 2:
        path.with_suffix(".json").write_text(json.dumps({"status": "omitido", "reason": "una sola clase"}), encoding="utf-8")
        return {}
    frac, mean_pred = calibration_curve(y, p, n_bins=n_bins, strategy="quantile")
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="ideal")
    ax.plot(mean_pred, frac, "o-", label="modelo")
    ax.set_xlabel("Probabilidad media predicha")
    ax.set_ylabel("Fracción positiva")
    ax.set_title(path.stem)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=120)
    plt.close(fig)
    report = {
        "bin_mean_predicted": [float(x) for x in mean_pred],
        "bin_fraction_positive": [float(x) for x in frac],
        "brier": float(brier_score_loss(y, p)),
        "n": int(len(y)),
    }
    path.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def permutation_importance_rows(model: SpecialistModel, df: pd.DataFrame, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    d = df.sample(min(len(df), 800), random_state=seed) if len(df) > 800 else df.copy()
    target = model.target

    def score(frame):
        if model.task == "binary":
            y = frame[target].astype(int)
            return roc_auc_score(y, model.predict_proba(frame)) if y.nunique() == 2 else np.nan
        if model.task == "multiclass":
            f = frame[frame[target].isin(model.classes)]
            pred = np.asarray(model.classes)[np.argmax(model.predict_proba(f), axis=1)]
            return f1_score(f[target], pred, average="macro", zero_division=0)
        p, _, _ = model.predict_regression(frame)
        return -float(np.mean(np.abs(frame[target].astype(float) - p)))

    base = score(d)
    out = []
    for c in model.num + model.cat:
        if c not in d.columns or d[c].nunique(dropna=False) <= 1:
            continue
        drops = []
        for _ in range(2):
            sh = d.copy()
            sh[c] = rng.permutation(sh[c].values)
            drops.append(base - score(sh))
        out.append({"feature": c, "importance": float(np.nanmean(drops))})
    return sorted(out, key=lambda r: r["importance"], reverse=True)


# --------------------------------------------------------------------------- optimization
def _lean_candidates(task: str, n_classes: int = 2, seed: int = 42) -> dict:
    """Smaller estimators for audit search (memory-safe on demo machines)."""
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.linear_model import LogisticRegression, Ridge

    c: dict = {}
    if task in ("binary", "multiclass"):
        c["logistic_regression"] = LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced")
        c["random_forest"] = RandomForestClassifier(
            n_estimators=150, min_samples_leaf=5, max_features="sqrt", max_depth=10,
            class_weight="balanced_subsample", n_jobs=1, random_state=seed,
        )
        if HAS_XGB:
            from xgboost import XGBClassifier
            kw = dict(n_estimators=150, max_depth=4, learning_rate=0.05, subsample=0.85,
                      colsample_bytree=0.8, reg_lambda=1.0, random_state=seed, n_jobs=1,
                      verbosity=0, tree_method="hist")
            if task == "multiclass":
                kw.update(objective="multi:softprob", num_class=n_classes)
            c["xgboost"] = XGBClassifier(**kw)
        if HAS_CATBOOST and task != "multiclass":
            # CatBoost multiclass + RandomizedSearchCV is memory-heavy on Windows demo boxes
            from catboost import CatBoostClassifier
            c["catboost"] = CatBoostClassifier(
                iterations=150, depth=4, learning_rate=0.05, random_seed=seed, verbose=0,
                loss_function="Logloss", thread_count=1, allow_writing_files=False,
            )
    else:
        c["ridge"] = Ridge(alpha=3.0)
        c["random_forest"] = RandomForestRegressor(
            n_estimators=150, min_samples_leaf=5, max_features=0.5, max_depth=10,
            n_jobs=1, random_state=seed,
        )
        if HAS_XGB:
            from xgboost import XGBRegressor
            c["xgboost"] = XGBRegressor(
                n_estimators=150, max_depth=4, learning_rate=0.05, subsample=0.85,
                colsample_bytree=0.8, random_state=seed, n_jobs=1, verbosity=0, tree_method="hist",
            )
        if HAS_CATBOOST:
            from catboost import CatBoostRegressor
            c["catboost"] = CatBoostRegressor(
                iterations=150, depth=4, learning_rate=0.05, random_seed=seed, verbose=0,
                thread_count=1, allow_writing_files=False,
            )
    return c


def _param_space(algo: str, task: str) -> dict:
    if algo == "logistic_regression":
        return {"model__C": [0.1, 0.5, 1.0], "model__class_weight": ["balanced", None]}
    if algo == "ridge":
        return {"model__alpha": [1.0, 3.0, 10.0]}
    if algo == "random_forest":
        if task == "regression":
            return {
                "model__n_estimators": [100, 200],
                "model__max_depth": [6, 10],
                "model__min_samples_leaf": [3, 8],
            }
        return {
            "model__n_estimators": [100, 200],
            "model__max_depth": [6, 10],
            "model__min_samples_leaf": [3, 8],
            "model__class_weight": ["balanced_subsample", None],
        }
    if algo == "xgboost" and HAS_XGB:
        if task == "regression":
            return {
                "model__n_estimators": [100, 200],
                "model__max_depth": [3, 5],
                "model__learning_rate": [0.05, 0.1],
            }
        return {
            "model__n_estimators": [100, 200],
            "model__max_depth": [3, 5],
            "model__learning_rate": [0.05, 0.1],
            "model__scale_pos_weight": [1.0, 3.0],
        }
    if algo == "catboost" and HAS_CATBOOST:
        if task == "regression":
            return {
                "model__iterations": [100, 200],
                "model__depth": [4, 6],
                "model__learning_rate": [0.05, 0.1],
            }
        return {
            "model__iterations": [100, 200],
            "model__depth": [4, 6],
            "model__learning_rate": [0.05, 0.1],
            "model__auto_class_weights": ["Balanced"],
        }
    return {}


def _select_features_mi(train: pd.DataFrame, task: str, task_type: str, num: list, cat: list,
                        top_k: int = 25) -> tuple[list, list]:
    X = prepare_X(train, num, cat)
    # encode cats lightly for MI
    Xenc = X.copy()
    for c in cat:
        Xenc[c] = Xenc[c].astype("category").cat.codes.replace(-1, np.nan)
    Xenc = Xenc.apply(pd.to_numeric, errors="coerce").fillna(Xenc.median(numeric_only=True))
    y = train[task]
    if task_type == "binary":
        mi = mutual_info_classif(Xenc, y.astype(int), random_state=0)
    elif task_type == "regression":
        mi = mutual_info_regression(Xenc, y.astype(float), random_state=0)
    else:
        # multiclass via codes
        mi = mutual_info_classif(Xenc, y.astype("category").cat.codes, random_state=0)
    order = np.argsort(mi)[::-1]
    ranked = [Xenc.columns[i] for i in order]
    keep = ranked[:top_k]
    num2 = [c for c in num if c in keep]
    cat2 = [c for c in cat if c in keep]
    # keep at least a few features
    if len(num2) + len(cat2) < 8:
        return num, cat
    return num2, cat2


def optimize_task(task: str, spec: dict, tr: pd.DataFrame, va: pd.DataFrame, te: pd.DataFrame,
                  n_iter: int = 4, seed: int = 42) -> dict:
    """Independent optimization experiment. Does not touch production registry."""
    task_type = spec["task"]
    num, cat = feature_lists(spec["level"])
    n_classes = len([c for c in (spec.get("classes") or []) if c in set(tr[task])]) if task_type == "multiclass" else 2
    cands = _lean_candidates("multiclass" if task_type == "multiclass" else task_type,
                             n_classes=max(n_classes, 2), seed=seed)
    algos = [a for a in (AUDIT_ALGOS_CLS if task_type != "regression" else AUDIT_ALGOS_REG) if a in cands]

    tv = pd.concat([tr, va], ignore_index=True).sort_values(
        "arrival_time" if "arrival_time" in tr.columns else "snapshot_time"
    ).reset_index(drop=True)
    n_splits = 2
    tscv = TimeSeriesSplit(n_splits=n_splits)

    results = {"task": task, "algorithms": {}, "feature_selection": {}, "best": None}
    best_name, best_score, best_bundle = None, -np.inf, None

    feat_sets = {"all": (num, cat)}
    try:
        feat_sets["mi_top25"] = _select_features_mi(tr, task, task_type, num, cat, top_k=25)
    except Exception as exc:
        results["feature_selection"]["mi_error"] = str(exc)

    for fset_name, (n2, c2) in feat_sets.items():
        for algo in algos:
            space = _param_space(algo, task_type)
            if not space:
                continue
            est = clone(cands[algo])
            pipe = Pipeline([("prep", make_preprocessor(n2, c2, scale=is_linear(algo))), ("model", est)])
            if task_type == "binary":
                X = prepare_X(tv, n2, c2)
                y = tv[task].astype(int).values
                scoring = "roc_auc"
            elif task_type == "regression":
                X = prepare_X(tv, n2, c2)
                y = tv[task].astype(float).values
                if spec.get("log_target"):
                    y = np.log1p(y)
                scoring = "neg_mean_absolute_error"
            else:
                classes = [c for c in spec["classes"] if c in set(tv[task])]
                enc = {c: i for i, c in enumerate(classes)}
                mask = tv[task].isin(classes)
                X = prepare_X(tv.loc[mask], n2, c2)
                y = tv.loc[mask, task].map(enc).astype(int).values
                scoring = "neg_log_loss"
            t0 = time.time()
            try:
                search = RandomizedSearchCV(
                    pipe, space, n_iter=min(n_iter, 4),
                    cv=tscv, scoring=scoring, random_state=seed, n_jobs=1, refit=True,
                    error_score="raise",
                )
                search.fit(X, y)
            except Exception as exc:
                results["algorithms"][f"{algo}__{fset_name}"] = {"error": f"{type(exc).__name__}: {exc}"}
                gc.collect()
                continue
            Xte = prepare_X(te, n2, c2)
            entry = {
                "algo": algo,
                "feature_set": fset_name,
                "n_features": len(n2) + len(c2),
                "best_params": {k: (None if v is None else v) for k, v in search.best_params_.items()},
                "cv_best_score": float(search.best_score_),
                "seconds": round(time.time() - t0, 2),
            }
            model = search.best_estimator_
            bundle = None
            if task_type == "binary":
                Xva = prepare_X(va, n2, c2)
                p_va = model.predict_proba(Xva)[:, 1]
                cal = PlattCalibrator().fit(p_va, va[task].astype(int).values)
                thr = best_f1_threshold(va[task].astype(int).values, cal.transform(p_va))
                p_te = cal.transform(model.predict_proba(Xte)[:, 1])
                m = extended_binary_metrics(te[task].astype(int), p_te, thr)
                entry["test_metrics"] = m
                entry["threshold"] = thr
                score = m["roc_auc"] if not np.isnan(m["roc_auc"]) else -m["brier"]
                bundle = {"threshold": thr, "task_type": task_type, "proba": p_te}
            elif task_type == "regression":
                z = model.predict(Xte)
                pred = np.maximum(np.expm1(z), 0) if spec.get("log_target") else z
                m = extended_regression_metrics(te[task].astype(float), pred)
                entry["test_metrics"] = m
                score = -m["mae"]
                bundle = {"task_type": task_type, "pred": pred}
            else:
                classes = [c for c in spec["classes"] if c in set(tr[task])]
                d = te[te[task].isin(classes)]
                Xd = prepare_X(d, n2, c2)
                proba = model.predict_proba(Xd)
                # map sklearn class order to our label list when possible
                if hasattr(model, "named_steps") and hasattr(model.named_steps.get("model", None), "classes_"):
                    # predictions already over encoded ints 0..K-1 matching `classes` order used in fit
                    pass
                pred_idx = np.argmax(proba, axis=1)
                pred_lbl = np.asarray(classes)[pred_idx]
                m = {
                    "n": int(len(d)),
                    "accuracy": float(np.mean(pred_lbl == d[task].values)),
                    "balanced_accuracy": float(balanced_accuracy_score(d[task].values, pred_lbl)),
                    "macro_f1": float(f1_score(d[task].values, pred_lbl, average="macro", zero_division=0)),
                    "weighted_f1": float(f1_score(d[task].values, pred_lbl, average="weighted", zero_division=0)),
                }
                entry["test_metrics"] = m
                score = m["macro_f1"]
                bundle = {"task_type": task_type, "classes": classes, "proba": proba, "y": d[task].values}
            results["algorithms"][f"{algo}__{fset_name}"] = entry
            if score > best_score:
                best_score = score
                best_name = f"{algo}__{fset_name}"
                best_bundle = {"test_metrics": entry["test_metrics"], **(bundle or {})}
            del search, model, pipe, est
            gc.collect()
    results["best"] = best_name
    results["best_test_metrics"] = None if not best_bundle else best_bundle.get("test_metrics")
    results["_best_bundle"] = best_bundle
    return results


# --------------------------------------------------------------------------- robustness (shift scenarios on existing data)
def _apply_scenario(test: pd.DataFrame, name: str, rng: np.random.Generator) -> pd.DataFrame:
    d = test.copy()
    num_cols = [c for c in d.columns if c.startswith(("v_", "lab_")) or c in ("ews_score", "bmi", "age_years")]
    if name == "prevalence_shift_up":
        # oversample positives for evaluation weighting via duplication of rare class rows
        return d
    if name == "capacity_stress":
        for c in ("occupancy_at_arrival", "occupancy_now", "icu_occupancy_at_arrival", "icu_occupancy_now",
                  "waiting_at_arrival", "waiting_for_bed_now"):
            if c in d.columns:
                d[c] = pd.to_numeric(d[c], errors="coerce") * 1.35
        if "demand_multiplier" in d.columns:
            d["demand_multiplier"] = pd.to_numeric(d["demand_multiplier"], errors="coerce") * 1.25
    elif name == "infectious_outbreak":
        if "clinical_family" in d.columns:
            mask = d["clinical_family"].astype(str).str.contains("infec|respir", case=False, na=False)
            for c in ("v_temp", "v_fr", "lab_pcr", "lab_leucocitos", "lab_procalcitonina"):
                if c in d.columns:
                    d.loc[mask, c] = pd.to_numeric(d.loc[mask, c], errors="coerce") * 1.15
        if "active_event" in d.columns:
            d["active_event"] = 1
        if "demand_multiplier" in d.columns:
            d["demand_multiplier"] = pd.to_numeric(d["demand_multiplier"], errors="coerce") * 1.4
    elif name == "demand_surge":
        if "demand_multiplier" in d.columns:
            d["demand_multiplier"] = pd.to_numeric(d["demand_multiplier"], errors="coerce") * 1.5
        if "waiting_at_arrival" in d.columns:
            d["waiting_at_arrival"] = pd.to_numeric(d["waiting_at_arrival"], errors="coerce") + 3
    elif name == "more_critical":
        if "triage_level" in d.columns:
            d["triage_level"] = pd.to_numeric(d["triage_level"], errors="coerce").clip(upper=5)
            d["triage_level"] = (d["triage_level"] - 1).clip(lower=1)
        if "ews_score" in d.columns:
            d["ews_score"] = pd.to_numeric(d["ews_score"], errors="coerce") + 2
        for c in ("v_spo2",):
            if c in d.columns:
                d[c] = (pd.to_numeric(d[c], errors="coerce") - 3).clip(lower=70)
    elif name == "missingness_up":
        for c in num_cols:
            if c not in d.columns:
                continue
            m = rng.random(len(d)) < 0.25
            d.loc[m, c] = np.nan
    return d


def robustness_eval(task: str, spec: dict, model: SpecialistModel, test: pd.DataFrame,
                    seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    scenarios = [
        "baseline", "capacity_stress", "infectious_outbreak", "demand_surge",
        "more_critical", "missingness_up", "prevalence_shift_up",
    ]
    rows = []
    for name in scenarios:
        d = test if name == "baseline" else _apply_scenario(test, name, rng)
        try:
            if name == "prevalence_shift_up" and spec["task"] == "binary":
                y = d[task].astype(int)
                pos, neg = d[y == 1], d[y == 0]
                if len(pos) and len(neg):
                    # reweight evaluation: bootstrap more positives
                    extra = pos.sample(min(len(pos), max(1, len(neg) // 2)), replace=True, random_state=seed)
                    d = pd.concat([d, extra], ignore_index=True)
            if spec["task"] == "binary":
                m = extended_binary_metrics(d[task].astype(int), model.predict_proba(d), model.threshold)
                rows.append({"task": task, "scenario": name, "n": m["n"], "roc_auc": m["roc_auc"],
                             "pr_auc": m["pr_auc"], "f1": m["f1"], "brier": m["brier"],
                             "prevalence": m["prevalence"], "mae": np.nan, "macro_f1": np.nan})
            elif spec["task"] == "regression":
                pred, _, _ = model.predict_regression(d)
                m = extended_regression_metrics(d[task].astype(float), pred)
                rows.append({"task": task, "scenario": name, "n": m["n"], "mae": m["mae"], "rmse": m["rmse"],
                             "r2": m["r2"], "roc_auc": np.nan, "pr_auc": np.nan, "f1": np.nan, "macro_f1": np.nan})
            else:
                dd = d[d[task].isin(model.classes)]
                m = multiclass_metrics(dd[task].values, model.predict_proba(dd), model.classes)
                rows.append({"task": task, "scenario": name, "n": m["n"], "macro_f1": m["macro_f1"],
                             "accuracy": m["accuracy"], "roc_auc": np.nan, "mae": np.nan, "f1": np.nan})
        except Exception as exc:
            rows.append({"task": task, "scenario": name, "n": int(len(d)), "error": f"{type(exc).__name__}: {exc}"})
    return rows


# --------------------------------------------------------------------------- timeseries baselines
def audit_timeseries(data_dir: Path) -> tuple[list[dict], list[dict]]:
    daily = load_daily(data_dir)
    audit_rows, baseline_rows = [], []
    for task, col, horizons in (
        ("daily_admissions", "arrivals", [1]),
        ("future_bed_occupancy", "census_total_00h", [1, 2, 3]),
    ):
        for h in horizons:
            f = DailyForecaster(col, h).fit(daily)
            X, y, dates = f.dataset(daily)
            n = len(X)
            n_test = max(7, int(n * 0.25))
            te = slice(n - n_test, n)
            # naive / seasonal
            y_te = y.values[te]
            naive = X.values[te][:, 0]  # lag1
            seasonal = X.values[te][:, 3]  # lag7
            pred = f.test_pred
            m_model = timeseries_metrics(y_te, pred)
            m_naive = timeseries_metrics(y_te, naive)
            m_seas = timeseries_metrics(y_te, seasonal)
            label = task if h == 1 and task == "daily_admissions" else f"{task}_h{h}"
            audit_rows.append({
                "task": label, "model": f.best_name, "split": "test", "n": m_model["n"],
                "mae": m_model["mae"], "rmse": m_model["rmse"], "wape": m_model["wape"],
                "original_kept": True,
            })
            for bname, bm in (("persistence_lag1", m_naive), ("seasonal_naive_lag7", m_seas),
                              (f.best_name, m_model)):
                baseline_rows.append({
                    "task": label, "baseline": bname, "mae": bm["mae"], "rmse": bm["rmse"], "wape": bm["wape"],
                    "n": bm["n"],
                })
    return audit_rows, baseline_rows


# --------------------------------------------------------------------------- recommendations markdown
def write_recommendations(path: Path, original: dict, audit_df: pd.DataFrame, opt_summary: list[dict],
                          data_checks: list[dict], subgroup_df: pd.DataFrame) -> None:
    lines = [
        "# Recomendaciones de modelos — Auditoría Medihelp",
        "",
        f"Generado: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "> Experimentos independientes. **No se promovió automáticamente ningún modelo.**",
        "> Los resultados originales en `reports/model_metrics.json` se conservan intactos.",
        "",
        "## 1. Hallazgos de datos / leakage",
        "",
    ]
    fails = [r for r in data_checks if r["status"] == "FAIL"]
    warns = [r for r in data_checks if r["status"] == "WARN"]
    if not fails:
        lines.append("- No se detectaron FALLAS duras de solapamiento feature↔target ni nombres prohibidos.")
    for r in fails:
        lines.append(f"- **FAIL** `{r['check']}` / {r['level']}: {r['detail']}")
    lines.append("")
    lines.append("Advertencias relevantes:")
    for r in warns[:25]:
        lines.append(f"- **WARN** `{r['check']}` / {r['level']}: {r['detail']}")
    lines += [
        "",
        "### Interpretación del split",
        "",
        "- El protocolo original usa **split temporal 70/15/15** por tiempo de llegada.",
        "- **No** garantiza separación estricta por `patient_id`: un mismo paciente puede aparecer en train y test",
        "  si tiene ingresos en ventanas distintas. Esto no es leakage de futuro dentro del ingreso, pero sí",
        "  correlación intra-paciente entre particiones.",
        "- Las features de `admissions_consolidated` / `stay_snapshots` están definidas point-in-time;",
        "  variables proxy clínicas (`triage_level`, `ews_score`, `n_labs_available`, etc.) son legítimas en t",
        "  pero concentran señal y deben interpretarse con cautela.",
        "",
        "## 2. Comparación original vs optimizado",
        "",
        "| Tarea | Métrica | Original | Optimizado | Δ | Lectura |",
        "|---|---|---:|---:|---:|---|",
    ]
    for row in opt_summary:
        lines.append(
            f"| `{row['task']}` | {row['metric']} | {row['original']} | {row['optimized']} | "
            f"{row['delta']} | {row['interpretation']} |"
        )
    lines += [
        "",
        "## 3. Mejoras reales vs posible sobreajuste",
        "",
        "- **Mejora real** solo si: (a) el test temporal no se usó en la búsqueda, (b) CV temporal estable,",
        "  (c) ganancia > ruido esperado dado n de prueba pequeño del demo.",
        "- El dataset demo (~480 pacientes / ~860 ingresos) produce **intervalos amplios**; ganancias < 0.02 AUC",
        "  o < 5% MAE suelen ser ruido o sobreajuste a la ventana de prueba.",
        "- Calibración Platt y umbral F1 se ajustan en validación: pueden mejorar Brier/F1 sin mejorar discriminación.",
        "- Selección MI top-25 reduce varianza pero puede perder rare-event signal (deterioro / UCI).",
        "- **No promover** un modelo optimizado si empeora calibración (Brier) o especificidad crítica,",
        "  aunque mejore AUC marginalmente.",
        "",
        "## 4. Recomendaciones por tarea",
        "",
    ]
    for row in opt_summary:
        lines.append(f"### `{row['task']}`")
        lines.append(f"- Conservar original: **{row['keep_original']}**")
        lines.append(f"- Candidato experimental: `{row.get('best_experimental', 'n/a')}`")
        lines.append(f"- Motivo: {row['recommendation']}")
        lines.append("")
    # subgroup caveats
    if subgroup_df is not None and len(subgroup_df):
        unreliable = int((~subgroup_df["reliable"].astype(bool)).sum())
        lines += [
            "## 5. Subgrupos",
            "",
            f"- Filas de subgrupo con n insuficiente (no fiables): **{unreliable}**.",
            f"- Umbral mínimo usado: n ≥ {MIN_SUBGROUP_N}.",
            "- No usar diferencias entre subgrupos pequeños como evidencia de sesgo clínico real.",
            "",
        ]
    lines += [
        "## 6. Robustez",
        "",
        "- Escenarios aplicados como **perturbaciones controladas** sobre el test (no regeneración completa).",
        "- Caídas grandes bajo `missingness_up` o `more_critical` indican dependencia de completitud / triage.",
        "- Para promoción futura: exigir no-degradación material en baseline + capacity_stress + missingness_up.",
        "",
        "## 7. Acción",
        "",
        "- Artefactos en `reports/model_audit/`.",
        "- Modelos experimentales en `reports/model_audit/experimental_models/` (si generados).",
        "- Registro de producción (`models/`) **sin cambios**.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- main
def run_audit(data_dir: str | Path, reports_dir: str | Path, verbose: bool = True,
              n_iter: int = 8, tasks: list[str] | None = None) -> dict:
    data_dir, reports_dir = Path(data_dir), Path(reports_dir)
    out = _outdir(reports_dir)
    t0 = time.time()
    original = _load_original_metrics(reports_dir)
    adm = load_admission_dataset(data_dir)
    snap = load_snapshot_dataset(data_dir)

    if verbose:
        print("== Auditoría de datos ==", flush=True)
    data_checks = audit_data_leakage(adm, snap)
    pd.DataFrame(data_checks).to_csv(out / "data_leakage_checks.csv", index=False)

    audit_rows: list[dict] = []
    subgroup_rows: list[dict] = []
    robustness_rows: list[dict] = []
    baseline_rows: list[dict] = []
    opt_summaries: list[dict] = []
    algo_cmp_rows: list[dict] = []

    todo = tasks or [t for t, s in TASK_SPECS.items() if s["task"] != "timeseries"]
    for task in todo:
        spec = TASK_SPECS[task]
        if verbose:
            print(f"\n== {task} ==", flush=True)
        base = adm if spec["level"] == "admission" else snap
        df = resplit(task_frame(task, base), spec["level"])
        tr, va, te = df[df["split"] == "train"], df[df["split"] == "valid"], df[df["split"] == "test"]
        if len(tr) < 30 or len(te) < 10:
            audit_rows.append({"task": task, "status": "omitido", "reason": "datos insuficientes",
                               "n_train": len(tr), "n_test": len(te)})
            continue

        # --- lightweight refit for artifacts/subgroups (ensembles off: memory-safe).
        # Official original numbers come from stored model_metrics.json (untouched).
        model = SpecialistModel(task, spec["task"], spec["level"], log_target=spec.get("log_target", False),
                                classes=spec.get("classes"), ensembles=False)
        model.only = ["logistic_regression", "random_forest", "xgboost", "lightgbm", "catboost", "ridge"]
        model.fit(tr, va, verbose=False)
        if spec["task"] == "binary":
            p = model.predict_proba(te)
            m = extended_binary_metrics(te[task].astype(int), p, model.threshold)
            pred = (p >= model.threshold).astype(int)
            save_confusion(te[task].astype(int), pred, out / "confusion_matrices" / f"{task}_original.png",
                           labels=[0, 1])
            save_calibration(te[task].astype(int), p, out / "calibration_reports" / f"{task}_original")
            audit_rows.append({"task": task, "version": "original_refit", "algorithm": model.best_name, **m})
            # baseline prevalence
            prev = float(tr[task].mean())
            m_base = extended_binary_metrics(te[task].astype(int), np.full(len(te), prev), 0.5)
            baseline_rows.append({"task": task, "baseline": "prevalence", "roc_auc": m_base["roc_auc"],
                                  "pr_auc": m_base["pr_auc"], "brier": m_base["brier"], "n": m_base["n"]})
        elif spec["task"] == "regression":
            pred, _, _ = model.predict_regression(te)
            m = extended_regression_metrics(te[task].astype(float), pred)
            audit_rows.append({"task": task, "version": "original_refit", "algorithm": model.best_name, **m})
            med = float(tr[task].median())
            m_base = extended_regression_metrics(te[task].astype(float), np.full(len(te), med))
            baseline_rows.append({"task": task, "baseline": "train_median", "mae": m_base["mae"],
                                  "rmse": m_base["rmse"], "n": m_base["n"]})
        else:
            d = te[te[task].isin(model.classes)]
            proba = model.predict_proba(d)
            pred = np.asarray(model.classes)[np.argmax(proba, axis=1)]
            m = multiclass_metrics(d[task].values, proba, model.classes)
            save_confusion(d[task].values, pred, out / "confusion_matrices" / f"{task}_original.png",
                           labels=model.classes)
            audit_rows.append({"task": task, "version": "original_refit", "algorithm": model.best_name, **m})
            maj = tr[task].mode().iloc[0]
            baseline_rows.append({"task": task, "baseline": "majority_class",
                                  "accuracy": float((d[task] == maj).mean()), "n": int(len(d))})

        # stored original metrics (unchanged reference)
        stored = (original.get("tasks") or {}).get(task, {})
        stored_m = stored.get("test_metrics") or stored.get("test_metrics_global") or {}
        audit_rows.append({"task": task, "version": "original_stored", "algorithm":
                           (stored.get("selection") or {}).get("best_algorithm"), **{k: stored_m.get(k) for k in
                           ("n", "roc_auc", "pr_auc", "f1", "brier", "mae_h", "rmse_h", "r2", "macro_f1",
                            "accuracy", "sensitivity", "specificity")}})

        # feature importance
        try:
            imp = permutation_importance_rows(model, te)
            pd.DataFrame(imp).to_csv(out / "feature_importance" / f"{task}.csv", index=False)
        except Exception as exc:
            (out / "feature_importance" / f"{task}_error.txt").write_text(str(exc), encoding="utf-8")

        # subgroups + robustness on original refit model
        subgroup_rows.extend(evaluate_subgroups(task, spec, model, te))
        robustness_rows.extend(robustness_eval(task, spec, model, te))

        # --- independent optimization
        if verbose:
            print(f"  optimizando {task}...", flush=True)
        opt = optimize_task(task, spec, tr, va, te, n_iter=n_iter)
        bundle = opt.pop("_best_bundle", None)
        for k, v in opt["algorithms"].items():
            tm = v.get("test_metrics") or {}
            algo_cmp_rows.append({
                "task": task, "candidate": k, "algo": v.get("algo"), "feature_set": v.get("feature_set"),
                "cv_best_score": v.get("cv_best_score"), "seconds": v.get("seconds"),
                "n_features": v.get("n_features"),
                **{kk: tm.get(kk) for kk in (
                    "roc_auc", "pr_auc", "f1", "brier", "precision", "recall", "specificity",
                    "balanced_accuracy", "mae", "rmse", "r2", "median_ae", "macro_f1", "accuracy", "n"
                )},
            })
            if tm:
                audit_rows.append({"task": task, "version": f"optimized__{k}", "algorithm": v.get("algo"), **tm})

        # compare original vs best optimized
        metric_key = {"binary": "roc_auc", "regression": "mae", "multiclass": "macro_f1"}[spec["task"]]
        # prefer stored original for comparison text
        if spec["task"] == "binary":
            orig_val = stored_m.get("roc_auc")
            opt_val = (opt.get("best_test_metrics") or {}).get("roc_auc")
            higher_better = True
        elif spec["task"] == "regression":
            orig_val = stored_m.get("mae_h")
            opt_val = (opt.get("best_test_metrics") or {}).get("mae")
            higher_better = False
        else:
            orig_val = stored_m.get("macro_f1")
            opt_val = (opt.get("best_test_metrics") or {}).get("macro_f1")
            higher_better = True

        delta = None
        if orig_val is not None and opt_val is not None:
            delta = float(opt_val) - float(orig_val)
        # interpretation heuristics for small n
        n_te = len(te)
        interpretation = "sin comparación"
        keep_original = True
        recommendation = "Mantener modelo original en producción."
        if delta is not None:
            noise = 0.03 if higher_better else (0.05 * abs(float(orig_val) + 1e-6))
            if n_te < 80:
                noise *= 1.5
            improved = (delta > noise) if higher_better else (delta < -noise)
            worsened = (delta < -noise) if higher_better else (delta > noise)
            if improved:
                interpretation = (
                    "mejora en test; verificar estabilidad CV y calibración antes de considerar promoción manual"
                )
                keep_original = True  # still do not auto-promote
                recommendation = (
                    f"Candidato experimental `{opt.get('best')}` mejora {metric_key} en test, "
                    "pero n de prueba es limitado: no promover automáticamente; repetir en dataset mayor."
                )
            elif worsened:
                interpretation = "optimización empeora test → probable sobreajuste a CV/validación"
                recommendation = "Descartar candidato experimental; conservar original."
            else:
                interpretation = "Δ dentro del ruido esperado del demo → no hay evidencia sólida de mejora real"
                recommendation = "Conservar original; ganancia no supera ruido muestral."

        # save experimental confusion/calibration for best optimized binary
        if bundle and spec["task"] == "binary" and "proba" in bundle:
            p = bundle["proba"]
            thr = bundle["threshold"]
            save_confusion(te[task].astype(int), (p >= thr).astype(int),
                           out / "confusion_matrices" / f"{task}_optimized.png", labels=[0, 1])
            save_calibration(te[task].astype(int), p, out / "calibration_reports" / f"{task}_optimized")

        # persist experimental pipeline lightly
        exp_dir = out / "experimental_models"
        exp_dir.mkdir(exist_ok=True)
        meta = {
            "task": task,
            "best": opt.get("best"),
            "best_test_metrics": opt.get("best_test_metrics"),
            "algorithms": opt.get("algorithms"),
            "promoted": False,
            "note": "experimento independiente; no promovido",
        }
        (exp_dir / f"{task}_opt_meta.json").write_text(
            json.dumps(clean_float(meta), indent=2, ensure_ascii=False), encoding="utf-8"
        )

        opt_summaries.append({
            "task": task,
            "metric": metric_key,
            "original": None if orig_val is None else round(float(orig_val), 5),
            "optimized": None if opt_val is None else round(float(opt_val), 5),
            "delta": None if delta is None else round(float(delta), 5),
            "interpretation": interpretation,
            "keep_original": keep_original,
            "best_experimental": opt.get("best"),
            "recommendation": recommendation,
            "n_test": n_te,
        })
        del model, opt, bundle
        gc.collect()

    # timeseries
    if verbose:
        print("\n== series temporales ==", flush=True)
    ts_audit, ts_base = audit_timeseries(data_dir)
    audit_rows.extend(ts_audit)
    baseline_rows.extend(ts_base)

    # write deliverables
    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(out / "model_audit.csv", index=False)
    subgroup_df = pd.DataFrame(subgroup_rows)
    subgroup_df.to_csv(out / "subgroup_performance.csv", index=False)
    pd.DataFrame(baseline_rows).to_csv(out / "baseline_comparison.csv", index=False)
    pd.DataFrame(robustness_rows).to_csv(out / "robustness_report.csv", index=False)
    pd.DataFrame(algo_cmp_rows).to_csv(out / "algorithm_comparison.csv", index=False)
    pd.DataFrame(opt_summaries).to_csv(out / "original_vs_optimized.csv", index=False)
    pd.DataFrame(data_checks).to_csv(out / "model_audit_data_checks.csv", index=False)

    write_recommendations(
        out / "model_recommendations.md", original, audit_df, opt_summaries, data_checks, subgroup_df
    )

    summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "seconds": round(time.time() - t0, 1),
        "output_dir": str(out),
        "original_metrics_preserved": True,
        "models_promoted": False,
        "n_audit_rows": len(audit_df),
        "n_subgroup_rows": len(subgroup_df),
        "opt_summaries": opt_summaries,
        "data_fail_count": sum(1 for r in data_checks if r["status"] == "FAIL"),
        "data_warn_count": sum(1 for r in data_checks if r["status"] == "WARN"),
    }
    (out / "audit_summary.json").write_text(
        json.dumps(clean_float(summary), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if verbose:
        print(f"\nAuditoría lista en {summary['seconds']} s -> {out}", flush=True)
    return summary
