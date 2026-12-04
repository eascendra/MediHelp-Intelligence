"""Shared ML utilities: dataset assembly with temporal splits, preprocessing, candidate models, metrics."""
from __future__ import annotations

import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
                             f1_score, log_loss, mean_absolute_error, median_absolute_error, r2_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ..features import ADMISSION_CATEGORICAL, ADMISSION_NUMERIC, SNAPSHOT_CATEGORICAL, SNAPSHOT_NUMERIC
from ..schema import rel_path

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

HAS_XGB = importlib.util.find_spec("xgboost") is not None
HAS_LGBM = importlib.util.find_spec("lightgbm") is not None
HAS_CATBOOST = importlib.util.find_spec("catboost") is not None
HAS_LIFELINES = importlib.util.find_spec("lifelines") is not None
HAS_RIVER = importlib.util.find_spec("river") is not None
HAS_MLFLOW = importlib.util.find_spec("mlflow") is not None

UNIT_CLASSES = ["Observación", "Hospitalización general", "Cuidados intermedios", "UCI adultos", "Aislamiento",
                "Pediatría", "Obstetricia"]


def library_status() -> dict:
    return {"xgboost": HAS_XGB, "lightgbm": HAS_LGBM, "catboost": HAS_CATBOOST, "lifelines": HAS_LIFELINES,
            "river": HAS_RIVER, "mlflow": HAS_MLFLOW}


# ---------------------------------------------------------------------------------- datasets
def temporal_split(times: pd.Series, train=0.70, valid=0.15) -> pd.Series:
    """Chronological split by event time: oldest -> train, then valid, newest -> test."""
    r = times.rank(method="first") / len(times)
    return pd.Series(np.where(r <= train, "train", np.where(r <= train + valid, "valid", "test")), index=times.index)


def resplit(df: pd.DataFrame, level: str, train=0.70, valid=0.15) -> pd.DataFrame:
    """Chronological split computed on the rows where a task's label is defined (group-aware for snapshots)."""
    df = df.copy()
    if level == "snapshot":
        adm = df.drop_duplicates("admission_id")[["admission_id", "arrival_time"]].copy()
        adm["split"] = temporal_split(pd.to_datetime(adm["arrival_time"]), train, valid).values
        df["split"] = df["admission_id"].map(dict(zip(adm["admission_id"], adm["split"])))
    else:
        df["split"] = temporal_split(pd.to_datetime(df["arrival_time"]), train, valid).values
    return df


def load_admission_dataset(data_dir: str | Path) -> pd.DataFrame:
    d = Path(data_dir)
    X = pd.read_csv(d / rel_path("admissions_consolidated"), low_memory=False, parse_dates=["arrival_time", "observation_time"])
    y = pd.read_csv(d / rel_path("labels_admission"), low_memory=False)
    df = X.merge(y.drop(columns=["observation_time"]), on="admission_id", how="inner")
    df["split"] = temporal_split(df["arrival_time"])
    return df


def load_snapshot_dataset(data_dir: str | Path) -> pd.DataFrame:
    d = Path(data_dir)
    X = pd.read_csv(d / rel_path("stay_snapshots"), low_memory=False, parse_dates=["snapshot_time", "arrival_time"])
    y = pd.read_csv(d / rel_path("labels_stay_snapshots"), low_memory=False).drop(columns=["admission_id", "snapshot_time"])
    df = X.merge(y, on="snapshot_id", how="inner")
    # group-aware temporal split: every snapshot of an admission falls in the split of its arrival time
    adm = df.drop_duplicates("admission_id")[["admission_id", "arrival_time"]]
    adm["split"] = temporal_split(adm["arrival_time"]).values
    df = df.merge(adm[["admission_id", "split"]], on="admission_id")
    return df


def feature_lists(level: str) -> tuple[list[str], list[str]]:
    if level == "snapshot":
        return list(SNAPSHOT_NUMERIC), list(SNAPSHOT_CATEGORICAL)
    return list(ADMISSION_NUMERIC), list(ADMISSION_CATEGORICAL)


def make_preprocessor(num: list[str], cat: list[str], scale: bool = True) -> ColumnTransformer:
    num_steps = [("imp", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True))]
    if scale:
        num_steps.append(("sc", StandardScaler()))
    cat_pipe = Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="NA", keep_empty_features=True)),
                         ("oh", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5, sparse_output=False))])
    return ColumnTransformer([("num", Pipeline(num_steps), num), ("cat", cat_pipe, cat)], remainder="drop",
                             verbose_feature_names_out=False)


def prepare_X(df: pd.DataFrame, num: list[str], cat: list[str]) -> pd.DataFrame:
    X = df.reindex(columns=num + cat).copy()
    for c in num:
        X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
    for c in cat:
        X[c] = X[c].astype(object).where(X[c].notna(), None)
        X[c] = X[c].map(lambda v: None if v is None else str(v))
    return X


# ---------------------------------------------------------------------------------- candidates
def candidate_estimators(task: str, n_classes: int = 2, seed: int = 42) -> dict:
    """task: 'binary' | 'multiclass' | 'regression'. Only installed libraries are included."""
    c: dict = {}
    if task in ("binary", "multiclass"):
        c["logistic_regression"] = LogisticRegression(max_iter=3000, C=0.5, class_weight="balanced")
        c["random_forest"] = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, max_features="sqrt",
                                                    class_weight="balanced_subsample", n_jobs=-1, random_state=seed)
        if HAS_XGB:
            from xgboost import XGBClassifier
            kw = dict(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.85, colsample_bytree=0.8,
                      reg_lambda=1.0, random_state=seed, n_jobs=4, verbosity=0, tree_method="hist")
            if task == "multiclass":
                kw.update(objective="multi:softprob", num_class=n_classes)
            c["xgboost"] = XGBClassifier(**kw)
        if HAS_LGBM:
            from lightgbm import LGBMClassifier
            c["lightgbm"] = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=10,
                                           subsample=0.85, subsample_freq=1, colsample_bytree=0.8, random_state=seed,
                                           verbose=-1, n_jobs=4)
        if HAS_CATBOOST:
            from catboost import CatBoostClassifier
            c["catboost"] = CatBoostClassifier(iterations=400, depth=5, learning_rate=0.05, random_seed=seed, verbose=0,
                                               loss_function="MultiClass" if task == "multiclass" else "Logloss",
                                               thread_count=4, allow_writing_files=False)
    else:
        c["ridge"] = Ridge(alpha=3.0)
        c["random_forest"] = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, max_features=0.5, n_jobs=-1,
                                                   random_state=seed)
        if HAS_XGB:
            from xgboost import XGBRegressor
            c["xgboost"] = XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.85,
                                        colsample_bytree=0.8, random_state=seed, n_jobs=4, verbosity=0, tree_method="hist")
        if HAS_LGBM:
            from lightgbm import LGBMRegressor
            c["lightgbm"] = LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=10,
                                          subsample=0.85, subsample_freq=1, colsample_bytree=0.8, random_state=seed,
                                          verbose=-1, n_jobs=4)
        if HAS_CATBOOST:
            from catboost import CatBoostRegressor
            c["catboost"] = CatBoostRegressor(iterations=400, depth=5, learning_rate=0.05, random_seed=seed, verbose=0,
                                              thread_count=4, allow_writing_files=False)
    return c


def is_linear(name: str) -> bool:
    return name in ("logistic_regression", "ridge")


# ---------------------------------------------------------------------------------- metrics
def binary_metrics(y, p, threshold: float = 0.5) -> dict:
    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    out = {"n": int(len(y)), "prevalence": float(y.mean()), "brier": float(brier_score_loss(y, p)),
           "brier_baseline_prevalence": float(brier_score_loss(y, np.full(len(y), y.mean()))) if len(y) else np.nan,
           "log_loss": float(log_loss(y, p, labels=[0, 1])), "threshold": float(threshold)}
    if len(np.unique(y)) == 2:
        out["roc_auc"] = float(roc_auc_score(y, p))
        out["pr_auc"] = float(average_precision_score(y, p))
    else:
        out["roc_auc"] = out["pr_auc"] = np.nan
    pred = (p >= threshold).astype(int)
    out["f1"] = float(f1_score(y, pred, zero_division=0))
    out["accuracy"] = float(accuracy_score(y, pred))
    out["sensitivity"] = float(((pred == 1) & (y == 1)).sum() / max(1, (y == 1).sum()))
    out["specificity"] = float(((pred == 0) & (y == 0)).sum() / max(1, (y == 0).sum()))
    return out


def best_f1_threshold(y, p) -> float:
    y = np.asarray(y).astype(int)
    best, thr = -1, 0.5
    for t in np.linspace(0.05, 0.95, 37):
        f = f1_score(y, (np.asarray(p) >= t).astype(int), zero_division=0)
        if f > best:
            best, thr = f, t
    return float(thr)


def multiclass_metrics(y, proba, classes) -> dict:
    y = np.asarray(y)
    pred = np.asarray(classes)[np.argmax(proba, axis=1)]
    out = {"n": int(len(y)), "accuracy": float(accuracy_score(y, pred)),
           "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
           "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
           "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0))}
    try:  # encode to column indices: sklearn's log_loss assumes lexicographically ordered string labels
        idx = {c: i for i, c in enumerate(classes)}
        y_idx = np.array([idx[v] for v in y])
        out["log_loss"] = float(log_loss(y_idx, np.clip(proba, 1e-9, 1), labels=list(range(len(classes)))))
    except (ValueError, KeyError):
        out["log_loss"] = np.nan
    return out


def regression_metrics(y, pred, lo=None, hi=None) -> dict:
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    out = {"n": int(len(y)), "mae_h": float(mean_absolute_error(y, pred)), "median_ae_h": float(median_absolute_error(y, pred)),
           "rmse_h": float(np.sqrt(np.mean((y - pred) ** 2))), "r2": float(r2_score(y, pred)) if len(y) > 1 else np.nan,
           "mae_baseline_median_h": float(np.mean(np.abs(y - np.median(y))))}
    if lo is not None and hi is not None:
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        out["interval_coverage_80"] = float(((y >= lo) & (y <= hi)).mean())
        out["interval_mean_width_h"] = float(np.mean(hi - lo))
    return out


def concordance_index(time, pred_risk_or_time, event, higher_is_longer: bool = True) -> float:
    """Harrell's C-index (O(n^2) vectorised in blocks; fine for <= ~20k rows)."""
    t = np.asarray(time, float)
    s = np.asarray(pred_risk_or_time, float)
    e = np.asarray(event).astype(bool)
    if not higher_is_longer:
        s = -s
    n = len(t)
    if n > 20000:
        idx = np.random.default_rng(0).choice(n, 20000, replace=False)
        t, s, e = t[idx], s[idx], e[idx]
    conc = disc = 0.0
    for i in np.flatnonzero(e):
        mask = t > t[i]
        if not mask.any():
            continue
        si = s[i]
        sj = s[mask]
        conc += np.sum(sj > si) + 0.5 * np.sum(sj == si)
        disc += mask.sum()
    return float(conc / disc) if disc else np.nan


def clean_float(d):
    if isinstance(d, dict):
        return {k: clean_float(v) for k, v in d.items()}
    if isinstance(d, list):
        return [clean_float(v) for v in d]
    if isinstance(d, (np.floating, float)):
        return None if np.isnan(d) else round(float(d), 5)
    if isinstance(d, np.integer):
        return int(d)
    return d
