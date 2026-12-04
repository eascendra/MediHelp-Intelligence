"""SpecialistModel: per-target model selection (LR / RF / XGBoost / LightGBM / CatBoost + soft-voting and
stacking ensembles), probability calibration, decision threshold and split-conformal prediction intervals."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import StackingClassifier, StackingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline

from .common import (best_f1_threshold, binary_metrics, candidate_estimators, feature_lists, is_linear,
                     make_preprocessor, multiclass_metrics, prepare_X, regression_metrics)


class PlattCalibrator:
    """Sigmoid calibration fitted on held-out (validation) predictions."""

    def __init__(self):
        self.lr = LogisticRegression(C=1e4, max_iter=2000)

    def fit(self, p, y):
        z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
        self.lr.fit(z, np.asarray(y).astype(int))
        return self

    def transform(self, p):
        z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
        return self.lr.predict_proba(z)[:, 1]


class AveragingEnsemble:
    """Soft-voting ensemble over already fitted pipelines."""

    def __init__(self, members: list, names: list[str], task: str):
        self.members, self.names, self.task = members, names, task
        self.classes_ = getattr(members[0], "classes_", None)

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.members], axis=0)

    def predict(self, X):
        if self.task == "regression":
            return np.mean([m.predict(X) for m in self.members], axis=0)
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class SpecialistModel:
    """Model for one target. ``task``: binary | multiclass | regression. ``level``: admission | snapshot."""

    def __init__(self, target: str, task: str, level: str = "admission", log_target: bool = False,
                 classes: list | None = None, seed: int = 42, ensembles: bool = True, max_train_rows: int = 200_000):
        self.target, self.task, self.level = target, task, level
        self.log_target = log_target
        self.classes = classes
        self.seed = seed
        self.ensembles = ensembles
        self.max_train_rows = max_train_rows
        self.num, self.cat = feature_lists(level)
        self.model = None
        self.best_name = None
        self.calibrator = None
        self.threshold = 0.5
        self.conformal = (0.0, 0.0)
        self.valid_scores: dict = {}
        self.fit_seconds: dict = {}
        self.train_rows = 0
        self.feature_ranges: dict = {}
        self.label_encoder: dict | None = None
        self.only: list[str] | None = None  # restrict candidate algorithms (used by segment specialists)

    # ------------------------------------------------------------------ helpers
    def _y(self, df):
        y = df[self.target]
        if self.task == "binary":
            return y.astype(int).values
        if self.task == "multiclass":
            return y.map(self.label_encoder).astype(int).values
        y = y.astype(float).values
        return np.log1p(y) if self.log_target else y

    def _pipe(self, name, est):
        return Pipeline([("prep", make_preprocessor(self.num, self.cat, scale=is_linear(name))), ("model", est)])

    def _raw_proba(self, model, X):
        p = model.predict_proba(X)
        return p[:, 1] if self.task == "binary" else p

    def _score(self, y, pred) -> float:
        """Higher is better."""
        if self.task == "binary":
            m = binary_metrics(y, pred)
            return m["roc_auc"] if not np.isnan(m["roc_auc"]) else -m["brier"]
        if self.task == "multiclass":
            return -multiclass_metrics(y, pred, list(range(len(self.classes))))["log_loss"]
        yt = np.expm1(y) if self.log_target else y
        pt = np.expm1(pred) if self.log_target else pred
        return -float(np.mean(np.abs(yt - pt)))

    # ------------------------------------------------------------------ fit
    def fit(self, train: pd.DataFrame, valid: pd.DataFrame, verbose: bool = False) -> "SpecialistModel":
        if len(train) > self.max_train_rows:
            train = train.sample(self.max_train_rows, random_state=self.seed)
        if self.task == "multiclass":
            present = [c for c in self.classes if c in set(train[self.target])]
            self.classes = present
            self.label_encoder = {c: i for i, c in enumerate(self.classes)}
            valid = valid[valid[self.target].isin(self.classes)]
        Xtr, ytr = prepare_X(train, self.num, self.cat), self._y(train)
        Xva, yva = prepare_X(valid, self.num, self.cat), self._y(valid)
        self.train_rows = len(Xtr)
        for c in self.num:
            s = Xtr[c].dropna()
            if len(s):
                self.feature_ranges[c] = (float(s.quantile(0.005)), float(s.quantile(0.995)))
        cands = candidate_estimators(self.task, n_classes=len(self.classes or [0, 1]), seed=self.seed)
        if self.only:
            cands = {k: v for k, v in cands.items() if k in self.only} or cands
        fitted, preds = {}, {}
        for name, est in cands.items():
            t0 = time.time()
            try:
                pipe = self._pipe(name, est).fit(Xtr, ytr)
            except Exception as exc:  # a failing optional library must not stop training
                self.valid_scores[name] = f"error: {type(exc).__name__}"
                continue
            self.fit_seconds[name] = round(time.time() - t0, 2)
            pv = self._raw_proba(pipe, Xva) if self.task != "regression" else pipe.predict(Xva)
            fitted[name], preds[name] = pipe, pv
            self.valid_scores[name] = self._score(yva, pv)
            if verbose:
                print(f"    {self.target:<28} {name:<20} valid={self.valid_scores[name]:.4f}")
        ranked = sorted(preds, key=lambda n: self.valid_scores[n], reverse=True)
        if self.ensembles and len(ranked) >= 3:
            top = ranked[:3]
            vote = AveragingEnsemble([fitted[n] for n in top], top, self.task)
            pv = self._raw_proba(vote, Xva) if self.task != "regression" else vote.predict(Xva)
            fitted["soft_voting_top3"], preds["soft_voting_top3"] = vote, pv
            self.valid_scores["soft_voting_top3"] = self._score(yva, pv)
            try:
                t0 = time.time()
                base = [(n, clone(fitted[n])) for n in top]
                if self.task == "regression":
                    st = StackingRegressor(base, final_estimator=Ridge(alpha=1.0), cv=3, n_jobs=1)
                else:
                    st = StackingClassifier(base, final_estimator=LogisticRegression(max_iter=2000), cv=3,
                                            stack_method="predict_proba", n_jobs=1)
                st.fit(Xtr, ytr)
                self.fit_seconds["stacking_top3"] = round(time.time() - t0, 2)
                pv = self._raw_proba(st, Xva) if self.task != "regression" else st.predict(Xva)
                fitted["stacking_top3"], preds["stacking_top3"] = st, pv
                self.valid_scores["stacking_top3"] = self._score(yva, pv)
            except Exception as exc:
                self.valid_scores["stacking_top3"] = f"error: {type(exc).__name__}"
        best = max(preds, key=lambda n: self.valid_scores[n])
        self.best_name, self.model = best, fitted[best]
        pv = preds[best]
        if self.task == "binary" and len(np.unique(yva)) == 2:
            self.calibrator = PlattCalibrator().fit(pv, yva)
            self.threshold = best_f1_threshold(yva, self.calibrator.transform(pv))
        if self.task == "regression":
            r = yva - pv
            self.conformal = (float(np.quantile(r, 0.10)), float(np.quantile(r, 0.90)))
        return self

    # ------------------------------------------------------------------ predict
    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = prepare_X(df, self.num, self.cat)
        p = self._raw_proba(self.model, X)
        if self.task == "binary" and self.calibrator is not None:
            p = self.calibrator.transform(p)
        return p

    def predict_regression(self, df: pd.DataFrame):
        X = prepare_X(df, self.num, self.cat)
        z = self.model.predict(X)
        lo, hi = z + self.conformal[0], z + self.conformal[1]
        if self.log_target:
            return np.maximum(np.expm1(z), 0), np.maximum(np.expm1(lo), 0), np.expm1(hi)
        return z, lo, hi

    def evaluate(self, df: pd.DataFrame) -> dict:
        if self.task == "binary":
            return binary_metrics(df[self.target].astype(int), self.predict_proba(df), self.threshold)
        if self.task == "multiclass":
            d = df[df[self.target].isin(self.classes)]
            return multiclass_metrics(d[self.target].values, self.predict_proba(d), self.classes)
        pred, lo, hi = self.predict_regression(df)
        return regression_metrics(df[self.target].astype(float), pred, lo, hi)

    def out_of_range(self, row: dict) -> list[str]:
        out = []
        for c, (lo, hi) in self.feature_ranges.items():
            v = row.get(c)
            if v is None or (isinstance(v, float) and np.isnan(v)):
                continue
            span = hi - lo
            if v < lo - 0.25 * span or v > hi + 0.25 * span:
                out.append(c)
        return out

    def summary(self) -> dict:
        return {"target": self.target, "task": self.task, "level": self.level, "best_algorithm": self.best_name,
                "valid_scores": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in self.valid_scores.items()},
                "fit_seconds": self.fit_seconds, "train_rows": self.train_rows, "threshold": self.threshold,
                "conformal_log_residual_q10_q90": self.conformal, "classes": self.classes}
