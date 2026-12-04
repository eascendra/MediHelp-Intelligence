"""Survival models for LOS / remaining stay with right-censoring at the data cut-off.

* ``WeibullAFT`` - built-in penalised Weibull accelerated-failure-time model (scipy L-BFGS, analytic gradient).
* ``CoxPHModel`` - lifelines CoxPHFitter when lifelines is installed (optional).
Both share the same preprocessing (imputation + one-hot + scaling) as the tabular models.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .common import HAS_LIFELINES, concordance_index, feature_lists, make_preprocessor, prepare_X

warnings.filterwarnings("ignore", module="lifelines")
warnings.filterwarnings("ignore", message=".*keyword-only.*")


class WeibullAFT:
    def __init__(self, level: str = "admission", l2: float = 1.0):
        self.level = level
        self.l2 = l2
        self.num, self.cat = feature_lists(level)
        self.prep = None
        self.beta = None
        self.log_sigma = 0.0
        self.keep = None

    def _design(self, df, fit=False):
        X = prepare_X(df, self.num, self.cat)
        if fit:
            self.prep = make_preprocessor(self.num, self.cat, scale=True).fit(X)
        M = self.prep.transform(X)
        if fit:
            self.keep = np.flatnonzero(M.std(axis=0) > 1e-8)
        M = M[:, self.keep]
        return np.hstack([np.ones((len(M), 1)), M])

    def fit(self, df: pd.DataFrame, duration: str, event: str) -> "WeibullAFT":
        X = self._design(df, fit=True)
        t = np.maximum(df[duration].astype(float).values, 0.5)
        d = df[event].astype(float).values
        lt = np.log(t)
        p = X.shape[1]
        l2 = self.l2

        def f(theta):
            b, ls = theta[:p], theta[p]
            s = np.exp(ls)
            z = (lt - X @ b) / s
            ez = np.exp(np.clip(z, -50, 50))
            ll = np.sum(d * (z - ls) - ez)
            g_z = d - ez
            gb = -(X.T @ g_z) / s
            gls = -np.sum(g_z * z) - d.sum()
            pen = l2 * np.sum(b[1:] ** 2)
            grad = np.concatenate([-gb + np.r_[0, 2 * l2 * b[1:]], [-gls]])
            return -ll + pen, grad

        x0 = np.zeros(p + 1)
        x0[0] = np.mean(lt)
        res = minimize(f, x0, jac=True, method="L-BFGS-B", options={"maxiter": 2000})
        self.beta, self.log_sigma = res.x[:p], res.x[p]
        self.converged = bool(res.success)
        return self

    def predict_quantile(self, df: pd.DataFrame, q: float = 0.5) -> np.ndarray:
        X = self._design(df)
        return np.exp(X @ self.beta) * (-np.log(1 - q)) ** np.exp(self.log_sigma)

    def survival_function(self, df: pd.DataFrame, times: np.ndarray) -> np.ndarray:
        X = self._design(df)
        mu = X @ self.beta
        s = np.exp(self.log_sigma)
        return np.exp(-np.exp((np.log(np.maximum(times, 1e-6))[None, :] - mu[:, None]) / s))

    def evaluate(self, df, duration, event) -> dict:
        med = self.predict_quantile(df, 0.5)
        lo, hi = self.predict_quantile(df, 0.1), self.predict_quantile(df, 0.9)
        t, e = df[duration].astype(float).values, df[event].astype(int).values
        obs = e == 1
        return {"n": int(len(df)), "events": int(obs.sum()), "c_index": concordance_index(t, med, e),
                "mae_h_observed": float(np.mean(np.abs(t[obs] - med[obs]))) if obs.any() else np.nan,
                "interval_coverage_80_observed": float(np.mean((t[obs] >= lo[obs]) & (t[obs] <= hi[obs]))) if obs.any() else np.nan,
                "sigma": float(np.exp(self.log_sigma)), "converged": self.converged}


class CoxPHModel:
    def __init__(self, level: str = "admission", penalizer: float = 0.1):
        self.level = level
        self.penalizer = penalizer
        self.num, self.cat = feature_lists(level)
        self.prep = None
        self.cph = None
        self.cols = None

    def _frame(self, df, fit=False):
        X = prepare_X(df, self.num, self.cat)
        if fit:
            self.prep = make_preprocessor(self.num, self.cat, scale=True).fit(X)
        M = self.prep.transform(X)
        names = [f"f{i}" for i in range(M.shape[1])]
        F = pd.DataFrame(M, columns=names, index=df.index)
        if fit:
            self.cols = [c for c in names if F[c].std() > 1e-8]
        return F[self.cols]

    def fit(self, df, duration, event):
        if not HAS_LIFELINES:
            raise ImportError("lifelines not installed")
        from lifelines import CoxPHFitter
        F = self._frame(df, fit=True)
        F["_T"] = np.maximum(df[duration].astype(float).values, 0.5)
        F["_E"] = df[event].astype(int).values
        self.cph = CoxPHFitter(penalizer=self.penalizer, l1_ratio=0.0)
        self.cph.fit(F, duration_col="_T", event_col="_E", show_progress=False)
        return self

    def predict_median(self, df):
        F = self._frame(df)
        m = self.cph.predict_median(F)
        return np.asarray(m, dtype=float).ravel()

    def evaluate(self, df, duration, event) -> dict:
        F = self._frame(df)
        risk = np.asarray(self.cph.predict_partial_hazard(F)).ravel()
        t, e = df[duration].astype(float).values, df[event].astype(int).values
        return {"n": int(len(df)), "events": int(e.sum()), "c_index": concordance_index(t, risk, e, higher_is_longer=False)}
