"""Temporal models: daily admissions (target 9) and future bed occupancy at +1/+2/+3 days (target 10).

Features are strictly past-only (lags / rolling means of the series) plus calendar and planned demand context
known in advance (weekday, month, holiday, planned demand multiplier from the temporal context)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..schema import rel_path
from .common import HAS_LGBM


def load_daily(data_dir) -> pd.DataFrame:
    d = Path(data_dir)
    dc = pd.read_csv(d / rel_path("daily_census"))
    ctx = pd.read_csv(d / rel_path("temporal_context"))[["date", "weekday", "month", "is_weekend", "is_holiday",
                                                          "demand_multiplier", "general_multiplier", "active_events"]]
    df = dc.merge(ctx, on="date", how="left").sort_values("date").reset_index(drop=True)
    df["is_weekend"] = df["is_weekend"].astype(int)
    df["is_holiday"] = df["is_holiday"].astype(int)
    df["event_active"] = (df["active_events"].fillna("").str.len() > 0).astype(int)
    return df


def _features(df: pd.DataFrame, col: str) -> pd.DataFrame:
    f = pd.DataFrame(index=df.index)
    s = df[col].astype(float)
    for lag in (1, 2, 3, 7, 14):
        f[f"lag{lag}"] = s.shift(lag)
    f["roll7"] = s.shift(1).rolling(7, min_periods=3).mean()
    f["roll28"] = s.shift(1).rolling(28, min_periods=7).mean()
    for c in ("weekday", "month", "is_weekend", "is_holiday", "demand_multiplier", "event_active"):
        f[c] = df[c].astype(float)
    for k in range(7):
        f[f"dow_{k}"] = (df["weekday"] == k).astype(float)
    return f


def _metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    denom = np.maximum((np.abs(y) + np.abs(p)) / 2, 1e-9)
    return {"n_days": int(len(y)), "mae": float(np.mean(np.abs(y - p))), "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
            "smape_pct": float(100 * np.mean(np.abs(y - p) / denom))}


class LagModel:
    """Naive forecaster (persistence / seasonal naive) exposed with the sklearn fit/predict API so it competes
    with the learned models during selection."""

    def __init__(self, col_index: int):
        self.col_index = col_index

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.asarray(X)[:, self.col_index]


def _models() -> dict:
    m = {"persistence_lag1": LagModel(0), "seasonal_naive_lag7": LagModel(3),
         "poisson_glm": make_pipeline(StandardScaler(), PoissonRegressor(alpha=0.5, max_iter=3000)),
         "ridge": make_pipeline(StandardScaler(), Ridge(alpha=3.0)),
         "gradient_boosting": GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8,
                                                        random_state=0)}
    if HAS_LGBM:
        from lightgbm import LGBMRegressor
        m["lightgbm"] = LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=7, min_child_samples=5, verbose=-1,
                                      random_state=0)
    return m


class DailyForecaster:
    """Fits several regressors for a daily series target at a given horizon and keeps the best (valid MAE)."""

    def __init__(self, col: str, horizon: int = 1, test_frac: float = 0.25):
        self.col, self.h, self.test_frac = col, horizon, test_frac
        self.best_name = None
        self.model = None
        self.results = {}
        self.feature_names = None

    def dataset(self, df):
        X = _features(df, self.col)
        y = df[self.col].astype(float).shift(-(self.h - 1))  # value h-1 days after the feature day (features use lags)
        ok = X.notna().all(axis=1) & y.notna()
        return X[ok], y[ok], df.loc[ok, "date"]

    def fit(self, df: pd.DataFrame) -> "DailyForecaster":
        X, y, dates = self.dataset(df)
        n = len(X)
        n_test = max(7, int(n * self.test_frac))
        n_valid = max(7, int(n * 0.15))
        tr, va, te = slice(0, n - n_test - n_valid), slice(n - n_test - n_valid, n - n_test), slice(n - n_test, n)
        self.feature_names = list(X.columns)
        assert self.feature_names[0] == "lag1" and self.feature_names[3] == "lag7"
        best, best_mae = None, np.inf
        fitted = {}
        for name, m in _models().items():
            try:
                m.fit(X.values[tr], y.values[tr])
            except Exception:
                continue
            mae_v = float(np.mean(np.abs(m.predict(X.values[va]) - y.values[va])))
            fitted[name] = m
            self.results[name] = {"valid_mae": mae_v}
            if mae_v < best_mae:
                best, best_mae = name, mae_v
        # refit the selected model on train+valid, evaluate on the untouched test window
        m = _models()[best]
        trva = slice(0, n - n_test)
        m.fit(X.values[trva], y.values[trva])
        pred = m.predict(X.values[te])
        self.results[best].update(_metrics(y.values[te], pred))
        for name, fm in fitted.items():
            if name != best:
                self.results[name].update(_metrics(y.values[te], fm.predict(X.values[te])))
        resid = y.values[trva] - m.predict(X.values[trva])
        self.resid_q = (float(np.quantile(resid, 0.1)), float(np.quantile(resid, 0.9)))
        self.best_name, self.model = best, m
        self.test_dates = dates.values[te].tolist()
        self.test_pred = pred.tolist()
        self.test_true = y.values[te].tolist()
        return self

    def forecast_next(self, df: pd.DataFrame) -> dict:
        """Forecast for the day after the last row of ``df`` (uses only rows in df)."""
        ext = pd.concat([df, df.iloc[[-1]].assign(**{self.col: np.nan})], ignore_index=True)
        last_date = pd.Timestamp(df["date"].iloc[-1])
        feat_day = last_date + pd.Timedelta(days=1)
        nd = last_date + pd.Timedelta(days=self.h)
        ext.loc[ext.index[-1], ["date", "weekday", "month", "is_weekend"]] = [
            feat_day.date().isoformat(), feat_day.weekday(), feat_day.month, int(feat_day.weekday() >= 5)]
        X = _features(ext, self.col).iloc[[-1]].astype(float)
        X = X.fillna(0.0)
        p = float(self.model.predict(X.values)[0])
        return {"date": nd.date().isoformat(), "prediction": max(p, 0.0), "lower": max(p + self.resid_q[0], 0.0),
                "upper": max(p + self.resid_q[1], 0.0), "model": self.best_name}
