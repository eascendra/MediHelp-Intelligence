"""DriftDetector: feature drift (PSI + Kolmogorov-Smirnov / chi-square) and performance drift."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def psi_numeric(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    if len(ref) < 20 or len(cur) < 20:
        return np.nan
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def psi_categorical(ref: pd.Series, cur: pd.Series) -> float:
    cats = set(ref.dropna()) | set(cur.dropna())
    if not cats or len(ref) < 20 or len(cur) < 20:
        return np.nan
    r = ref.value_counts(normalize=True).reindex(list(cats)).fillna(0).clip(lower=1e-4)
    c = cur.value_counts(normalize=True).reindex(list(cats)).fillna(0).clip(lower=1e-4)
    return float(np.sum((c - r) * np.log(c / r)))


class DriftDetector:
    """PSI < 0.1 no drift, 0.1-0.25 moderate, > 0.25 high (common industry convention)."""

    def __init__(self, reference: pd.DataFrame, numeric: list[str], categorical: list[str], psi_threshold: float = 0.25,
                 exclude: tuple = ("arrival_month",)):
        # calendar month differs between any two periods by construction, so it is not a drift signal
        self.ref = reference
        self.num = [c for c in numeric if c in reference.columns and c not in exclude]
        self.cat = [c for c in categorical if c in reference.columns and c not in exclude]
        self.thr = psi_threshold

    def feature_report(self, current: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for c in self.num:
            r = pd.to_numeric(self.ref[c], errors="coerce").values.astype(float)
            k = pd.to_numeric(current[c], errors="coerce").values.astype(float)
            psi = psi_numeric(r, k)
            rr, kk = r[~np.isnan(r)], k[~np.isnan(k)]
            ks, p = (stats.ks_2samp(rr, kk)[:2] if len(rr) > 5 and len(kk) > 5 else (np.nan, np.nan))
            miss_delta = float(np.isnan(k).mean() - np.isnan(r).mean())
            rows.append({"feature": c, "type": "numérica", "psi": psi, "ks_stat": ks, "p_value": p,
                         "ref_mean": float(np.nanmean(r)) if len(rr) else np.nan,
                         "cur_mean": float(np.nanmean(k)) if len(kk) else np.nan, "missing_rate_delta": miss_delta})
        for c in self.cat:
            psi = psi_categorical(self.ref[c], current[c])
            rows.append({"feature": c, "type": "categórica", "psi": psi, "ks_stat": np.nan, "p_value": np.nan,
                         "ref_mean": np.nan, "cur_mean": np.nan,
                         "missing_rate_delta": float(current[c].isna().mean() - self.ref[c].isna().mean())})
        df = pd.DataFrame(rows)
        df["level"] = np.where(df["psi"] > self.thr, "alto", np.where(df["psi"] > 0.1, "moderado", "sin deriva"))
        df.loc[df["psi"].isna(), "level"] = "insuficiente"
        return df.sort_values("psi", ascending=False, na_position="last").reset_index(drop=True)

    def summary(self, current: pd.DataFrame) -> dict:
        rep = self.feature_report(current)
        high = rep[rep["level"] == "alto"]
        return {"n_features": int(len(rep)), "n_high": int(len(high)), "n_moderate": int((rep["level"] == "moderado").sum()),
                "max_psi": float(rep["psi"].max()) if rep["psi"].notna().any() else np.nan,
                "top_drifting": high["feature"].head(8).tolist(), "drift_detected": bool(len(high) > 0)}

    @staticmethod
    def performance_drift(reference_metric: float, current_metric: float, higher_is_better: bool = True,
                          tolerance: float = 0.05) -> dict:
        delta = current_metric - reference_metric
        degraded = (delta < -tolerance) if higher_is_better else (delta > tolerance * abs(reference_metric))
        return {"reference": reference_metric, "current": current_metric, "delta": delta, "degraded": bool(degraded)}
