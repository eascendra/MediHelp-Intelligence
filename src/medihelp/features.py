"""Point-in-time feature builders shared by the generator (consolidated tables) and the AI prototype.

No-leakage contract: a measurement contributes to a feature at observation time ``t`` only if
``measured_at <= t`` AND ``available_at <= t`` AND it was actually observed (not missing). Outcomes,
latent severity and anything recorded after ``t`` are never used.
"""
from __future__ import annotations

import numpy as np

from .catalogs.clinical import COMORBIDITY_CODES, LAB_KEYS, VITAL_KEYS
from .synth.clinical_state import early_warning_score

STATIC_NUMERIC = [
    "age_years", "sex_female", "is_pediatric", "triage_level", "distance_km_sim", "socioeconomic_stratum",
    "n_comorbidities", "comorbidity_burden", *[f"cm_{c}" for c in COMORBIDITY_CODES],
    "prior_admissions", "prior_admissions_365d", "days_since_last_discharge", "last_los_hours", "prior_icu_count",
    "arrival_hour", "arrival_weekday", "arrival_month", "is_weekend", "is_holiday", "is_night",
    "demand_multiplier", "active_event", "occupancy_at_arrival", "icu_occupancy_at_arrival", "waiting_at_arrival",
    "weight_kg", "height_cm", "bmi",
]
STATIC_CATEGORICAL = ["sex", "age_group", "insurance_regime", "zone", "admission_type", "arrival_mode",
                      "clinical_family", "primary_icd10", "chief_complaint"]

VITAL_FEATURES = [f"v_{k}" for k in VITAL_KEYS]
LAB_FEATURES = [f"lab_{k}" for k in LAB_KEYS]
ADMISSION_NUMERIC = STATIC_NUMERIC + VITAL_FEATURES + ["v_map", "ews_score", "n_vitals_obs"] + LAB_FEATURES + ["n_labs_available"]
ADMISSION_CATEGORICAL = list(STATIC_CATEGORICAL)

SNAPSHOT_DYNAMIC_NUMERIC = [
    "hours_since_arrival", "snapshot_hour", "snapshot_weekday", "n_unit_changes", "in_icu_now", "waiting_for_bed_now",
    "delta24_v_fc", "delta24_v_spo2", "delta24_v_pas", "delta24_v_fr", "delta24_v_temp", "max_ews_24h",
    "delta_lab_creatinina", "delta_lab_pcr", "complication_recorded", "n_procedures_so_far",
    "occupancy_now", "icu_occupancy_now", "evolution_status_code", "oxygen_support_code",
]
SNAPSHOT_NUMERIC = ADMISSION_NUMERIC + SNAPSHOT_DYNAMIC_NUMERIC
SNAPSHOT_CATEGORICAL = ADMISSION_CATEGORICAL + ["current_unit"]

EVOLUTION_STATUS_CODE = {"Mejorando": 0, "Estable": 1, "Sin cambios": 2, "Deteriorando": 3, "Crítico": 4}
OXYGEN_CODE = {"Aire ambiente": 0, "Cánula nasal": 1, "Máscara de no reinhalación": 2, "Ventilación no invasiva": 3,
               "Ventilación mecánica invasiva": 4}


def prepare_series(series: dict) -> dict:
    """{name: (times, available_at, values)} -> {name: (times, avail, values)} as Python lists, observed values
    only, sorted by measurement time. Prepared series make point-in-time lookups cheap."""
    out = {}
    for k, (tt, aa, vv) in series.items():
        tt, aa, vv = np.asarray(tt, float), np.asarray(aa, float), np.asarray(vv, float)
        m = ~np.isnan(vv)
        order = np.argsort(tt[m], kind="stable")
        out[k] = (tt[m][order].tolist(), aa[m][order].tolist(), vv[m][order].tolist())
    return out


def _last(series, t):
    """Last observed value with measured_at <= t and available_at <= t, plus the count of such values."""
    times, avail, vals = series
    best, n = np.nan, 0
    best_t = -1e18
    for ti, ai, vi in zip(times, avail, vals):
        if ti > t:
            break
        if ai <= t:
            n += 1
            if ti >= best_t:
                best, best_t = vi, ti
    return best, n


def point_in_time_measurements(vitals: dict, labs: dict, t: float) -> dict:
    """``vitals``/``labs``: prepared series (see :func:`prepare_series`), hours relative to arrival."""
    out = {}
    n_v = 0
    for k in VITAL_KEYS:
        if k in vitals:
            v, n = _last(vitals[k], t)
            n_v += n
        else:
            v = np.nan
        out[f"v_{k}"] = v
    pas, pad = out["v_pas"], out["v_pad"]
    out["v_map"] = (pas + 2 * pad) / 3 if not (np.isnan(pas) or np.isnan(pad)) else np.nan
    out["n_vitals_obs"] = n_v
    n_l = 0
    for k in LAB_KEYS:
        v = _last(labs[k], t)[0] if k in labs else np.nan
        out[f"lab_{k}"] = v
        n_l += 0 if np.isnan(v) else 1
    out["n_labs_available"] = n_l
    return out


def add_ews(row: dict, age: float) -> dict:
    s, n = early_warning_score(row.get("v_fc"), row.get("v_fr"), row.get("v_pas"), row.get("v_temp"),
                               row.get("v_spo2"), row.get("v_glasgow"), age)
    row["ews_score"] = float(s) if n >= 3 else np.nan
    return row


def admission_features(static: dict, vitals: dict, labs: dict, obs_t: float) -> dict:
    row = dict(static)
    row.update(point_in_time_measurements(vitals, labs, obs_t))
    add_ews(row, float(static.get("age_years", 40)))
    return row


def snapshot_features(static: dict, vitals: dict, labs: dict, t: float, dyn: dict) -> dict:
    row = admission_features(static, vitals, labs, t)
    prev = point_in_time_measurements(vitals, labs, t - 24)
    for k in ("fc", "spo2", "pas", "fr", "temp"):
        a, b = row[f"v_{k}"], prev[f"v_{k}"]
        row[f"delta24_v_{k}"] = a - b if not (np.isnan(a) or np.isnan(b)) else np.nan
    for k in ("creatinina", "pcr"):
        a, b = row[f"lab_{k}"], prev[f"lab_{k}"]
        row[f"delta_lab_{k}"] = a - b if not (np.isnan(a) or np.isnan(b)) else np.nan
    row.update(dyn)
    return row


def comorbidity_burden(flags: dict) -> float:
    w = {"hta": 0.5, "dm2": 1, "epoc": 1, "erc": 2, "icc": 2, "cancer": 2, "vih": 1.5, "cirrosis": 2, "asma": 0.5,
         "acv_previo": 1, "fa": 1}
    return float(sum(w.get(k, 1) for k, v in flags.items() if v))
