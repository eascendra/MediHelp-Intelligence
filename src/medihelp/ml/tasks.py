"""Operational definitions of the 10 ML targets (labels exist only once the outcome is knowable)."""
from __future__ import annotations

import pandas as pd

from .common import UNIT_CLASSES

TASK_SPECS: dict[str, dict] = {
    "hospitalization_required": {
        "level": "admission", "task": "binary", "primary": "roc_auc", "higher_is_better": True, "router": True,
        "definition": "1 si la atención terminó en hospitalización (cama de hospitalización asignada/solicitada); "
                      "0 si egresó desde urgencias/observación. Conocible al solicitar cama o al egreso de urgencias.",
    },
    "length_of_stay_hours": {
        "level": "admission", "task": "regression", "log_target": True, "primary": "mae_h", "higher_is_better": False,
        "router": True, "survival": ("los_duration_hours", "los_event_observed"),
        "definition": "Horas entre llegada y salida física (discharge_time - arrival_time) en hospitalizados con egreso "
                      "observado antes del corte; los no egresados son censurados (supervivencia).",
    },
    "clinically_required_unit": {
        "level": "admission", "task": "multiclass", "classes": UNIT_CLASSES, "primary": "macro_f1", "higher_is_better": True,
        "definition": "Unidad que el estado clínico requiere (latente), independiente de la disponibilidad de camas. "
                      "Distinta de predicted_unit (triage) y actual_unit (asignación real).",
    },
    "discharge_within_24h": {
        "level": "snapshot", "task": "binary", "primary": "roc_auc", "higher_is_better": True,
        "definition": "En la fotografía diaria de las 08:00, 1 si la salida física (cualquier condición) ocurre en (t, t+24h].",
    },
    "deterioration_within_24h": {
        "level": "snapshot", "task": "binary", "primary": "roc_auc", "higher_is_better": True,
        "definition": "1 si ocurre un evento de deterioro clínico (incremento agudo de severidad registrado) en (t, t+24h].",
    },
    "icu_transfer_within_24h": {
        "level": "snapshot", "task": "binary", "primary": "roc_auc", "higher_is_better": True,
        "definition": "1 si el paciente (no en UCI en t) ingresa a UCI adultos en (t, t+24h]. No definida si ya está en UCI.",
    },
    "readmission_within_30d": {
        "level": "admission", "task": "binary", "primary": "roc_auc", "higher_is_better": True,
        "definition": "1 si el paciente egresado vivo vuelve a llegar dentro de 30 días tras la salida. Conocible al "
                      "reingreso o a los 30 días del egreso; vacía si no es conocible al corte o si falleció.",
    },
    "remaining_stay_hours": {
        "level": "snapshot", "task": "regression", "log_target": True, "primary": "mae_h", "higher_is_better": False,
        "survival": ("remaining_duration_hours", "remaining_event_observed"),
        "definition": "Horas desde la fotografía hasta la salida física; censurada si la salida ocurre después del corte.",
    },
    "daily_admissions": {
        "level": "daily", "task": "timeseries", "column": "arrivals", "primary": "mae", "higher_is_better": False,
        "definition": "Número de llegadas (atenciones) por día calendario; pronóstico a 1 día con información hasta el día previo.",
    },
    "future_bed_occupancy": {
        "level": "daily", "task": "timeseries", "column": "census_total_00h", "horizons": [1, 2, 3], "primary": "mae",
        "higher_is_better": False,
        "definition": "Camas de hospitalización ocupadas a las 00:00 (excluye Observación), pronóstico a +1, +2 y +3 días.",
    },
}


CENSORING_WINDOW_DAYS = 21


def task_frame(task: str, df: pd.DataFrame) -> pd.DataFrame:
    """Rows where the label of ``task`` is defined (known at the cut-off).

    For LOS / remaining-stay *regression* only encounters that started at least ``CENSORING_WINDOW_DAYS`` before the
    last observed time are used: near the cut-off only short stays are complete, which would bias training and
    test sets towards short stays. (Survival models use every row with proper right-censoring instead.)"""
    s = TASK_SPECS[task]
    if task == "length_of_stay_hours":
        t = pd.to_datetime(df["arrival_time"])
        ok = t <= t.max() - pd.Timedelta(days=CENSORING_WINDOW_DAYS)
        return df[(df["hospitalization_required"] == 1) & (df["los_event_observed"] == 1) & df[task].notna() & ok]
    if task == "remaining_stay_hours":
        t = pd.to_datetime(df["snapshot_time"])
        ok = t <= t.max() - pd.Timedelta(days=CENSORING_WINDOW_DAYS)
        return df[(df["remaining_event_observed"] == 1) & df[task].notna() & ok]
    if s["task"] == "multiclass":
        return df[df[task].fillna("").astype(str).isin(s["classes"])]
    return df[df[task].notna()]
