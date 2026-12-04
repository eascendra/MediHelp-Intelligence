"""Bed management: point-in-time hospital state, occupancy projection (24/48/72 h) and bed-assignment
optimisation (minimum-cost assignment, scipy ``linear_sum_assignment``)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from ..catalogs.units import ADULT_UNITS, BOARDING_LOCATION, ED_STRETCHER_BED, UNITS
from ..schema import rel_path


class HospitalState:
    """Reconstructs bed states at any instant from hospital_stays + operational_events (observed data only)."""

    def __init__(self, data_dir):
        d = Path(data_dir)
        self.d = d
        self.stays = pd.read_csv(d / rel_path("hospital_stays"), parse_dates=["start_time", "end_time"], low_memory=False)
        ev = pd.read_csv(d / rel_path("operational_events"), parse_dates=["event_time"], low_memory=False)
        self.cleaning = ev[ev["event_type"] == "inicio_limpieza"].copy()
        self.cleaning["end"] = self.cleaning["event_time"] + pd.to_timedelta(self.cleaning["duration_minutes"].astype(float), unit="m")
        self.maint = ev[ev["event_type"] == "inicio_mantenimiento"].copy()
        self.maint["end"] = self.maint["event_time"] + pd.to_timedelta(self.maint["duration_minutes"].astype(float), unit="m")
        occ = pd.read_csv(d / rel_path("bed_occupancy"), low_memory=False)
        cap = occ.drop_duplicates("unit").set_index("unit")["beds_total"].to_dict()
        self.capacity = {u: int(cap.get(u, 0)) for u in UNITS}
        from ..catalogs.units import UNIT_CODES
        self.all_beds = [(f"{UNIT_CODES[u]}-{i:03d}", u) for u in UNITS for i in range(1, self.capacity[u] + 1)]
        self.adm = pd.read_csv(d / rel_path("admissions"), low_memory=False)
        cons = pd.read_csv(d / rel_path("admissions_consolidated"), low_memory=False, usecols=["admission_id", "age_years", "sex"])
        self.adm = self.adm.merge(cons, on="admission_id", how="left")
        self.time_range = (self.stays["start_time"].min(), self.stays["start_time"].max())

    def at(self, t: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
        t = pd.Timestamp(t)
        s = self.stays
        active = s[(s["start_time"] <= t) & (s["end_time"].isna() | (s["end_time"] > t))]
        in_bed = active[active["bed_id"].notna() & (active["bed_id"] != ED_STRETCHER_BED) & (active["care_unit"] != BOARDING_LOCATION)]
        beds = pd.DataFrame(self.all_beds, columns=["bed_id", "unit"])
        beds["state"] = "disponible"
        beds["admission_id"] = None
        occ_map = in_bed.set_index("bed_id")
        m = beds["bed_id"].isin(occ_map.index)
        beds.loc[m, "state"] = "ocupada"
        beds.loc[m, "admission_id"] = beds.loc[m, "bed_id"].map(occ_map["admission_id"])
        beds.loc[m, "since"] = beds.loc[m, "bed_id"].map(occ_map["start_time"])
        beds.loc[m, "is_overflow"] = beds.loc[m, "bed_id"].map(occ_map["is_overflow"])
        beds.loc[m, "required_unit"] = beds.loc[m, "bed_id"].map(occ_map["required_unit_at_time"])
        cl = self.cleaning[(self.cleaning["event_time"] <= t) & (self.cleaning["end"] > t)]["bed_id"]
        beds.loc[~m & beds["bed_id"].isin(set(cl)), "state"] = "limpieza"
        mt = self.maint[(self.maint["event_time"] <= t) & (self.maint["end"] > t)]["bed_id"]
        beds.loc[(beds["state"] == "disponible") & beds["bed_id"].isin(set(mt)), "state"] = "mantenimiento"
        beds = beds.merge(self.adm[["admission_id", "patient_id", "age_years", "sex", "clinical_family", "primary_dx_name",
                                    "arrival_time", "triage_level"]], on="admission_id", how="left")
        beds["hours_in_hospital"] = (t - pd.to_datetime(beds["arrival_time"])).dt.total_seconds() / 3600
        waiting = active[(active["transfer_reason"] == "espera_cama")].merge(
            self.adm[["admission_id", "patient_id", "age_years", "sex", "clinical_family", "primary_dx_name", "triage_level"]],
            on="admission_id", how="left")
        waiting["hours_waiting"] = (t - waiting["start_time"]).dt.total_seconds() / 3600
        return beds, waiting

    def summary(self, beds: pd.DataFrame) -> pd.DataFrame:
        g = beds.groupby(["unit", "state"]).size().unstack(fill_value=0)
        for c in ("ocupada", "limpieza", "mantenimiento", "disponible"):
            if c not in g:
                g[c] = 0
        g["total"] = g[["ocupada", "limpieza", "mantenimiento", "disponible"]].sum(axis=1)
        g["ocupacion_%"] = (100 * g["ocupada"] / g["total"].clip(lower=1)).round(1)
        return g.reindex(UNITS).reset_index()


def project_occupancy(beds: pd.DataFrame, remaining_hours: pd.Series, arrivals_per_day: float, hosp_share: float,
                      unit_mix: dict, horizons=(24, 48, 72)) -> pd.DataFrame:
    """Projected occupied beds per unit at t+h = occupied now - predicted departures by h + expected admissions by h.

    ``remaining_hours`` is indexed by admission_id (model-predicted remaining stay at t)."""
    occ = beds[beds["state"] == "ocupada"].copy()
    occ["remaining_h"] = occ["admission_id"].map(remaining_hours)
    rows = []
    for u in UNITS:
        cap = int((beds["unit"] == u).sum())
        cur = occ[occ["unit"] == u]
        r = {"unit": u, "beds_total": cap, "occupied_now": int(len(cur))}
        for h in horizons:
            leaving = int((cur["remaining_h"].fillna(1e9) <= h).sum())
            incoming = arrivals_per_day * h / 24 * (hosp_share if u != "Observación" else 1 - hosp_share) * unit_mix.get(u, 0.0)
            proj = max(0.0, len(cur) - leaving + incoming)
            r[f"departures_{h}h"] = leaving
            r[f"admissions_{h}h"] = round(incoming, 1)
            r[f"projected_{h}h"] = round(proj, 1)
            r[f"projected_free_{h}h"] = round(cap - proj, 1)
            r[f"projected_occupancy_{h}h_%"] = round(100 * proj / max(cap, 1), 1)
        rows.append(r)
    return pd.DataFrame(rows)


class BedAssignmentOptimizer:
    """Minimum-cost assignment of waiting patients to free beds.

    Cost: 0 required unit; overflow units (configured order) 4 + rank; incompatible placements (child < 14 in an
    adult unit, adult in Pediatría, non-female in Obstetricia, isolation patient outside Aislamiento) are forbidden.
    Leaving a patient unassigned costs 30 - 5 * priority, so higher-priority patients are served first."""

    FORBIDDEN = 1e6

    def __init__(self, overflow_rules: dict | None = None):
        self.overflow = overflow_rules or {
            "Hospitalización general": ["Cuidados intermedios", "Aislamiento"],
            "Cuidados intermedios": ["UCI adultos", "Hospitalización general"], "UCI adultos": ["Cuidados intermedios"],
            "Aislamiento": ["Hospitalización general"], "Pediatría": ["Hospitalización general"],
            "Obstetricia": ["Hospitalización general"], "Observación": []}

    def cost(self, patient: dict, unit: str) -> tuple[float, str]:
        req = patient["required_unit"]
        age = float(patient.get("age_years") or 40)
        if unit == "Obstetricia" and patient.get("sex") != "F":
            return self.FORBIDDEN, "Obstetricia solo pacientes de sexo femenino"
        if unit == "Pediatría" and age >= 18:
            return self.FORBIDDEN, "adulto en Pediatría"
        if unit in ADULT_UNITS and age < 14:
            return self.FORBIDDEN, "menor de 14 años en unidad de adultos"
        if patient.get("isolation") and unit != "Aislamiento" and req == "Aislamiento":
            return self.FORBIDDEN, "requiere aislamiento"
        if unit == req:
            return 0.0, "unidad requerida"
        alts = self.overflow.get(req, [])
        if unit in alts:
            return 4.0 + alts.index(unit), f"sobrecupo aceptable ({req} → {unit})"
        return self.FORBIDDEN, "unidad no compatible"

    def recommend(self, patients: list[dict], free_beds: pd.DataFrame) -> pd.DataFrame:
        if not patients:
            return pd.DataFrame(columns=["patient", "required_unit", "bed_id", "unit", "cost", "rationale"])
        beds = free_beds.reset_index(drop=True)
        n_p, n_b = len(patients), len(beds)
        C = np.full((n_p, n_b + n_p), self.FORBIDDEN)
        why = {}
        for i, p in enumerate(patients):
            for j, b in beds.iterrows():
                c, r = self.cost(p, b["unit"])
                C[i, j] = c
                why[(i, j)] = r
            C[i, n_b + i] = 30 - 5 * float(p.get("priority", 1))  # dummy "remain waiting" column
        ri, ci = linear_sum_assignment(C)
        out = []
        for i, j in zip(ri, ci):
            p = patients[i]
            if j >= n_b or C[i, j] >= self.FORBIDDEN:
                out.append({"patient": p["id"], "required_unit": p["required_unit"], "bed_id": "—", "unit": "En espera",
                            "cost": float(C[i, n_b + i]), "rationale": "sin cama compatible disponible"})
            else:
                out.append({"patient": p["id"], "required_unit": p["required_unit"], "bed_id": beds.loc[j, "bed_id"],
                            "unit": beds.loc[j, "unit"], "cost": float(C[i, j]), "rationale": why[(i, j)]})
        return pd.DataFrame(out)
