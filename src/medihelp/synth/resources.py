"""Operational engines: ResourceEngine, BedManager, UnitAssignmentEngine, OccupancyEngine, DischargeEngine."""
from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta

import numpy as np

from ..catalogs.units import ADULT_UNITS, UNIT_CODES, UNITS


# =====================================================================================
class BedManager:
    """Tracks every physical bed (state machine) and the per-unit waiting queues.

    Bed states: disponible -> ocupada -> limpieza -> disponible ; disponible -> mantenimiento -> disponible.
    Invariant (tested): a bed is never occupied by two admissions at the same time and occupied beds never
    exceed unit capacity.
    """

    def __init__(self, cfg: dict):
        self.capacity = {u: int(cfg["hospital"]["bed_capacity"].get(u, 0)) for u in UNITS}
        self.beds: dict[str, dict] = {}
        self.by_unit: dict[str, list[str]] = {u: [] for u in UNITS}
        self.free: dict[str, deque] = {u: deque() for u in UNITS}   # lazy FIFO of candidate free beds
        self.state_count = {u: {"ocupada": 0, "limpieza": 0, "mantenimiento": 0, "disponible": 0} for u in UNITS}
        for u in UNITS:
            for i in range(1, self.capacity[u] + 1):
                bid = f"{UNIT_CODES[u]}-{i:03d}"
                self.beds[bid] = {"bed_id": bid, "unit": u, "state": "disponible", "admission_id": None,
                                  "since": None, "is_isolation_room": u == "Aislamiento"}
                self.by_unit[u].append(bid)
                self.free[u].append(bid)
                self.state_count[u]["disponible"] += 1
        self.queues: dict[str, deque] = {u: deque() for u in UNITS}
        self._inp_cap = sum(c for u, c in self.capacity.items() if u != "Observación")

    def _set(self, bid: str, state: str, **kw) -> None:
        b = self.beds[bid]
        sc = self.state_count[b["unit"]]
        sc[b["state"]] -= 1
        sc[state] += 1
        b["state"] = state
        b.update(kw)
        if state == "disponible":
            self.free[b["unit"]].append(bid)

    def free_bed(self, unit: str) -> str | None:
        q = self.free[unit]
        while q:
            bid = q[0]
            if self.beds[bid]["state"] == "disponible":
                return bid
            q.popleft()
        return None

    def occupy(self, bid: str, adm_id: str, t: datetime) -> None:
        b = self.beds[bid]
        assert b["state"] == "disponible", f"bed {bid} not available ({b['state']})"
        self._set(bid, "ocupada", admission_id=adm_id, since=t)

    def release(self, bid: str, t: datetime) -> None:
        self._set(bid, "limpieza", admission_id=None, since=t)

    def ready(self, bid: str, t: datetime) -> None:
        if self.beds[bid]["state"] in ("limpieza", "mantenimiento"):
            self._set(bid, "disponible", since=t)

    def block(self, bid: str, t: datetime) -> bool:
        if self.beds[bid]["state"] == "disponible":
            self._set(bid, "mantenimiento", since=t)
            return True
        return False

    def counts(self, unit: str) -> dict:
        return dict(self.state_count[unit])

    def inpatient_occupancy(self) -> float:
        occ = sum(self.state_count[u]["ocupada"] for u in UNITS if u != "Observación")
        return occ / self._inp_cap if self._inp_cap else 0.0

    def unit_occupancy(self, unit: str) -> float:
        cap = self.capacity[unit]
        return self.state_count[unit]["ocupada"] / cap if cap else 0.0


# =====================================================================================
class UnitAssignmentEngine:
    """Separates three notions of unit:

    * ``clinically_required_unit`` - latent clinical need (ground truth, ClinicalStateEngine)
    * ``predicted_unit``           - estimate available at triage (rule-based heuristic v0, or ML model)
    * ``actual_unit``              - where the BedManager could actually place the patient (overflow / boarding)
    """

    def __init__(self, cfg: dict, rng: np.random.Generator, beds: BedManager):
        self.h = cfg["hospital"]
        self.rng = rng
        self.beds = beds
        self.overflow = self.h.get("overflow_rules", {})
        self.accept_p = float(self.h.get("overflow_accept_prob", 0.55))
        self.max_wait = float(self.h.get("max_wait_hours_before_overflow", 6.0))

    @staticmethod
    def heuristic_predicted_unit(triage, family_key: str, age: float, isolation_dx: bool, programmed: bool) -> str:
        """Rule-based triage estimate using only information available at arrival."""
        if family_key == "obstetrico":
            return "Obstetricia"
        if age < 18:
            return "Pediatría"
        if isolation_dx:
            return "Aislamiento"
        if programmed:
            return "Hospitalización general"
        if triage == 1:
            return "UCI adultos"
        if triage == 2:
            return "Cuidados intermedios"
        if triage == 3:
            return "Hospitalización general"
        return "Observación"

    def candidate_units(self, unit: str, age: float, waited_h: float, force: bool = False) -> list[str]:
        cands = [unit]
        for alt in self.overflow.get(unit, []):
            if unit == "Pediatría" and age < 14:
                continue
            if alt in ADULT_UNITS and age < 14:
                continue
            if force or waited_h >= self.max_wait or self.rng.uniform() < self.accept_p:
                cands.append(alt)
        return cands

    def try_assign(self, unit: str, age: float, waited_h: float, force: bool = False):
        for u in self.candidate_units(unit, age, waited_h, force):
            bid = self.beds.free_bed(u)
            if bid is not None:
                return u, bid, u != unit
        return None, None, False


# =====================================================================================
class DischargeEngine:
    """Discharge process: clinical readiness -> discharge order (rounds) -> administrative delay -> departure
    -> cleaning/disinfection -> bed ready."""

    def __init__(self, cfg: dict, rng: np.random.Generator):
        self.o = cfg["operations"]
        self.rng = rng

    def discharge_times(self, ready: datetime, observation_only: bool, disposition: str, insurance: str):
        rng, o = self.rng, self.o
        if disposition == "Fallecido":
            order = ready
            dep = ready + timedelta(hours=float(rng.uniform(1.5, 4.0)))
            return order, dep, (dep - order).total_seconds() / 3600
        if observation_only:
            order = ready
            dep = ready + timedelta(hours=float(rng.uniform(0.3, 1.5)))
            return order, dep, (dep - order).total_seconds() / 3600
        rs, re_ = int(o["rounds_start_hour"]), int(o["rounds_end_hour"])
        h = ready.hour + ready.minute / 60
        day0 = datetime(ready.year, ready.month, ready.day)
        if rs <= h <= re_ + 2:
            order = ready + timedelta(hours=float(rng.uniform(0, 1.0)))
        elif h < rs:
            order = day0 + timedelta(hours=rs + float(rng.uniform(0, 3.0)))
        else:
            if rng.uniform() < 0.25:
                order = ready + timedelta(hours=float(rng.uniform(0, 1.5)))
            else:
                order = day0 + timedelta(days=1, hours=rs + float(rng.uniform(0, 3.0)))
        if order.weekday() >= 5 and rng.uniform() < float(o["weekend_discharge_delay_prob"]):
            days = 7 - order.weekday()
            od = datetime(order.year, order.month, order.day) + timedelta(days=days)
            order = od + timedelta(hours=rs + float(rng.uniform(0, 3.0)))
        med = float(o["discharge_admin_delay_hours_median"])
        if disposition == "Remisión a otra institución":
            med *= 2.5
        if insurance == "Subsidiado":
            med *= 1.15
        delay = float(np.clip(rng.lognormal(np.log(med), float(o["discharge_admin_delay_sigma"])), 0.25, 48))
        dep = order + timedelta(hours=delay)
        return order, dep, delay

    def cleaning(self, unit: str, start: datetime) -> tuple[datetime, datetime]:
        med = self.o["cleaning_minutes_median"]
        m = float(med.get(unit, med.get("default", 55)))
        if start.hour >= 22 or start.hour < 6:
            m *= 1.2
        wait = float(self.rng.uniform(0, 30))
        dur = float(np.clip(self.rng.lognormal(np.log(m), float(self.o["cleaning_sigma"])), 15, 360))
        cs = start + timedelta(minutes=wait)
        return cs, cs + timedelta(minutes=dur)


# =====================================================================================
class OccupancyEngine:
    """Periodic bed-occupancy snapshots plus an in-memory occupancy time series (for features)."""

    def __init__(self, beds: BedManager):
        self.beds = beds
        self.series_t: list[datetime] = []
        self.series_occ: list[float] = []
        self.series_icu: list[float] = []
        self.series_boarding: list[int] = []

    def snapshot(self, t: datetime, boarding_by_unit: dict, overflow_by_unit: dict) -> list[dict]:
        rows = []
        for u in UNITS:
            c = self.beds.counts(u)
            cap = self.beds.capacity[u]
            rows.append({
                "snapshot_time": t, "unit": u, "beds_total": cap, "beds_occupied": c["ocupada"],
                "beds_cleaning": c["limpieza"], "beds_maintenance": c["mantenimiento"], "beds_available": c["disponible"],
                "patients_waiting": int(boarding_by_unit.get(u, 0)), "overflow_patients": int(overflow_by_unit.get(u, 0)),
                "occupancy_rate": round(c["ocupada"] / cap, 4) if cap else 0.0,
                "effective_occupancy_rate": round((c["ocupada"] + c["limpieza"] + c["mantenimiento"]) / cap, 4) if cap else 0.0,
            })
        self.series_t.append(t)
        self.series_occ.append(self.beds.inpatient_occupancy())
        self.series_icu.append(self.beds.unit_occupancy("UCI adultos"))
        self.series_boarding.append(int(sum(boarding_by_unit.values())))
        return rows

    def latest(self, t: datetime) -> tuple[float, float, int]:
        """Most recent snapshot at or before t (operationally known information)."""
        import bisect
        i = bisect.bisect_right(self.series_t, t) - 1
        if i < 0:
            return np.nan, np.nan, 0
        return self.series_occ[i], self.series_icu[i], self.series_boarding[i]


# =====================================================================================
class ResourceEngine:
    """Daily resources per unit: beds, maintenance blocks, nursing staff, ventilators, monitors."""

    def __init__(self, cfg: dict, rng: np.random.Generator, beds: BedManager):
        self.h = cfg["hospital"]
        self.rng = rng
        self.beds = beds

    def maintenance_blocks(self, t: datetime) -> list[tuple[str, datetime]]:
        p = float(self.h.get("maintenance_block_prob_per_bed_day", 0.004))
        med = float(self.h.get("maintenance_hours_median", 18))
        out = []
        bids = list(self.beds.beds)
        hits = np.flatnonzero(self.rng.uniform(size=len(bids)) < p)
        for k in hits:
            bid = bids[k]
            if self.beds.beds[bid]["state"] == "disponible":
                start = t + timedelta(hours=float(self.rng.uniform(7, 15)))
                out.append((bid, start, float(np.clip(self.rng.lognormal(np.log(med), 0.6), 2, 120))))
        return out

    def daily_rows(self, d: datetime, census: dict) -> list[dict]:
        rows = []
        nurses = self.h.get("nurses_per_shift", {})
        for u in UNITS:
            cap = self.beds.capacity[u]
            c = self.beds.counts(u)
            n_base = int(nurses.get(u, 2))
            absent = int(self.rng.binomial(n_base, 0.06))
            on_shift = max(1, n_base - absent)
            row = {
                "date": d.date().isoformat(), "unit": u, "beds_total": cap, "beds_blocked_maintenance": c["mantenimiento"],
                "beds_operational": cap - c["mantenimiento"], "nurses_scheduled_per_shift": n_base,
                "nurses_on_shift": on_shift, "census_00h": int(census.get(u, 0)),
                "patients_per_nurse": round(census.get(u, 0) / on_shift, 2),
                "isolation_rooms": cap if u == "Aislamiento" else 0,
                "ventilators_total": int(self.h.get("ventilators", 0)) if u == "UCI adultos" else 0,
                "ventilators_available": (int(self.h.get("ventilators", 0)) - int(self.rng.binomial(int(self.h.get("ventilators", 0)), 0.05)))
                if u == "UCI adultos" else 0,
                "monitors_total": int(round(int(self.h.get("monitors", 0)) * cap / max(1, sum(self.beds.capacity.values())))),
            }
            rows.append(row)
        return rows
