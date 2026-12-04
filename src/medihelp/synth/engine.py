"""SyntheticDataEngine: discrete-event simulation that ties every engine together and streams tables to disk.

Memory is bounded: only active inpatients, the event heap, waiting queues and compact per-patient arrays
are kept in RAM. Finished admissions are written immediately through batched writers, so the same code
path generates 1k or 1M admissions (only the YAML changes).
"""
from __future__ import annotations

import heapq
import json
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

from ..catalogs.clinical import (COMORBIDITIES, COMORBIDITY_CODES, FAMILIES, FAMILY_KEYS, LABS, VITALS, age_group,
                                 family_by_key)
from ..catalogs.geography import MUNICIPALITIES
from ..catalogs.units import BOARDING_LOCATION, ED_STRETCHER_BED, UNITS
from ..config import config_hash, data_paths, resolve_output_dir
from ..features import (EVOLUTION_STATUS_CODE, OXYGEN_CODE, admission_features, comorbidity_burden,
                        prepare_series, snapshot_features)
from ..schema import TABLES, columns, rel_path
from .clinical_state import ClinicalStateEngine, early_warning_score
from .distributions import logit, sigmoid, weibull_truncated
from .missingness import MissingnessEngine
from .population import PatientPool
from .resources import BedManager, DischargeEngine, OccupancyEngine, ResourceEngine, UnitAssignmentEngine
from .temporal import TemporalEngine
from .writers import WriterSet

EV_DAY, EV_SNAPSHOT, EV_ARRIVAL, EV_REQUEST, EV_SEG_END, EV_DEATH, EV_DEPART, EV_BED_READY, EV_OVERFLOW, \
    EV_MAINT_START, EV_MAINT_END = range(11)

STREAM_TABLES = ["patients", "patient_residence", "admissions", "diagnoses", "procedures", "clinical_evolution",
                 "hospital_stays", "operational_events", "hospital_resources", "bed_occupancy", "prediction_snapshots",
                 "alerts", "feedback", "vitals", "lab_results", "anthropometry", "admission_outcomes", "vitals_true",
                 "lab_results_true", "anthropometry_true", "clinical_state_true", "admissions_consolidated",
                 "stay_snapshots", "labels_stay_snapshots"]


class Adm:
    __slots__ = ("id", "num", "pidx", "pid", "enc", "arrival", "type", "hist", "occ", "seg", "bed", "unit",
                 "wait_unit", "wait_seg", "wait_since", "stays", "events", "finished", "order", "depart",
                 "ready", "died", "is_readm", "predicted_unit", "first_bed_time", "request_time", "cleanings",
                 "static", "family_key", "admin_delay", "obs_only", "first_wait")

    def __init__(self):
        self.stays, self.events, self.cleanings = [], [], []
        self.bed = None
        self.unit = None
        self.wait_unit = None
        self.wait_seg = None
        self.wait_since = None
        self.finished = False
        self.order = self.depart = self.ready = None
        self.died = False
        self.first_bed_time = None
        self.request_time = None
        self.first_wait = 0.0
        self.seg = 0


class SyntheticDataEngine:
    def __init__(self, cfg: dict, output_dir: str | Path | None = None, verbose: bool = True):
        self.cfg = cfg
        self.verbose = verbose
        seed = int(cfg["project"]["seed"])
        ss = np.random.SeedSequence(seed)
        r = [np.random.default_rng(s) for s in ss.spawn(8)]
        self.rng_main, self.rng_temporal, self.rng_clin, self.rng_miss, self.rng_ops, self.rng_pool, self.rng_ai, \
            self.rng_res = r
        self.out = Path(output_dir) if output_dir else resolve_output_dir(cfg)
        self.paths = data_paths(self.out)
        self.temporal = TemporalEngine(cfg, self.rng_temporal)
        self.pool = PatientPool(cfg, self.rng_pool)
        self.clin = ClinicalStateEngine(cfg, self.rng_clin)
        self.miss = MissingnessEngine(cfg, self.rng_miss)
        self.beds = BedManager(cfg)
        self.assign = UnitAssignmentEngine(cfg, self.rng_ops, self.beds)
        self.discharge = DischargeEngine(cfg, self.rng_ops)
        self.occupancy = OccupancyEngine(self.beds)
        self.resources = ResourceEngine(cfg, self.rng_res, self.beds)
        self.epoch = self.pool.epoch
        start = self.temporal.start
        self.t0 = self.pool.hours(datetime(start.year, start.month, start.day))
        end = self.temporal.end
        self.cutoff = self.pool.hours(datetime(end.year, end.month, end.day) + timedelta(days=1)) - 1 / 3600
        self.heap: list = []
        self.seq = 0
        self.adms: dict[str, Adm] = {}
        self.counter = {"adm": 0, "pat": 0, "diag": 0, "proc": 0, "evo": 0, "stay": 0, "ev": 0, "meas": 0, "lab": 0,
                        "alert": 0, "pred": 0, "fb": 0, "snap": 0}
        self.patient_ids: dict[int, str] = {}
        self.overflow_count = {u: 0 for u in UNITS}
        self.spont_generated = 0
        self.daily = {}  # date -> dict(arrivals, hosp)
        self.cc = cfg["consolidation"]
        self.ai = cfg["ai_simulation"]
        readm = float(cfg["clinical"]["readmission_30d_base_prob"])
        self.target_spont = float(cfg["scale"]["n_admissions"]) / (1 + 0.62 * readm)
        self.stats = {"arrivals": 0, "hospitalized": 0, "deaths": 0, "readmissions_scheduled": 0, "overflow": 0,
                      "boarding": 0}
        self._day_str: dict[int, str] = {}
        self._occ_alert: dict[str, float] = {}

    # ================================================================== utils
    def dt(self, h: float) -> datetime:
        return self.epoch + timedelta(hours=float(h))

    def ts(self, h) -> str:
        if h is None:
            return ""
        h = float(h)
        if h != h:
            return ""
        sec = int(round(h * 3600))
        day, rem = divmod(sec, 86400)
        p = self._day_str.get(day)
        if p is None:
            p = (self.epoch.date() + timedelta(days=day)).isoformat()
            self._day_str[day] = p
        hh, rem = divmod(rem, 3600)
        mm, ss = divmod(rem, 60)
        return f"{p} {hh:02d}:{mm:02d}:{ss:02d}"

    def ts_vec(self, h: np.ndarray) -> np.ndarray:
        secs = np.round(np.asarray(h, dtype=float) * 3600).astype("int64").astype("timedelta64[s]")
        s = np.datetime_as_string(np.datetime64("2000-01-01T00:00:00") + secs, unit="s")
        return np.char.replace(s, "T", " ")

    def push(self, t: float, ev: int, payload) -> None:
        self.seq += 1
        heapq.heappush(self.heap, (t, ev, self.seq, payload))

    def next_id(self, key: str, prefix: str, width: int = 7) -> str:
        self.counter[key] += 1
        return f"{prefix}-{self.counter[key]:0{width}d}"

    # ================================================================== setup
    def _open_writers(self) -> None:
        for sub in ("raw", "observed", "ground_truth", "consolidated", "longitudinal", "metadata"):
            self.paths[sub].mkdir(parents=True, exist_ok=True)
        self.w = WriterSet(int(self.cfg["scale"]["batch_size"]))
        for t in STREAM_TABLES:
            self.w.register(t, self.out / rel_path(t), columns(t))

    # ================================================================== run
    def run(self) -> dict:
        t_start = time.time()
        self._open_writers()
        self.temporal.calibrate(self.target_spont)
        self.push(self.t0, EV_DAY, self.temporal.start)
        self.push(self.t0, EV_SNAPSHOT, None)
        self.context_rows = []
        handlers = {EV_DAY: self.on_day, EV_SNAPSHOT: self.on_snapshot, EV_ARRIVAL: self.on_arrival,
                    EV_REQUEST: self.on_request, EV_SEG_END: self.on_seg_end, EV_DEATH: self.on_death,
                    EV_DEPART: self.on_depart, EV_BED_READY: self.on_bed_ready, EV_OVERFLOW: self.on_overflow,
                    EV_MAINT_START: self.on_maint_start, EV_MAINT_END: self.on_maint_end}
        n_events = 0
        last_report = time.time()
        while self.heap:
            t, ev, _, payload = heapq.heappop(self.heap)
            self.now = t
            handlers[ev](t, payload)
            n_events += 1
            if self.verbose and time.time() - last_report > 15:
                last_report = time.time()
                print(f"  ... sim time {self.dt(t):%Y-%m-%d} | admissions {self.counter['adm']:,} | active {len(self.adms):,}",
                      flush=True)
        self.heap = []
        rows = self.w.close_all()
        post = self._post_process()
        rows.update(post)
        summary = self._write_metadata(rows, time.time() - t_start, n_events)
        return summary

    # ================================================================== day / snapshot / maintenance
    def on_day(self, t: float, d: date) -> None:
        ctx = self.temporal.context_row(d)
        self.context_rows.append(ctx)
        census = {u: self.beds.counts(u)["ocupada"] for u in UNITS}
        self.w["hospital_resources"].extend(self.resources.daily_rows(self.dt(t), census))
        for bid, start, dur in self.resources.maintenance_blocks(self.dt(t)):
            self.push(self.pool.hours(start), EV_MAINT_START, (bid, dur))
        n = self.temporal.daily_count(d)
        prof = self.temporal.day_profile(d)
        props = self.cfg["clinical"]["admission_type_proportions"]
        p_prog = float(props.get("Programada", 0.14)) * 7 / 5 if self.temporal.is_programmed_day(d) else 0.0
        p_rem = float(props.get("Remisión", 0.08))
        prog_w = np.array([f["programmed_weight"] for f in FAMILIES])
        for _ in range(n):
            u = self.rng_main.uniform()
            atype = "Programada" if u < p_prog else ("Remisión" if u < p_prog + p_rem else "Urgencias")
            mix = prof["family_mix"] * (prog_w if atype == "Programada" else 1.0)
            fam = FAMILY_KEYS[self.rng_main.choice(len(FAMILY_KEYS), p=mix / mix.sum())]
            hour = self.temporal.sample_arrival_hour(fam, atype == "Programada", d.weekday() >= 5)
            self.push(t + hour, EV_ARRIVAL, {"type": atype, "family": fam, "pidx": None})
        nd = d + timedelta(days=1)
        if nd <= self.temporal.end:
            self.push(t + 24, EV_DAY, nd)

    def on_snapshot(self, t: float, _) -> None:
        boarding = {u: len(self.beds.queues[u]) for u in UNITS}
        rows = self.occupancy.snapshot(self.dt(t), boarding, self.overflow_count)
        for r in rows:
            r["snapshot_time"] = self.ts(t)
            last = self._occ_alert.get(r["unit"])
            if r["unit"] != "Observación" and r["occupancy_rate"] >= float(self.ai["alert_occupancy_threshold"]) \
                    and r["beds_total"] >= 2 and (last is None or t - last >= 24):
                self._occ_alert[r["unit"]] = t
                self._alert(t, None, r["unit"], "ocupacion_critica", "alta" if r["occupancy_rate"] >= 1 else "media",
                            f"Ocupación de {r['unit']} en {r['occupancy_rate']:.0%} ({r['beds_occupied']}/{r['beds_total']}); "
                            f"{r['patients_waiting']} pacientes en espera.", resolve_h=float(self.cfg["operations"]["occupancy_snapshot_hours"]))
        self.w["bed_occupancy"].extend(rows)
        nt = t + float(self.cfg["operations"]["occupancy_snapshot_hours"])
        if nt <= self.cutoff:
            self.push(nt, EV_SNAPSHOT, None)

    def on_maint_start(self, t: float, payload) -> None:
        bid, dur = payload
        if self.beds.block(bid, self.dt(t)):
            self.w["operational_events"].add(self._ev_row(None, "inicio_mantenimiento", t, self.beds.beds[bid]["unit"], bid,
                                                          dur * 60, "Bloqueo de cama por mantenimiento"))
            self.push(t + dur, EV_MAINT_END, bid)

    def on_maint_end(self, t: float, bid: str) -> None:
        self.beds.ready(bid, self.dt(t))
        self.w["operational_events"].add(self._ev_row(None, "fin_mantenimiento", t, self.beds.beds[bid]["unit"], bid, None, ""))
        self._serve_queues(t, self.beds.beds[bid]["unit"])

    # ================================================================== arrivals
    def _choose_patient(self, payload, when: datetime) -> tuple[int, str, bool]:
        fam_key = payload["family"]
        if payload.get("pidx") is not None:
            return payload["pidx"], fam_key, False
        self.spont_generated += 1
        remaining_new = self.pool.target - self.pool.n
        remaining_spont = max(1.0, self.target_spont - self.spont_generated + 1)
        p_new = np.clip(remaining_new / remaining_spont, 0.0, 1.0)
        if self.rng_main.uniform() >= p_new:
            idx = self.pool.pick_returning(self.pool.hours(when))
            if idx is not None:
                age = self.pool.age_at(idx, when)
                ok = self.pool.compatible_families(idx, age)
                last = int(self.pool.last_family[idx])
                if last >= 0 and ok[last] and self.rng_main.uniform() < float(self.cfg["population"]["same_family_on_return_prob"]):
                    return idx, FAMILY_KEYS[last], False
                if ok[FAMILY_KEYS.index(fam_key)]:
                    return idx, fam_key, False
                w = np.array([family_by_key(f)["age_profile"][self._band(age)] for f in FAMILY_KEYS]) * ok + 1e-9 * ok
                if w.sum() > 0:
                    return idx, FAMILY_KEYS[self.rng_main.choice(len(FAMILY_KEYS), p=w / w.sum())], False
        idx = self.pool.create(family_by_key(fam_key), when)
        return idx, fam_key, True

    def _band(self, age: float) -> int:
        for i, (lo, hi) in enumerate(self.pool.age_bands):
            if lo <= age < hi:
                return i
        return len(self.pool.age_bands) - 1

    def on_arrival(self, t: float, payload) -> None:
        when = self.dt(t)
        pidx, fam_key, is_new = self._choose_patient(payload, when)
        pool = self.pool
        if pool.active[pidx] or pool.deceased[pidx]:
            pidx = pool.create(family_by_key(fam_key), when)
            is_new = True
        if is_new:
            self.counter["pat"] += 1
            pid = f"PAC-{self.counter['pat']:07d}"
            self.patient_ids[pidx] = pid
            self.w["patients"].add(pool.patient_row(pidx, pid, when))
            self.w["patient_residence"].add(pool.residence_row(pidx, pid, when))
        pid = self.patient_ids[pidx]
        age = pool.age_at(pidx, when)
        female = bool(pool.sex_female[pidx])
        atype = payload["type"]
        if fam_key == "obstetrico" and not (female and 14 <= age <= 48):
            fam_key = "otro"
        if fam_key == "pediatrico" and age >= 18:
            fam_key = "otro"
        enc = self.clin.build(fam_key, age, female, pool.comorb[pidx].copy(), float(pool.frailty[pidx]), atype,
                              tuple(pool.vital_off[pidx]), is_return=not is_new)
        a = Adm()
        a.id = self.next_id("adm", "ADM")
        a.num = int(pool.n_adm[pidx]) + 1
        a.pidx, a.pid, a.enc, a.arrival, a.type, a.family_key = pidx, pid, enc, t, atype, fam_key
        a.is_readm = payload.get("pidx") is not None
        a.obs_only = not (enc.hosp_required or enc.social_admission)
        # ---- history known at arrival (patient is not active => previous stays are closed)
        last_dep = pool.last_departure[pidx]
        times = pool.adm_times[pidx]
        a.hist = {
            "prior_admissions": int(pool.n_adm[pidx]),
            "prior_admissions_365d": int(sum(1 for x in times if t - x <= 24 * 365)),
            "days_since_last_discharge": (t - last_dep) / 24 if not np.isnan(last_dep) else np.nan,
            "last_los_hours": float(pool.last_los[pidx]) if not np.isnan(pool.last_los[pidx]) else np.nan,
            "prior_icu_count": int(pool.n_icu[pidx]),
        }
        occ, icu_occ, waiting = self.beds.inpatient_occupancy(), self.beds.unit_occupancy("UCI adultos"), \
            sum(len(q) for q in self.beds.queues.values())
        a.occ = (occ, icu_occ, waiting)
        pool.active[pidx] = True
        pool.pending_return[pidx] = False
        pool.n_adm[pidx] += 1
        pool.adm_times[pidx].append(t)
        pool.last_family[pidx] = FAMILY_KEYS.index(fam_key)
        a.predicted_unit = UnitAssignmentEngine.heuristic_predicted_unit(
            enc.triage_level if not np.isnan(enc.triage_level) else None, fam_key, age, enc.isolation, atype == "Programada")
        a.static = self._static_features(a, when)
        self.adms[a.id] = a
        self.stats["arrivals"] += 1
        dkey = when.date()
        dd = self.daily.setdefault(dkey, {"arrivals": 0, "hosp": 0})
        dd["arrivals"] += 1
        a.events.append(("llegada", t, None, None, None, f"{atype} - {enc.arrival_mode}"))
        if not np.isnan(enc.triage_level):
            a.events.append(("triage", t + 0.15, None, None, None, f"Triage {int(enc.triage_level)}"))
        if a.obs_only:
            self.push(t + enc.plan[0]["start"], EV_REQUEST, (a.id, 0))
        else:
            self.stats["hospitalized"] += 1
            dd["hosp"] += 1
            a.request_time = t + enc.decision_h
            a.events.append(("solicitud_cama", a.request_time, enc.plan[0]["unit"], None, None,
                             f"Unidad requerida: {enc.plan[0]['unit']}"))
            self.push(a.request_time, EV_REQUEST, (a.id, 0))
        if enc.death_time is not None:
            self.push(t + enc.death_time, EV_DEATH, a.id)

    def _static_features(self, a: Adm, when: datetime) -> dict:
        enc, pool, i = a.enc, self.pool, a.pidx
        flags = {c: bool(enc.comorb[j]) for j, c in enumerate(COMORBIDITY_CODES)}
        muni = MUNICIPALITIES[pool.muni[i]]
        prof = self.temporal.day_profile(when.date()) if self.temporal.start <= when.date() <= self.temporal.end else None
        age_r = np.floor(enc.age * 100) / 100  # floor keeps age-group boundaries consistent after rounding
        s = {
            "age_years": age_r, "sex_female": int(enc.female), "is_pediatric": int(age_r < 18),
            "triage_level": enc.triage_level, "distance_km_sim": float(muni[3]),
            "socioeconomic_stratum": int(pool.stratum[i]), "n_comorbidities": enc.n_comorb,
            "comorbidity_burden": comorbidity_burden(flags), **{f"cm_{k}": int(v) for k, v in flags.items()},
            **a.hist,
            "arrival_hour": when.hour, "arrival_weekday": when.weekday(), "arrival_month": when.month,
            "is_weekend": int(when.weekday() >= 5), "is_holiday": int(when.date() in self.temporal.holidays),
            "is_night": int(when.hour < 7 or when.hour >= 19),
            "demand_multiplier": round(prof["total_multiplier"], 4) if prof else 1.0,
            "active_event": int(bool(prof and prof["events"])),
            "occupancy_at_arrival": round(a.occ[0], 4), "icu_occupancy_at_arrival": round(a.occ[1], 4),
            "waiting_at_arrival": a.occ[2],
            "sex": "F" if enc.female else "M", "age_group": age_group(age_r),
            "insurance_regime": pool.ins_labels[pool.insurance[i]], "zone": "Urbana" if pool.urban[i] else "Rural",
            "admission_type": a.type, "arrival_mode": enc.arrival_mode, "clinical_family": a.family_key,
            "primary_icd10": enc.dx["icd10"], "chief_complaint": enc.symptom,
        }
        return s

    # ================================================================== bed logic
    def on_request(self, t: float, payload) -> None:
        adm_id, seg_idx = payload
        a = self.adms.get(adm_id)
        if a is None or a.finished or a.died or a.seg != seg_idx:
            return
        seg = a.enc.plan[seg_idx]
        if a.obs_only:
            bid = self.beds.free_bed("Observación")
            self._assign(a, seg_idx, "Observación", bid, t, False)
            return
        u, bid, overflow = self.assign.try_assign(seg["unit"], a.enc.age, 0.0)
        if bid is not None:
            self._assign(a, seg_idx, u, bid, t, overflow)
            return
        # wait: stay in current bed (transfer) or board in Observación / ED
        a.wait_unit, a.wait_seg, a.wait_since = seg["unit"], seg_idx, t
        self.beds.queues[seg["unit"]].append(a.id)
        if a.bed is None and a.unit is None:
            self.stats["boarding"] += 1
            obs = self.beds.free_bed("Observación")
            self._open_stay(a, "Observación" if obs else BOARDING_LOCATION, obs, t, "espera_cama", seg["unit"], False, 0.0)
            if obs:
                self.beds.occupy(obs, a.id, self.dt(t))
        self.push(t + self.assign.max_wait, EV_OVERFLOW, (a.id, seg_idx))

    def on_overflow(self, t: float, payload) -> None:
        adm_id, seg_idx = payload
        a = self.adms.get(adm_id)
        if a is None or a.finished or a.died or a.wait_seg != seg_idx:
            return
        u, bid, overflow = self.assign.try_assign(a.wait_unit, a.enc.age, t - a.wait_since, force=True)
        if bid is not None:
            self._assign(a, seg_idx, u, bid, t, overflow)
        else:
            self.push(t + self.assign.max_wait, EV_OVERFLOW, (a.id, seg_idx))

    def _open_stay(self, a: Adm, unit, bid, t, reason, required, overflow, wait_before):
        a.stays.append({"unit": unit, "bed": bid if bid else (ED_STRETCHER_BED if unit in (BOARDING_LOCATION, "Observación") else None),
                        "start": t, "end": None, "reason": reason, "required": required, "overflow": overflow,
                        "wait": wait_before})
        a.unit = unit
        a.bed = bid

    def _close_current(self, a: Adm, t: float) -> None:
        if a.stays and a.stays[-1]["end"] is None:
            a.stays[-1]["end"] = t
        if a.bed is not None:
            unit = self.beds.beds[a.bed]["unit"]
            self.beds.release(a.bed, self.dt(t))
            if a.stays and a.stays[-1]["overflow"]:
                self.overflow_count[unit] = max(0, self.overflow_count[unit] - 1)
            cs, ce = self.discharge.cleaning(unit, self.dt(t))
            a.cleanings.append((a.bed, unit, self.pool.hours(cs), self.pool.hours(ce)))
            self.push(self.pool.hours(ce), EV_BED_READY, a.bed)
            a.bed = None

    def _assign(self, a: Adm, seg_idx: int, unit: str, bid, t: float, overflow: bool) -> None:
        seg = a.enc.plan[seg_idx]
        wait = 0.0
        if a.wait_seg == seg_idx and a.wait_since is not None:
            wait = t - a.wait_since
            try:
                self.beds.queues[a.wait_unit].remove(a.id)
            except ValueError:
                pass
        a.wait_unit = a.wait_seg = a.wait_since = None
        moving = bool(a.stays)
        self._close_current(a, t)
        reason = seg["reason"]
        self._open_stay(a, unit, bid, t, reason, seg["unit"], overflow, wait)
        if bid is not None:
            self.beds.occupy(bid, a.id, self.dt(t))
        if overflow:
            self.overflow_count[unit] += 1
            self.stats["overflow"] += 1
        if seg_idx == 0 and not a.obs_only:
            a.first_bed_time = t
            a.first_wait = (t - a.request_time) if a.request_time else 0.0
        ev = "traslado" if moving and seg_idx > 0 else "asignacion_cama"
        a.events.append((ev, t, unit, bid, None, f"{reason}; requerida={seg['unit']}; overflow={overflow}; espera_h={wait:.1f}"))
        if wait >= float(self.ai["alert_wait_hours"]):
            self._alert(t, a.id, seg["unit"], "espera_prolongada", "media",
                        f"Paciente esperó {wait:.1f} h por cama de {seg['unit']}.", resolve_h=0.0)
        end_t = max(a.arrival + seg["end"], t + 2.0)
        self.push(end_t, EV_SEG_END, (a.id, seg_idx))

    def on_seg_end(self, t: float, payload) -> None:
        adm_id, seg_idx = payload
        a = self.adms.get(adm_id)
        if a is None or a.finished or a.died or a.seg != seg_idx:
            return
        plan = a.enc.plan
        if seg_idx + 1 < len(plan):
            a.seg = seg_idx + 1
            self.on_request(t, (a.id, seg_idx + 1))
            return
        if a.enc.disposition == "Fallecido":
            return  # handled by EV_DEATH
        a.ready = t
        ins = self.pool.ins_labels[self.pool.insurance[a.pidx]]
        order, dep, delay = self.discharge.discharge_times(self.dt(t), a.obs_only, a.enc.disposition, ins)
        a.order, a.depart, a.admin_delay = self.pool.hours(order), self.pool.hours(dep), delay
        a.events.append(("orden_egreso", a.order, a.unit, a.bed, None, a.enc.disposition))
        a.seg = -1
        self.push(a.depart, EV_DEPART, a.id)

    def on_death(self, t: float, adm_id: str) -> None:
        a = self.adms.get(adm_id)
        if a is None or a.finished or a.died:
            return
        a.died = True
        if a.wait_unit is not None:
            try:
                self.beds.queues[a.wait_unit].remove(a.id)
            except ValueError:
                pass
            a.wait_unit = a.wait_seg = a.wait_since = None
        a.ready = t
        order, dep, delay = self.discharge.discharge_times(self.dt(t), False, "Fallecido", "")
        a.order, a.depart, a.admin_delay = self.pool.hours(order), self.pool.hours(dep), delay
        a.events.append(("defuncion", t, a.unit, a.bed, None, "Fallecimiento intrahospitalario"))
        a.seg = -1
        self.push(a.depart, EV_DEPART, a.id)

    def on_depart(self, t: float, adm_id: str) -> None:
        a = self.adms.get(adm_id)
        if a is None or a.finished:
            return
        self._close_current(a, t)
        a.events.append(("salida_paciente", t, a.unit, None, None, a.enc.disposition))
        a.finished = True
        unit_left = a.unit
        self._finalize(a)
        del self.adms[a.id]
        pool = self.pool
        pool.active[a.pidx] = False
        pool.last_departure[a.pidx] = t
        pool.last_los[a.pidx] = t - a.arrival
        if any(s["unit"] == "UCI adultos" for s in a.stays):
            pool.n_icu[a.pidx] += 1
        if a.enc.disposition == "Fallecido":
            pool.deceased[a.pidx] = True
            self.stats["deaths"] += 1
            return
        # ---- 30-day readmission (soft logistic; congestion at discharge raises risk)
        enc = a.enc
        base = float(self.cfg["clinical"]["readmission_30d_base_prob"])
        cm = sum(COMORBIDITIES[j]["readmit"] for j in np.flatnonzero(enc.comorb))
        lg = (logit(base) + 0.18 * enc.n_comorb + 0.9 * (enc.s0 - 0.4) + 0.5 * np.log(enc.frailty)
              + enc.family["readmit_logit"] + 0.5 * cm + (0.6 if enc.disposition == "Alta voluntaria" else 0.0)
              + (0.35 if self.beds.inpatient_occupancy() > 0.9 else 0.0) + (0.3 if enc.long_stay else 0.0)
              + (0.25 if a.enc.complication else 0.0) - (0.9 if a.obs_only else 0.0)
              - (0.7 if enc.family["key"] == "obstetrico" else 0.0))
        if enc.disposition == "Remisión a otra institución":
            lg -= 0.7
        if self.rng_main.uniform() < sigmoid(lg):
            gap_h = 24 * weibull_truncated(self.rng_main, 1.1, 12.0, 30.0)
            ta = t + max(6.0, gap_h)
            if ta <= self.cutoff:
                fam = a.family_key if self.rng_main.uniform() < 0.65 else FAMILY_KEYS[
                    self.rng_main.choice(len(FAMILY_KEYS), p=self.temporal.family_props)]
                self.push(ta, EV_ARRIVAL, {"type": "Urgencias", "family": fam, "pidx": a.pidx})
                pool.pending_return[a.pidx] = True
                self.stats["readmissions_scheduled"] += 1

    def on_bed_ready(self, t: float, bid: str) -> None:
        self.beds.ready(bid, self.dt(t))
        self._serve_queues(t, self.beds.beds[bid]["unit"])

    def _serve_queues(self, t: float, unit: str) -> None:
        bid = self.beds.free_bed(unit)
        if bid is None:
            return
        q = self.beds.queues[unit]
        if q:
            adm_id = q[0]
            a = self.adms.get(adm_id)
            if a is None or a.wait_seg is None:
                q.popleft()
                return
            self._assign(a, a.wait_seg, unit, bid, t, False)
            return
        # overflow candidates: patients waiting long enough in units that may overflow here
        for src, alts in self.assign.overflow.items():
            if unit in alts and self.beds.queues[src]:
                a = self.adms.get(self.beds.queues[src][0])
                if a is None:
                    continue
                if t - a.wait_since >= self.assign.max_wait and (a.enc.age >= 14 or unit == "Pediatría"):
                    self._assign(a, a.wait_seg, unit, bid, t, True)
                    return

    # ================================================================== alerts
    def _alert(self, t, adm_id, unit, atype, severity, msg, resolve_h=None) -> None:
        if t > self.cutoff:
            return
        rid = self.next_id("alert", "ALR")
        if resolve_h is None:
            resolve_h = float(self.rng_ai.lognormal(np.log(2.0), 0.6))
        res = t + resolve_h if resolve_h > 0 else t + float(self.rng_ai.uniform(0.2, 3))
        status = "activa" if res > self.cutoff else ("descartada" if self.rng_ai.uniform() < 0.12 else "atendida")
        self.w["alerts"].add({"alert_id": rid, "created_at": self.ts(t), "admission_id": adm_id or "", "unit": unit or "",
                              "alert_type": atype, "severity": severity, "message": msg, "source": "regla_simulada",
                              "status": status, "resolved_at": "" if status == "activa" else self.ts(res)})

    def _ev_row(self, adm_id, etype, t, unit, bid, dur_min, details) -> dict:
        return {"event_id": self.next_id("ev", "EVT", 8), "admission_id": adm_id or "", "event_type": etype,
                "event_time": self.ts(t), "care_unit": unit or "", "bed_id": bid or "",
                "duration_minutes": round(dur_min, 1) if dur_min is not None else "", "details": details}

    # ================================================================== finalisation (write one admission)
    def _unit_at(self, a: Adm, t: float) -> tuple[str, bool]:
        for s in a.stays:
            if s["start"] <= t < (s["end"] if s["end"] is not None else 1e18):
                return s["unit"], s["unit"] == BOARDING_LOCATION or s["reason"] == "espera_cama"
        return (a.stays[-1]["unit"] if a.stays else BOARDING_LOCATION), False

    def _finalize(self, a: Adm) -> None:
        enc, cfg, C = a.enc, self.cfg["clinical"], self.cutoff
        arr, dep = a.arrival, a.depart
        rel_dep = dep - arr
        w, rng = self.w, self.rng_miss
        beyond = dep > C
        ins = self.pool.ins_labels[self.pool.insurance[a.pidx]]
        muni = MUNICIPALITIES[self.pool.muni[a.pidx]][0]

        # ---------------------------------------------------------- vitals schedule
        vint = cfg["vitals_interval_hours"]
        times = []
        tt = float(rng.uniform(0.08, 0.4))
        while tt < rel_dep and len(times) < int(cfg["max_vitals_per_admission"]):
            times.append(tt)
            unit, _ = self._unit_at(a, arr + tt)
            step = float(vint.get(unit, vint.get("default", 8)))
            tt += step * float(rng.uniform(0.85, 1.15))
        vt = np.array(times)
        truev = self.clin.true_vitals(enc, vt)
        sev = self.clin.severity_at(enc, vt)
        abs_t = arr + vt
        hod = np.array([self.dt(x).hour for x in abs_t])
        wkd = np.array([self.dt(x).weekday() >= 5 for x in abs_t])
        units_at = [self._unit_at(a, x) for x in abs_t]
        low_ac = np.array([(u in ("Hospitalización general", "Obstetricia", "Pediatría")) for u, _ in units_at]) & (sev < 0.3)
        board = np.array([b for _, b in units_at])
        obs_vitals = {}
        nv = len(vt)
        ts_meas = self.ts_vec(abs_t)
        unit_names = np.array([u for u, _ in units_at], dtype=object)
        in_cut = abs_t <= C
        for var in VITALS:
            vals = truev[var]
            miss, reasons, _ = self.miss.vitals(var, vals, hod, wkd, low_ac, board, sev)
            lag = rng.uniform(0.0, 0.5, size=nv)
            avail = vt + lag
            observed = np.where(miss, np.nan, vals)
            obs_vitals[var] = (vt, avail, observed)
            start = self.counter["meas"]
            mids = np.array([f"VIT-{i:09d}" for i in range(start + 1, start + nv + 1)], dtype=object)
            self.counter["meas"] += nv
            w["vitals_true"].add_block({"measurement_id": mids, "admission_id": a.id, "measured_at": ts_meas,
                                        "variable": var, "true_value": vals}, nv)
            k = int(in_cut.sum())
            if k:
                m = in_cut
                w["vitals"].add_block({
                    "measurement_id": mids[m], "admission_id": a.id, "patient_id": a.pid, "measured_at": ts_meas[m],
                    "variable": var, "value": observed[m], "unit_of_measure": VITALS[var]["unit"],
                    "care_unit": unit_names[m], "is_missing": miss[m], "missing_reason": reasons[m], "ordered": True,
                    "available_at": self.ts_vec(arr + avail[m]),
                    "measurement_status": np.where(miss[m], "no_registrado", "registrado")}, k)

        # ---------------------------------------------------------- labs
        lint = cfg["labs_interval_hours"]
        lt = [float(rng.uniform(0.3, 1.2))]
        if not a.obs_only:
            while True:
                unit, _ = self._unit_at(a, arr + lt[-1])
                nxt = lt[-1] + float(lint.get(unit, lint.get("default", 48))) * float(rng.uniform(0.9, 1.1))
                if nxt >= rel_dep - 2 or len(lt) >= 60:
                    break
                lt.append(nxt)
        lt = np.array(lt)
        sev_l = self.clin.severity_at(enc, lt)
        is_adm = np.arange(len(lt)) == 0
        obs_labs = {}
        ts_lab = self.ts_vec(arr + lt)
        lab_in_cut = (arr + lt) <= C
        for lab, spec in LABS.items():
            true = self.clin.true_lab(enc, lab, lt)
            in_panel = lab in enc.lab_panel
            ordered, reasons = self.miss.lab_order(lab, true, in_panel, sev_l, is_adm, not a.obs_only)
            rej, tat = self.miss.lab_result(lab, ordered)
            avail = lt + tat
            obs_val = np.where(ordered & ~rej, true, np.nan)
            obs_labs[lab] = (lt, avail, obs_val)
            keep = ordered | in_panel  # tests outside the clinical panel only appear when ordered
            nk = int(keep.sum())
            if nk == 0:
                continue
            start = self.counter["lab"]
            mids = np.array([f"LAB-{i:09d}" for i in range(start + 1, start + nk + 1)], dtype=object)
            self.counter["lab"] += nk
            w["lab_results_true"].add_block({"measurement_id": mids, "admission_id": a.id, "taken_at": ts_lab[keep],
                                             "test_code": lab, "true_value": true[keep]}, nk)
            sel = lab_in_cut[keep]
            ns = int(sel.sum())
            if ns == 0:
                continue
            o, r, tv, av = ordered[keep][sel], rej[keep][sel], true[keep][sel], avail[keep][sel]
            pending = o & ~r & (arr + av > C)
            status = np.where(~o, "no_ordenado", np.where(r, "muestra_rechazada", np.where(pending, "pendiente",
                                                                                         "resultado_disponible")))
            reason = np.where(~o, reasons[keep][sel], np.where(r, "MCAR_muestra_rechazada",
                                                               np.where(pending, "pendiente_al_corte", "")))
            ok = status == "resultado_disponible"
            val = np.where(ok, tv, np.nan)
            c = spec["center"]
            lo, hi = (c - 2 * spec["spread"], c + 2 * spec["spread"]) if spec["dist"] == "normal" else (
                c * np.exp(-2 * spec["spread"]), c * np.exp(2 * spec["spread"]))
            flag = np.where(~ok, "", np.where(tv < lo, "L", np.where(tv > hi, "H", "N")))
            av_s = np.where(o, self.ts_vec(arr + av), "")
            w["lab_results"].add_block({
                "measurement_id": mids[sel], "admission_id": a.id, "patient_id": a.pid, "taken_at": ts_lab[keep][sel],
                "test_code": lab, "test_name": spec["name"], "value": val, "unit_of_measure": spec["unit"],
                "is_missing": ~ok, "missing_reason": reason, "ordered": o, "available_at": av_s,
                "measurement_status": status, "is_admission_panel": is_adm[keep][sel], "abnormal_flag": flag}, ns)

        # ---------------------------------------------------------- anthropometry
        wt, ht, bmi = self.pool.anthropometry(a.pidx, enc.age)
        has_icu = any(s["unit"] == "UCI adultos" for s in a.stays)
        mw, mh, mreason = self.miss.anthropometry(bmi, enc.s0, enc.age, has_icu)
        ow, oh = (np.nan if mw else wt), (np.nan if mh else ht)
        obmi = round(ow / (oh / 100) ** 2, 1) if not (np.isnan(ow) or np.isnan(oh)) else np.nan
        w["anthropometry_true"].add({"admission_id": a.id, "weight_kg": wt, "height_cm": ht, "bmi": bmi})
        anth_t = arr + 0.5
        if anth_t <= C:
            w["anthropometry"].add({"admission_id": a.id, "patient_id": a.pid, "measured_at": self.ts(anth_t),
                                    "weight_kg": "" if np.isnan(ow) else ow, "height_cm": "" if np.isnan(oh) else oh,
                                    "bmi": "" if np.isnan(obmi) else obmi, "weight_missing": bool(mw), "height_missing": bool(mh),
                                    "missing_reason": mreason if (mw or mh) else ""})

        # ---------------------------------------------------------- diagnoses
        dx_rows = [("principal", enc.dx["icd10"], enc.dx["name"], arr + min(enc.decision_h, 2.0) * 0.6)]
        for j in np.flatnonzero(enc.comorb):
            c = COMORBIDITIES[j]
            dx_rows.append(("comorbilidad", c["icd10"], c["name"], arr + 1.0))
        if bmi >= 30 and enc.age >= 18:
            dx_rows.append(("comorbilidad", "E66.9", "Obesidad", arr + 1.0))
        if enc.complication is not None:
            dx_rows.append(("complicación", enc.complication[1], enc.complication[0], arr + enc.comp_time + 2.0))
        for dtype, icd, name, tt_ in dx_rows:
            if tt_ <= C and tt_ <= dep:
                w["diagnoses"].add({"diagnosis_id": self.next_id("diag", "DX", 8), "admission_id": a.id, "patient_id": a.pid,
                                    "icd10": icd, "description": name, "diagnosis_type": dtype,
                                    "clinical_family": a.family_key, "recorded_at": self.ts(tt_)})

        # ---------------------------------------------------------- procedures
        proc_times = []
        for code, name, rt in enc.procedures:
            tt_ = arr + rt
            if tt_ > dep:
                continue
            proc_times.append(tt_)
            if tt_ <= C:
                w["procedures"].add({"procedure_id": self.next_id("proc", "PRC", 8), "admission_id": a.id, "patient_id": a.pid,
                                     "procedure_code": code, "procedure_name": name, "performed_at": self.ts(tt_),
                                     "care_unit": self._unit_at(a, tt_)[0], "clinical_family": a.family_key})

        # ---------------------------------------------------------- clinical evolution (+ latent truth)
        evo_times = []
        if a.obs_only:
            evo_times = [min(rel_dep - 0.1, max(0.5, rel_dep * 0.5))]
        else:
            first = self.dt(arr + 2)
            hh = 7 if first.hour < 7 else (19 if first.hour < 19 else 31)
            base = datetime(first.year, first.month, first.day) + timedelta(hours=hh)
            et = self.pool.hours(base) - arr
            step = float(cfg["evolution_interval_hours"])
            while et < rel_dep and len(evo_times) < 400:
                evo_times.append(et)
                et += step
        evo_times = np.array(evo_times)
        evo_status_rows = []
        if len(evo_times):
            ev_v = self.clin.true_vitals(enc, evo_times)
            s_now = self.clin.severity_at(enc, evo_times)
            s_prev = self.clin.severity_at(enc, np.maximum(evo_times - 12, 0))
            vent = any("Ventilación mecánica" in p[1] for p in enc.procedures)
            prev_ews = 0
            for j, et in enumerate(evo_times):
                tabs = arr + et
                s, ds = float(s_now[j]), float(s_now[j] - s_prev[j])
                status = "Crítico" if s > 0.8 else "Deteriorando" if ds > 0.05 else "Mejorando" if ds < -0.03 else \
                    ("Estable" if s < 0.45 else "Sin cambios")
                if self.rng_ai.uniform() < 0.08:
                    keys = list(EVOLUTION_STATUS_CODE)
                    k = keys.index(status) + int(self.rng_ai.choice([-1, 1]))
                    status = keys[int(np.clip(k, 0, 4))]
                ews, _ = early_warning_score(ev_v["fc"][j], ev_v["fr"][j], ev_v["pas"][j], ev_v["temp"][j],
                                             ev_v["spo2"][j], ev_v["glasgow"][j], enc.age)
                unit, _ = self._unit_at(a, tabs)
                spo2 = ev_v["spo2"][j]
                if vent and unit == "UCI adultos" and s > 0.7:
                    oxy = "Ventilación mecánica invasiva"
                elif s > 0.75 and spo2 < 92:
                    oxy = "Ventilación no invasiva"
                elif spo2 < 90:
                    oxy = "Máscara de no reinhalación"
                elif spo2 < 94 or (enc.family["key"] == "respiratorio" and s > 0.4):
                    oxy = "Cánula nasal"
                else:
                    oxy = "Aire ambiente"
                g = ev_v["glasgow"][j]
                cons = "Alerta" if g >= 14 else "Somnoliento" if g >= 11 else "Estupor" if g >= 8 else "Coma"
                event = ""
                if enc.det_time is not None and et - 12 < enc.det_time <= et:
                    event = "Deterioro clínico"
                if enc.complication is not None and et - 12 < enc.comp_time <= et:
                    event = (event + " | " if event else "") + f"Complicación: {enc.complication[0]}"
                for s_ in a.stays[1:]:
                    if et - 12 < s_["start"] - arr <= et and s_["reason"] not in ("espera_cama",):
                        event = (event + " | " if event else "") + f"Traslado a {s_['unit']}"
                tr = enc.treatments[j % len(enc.treatments)]
                note = (f"Paciente {enc.age:.0f} años, {enc.dx['name'].lower()}. Estado {status.lower()}, conciencia "
                        f"{cons.lower()}, {oxy.lower()}. EWS {ews}. Plan: {tr.lower()}.")
                eid = self.next_id("evo", "EVO", 8)
                evo_status_rows.append((et, EVOLUTION_STATUS_CODE[status], OXYGEN_CODE[oxy]))
                w["clinical_state_true"].add({"evolution_id": eid, "admission_id": a.id, "recorded_at": self.ts(tabs),
                                              "severity_latent": round(s, 4)})
                if tabs <= C:
                    w["clinical_evolution"].add({"evolution_id": eid, "admission_id": a.id, "patient_id": a.pid,
                                                 "recorded_at": self.ts(tabs), "care_unit": unit, "clinical_status": status,
                                                 "early_warning_score": ews, "oxygen_support": oxy, "consciousness": cons,
                                                 "treatment": tr, "care_needs": "|".join(enc.care_needs), "event": event,
                                                 "note": note})
                    thr_h, thr_m = int(self.ai["alert_news_high"]), int(self.ai["alert_news_medium"])
                    if ews >= thr_h and prev_ews < thr_h:
                        self._alert(tabs, a.id, unit, "deterioro_clinico", "alta",
                                    f"EWS {ews} en {unit}: valorar escalamiento de cuidado.")
                    elif thr_m <= ews < thr_h and prev_ews < thr_m:
                        self._alert(tabs, a.id, unit, "vigilancia_clinica", "media", f"EWS {ews}: aumentar vigilancia.")
                prev_ews = ews

        # ---------------------------------------------------------- stays + operational events
        for k, s in enumerate(a.stays):
            if s["start"] > C:
                continue
            end = s["end"] if (s["end"] is not None and s["end"] <= C) else None
            w["hospital_stays"].add({"stay_id": self.next_id("stay", "STY", 8), "admission_id": a.id, "patient_id": a.pid,
                                     "seq": k + 1, "care_unit": s["unit"], "bed_id": s["bed"] or "",
                                     "start_time": self.ts(s["start"]), "end_time": self.ts(end),
                                     "duration_hours": round(end - s["start"], 2) if end is not None else "",
                                     "transfer_reason": s["reason"], "required_unit_at_time": s["required"],
                                     "is_overflow": bool(s["overflow"]), "wait_before_hours": round(s["wait"], 2)})
        if enc.det_time is not None:
            a.events.append(("deterioro_clinico", arr + enc.det_time, self._unit_at(a, arr + enc.det_time)[0], None, None,
                             "Evento de deterioro clínico"))
        if a.order is not None and not a.died:
            a.events.append(("facturacion_completa", dep - float(self.rng_ai.uniform(0.1, 0.4)), a.unit, None, None, ""))
        for bid, unit, cs, ce in a.cleanings:
            a.events.append(("inicio_limpieza", cs, unit, bid, (ce - cs) * 60, "Limpieza y desinfección"))
            a.events.append(("cama_lista", ce, unit, bid, None, ""))
        for etype, tt_, unit, bid, dur, det in sorted(a.events, key=lambda e: e[1]):
            if tt_ <= C:
                w["operational_events"].add(self._ev_row(a.id, etype, tt_, unit, bid, dur, det))
        if a.admin_delay is not None and a.admin_delay > 4 and not a.died and a.order is not None and not a.obs_only:
            self._alert(a.order + 4, a.id, a.unit, "egreso_demorado", "baja",
                        f"Egreso ordenado hace más de 4 h sin salida del paciente ({a.enc.disposition}).", resolve_h=a.admin_delay - 4)
        if not a.obs_only and rel_dep > float(self.ai["alert_prolonged_stay_factor"]) * enc.expected_los_h:
            self._alert(arr + float(self.ai["alert_prolonged_stay_factor"]) * enc.expected_los_h, a.id, a.unit,
                        "estancia_prolongada", "baja", "Estancia supera 2x la esperada para su perfil clínico.", resolve_h=24)

        # ---------------------------------------------------------- admissions (observed, censored)
        inpatient_stays = [s for s in a.stays if s["reason"] != "espera_cama" and s["unit"] != BOARDING_LOCATION]
        stays_c = [s for s in a.stays if s["start"] <= C]
        actual_unit = inpatient_stays[0]["unit"] if inpatient_stays else BOARDING_LOCATION
        if a.obs_only and inpatient_stays and inpatient_stays[0]["bed"] == ED_STRETCHER_BED:
            actual_unit = "Observación"
        fb = a.first_bed_time
        w["admissions"].add({
            "admission_id": a.id, "patient_id": a.pid, "admission_number": a.num, "arrival_time": self.ts(arr),
            "admission_type": a.type, "arrival_mode": enc.arrival_mode,
            "triage_level": "" if np.isnan(enc.triage_level) else int(enc.triage_level),
            "triage_time": "" if np.isnan(enc.triage_level) else self.ts(arr + 0.15), "chief_complaint": enc.symptom,
            "clinical_family": a.family_key, "primary_icd10": enc.dx["icd10"], "primary_dx_name": enc.dx["name"],
            "was_hospitalized": not a.obs_only,
            "bed_request_time": self.ts(a.request_time) if (a.request_time and a.request_time <= C) else "",
            "first_bed_time": self.ts(fb) if (fb is not None and fb <= C) else "",
            "wait_for_bed_hours": round(a.first_wait, 2) if (fb is not None and fb <= C) else "",
            "predicted_unit": a.predicted_unit, "actual_unit": actual_unit if (not inpatient_stays or inpatient_stays[0]["start"] <= C) else "",
            "n_unit_changes": max(0, len([s for s in stays_c if s["reason"] != "espera_cama"]) - 1),
            "icu_admission": any(s["unit"] == "UCI adultos" for s in stays_c),
            "discharge_order_time": self.ts(a.order) if a.order <= C else "",
            "discharge_time": "" if beyond else self.ts(dep),
            "discharge_disposition": "" if beyond else enc.disposition,
            "los_hours": "" if beyond else round(rel_dep, 2),
            "status_at_cutoff": "hospitalizado_al_corte" if beyond else "egresado",
            "insurance_regime": ins, "municipality": muni, "is_synthetic": True})

        icu_stays = [s for s in a.stays if s["unit"] == "UCI adultos"]
        icu_transfer = next((s["start"] for s in icu_stays if s is not a.stays[0] and s["reason"] != "ingreso"), None)
        if icu_transfer is None and icu_stays and a.stays and a.stays[0]["reason"] == "espera_cama":
            icu_transfer = None
        w["admission_outcomes"].add({
            "admission_id": a.id, "patient_id": a.pid, "arrival_time": self.ts(arr),
            "hospitalization_required": enc.hosp_required, "social_admission": enc.social_admission,
            "clinically_required_unit": enc.required_unit, "unit_need_probabilities": json.dumps(enc.unit_probs, ensure_ascii=False),
            "severity_latent_admission": round(enc.s0, 4), "clinical_ready_time": self.ts(a.ready),
            "discharge_time_true": self.ts(dep), "los_hours_true": round(rel_dep, 2),
            "deterioration_time": self.ts(arr + enc.det_time) if enc.det_time is not None else "",
            "icu_transfer_time": self.ts(icu_transfer) if icu_transfer is not None else "",
            "complication": enc.complication[0] if enc.complication else "", "died": a.died,
            "disposition_true": enc.disposition, "long_stay_component": enc.long_stay,
            "frailty": round(enc.frailty, 4), "is_readmission_scheduled": a.is_readm, "beyond_cutoff": beyond})

        # ---------------------------------------------------------- consolidated admission features (point in time)
        static = dict(a.static)
        static.update({"weight_kg": ow, "height_cm": oh, "bmi": obmi})
        obs_h = float(self.cc["observation_hours_after_arrival"])
        anth_avail = 0.5
        if obs_h < anth_avail:
            static.update({"weight_kg": np.nan, "height_cm": np.nan, "bmi": np.nan})
        obs_t = min(obs_h, rel_dep)  # never beyond the stay itself
        pv, pl = prepare_series(obs_vitals), prepare_series(obs_labs)
        if arr + obs_t <= C:
            row = admission_features(static, pv, pl, obs_t)
            row.update({"admission_id": a.id, "patient_id": a.pid, "arrival_time": self.ts(arr),
                        "observation_time": self.ts(arr + obs_t)})
            w["admissions_consolidated"].add(row)
            self._heuristic_prediction(a, arr + obs_t, rel_dep, beyond)

        # ---------------------------------------------------------- daily in-stay snapshots + labels
        if not a.obs_only:
            self._snapshots(a, static, obs_vitals, pv, pl, evo_status_rows, proc_times, icu_stays)

    # ------------------------------------------------------------------ snapshots
    def _snapshots(self, a, static, obs_vitals, pv, pl, evo_rows, proc_times, icu_stays):
        arr, dep, C = a.arrival, a.depart, self.cutoff
        hh = int(self.cc["snapshot_hour"])
        first = self.dt(arr + 4)
        base = datetime(first.year, first.month, first.day) + timedelta(hours=hh)
        if base < first:
            base += timedelta(days=1)
        t = self.pool.hours(base)
        n = 0
        enc = a.enc
        det_abs = arr + enc.det_time if enc.det_time is not None else None
        icu_entries = [s["start"] for s in icu_stays]
        comp_abs = arr + enc.comp_time + 2.0 if enc.complication is not None else None
        while t < dep and t <= C and n < int(self.cc["max_snapshots_per_admission"]):
            rel = t - arr
            unit, boarding = self._unit_at(a, t)
            occ, icu_occ, _ = self.occupancy.latest(self.dt(t))
            ev_prev = [r for r in evo_rows if r[0] <= rel]
            ews_win = []
            # max EWS over previous 24 h from observed vitals
            tt, aa, _ = obs_vitals["fc"]
            idx = np.flatnonzero((tt <= rel) & (tt > rel - 24) & (aa <= rel))
            for j in idx:
                vals = {k: obs_vitals[k][2][j] for k in ("fc", "fr", "pas", "temp", "spo2", "glasgow")}
                s_, n_ = early_warning_score(vals["fc"], vals["fr"], vals["pas"], vals["temp"], vals["spo2"],
                                             vals["glasgow"], enc.age)
                if n_ >= 3:
                    ews_win.append(s_)
            dyn = {
                "hours_since_arrival": round(rel, 2), "snapshot_hour": self.dt(t).hour, "snapshot_weekday": self.dt(t).weekday(),
                "n_unit_changes": max(0, len([s for s in a.stays if s["start"] <= t and s["reason"] != "espera_cama"]) - 1),
                "in_icu_now": int(unit == "UCI adultos"), "waiting_for_bed_now": int(boarding),
                "max_ews_24h": float(max(ews_win)) if ews_win else np.nan,
                "complication_recorded": int(comp_abs is not None and comp_abs <= t),
                "n_procedures_so_far": int(sum(1 for p in proc_times if p <= t)),
                "occupancy_now": round(occ, 4) if not np.isnan(occ) else np.nan,
                "icu_occupancy_now": round(icu_occ, 4) if not np.isnan(icu_occ) else np.nan,
                "evolution_status_code": ev_prev[-1][1] if ev_prev else np.nan,
                "oxygen_support_code": ev_prev[-1][2] if ev_prev else np.nan,
                "current_unit": unit,
            }
            row = snapshot_features(static, pv, pl, rel, dyn)
            sid = self.next_id("snap", "SNP", 8)
            row.update({"snapshot_id": sid, "admission_id": a.id, "patient_id": a.pid, "snapshot_time": self.ts(t),
                        "arrival_time": self.ts(arr)})
            self.w["stay_snapshots"].add(row)
            # labels with censoring at the cut-off
            horizon = t + 24
            known24 = horizon <= C or dep <= C
            dis24 = (1 if dep <= horizon else 0) if known24 else ""
            det24 = (1 if (det_abs is not None and t < det_abs <= horizon) else 0) if (horizon <= C or (det_abs is not None and det_abs <= C and t < det_abs <= horizon)) else ""
            if unit == "UCI adultos":
                icu24 = ""
            else:
                hit = any(t < e <= horizon for e in icu_entries)
                icu24 = (1 if hit else 0) if (horizon <= C or (hit and min(e for e in icu_entries if t < e <= horizon) <= C)) else ""
            rem_obs = dep <= C
            self.w["labels_stay_snapshots"].add({
                "snapshot_id": sid, "admission_id": a.id, "snapshot_time": self.ts(t), "discharge_within_24h": dis24,
                "deterioration_within_24h": det24, "icu_transfer_within_24h": icu24,
                "remaining_stay_hours": round(dep - t, 2) if rem_obs else "", "remaining_event_observed": int(rem_obs),
                "remaining_duration_hours": round((dep if rem_obs else C) - t, 2), "departure_is_death": int(a.died),
                "label_available_at": self.ts(min(horizon, dep)) if known24 else ""})
            t += 24
            n += 1

    # ------------------------------------------------------------------ heuristic AI log (v0)
    def _heuristic_prediction(self, a: Adm, t: float, rel_dep: float, beyond: bool) -> None:
        enc = a.enc
        tri = enc.triage_level
        p_h = {1: 0.97, 2: 0.9, 3: 0.72, 4: 0.4, 5: 0.15}.get(int(tri), 0.85) if not np.isnan(tri) else 0.95
        los_pred = enc.family["los_median_h"] * ({1: 1.6, 2: 1.3, 3: 1.0, 4: 0.7, 5: 0.5}.get(int(tri), 0.9)
                                                 if not np.isnan(tri) else 0.85)
        rows = []
        for target, val, proba, lo, hi in [
            ("hospitalization_required", int(p_h >= 0.5), round(p_h, 3), "", ""),
            ("clinically_required_unit", a.predicted_unit, "", "", ""),
            ("length_of_stay_hours", round(los_pred, 1), "", round(los_pred * 0.45, 1), round(los_pred * 2.2, 1)),
        ]:
            pid = self.next_id("pred", "PRD", 8)
            rows.append(pid)
            self.w["prediction_snapshots"].add({
                "prediction_id": pid, "admission_id": a.id, "patient_id": a.pid, "predicted_at": self.ts(t),
                "model_name": f"heuristica_{target}", "model_version": self.ai["heuristic_model_version"], "target": target,
                "predicted_value": val, "predicted_proba": proba, "lower_bound": lo, "upper_bound": hi,
                "source": "simulacion_historica", "context": json.dumps({"triage": None if np.isnan(tri) else int(tri)})})
            fb_t = a.depart + float(self.rng_ai.uniform(1, 48))
            if self.rng_ai.uniform() < float(self.ai["feedback_sample_rate"]) and not beyond and fb_t <= self.cutoff:
                if target == "hospitalization_required":
                    actual = int(not a.obs_only)
                    ok = actual == val
                elif target == "clinically_required_unit":
                    actual = enc.required_unit
                    ok = actual == val
                else:
                    actual = round(rel_dep, 1)
                    ok = abs(actual - val) / max(actual, 1) < 0.3
                ftype = "correcta" if ok else ("parcialmente_correcta" if target == "length_of_stay_hours" and
                                               abs(actual - val) / max(actual, 1) < 0.6 else "incorrecta")
                role = ["Enfermería jefe", "Médico hospitalista", "Gestor de camas", "Coordinación de urgencias"][
                    int(self.rng_ai.integers(4))]
                self.w["feedback"].add({
                    "feedback_id": self.next_id("fb", "FBK"), "prediction_id": pid, "admission_id": a.id,
                    "created_at": self.ts(fb_t), "user_role": role, "feedback_type": ftype, "target": target,
                    "predicted_value": val, "actual_value": actual, "rating": int(np.clip(round(4.5 if ok else 2 + self.rng_ai.normal(0, 0.8)), 1, 5)),
                    "comment": "Coincide con la evolución observada." if ok else "La estimación no coincidió con el desenlace real.",
                    "validated": bool(self.rng_ai.uniform() < 0.85), "source": "simulacion_historica"})

    # ================================================================== post-processing
    def _post_process(self) -> dict:
        import pandas as pd
        out = {}
        C = self.cutoff
        cut_dt = self.dt(C)
        g = pd.read_csv(self.out / rel_path("admission_outcomes"),
                        usecols=["admission_id", "patient_id", "arrival_time", "hospitalization_required",
                                 "clinically_required_unit", "discharge_time_true", "died", "disposition_true", "beyond_cutoff"],
                        parse_dates=["arrival_time", "discharge_time_true"])
        adm = pd.read_csv(self.out / rel_path("admissions"),
                          usecols=["admission_id", "admission_number", "clinical_family", "primary_icd10", "was_hospitalized",
                                   "bed_request_time", "discharge_time", "los_hours"],
                          parse_dates=["bed_request_time", "discharge_time"])
        cons = pd.read_csv(self.out / rel_path("admissions_consolidated"), usecols=["admission_id", "observation_time"],
                           parse_dates=["observation_time"])
        g = g.merge(adm, on="admission_id", how="left").sort_values(["patient_id", "arrival_time"])
        # ---- readmission within 30d (truth and observed-knowable)
        g["next_arrival"] = g.groupby("patient_id")["arrival_time"].shift(-1)
        gap = (g["next_arrival"] - g["discharge_time_true"]).dt.total_seconds() / 86400
        g["readmit_true"] = (gap <= 30).fillna(False)
        alive = ~g["died"].astype(bool)
        # full 30-day follow-up required for every label (positive or negative); otherwise late discharges would only
        # be labelled when readmitted, a label-availability bias that inverts the model near the cut-off
        known = alive & (g["discharge_time_true"] + pd.Timedelta(days=30) <= cut_dt)
        g["readmission_within_30d"] = np.where(known, g["readmit_true"].astype(int), np.nan)
        g["readm_avail"] = np.where(g["readmit_true"], g["next_arrival"], g["discharge_time_true"] + pd.Timedelta(days=30))
        # ---- admission labels
        lab = g.merge(cons, on="admission_id", how="inner")
        hosp_known_at = lab["bed_request_time"].fillna(lab["discharge_time_true"])
        hosp_label = np.where(hosp_known_at <= cut_dt, lab["was_hospitalized"].astype(int), np.nan)
        los_obs = lab["was_hospitalized"].astype(bool) & (lab["discharge_time_true"] <= cut_dt)
        dur = ((lab["discharge_time_true"].where(lab["discharge_time_true"] <= cut_dt, cut_dt) - lab["arrival_time"])
               .dt.total_seconds() / 3600)
        order = lab["arrival_time"].rank(method="first") / len(lab)
        labels = pd.DataFrame({
            "admission_id": lab["admission_id"], "observation_time": lab["observation_time"].dt.strftime("%Y-%m-%d %H:%M:%S"),
            "hospitalization_required": hosp_label,
            "length_of_stay_hours": np.where(los_obs, lab["los_hours"], np.nan),
            "los_event_observed": np.where(lab["was_hospitalized"].astype(bool), los_obs.astype(int), np.nan),
            "los_duration_hours": np.where(lab["was_hospitalized"].astype(bool), dur.round(2), np.nan),
            "clinically_required_unit": np.where(hosp_known_at <= cut_dt, lab["clinically_required_unit"], ""),
            "readmission_within_30d": lab["readmission_within_30d"],
            "label_available_at": pd.to_datetime(lab["readm_avail"]).where(lab["readmission_within_30d"].notna(),
                                                                           lab["discharge_time_true"]).dt.strftime("%Y-%m-%d %H:%M:%S"),
            "split_hint": np.where(order <= 0.7, "train", np.where(order <= 0.85, "valid", "test")),
        })
        labels.to_csv(self.out / rel_path("labels_admission"), index=False, encoding="utf-8")
        out["labels_admission"] = len(labels)
        # ---- patient timeline (observed only)
        tl = g[g["arrival_time"] <= cut_dt].copy()
        tl["prev_dis"] = tl.groupby("patient_id")["discharge_time"].shift(1)
        tl["days_since_previous_discharge"] = ((tl["arrival_time"] - tl["prev_dis"]).dt.total_seconds() / 86400).round(2)
        tl["is_readmission_30d"] = (tl["days_since_previous_discharge"] <= 30).astype(int)
        tl = tl.rename(columns={})
        tl_out = pd.DataFrame({
            "patient_id": tl["patient_id"], "admission_id": tl["admission_id"], "admission_number": tl["admission_number"],
            "arrival_time": tl["arrival_time"].dt.strftime("%Y-%m-%d %H:%M:%S"),
            "discharge_time": tl["discharge_time"].dt.strftime("%Y-%m-%d %H:%M:%S"),
            "clinical_family": tl["clinical_family"], "primary_icd10": tl["primary_icd10"],
            "was_hospitalized": tl["was_hospitalized"], "los_hours": tl["los_hours"],
            "days_since_previous_discharge": tl["days_since_previous_discharge"], "is_readmission_30d": tl["is_readmission_30d"]})
        tl_out.to_csv(self.out / rel_path("patient_timeline"), index=False, encoding="utf-8")
        out["patient_timeline"] = len(tl_out)
        # ---- daily census + temporal context (realised)
        occ = pd.read_csv(self.out / rel_path("bed_occupancy"), parse_dates=["snapshot_time"])
        mid = occ[occ["snapshot_time"].dt.hour == 0].copy()
        mid["date"] = mid["snapshot_time"].dt.date.astype(str)
        piv = mid.pivot_table(index="date", columns="unit", values="beds_occupied", aggfunc="first").fillna(0)
        from ..catalogs.units import UNIT_CODES
        piv.columns = [f"census_{UNIT_CODES[c]}" for c in piv.columns]
        inpatient_cols = [c for c in piv.columns if c != "census_OBS"]
        cap_inp = sum(v for u, v in self.beds.capacity.items() if u != "Observación")
        dc = pd.DataFrame({"date": [d.isoformat() for d in sorted(self.daily)]})
        dc["arrivals"] = [self.daily[d]["arrivals"] for d in sorted(self.daily)]
        dc["hospitalizations"] = [self.daily[d]["hosp"] for d in sorted(self.daily)]
        all_days = pd.DataFrame({"date": [d.isoformat() for d in self.temporal.days]})
        dc = all_days.merge(dc, on="date", how="left").fillna({"arrivals": 0, "hospitalizations": 0})
        dc = dc.merge(piv.reset_index(), on="date", how="left")
        dc["census_total_00h"] = dc[inpatient_cols].sum(axis=1)
        dc["occupancy_rate_00h"] = (dc["census_total_00h"] / cap_inp).round(4)
        inp = occ[occ["unit"] != "Observación"].copy()
        inp["date"] = inp["snapshot_time"].dt.date.astype(str)
        sums = inp.groupby("date")[["beds_occupied", "beds_total"]].sum()
        daily_occ = sums["beds_occupied"] / sums["beds_total"].clip(lower=1)
        dc.to_csv(self.out / rel_path("daily_census"), index=False, encoding="utf-8")
        out["daily_census"] = len(dc)
        ctx = pd.DataFrame(self.context_rows)
        ctx["realized_arrivals"] = ctx["date"].map(dict(zip(dc["date"], dc["arrivals"]))).fillna(0).astype(int)
        ctx["congestion_index"] = ctx["date"].map(daily_occ.round(4).to_dict())
        ctx.to_csv(self.out / rel_path("temporal_context"), index=False, encoding="utf-8")
        out["temporal_context"] = len(ctx)
        # ---- model_versions baseline row
        mv = pd.DataFrame([{"model_version": self.ai["heuristic_model_version"], "model_name": "triage_heuristic",
                            "algorithm": "reglas (triage + familia clínica)", "created_at": self.ts(self.t0),
                            "stage": "baseline", "train_rows": 0, "metric_name": "", "metric_value": "",
                            "artifact_path": "", "notes": "Heurística histórica simulada usada como línea base."}])
        mv.to_csv(self.out / rel_path("model_versions"), index=False, encoding="utf-8")
        out["model_versions"] = 1
        return out

    # ================================================================== metadata + parquet
    def _write_metadata(self, rows: dict, elapsed: float, n_events: int) -> dict:
        import pandas as pd
        import yaml
        from .writers import csv_to_parquet
        cfg = self.cfg
        meta = {
            "dataset_name": cfg["project"]["name"], "generator_version": cfg["project"]["generator_version"],
            "seed": cfg["project"]["seed"], "config_hash": config_hash(cfg), "config_path": cfg.get("_meta", {}).get("config_path", ""),
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "period_start": cfg["period"]["start_date"],
            "period_end_cutoff": self.ts(self.cutoff), "n_patients": rows.get("patients", 0),
            "n_admissions": rows.get("admissions", 0), "target_patients": cfg["scale"]["n_patients"],
            "target_admissions": cfg["scale"]["n_admissions"], "hospital": cfg["hospital"]["name"],
            "geography": "Bolívar, Colombia (simulada, solo referencia)", "complexity": cfg["hospital"]["complexity"],
            "disclaimer": cfg["project"]["disclaimer"], "elapsed_seconds": round(elapsed, 1), "simulation_events": n_events,
            "stats": json.dumps(self.stats), "bed_capacity": json.dumps(self.beds.capacity, ensure_ascii=False),
            "observation_hours_after_arrival": self.cc["observation_hours_after_arrival"],
        }
        pd.DataFrame({"key": list(meta), "value": [str(v) for v in meta.values()]}).to_csv(
            self.out / rel_path("dataset_metadata"), index=False, encoding="utf-8")
        rows["dataset_metadata"] = len(meta)
        clean = {k: v for k, v in cfg.items() if not k.startswith("_")}
        with open(self.paths["metadata"] / "config_snapshot.yaml", "w", encoding="utf-8") as fh:
            yaml.safe_dump(clean, fh, allow_unicode=True, sort_keys=False)
        manifest = []
        for t in TABLES:
            p = self.out / rel_path(t)
            manifest.append({"table": t, "layer": TABLES[t]["layer"], "group": TABLES[t]["group"], "path": rel_path(t),
                             "rows": rows.get(t, ""), "exists": p.exists(), "description": TABLES[t]["description"]})
        if cfg["scale"].get("write_parquet", True):
            for t in TABLES:
                p = self.out / rel_path(t)
                if p.exists():
                    csv_to_parquet(p, int(cfg["scale"].get("parquet_chunk_rows", 500000)))
        pd.DataFrame(manifest).to_csv(self.paths["metadata"] / "tables_manifest.csv", index=False, encoding="utf-8")
        meta["rows"] = rows
        with open(self.paths["metadata"] / "generation_summary.json", "w", encoding="utf-8") as fh:
            json.dump(meta, fh, ensure_ascii=False, indent=2, default=str)
        return meta


def generate(cfg: dict, output_dir=None, verbose: bool = True) -> dict:
    return SyntheticDataEngine(cfg, output_dir, verbose).run()
