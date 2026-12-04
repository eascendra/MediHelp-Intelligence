"""ClinicalStateEngine: latent clinical state, physiology and clinical trajectory of each encounter.

Design principles
-----------------
* Conditioned distributions: categorical (diagnosis, unit), beta (latent severity), truncated normal
  (normal labs / vitals noise), lognormal (LOS, skewed labs), Weibull survival times (deterioration,
  readmission gap), Poisson/NegBin (counts, in TemporalEngine) and LOS mixtures (routine + long stay).
* Individual heterogeneity: persistent patient frailty and vital offsets, per-encounter lab random effects.
* Soft probabilistic rules: unit need, hospitalisation, ICU transfer and death come from logistic /
  softmax models of severity, age, comorbidity and family - never deterministic disease -> unit maps.
* Physiological plausibility: every value clipped to absolute physiological bounds; DBP < SBP; GCS
  integer 3-15; SpO2 <= 100; age-specific pediatric references.
* Temporal consistency: one latent severity curve s(t) drives all vitals and labs over the stay.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..catalogs.clinical import (BASE_LAB_PANEL, COMORBIDITIES, FAMILIES, GENERIC_PROCEDURES, LABS, VITALS,
                                 VITAL_AGE_REFERENCE, family_by_key)
from .distributions import mixture_lognormal, sigmoid, softmax_choice, weibull_truncated

VITAL_NOISE = {"fc": 5.0, "pas": 8.0, "pad": 6.0, "fr": 1.8, "temp": 0.25, "spo2": 1.0, "glasgow": 0.45, "dolor": 1.0}
COMORB_INDEX = {c["code"]: i for i, c in enumerate(COMORBIDITIES)}


def vital_reference(age: float) -> tuple[float, float, float]:
    for max_age, fc, fr, pas in VITAL_AGE_REFERENCE:
        if age < max_age:
            return fc, fr, pas
    return VITAL_AGE_REFERENCE[-1][1:]


def early_warning_score(fc, fr, pas, temp, spo2, glasgow, age=40.0):
    """NEWS2-like score (adult thresholds; pediatric HR/RR/SBP re-centred on age references).

    NaN components are skipped. Returns (score, n_components)."""
    ref_fc, ref_fr, ref_pas = vital_reference(age)
    score, n = 0, 0
    if fr is not None and not np.isnan(fr):
        r = fr - (ref_fr - 16)
        score += 3 if r <= 8 else 1 if r <= 11 else 0 if r <= 20 else 2 if r <= 24 else 3
        n += 1
    if spo2 is not None and not np.isnan(spo2):
        score += 3 if spo2 <= 91 else 2 if spo2 <= 93 else 1 if spo2 <= 95 else 0
        n += 1
    if pas is not None and not np.isnan(pas):
        p = pas + (120 - ref_pas)
        score += 3 if p <= 90 else 2 if p <= 100 else 1 if p <= 110 else 0 if p <= 219 else 3
        n += 1
    if fc is not None and not np.isnan(fc):
        h = fc - (ref_fc - 78)
        score += 3 if h <= 40 else 1 if h <= 50 else 0 if h <= 90 else 1 if h <= 110 else 2 if h <= 130 else 3
        n += 1
    if glasgow is not None and not np.isnan(glasgow):
        score += 3 if glasgow < 15 else 0
        n += 1
    if temp is not None and not np.isnan(temp):
        score += 3 if temp <= 35.0 else 1 if temp <= 36.0 else 0 if temp <= 38.0 else 1 if temp <= 39.0 else 2
        n += 1
    return score, n


@dataclass
class Encounter:
    family: dict
    dx: dict
    age: float
    female: bool
    comorb: np.ndarray
    n_comorb: int
    frailty: float
    admission_type: str
    s0: float
    triage_level: float
    arrival_mode: str
    symptom: str
    hosp_required: bool
    social_admission: bool
    required_unit: str
    unit_probs: dict
    decision_h: float
    los_total_h: float
    long_stay: bool
    expected_los_h: float
    det_time: float | None = None
    det_jump: float = 0.0
    icu_transfer_planned: bool = False
    complication: tuple | None = None
    comp_time: float | None = None
    death_time: float | None = None
    disposition: str = "Casa"
    plan: list = field(default_factory=list)
    procedures: list = field(default_factory=list)
    treatments: list = field(default_factory=list)
    care_needs: list = field(default_factory=list)
    vital_base: dict = field(default_factory=dict)
    vital_fx: dict = field(default_factory=dict)
    vital_const: dict = field(default_factory=dict)
    lab_fx: dict = field(default_factory=dict)
    lab_const: dict = field(default_factory=dict)
    lab_re: dict = field(default_factory=dict)
    tau: float = 48.0
    floor: float = 0.05
    tau2: float = 48.0
    ped_scale: float = 1.0
    isolation: bool = False
    lab_panel: list = field(default_factory=list)


class ClinicalStateEngine:
    def __init__(self, cfg: dict, rng: np.random.Generator):
        self.cfg = cfg
        self.c = cfg["clinical"]
        self.rng = rng

    # ------------------------------------------------------------------ diagnosis
    def choose_diagnosis(self, family: dict, age: float, programmed: bool) -> dict:
        dxs = family["diagnoses"]
        w = []
        for d in dxs:
            ok = not (d["ped_only"] and age >= 18) and not (d["adult_only"] and age < 18)
            if family["key"] == "pediatrico" and age >= 1 and d["icd10"] in ("P59.9", "P07.3"):
                ok = False
            if programmed and not d["programmed"]:
                ok = ok and not any(x["programmed"] for x in dxs)
            w.append(d["weight"] if ok else 0.0)
        w = np.asarray(w)
        if w.sum() == 0:
            w = np.array([d["weight"] for d in dxs])
        return dxs[self.rng.choice(len(dxs), p=w / w.sum())]

    # ------------------------------------------------------------------ main builder
    def build(self, family_key: str, age: float, female: bool, comorb: np.ndarray, frailty: float,
              admission_type: str, vital_offsets=(0.0, 0.0), is_return: bool = False) -> Encounter:
        rng = self.rng
        fam = family_by_key(family_key)
        programmed = admission_type == "Programada"
        dx = self.choose_diagnosis(fam, age, programmed)
        n_com = int(comorb.sum())
        a, b = fam["severity_beta"]
        s0 = rng.beta(a, b) + dx["sev_shift"] + 0.06 * np.log(frailty) + 0.0025 * (age - 50) + 0.02 * n_com
        s0 += float(self.c.get("severity_shift", 0.0))
        if programmed:
            s0 -= 0.12
        if admission_type == "Remisión":
            s0 += 0.10
        s0 = float(np.clip(s0, 0.01, 0.99))

        triage = float(np.nan)
        if not programmed:
            z = s0 + rng.normal(0, 0.07)
            triage = 1.0 if z > 0.72 else 2.0 if z > 0.52 else 3.0 if z > 0.32 else 4.0 if z > 0.16 else 5.0
        if programmed:
            mode = "Programada (ingreso electivo)"
        elif admission_type == "Remisión":
            mode = "Ambulancia (remisión)"
        else:
            mode = "Ambulancia" if rng.uniform() < sigmoid(-2.2 + 4.0 * s0) else "Propios medios"
        symptom = fam["symptoms"][rng.integers(len(fam["symptoms"]))]

        # -------- hospitalization requirement (soft logistic rule)
        lg = (fam["hosp_logit"] + 5.0 * (s0 - 0.33) + 0.012 * (age - 45) + 0.22 * n_com + 0.35 * np.log(frailty)
              + 0.5 * np.log(dx["los_mult"]) + (3.0 if programmed else 0.0) + (0.8 if admission_type == "Remisión" else 0.0))
        if 1 <= age < 15 and s0 < 0.3:
            lg -= 0.8
        hosp_required = bool(rng.uniform() < sigmoid(lg))
        social = False
        if not hosp_required and rng.uniform() < float(self.c.get("social_admission_prob", 0.03)) * (2 if age >= 75 else 1):
            social = True
        hospitalized = hosp_required or social

        isolation = bool(dx["isolation"])
        req_unit, unit_probs = self.required_unit(fam, dx, age, s0, hosp_required, n_com, isolation)
        if social:
            req_unit_effective = "Hospitalización general" if age >= 18 else "Pediatría"
        else:
            req_unit_effective = req_unit

        # -------- LOS (clinical time from arrival to clinical discharge readiness)
        if hospitalized:
            med = (float(self.c.get("los_scale", 1.0)) * fam["los_median_h"] * dx["los_mult"] * np.exp(1.0 * (s0 - 0.35))
                   * (1 + 0.04 * n_com)
                   * frailty ** 0.5 * (1.12 if age >= 70 else 1.0) * (0.85 if programmed else 1.0))
            if social:
                med *= 0.6
            los, long_stay = mixture_lognormal(rng, med, fam["los_sigma"], float(self.c["long_stay_mixture_prob"]),
                                               float(self.c["long_stay_factor"]))
            los = float(np.clip(los, 18.0, 24 * 90))
            expected = float(med)
        else:
            los = float(np.clip(rng.lognormal(np.log(9.0 * (0.7 + s0)), 0.45), 2.0, 23.0))
            long_stay, expected = False, 9.0 * (0.7 + s0)

        if programmed:
            decision_h = float(rng.uniform(0.5, 1.5))
        elif admission_type == "Remisión":
            decision_h = float(rng.uniform(0.6, 1.8))
        else:
            decision_h = float(np.clip(rng.lognormal(np.log(2.2), 0.5), 0.5, 10.0))

        enc = Encounter(family=fam, dx=dx, age=age, female=female, comorb=comorb, n_comorb=n_com, frailty=frailty,
                        admission_type=admission_type, s0=s0, triage_level=triage, arrival_mode=mode, symptom=symptom,
                        hosp_required=hosp_required, social_admission=social, required_unit=req_unit,
                        unit_probs=unit_probs, decision_h=decision_h, los_total_h=los, long_stay=long_stay,
                        expected_los_h=expected, isolation=isolation)
        enc.ped_scale = 1.3 if age < 12 else 1.0
        enc.tau = max(6.0, los / 2.2)
        enc.floor = 0.04 + 0.03 * min(n_com, 4)
        enc.tau2 = max(6.0, los / 2.0)

        if hospitalized:
            self._trajectory(enc, req_unit_effective)
        else:
            enc.plan = [{"unit": "Observación", "start": 0.25, "end": max(1.5, los), "reason": "observacion_urgencias"}]

        self._physiology(enc, vital_offsets)
        self._procedures_and_care(enc)
        return enc

    # ------------------------------------------------------------------ unit need
    def required_unit(self, fam, dx, age, s, hosp_required, n_com, isolation):
        if not hosp_required:
            return "Observación", {"Observación": 1.0}
        if fam["key"] == "obstetrico":
            labels = ["Obstetricia", "Cuidados intermedios", "UCI adultos"]
            logits = [2.6, -2.8 + 3.8 * s + 0.8 * dx["icu_shift"], -4.5 + 6.0 * s + 2.0 * dx["icu_shift"]]
        elif age < 18:
            labels = ["Pediatría", "UCI adultos"]
            logits = [3.0, -6.0 + 6.0 * s + (1.0 if age >= 14 else -3.0) + dx["icu_shift"]]
        else:
            labels = ["Hospitalización general", "Cuidados intermedios", "UCI adultos", "Aislamiento"]
            logits = [1.0,
                      -2.8 + 4.2 * s + fam["imc_bias"] + 0.8 * dx["icu_shift"],
                      -5.2 + 6.8 * s + fam["icu_bias"] + 2.0 * dx["icu_shift"] + 0.15 * n_com,
                      (2.8 - (1.5 if s > 0.8 else 0.0)) if isolation else -6.0]
        unit, p = softmax_choice(self.rng, labels, logits)
        return unit, {lab: round(float(pi), 4) for lab, pi in zip(labels, p)}

    # ------------------------------------------------------------------ trajectory
    def _trajectory(self, enc: Encounter, unit0: str) -> None:
        rng, fam, c = self.rng, enc.family, self.c
        L = enc.los_total_h
        start = enc.decision_h
        s0, age, n_com = enc.s0, enc.age, enc.n_comorb
        adult_icu_ok = age >= 18 or (fam["key"] == "obstetrico" and age >= 15)

        # complications (at most one, soft probability increasing with severity)
        comp = None
        mult = float(c.get("complication_prob_multiplier", 1.0))
        for name, icd, p, los_m in fam["complications"]:
            if rng.uniform() < min(0.6, p * mult * np.exp(1.3 * (s0 - 0.4)) * enc.frailty ** 0.5):
                comp = (name, icd, los_m)
                break

        # deterioration (Weibull time-to-event within the stay)
        p_det = sigmoid(-4.2 + 4.2 * s0 + fam["det_logit"] + 0.2 * n_com + 0.4 * np.log(enc.frailty) + 0.01 * (age - 60))
        p_det = min(0.9, p_det * float(c.get("deterioration_multiplier", 1.0)) * (1.6 if comp else 1.0))
        det = rng.uniform() < p_det
        if comp is not None:
            L *= comp[2]
        if det:
            T = max(start + 2.0, weibull_truncated(rng, 1.2, 0.4 * L, 0.85 * L))
            enc.det_time = float(T)
            enc.det_jump = float(0.2 + 0.2 * rng.uniform())
            if comp is None and rng.uniform() < 0.6 and fam["complications"]:
                name, icd, p, los_m = fam["complications"][rng.integers(len(fam["complications"]))]
                comp = (name, icd, los_m)
                L *= los_m
        if comp is not None:
            enc.complication = comp
            enc.comp_time = float(max(start + 1.0, enc.det_time - rng.uniform(0, 6)) if det else
                                  rng.uniform(0.2, 0.7) * L)

        # base plan
        plan = []
        if unit0 == "UCI adultos":
            icu = float(np.clip(rng.lognormal(np.log(55 * (0.6 + s0)), 0.5), 12, max(14, 0.7 * L)))
            plan.append(["UCI adultos", start, start + icu, "ingreso"])
            nxt = "Cuidados intermedios" if rng.uniform() < 0.35 else ("Hospitalización general" if age >= 18 else "Pediatría")
            if fam["key"] == "obstetrico":
                nxt = "Obstetricia"
            if nxt == "Cuidados intermedios":
                mid = start + icu + min(36.0, 0.3 * (L - icu))
                plan.append(["Cuidados intermedios", start + icu, mid, "descenso_de_nivel"])
                plan.append(["Hospitalización general", mid, max(L, mid + 12), "descenso_de_nivel"])
            else:
                plan.append([nxt, start + icu, max(L, start + icu + 18), "descenso_de_nivel"])
        elif unit0 == "Cuidados intermedios":
            mid = start + 0.45 * (L - start)
            if rng.uniform() < 0.65:
                plan.append(["Cuidados intermedios", start, mid, "ingreso"])
                plan.append(["Hospitalización general", mid, L, "descenso_de_nivel"])
            else:
                plan.append(["Cuidados intermedios", start, L, "ingreso"])
        elif unit0 == "Aislamiento" and rng.uniform() < 0.25 and L - start > 72:
            mid = start + 0.6 * (L - start)
            plan.append(["Aislamiento", start, mid, "ingreso"])
            plan.append(["Hospitalización general", mid, L, "desaislamiento"])
        else:
            plan.append([unit0, start, max(L, start + 6), "ingreso"])

        disposition = "Casa"
        # deterioration modifies the plan
        if det:
            T = enc.det_time
            s_after = min(1.0, self.severity_at(enc, np.array([T]), _pre_det=True)[0] + enc.det_jump)
            idx = next((i for i, p in enumerate(plan) if p[1] <= T < p[2]), len(plan) - 1)
            cur_unit = plan[idx][0]
            if cur_unit == "UCI adultos":
                ext = (plan[idx][2] - plan[idx][1]) * 0.4
                for p in plan[idx:]:
                    if p is plan[idx]:
                        p[2] += ext
                    else:
                        p[1] += ext
                        p[2] += ext
            elif age < 18 and fam["key"] != "obstetrico":
                if rng.uniform() < 0.3:  # transfer out to an external pediatric ICU
                    plan = plan[: idx + 1]
                    plan[idx][2] = T + float(rng.uniform(3, 10))
                    disposition = "Remisión a otra institución"
                else:
                    plan[idx][2] = max(plan[idx][2], plan[idx][2] * 1.2)
            else:
                p_icu = sigmoid(-0.6 + 4.0 * (s_after - 0.6) + 0.8 * enc.dx["icu_shift"])
                rest_unit = plan[-1][0]
                new_L = max(plan[-1][2] * 1.25, T + 48)
                if adult_icu_ok and rng.uniform() < p_icu:
                    enc.icu_transfer_planned = True
                    icu2 = float(np.clip(rng.lognormal(np.log(60 * (0.6 + s_after)), 0.5), 12, 24 * 30))
                    new_L = max(new_L, T + icu2 + 30)
                    plan = plan[: idx + 1]
                    plan[idx][2] = T
                    plan.append(["UCI adultos", T, T + icu2, "traslado_deterioro"])
                    back = "Obstetricia" if fam["key"] == "obstetrico" else (
                        "Hospitalización general" if rest_unit in ("UCI adultos", "Cuidados intermedios") else rest_unit)
                    plan.append([back, T + icu2, new_L, "descenso_de_nivel"])
                elif cur_unit in ("Hospitalización general", "Aislamiento") and rng.uniform() < 0.45:
                    plan = plan[: idx + 1]
                    plan[idx][2] = T
                    mid = T + 0.4 * (new_L - T)
                    plan.append(["Cuidados intermedios", T, mid, "traslado_deterioro"])
                    plan.append([cur_unit, mid, new_L, "descenso_de_nivel"])
                else:
                    plan[-1][2] = new_L
            enc.det_jump = s_after - self.severity_at(enc, np.array([T]), _pre_det=True)[0]

        # death (soft logistic of peak severity, age, comorbidity, deterioration)
        L_final = plan[-1][2]
        s_peak = s0 + (enc.det_jump if det else 0.0)
        mort = sum(COMORBIDITIES[i]["mort"] for i in np.flatnonzero(enc.comorb))
        p_death = sigmoid(-8.0 + 5.0 * s_peak + fam["mort_logit"] + 0.035 * (age - 60) + mort + (0.9 if det else 0.0))
        p_death = min(0.8, p_death * float(c.get("mortality_multiplier", 1.0)))
        if disposition == "Casa" and rng.uniform() < p_death:
            if det:
                dt = enc.det_time + float(rng.uniform(6, 120))
            else:
                dt = float(rng.uniform(0.3, 1.0)) * L_final
            dt = float(np.clip(dt, start + 2, L_final))
            enc.death_time = dt
            plan = [p for p in plan if p[1] < dt]
            plan[-1][2] = dt
            disposition = "Fallecido"
        elif disposition == "Casa":
            u = rng.uniform()
            if age >= 18 and u < 0.02 and plan[-1][0] != "UCI adultos":
                plan[-1][2] = max(plan[-1][1] + 4, plan[-1][1] + 0.6 * (plan[-1][2] - plan[-1][1]))
                disposition = "Alta voluntaria"
            elif u < 0.02 + 0.10 * (age >= 70 or fam["key"] == "oncologico"):
                disposition = "Casa con atención domiciliaria"
        enc.disposition = disposition
        for i in range(1, len(plan)):
            plan[i][1] = plan[i - 1][2]
            plan[i][2] = max(plan[i][2], plan[i][1] + 2.0)
        enc.plan = [{"unit": p[0], "start": float(p[1]), "end": float(max(p[2], p[1] + 2.0)), "reason": p[3]} for p in plan]
        enc.los_total_h = enc.plan[-1]["end"]
        if enc.death_time is not None:
            enc.death_time = enc.los_total_h
        if enc.det_time is not None and enc.det_time >= enc.los_total_h:
            enc.det_time = None
        enc.tau = max(6.0, enc.los_total_h / 2.2)

    # ------------------------------------------------------------------ latent severity curve
    def severity_at(self, enc: Encounter, t: np.ndarray, _pre_det: bool = False) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        s = enc.floor + (enc.s0 - enc.floor) * np.exp(-np.maximum(t, 0) / enc.tau)
        if not _pre_det and enc.det_time is not None:
            T = enc.det_time
            sT = enc.floor + (enc.s0 - enc.floor) * np.exp(-T / enc.tau)
            peak = min(1.0, sT + enc.det_jump)
            after = t >= T
            ramp = (t > T - 6) & (t < T)
            s = np.where(ramp, s + (peak - s) * (t - (T - 6)) / 6 * 0.5, s)
            s = np.where(after, enc.floor + (peak - enc.floor) * np.exp(-(t - T) / enc.tau2), s)
        if not _pre_det and enc.death_time is not None:
            D = enc.death_time
            w = np.clip((t - (D - 24)) / 24, 0, 1)
            s = s + (1.0 - s) * w
        return np.clip(s, 0.0, 1.0)

    # ------------------------------------------------------------------ physiology
    def _physiology(self, enc: Encounter, vital_offsets) -> None:
        fam, dx, age = enc.family, enc.dx, enc.age
        ref_fc, ref_fr, ref_pas = vital_reference(age)
        pas = ref_pas + (0.45 * (age - 40) if age > 40 else 0) - (8 if enc.female and age >= 18 else 0)
        if fam["key"] == "obstetrico":
            pas -= 6
        base = {"fc": ref_fc + vital_offsets[0], "pas": pas + vital_offsets[1], "fr": ref_fr, "temp": 36.8,
                "spo2": 97.6 - (0.04 * (age - 60) if age > 60 else 0), "glasgow": 15.0, "dolor": 1.0}
        base["pad"] = base["pas"] * 0.62
        enc.vital_base = base
        fx = {}
        for src in (fam["vital_fx"], dx["vital_fx"]):
            for k, v in src.items():
                fx[k] = fx.get(k, 0.0) + v
        if "pas" in fx:
            fx["pad"] = fx.get("pad", 0.0) + 0.55 * fx["pas"]
        const = {}
        for i in np.flatnonzero(enc.comorb):
            for k, v in COMORBIDITIES[i]["vital_fx"].items():
                const[k] = const.get(k, 0.0) + v
        enc.vital_fx, enc.vital_const = fx, const
        lfx = {}
        for src in (fam["lab_fx"], dx["lab_fx"]):
            for k, v in src.items():
                lfx[k] = lfx.get(k, 0.0) + v
        lconst = {}
        for i in np.flatnonzero(enc.comorb):
            for k, v in COMORBIDITIES[i]["lab_fx"].items():
                lconst[k] = lconst.get(k, 0.0) + v
        enc.lab_fx, enc.lab_const = lfx, lconst
        enc.lab_re = {k: float(self.rng.normal(0, 0.8)) for k in LABS}
        panel = list(BASE_LAB_PANEL) + [l for l in fam["lab_panel"] if l not in BASE_LAB_PANEL]
        enc.lab_panel = panel

    def true_vitals(self, enc: Encounter, t: np.ndarray) -> dict[str, np.ndarray]:
        rng = self.rng
        t = np.asarray(t, dtype=float)
        s = self.severity_at(enc, t)
        factor = 0.15 + 1.0 * s
        out = {}
        for k in ("fc", "pas", "pad", "fr", "temp", "spo2", "glasgow", "dolor"):
            scale = enc.ped_scale if k in ("fc", "fr") else (0.6 if (k in ("pas", "pad") and enc.age < 12) else 1.0)
            v = enc.vital_base[k] + enc.vital_const.get(k, 0.0) + enc.vital_fx.get(k, 0.0) * factor * scale
            if k == "fc":
                v = v - 3 * np.cos(2 * np.pi * (t % 24) / 24 - 0.5)  # circadian dip
            if k == "temp":
                v = v + 0.25 * np.sin(2 * np.pi * ((t % 24) - 10) / 24)
            v = v + rng.normal(0, VITAL_NOISE[k], size=t.shape)
            lo, hi = VITALS[k]["abs"]
            v = np.clip(v, lo, hi)
            out[k] = v
        out["glasgow"] = np.clip(np.round(np.minimum(out["glasgow"], 15)), 3, 15)
        out["dolor"] = np.clip(np.round(out["dolor"]), 0, 10)
        out["spo2"] = np.round(np.minimum(out["spo2"], 100))
        out["pad"] = np.minimum(out["pad"], out["pas"] - 12)
        out["pad"] = np.clip(out["pad"], VITALS["pad"]["abs"][0], VITALS["pad"]["abs"][1])
        for k in ("fc", "pas", "pad", "fr"):
            out[k] = np.round(out[k])
        out["temp"] = np.round(out["temp"], 1)
        return out

    def true_lab(self, enc: Encounter, lab: str, t: np.ndarray) -> np.ndarray:
        spec = LABS[lab]
        t = np.asarray(t, dtype=float)
        s = self.severity_at(enc, t)
        factor = 0.45 + 0.55 * s
        center = spec["center"]
        if enc.age < 18 and "ped" in spec:
            center = spec["ped"]
        elif enc.female and "female" in spec:
            center = spec["female"]
        eff = enc.lab_fx.get(lab, 0.0) * factor + enc.lab_const.get(lab, 0.0)
        z = enc.lab_re[lab] + self.rng.normal(0, 0.6, size=t.shape)
        if spec["dist"] == "lognormal":
            v = np.exp(np.log(center) + spec["spread"] * z + eff)
        else:
            v = center + spec["spread"] * z + eff
        lo, hi = spec["abs"]
        return np.round(np.clip(v, lo, hi), spec["decimals"])

    # ------------------------------------------------------------------ procedures / care
    def _procedures_and_care(self, enc: Encounter) -> None:
        rng, fam = self.rng, enc.family
        end = enc.plan[-1]["end"]
        has_icu = any(p["unit"] == "UCI adultos" for p in enc.plan)
        procs = []
        for code, name, p, slope in list(GENERIC_PROCEDURES) + list(fam["procedures"]):
            if "Ventilación mecánica invasiva" in name and not has_icu:
                continue
            if "Cesárea" in name and enc.dx["icd10"] == "O80":
                continue
            if "parto vaginal" in name and enc.dx["icd10"] == "O82":
                continue
            prob = min(0.98, p * np.exp(slope * (enc.s0 - 0.4) * 2))
            if not (enc.hosp_required or enc.social_admission):
                prob *= 0.35
            if rng.uniform() < prob:
                if code in ("PRC-GEN-10", "PRC-GEN-11"):
                    t = rng.uniform(0.05, 0.6)
                elif "Tomografía" in name or "Radiografía" in name or "Ecografía" in name or "Electrocardiograma" in name:
                    t = rng.uniform(0.3, min(8, end))
                elif "Ventilación mecánica" in name:
                    icu = next(p_ for p_ in enc.plan if p_["unit"] == "UCI adultos")
                    t = icu["start"] + rng.uniform(0, 3)
                else:
                    t = rng.uniform(min(2, end * 0.3), max(min(2, end * 0.3) + 0.5, end * 0.6))
                procs.append((code, name, float(min(t, end - 0.2))))
        enc.procedures = sorted(procs, key=lambda x: x[2])
        k = min(len(fam["treatments"]), 1 + int(enc.s0 * 3))
        enc.treatments = list(rng.choice(fam["treatments"], size=k, replace=False))
        needs = list(rng.choice(fam["care_needs"], size=min(2, len(fam["care_needs"])), replace=False))
        if enc.isolation:
            needs.append("Aislamiento por gotas/contacto")
        if enc.age < 18:
            needs.append("Acompañante pediátrico")
        if enc.s0 > 0.6:
            needs.append("Monitoreo continuo")
        enc.care_needs = needs
