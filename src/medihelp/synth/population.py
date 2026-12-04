"""Patient population pool with compact numpy state (scales to hundreds of thousands of patients).

Persistent per-patient traits (sex, birth date, frailty, comorbidities, anthropometric z-scores,
residence) are drawn once and reused across repeated admissions, giving individual heterogeneity
and longitudinal consistency.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np

from ..catalogs.clinical import COMORBIDITIES, FAMILY_KEYS, FAMILIES, age_group
from ..catalogs.geography import CARTAGENA_LOCALIDADES, MUNICIPALITIES, STRATA_PROBS
from .distributions import sigmoid

ETHNICITY = (["Ninguna", "Afrocolombiano", "Palenquero", "Indígena", "Raizal"], [0.72, 0.22, 0.02, 0.025, 0.015])
BLOOD = (["O+", "A+", "B+", "AB+", "O-", "A-", "B-", "AB-"], [0.61, 0.26, 0.08, 0.015, 0.025, 0.007, 0.002, 0.001])


class PatientPool:
    def __init__(self, cfg: dict, rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng
        pc = cfg["population"]
        n = int(cfg["scale"]["n_patients"])
        cap = int(n * 1.15) + 64  # headroom if the generator needs extra patients
        self.capacity = cap
        self.target = n
        self.n = 0
        self.sex_female = np.zeros(cap, dtype=bool)
        self.birth_ord = np.zeros(cap, dtype=np.int32)
        self.frailty = np.ones(cap, dtype=np.float32)
        self.comorb = np.zeros((cap, len(COMORBIDITIES)), dtype=bool)
        self.height_z = np.zeros(cap, dtype=np.float32)
        self.bmi_z = np.zeros(cap, dtype=np.float32)
        self.vital_off = np.zeros((cap, 2), dtype=np.float32)  # fc, pas persistent offsets
        self.muni = np.zeros(cap, dtype=np.int16)
        self.insurance = np.zeros(cap, dtype=np.int8)
        self.stratum = np.zeros(cap, dtype=np.int8)
        self.urban = np.zeros(cap, dtype=bool)
        self.last_departure = np.full(cap, np.nan)          # hours since epoch
        self.last_los = np.full(cap, np.nan, dtype=np.float32)
        self.n_adm = np.zeros(cap, dtype=np.int32)
        self.n_icu = np.zeros(cap, dtype=np.int16)
        self.adm_times: list[list[float]] = []               # arrival times (hours) for 365d counts
        self.last_family = np.full(cap, -1, dtype=np.int8)
        self.deceased = np.zeros(cap, dtype=bool)
        self.active = np.zeros(cap, dtype=bool)
        self.pending_return = np.zeros(cap, dtype=bool)
        self.ins_labels = list(pc["insurance_regime"].keys())
        self.ins_probs = np.array(list(pc["insurance_regime"].values()), dtype=float)
        self.ins_probs /= self.ins_probs.sum()
        self.muni_w = np.array([m[2] for m in MUNICIPALITIES], dtype=float)
        self.muni_w /= self.muni_w.sum()
        self.age_bands = [tuple(b) for b in pc["age_bands"]]
        self.age_weights = np.array(pc["age_weights"], dtype=float)
        self.epoch = datetime(2000, 1, 1)

    # ------------------------------------------------------------------ helpers
    def hours(self, dt: datetime) -> float:
        return (dt - self.epoch).total_seconds() / 3600.0

    def age_at(self, idx: int, when: datetime) -> float:
        bd = date.fromordinal(int(self.birth_ord[idx]))
        return max(0.0, (when.date() - bd).days / 365.25)

    def sample_age(self, family: dict) -> float:
        w = self.age_weights * np.asarray(family["age_profile"], dtype=float)
        if w.sum() <= 0:
            w = self.age_weights.copy()
        b = self.rng.choice(len(self.age_bands), p=w / w.sum())
        lo, hi = self.age_bands[b]
        lo = max(lo, family.get("age_min", lo))
        hi = min(hi, family.get("age_max", hi) + 0.999)
        if hi <= lo:
            lo, hi = family.get("age_min", 18), family.get("age_max", 40)
        return float(self.rng.uniform(lo, hi))

    def _comorbidities(self, age: float) -> np.ndarray:
        mult = float(self.cfg["population"].get("comorbidity_multiplier", 1.0))
        out = np.zeros(len(COMORBIDITIES), dtype=bool)
        for i, c in enumerate(COMORBIDITIES):
            if age < c["min_age"]:
                continue
            lg = c["base_logit"] + c["age_slope"] * (age - 50) / 10 + np.log(mult)
            out[i] = self.rng.uniform() < sigmoid(lg)
        return out

    # ------------------------------------------------------------------ creation
    def create(self, family: dict, when: datetime) -> int:
        if self.n >= self.capacity:
            self._grow()
        i = self.n
        self.n += 1
        age = self.sample_age(family)
        fp = float(self.cfg["population"]["female_prob"])
        if family.get("female_only"):
            female = True
        else:
            lo = np.log(fp / (1 - fp)) - family.get("male_logodds", 0.0)
            female = bool(self.rng.uniform() < sigmoid(lo))
        self.sex_female[i] = female
        bd = when.date() - timedelta(days=int(age * 365.25))
        self.birth_ord[i] = bd.toordinal()
        self.frailty[i] = float(self.rng.lognormal(0, float(self.cfg["population"]["frailty_sigma"])))
        self.comorb[i] = self._comorbidities(age)
        self.height_z[i] = self.rng.normal()
        self.bmi_z[i] = self.rng.normal()
        self.vital_off[i] = [self.rng.normal(0, 6), self.rng.normal(0, 8)]
        self.muni[i] = self.rng.choice(len(MUNICIPALITIES), p=self.muni_w)
        self.insurance[i] = self.rng.choice(len(self.ins_labels), p=self.ins_probs)
        self.stratum[i] = self.rng.choice(6, p=STRATA_PROBS) + 1
        self.urban[i] = self.rng.uniform() < MUNICIPALITIES[self.muni[i]][4]
        self.adm_times.append([])
        return i

    def _grow(self):
        extra = max(1024, self.capacity // 4)
        for name in ["sex_female", "birth_ord", "frailty", "height_z", "bmi_z", "muni", "insurance", "stratum", "urban",
                     "last_los", "n_adm", "n_icu", "last_family", "deceased", "active", "pending_return"]:
            arr = getattr(self, name)
            setattr(self, name, np.concatenate([arr, np.zeros(extra, dtype=arr.dtype)]))
        self.last_departure = np.concatenate([self.last_departure, np.full(extra, np.nan)])
        self.comorb = np.concatenate([self.comorb, np.zeros((extra, self.comorb.shape[1]), dtype=bool)])
        self.vital_off = np.concatenate([self.vital_off, np.zeros((extra, 2), dtype=np.float32)])
        self.capacity += extra

    def pick_returning(self, now_h: float, recency_days: float = 60.0, max_tries: int = 60) -> int | None:
        """Rejection-sample an eligible known patient, weighted by frailty, admission history and time since
        the last discharge (recently discharged patients return mainly through the causal 30-day readmission
        mechanism, not through this sampler)."""
        if self.n == 0:
            return None
        for _ in range(max_tries):
            i = int(self.rng.integers(0, self.n))
            if self.active[i] or self.deceased[i] or self.pending_return[i]:
                continue
            w = min(1.0, 0.25 * self.frailty[i] * (1 + 0.5 * min(self.n_adm[i], 4)) * (1 + 0.3 * self.comorb[i].sum()))
            ld = self.last_departure[i]
            if not np.isnan(ld):
                days = (now_h - ld) / 24
                if days <= 30:  # 30-day readmissions come only from the causal readmission mechanism
                    continue
                w *= 1 - np.exp(-days / recency_days)
            if self.rng.uniform() < w:
                return i
        return None

    # ------------------------------------------------------------------ anthropometry
    def anthropometry(self, idx: int, age: float) -> tuple[float, float, float]:
        female = self.sex_female[idx]
        hz, bz = float(self.height_z[idx]), float(self.bmi_z[idx])
        if age < 1:
            h = 50 + 25 * age + 2.0 * hz
            w = 3.4 + 6.5 * age
        elif age < 12:
            h = 75 + 6.2 * (age - 1) + 4.0 * hz
            w = 10 + 2.3 * (age - 1)
        elif age < 18:
            h = (143 + (4.5 if not female else 2.5) * (age - 12)) + 6.0 * hz
            w = 36 + (4.5 if not female else 3.2) * (age - 12)
        else:
            h = (158.0 if female else 171.0) + (6.5 if female else 7.0) * hz
            if age > 65:
                h -= 0.12 * (age - 65)
            w = None
        if w is None:
            bmi = float(np.clip(26.3 + 4.6 * bz + 0.03 * (min(age, 65) - 40), 15.5, 55))
            w = bmi * (h / 100) ** 2
        else:
            w = float(w * np.exp(0.12 * bz))
            bmi = w / (h / 100) ** 2
        return round(float(w), 1), round(float(h), 1), round(float(bmi), 1)

    # ------------------------------------------------------------------ records
    def patient_row(self, idx: int, pid: str, first_seen: datetime) -> dict:
        age = self.age_at(idx, first_seen)
        com = [COMORBIDITIES[j]["code"] for j in np.flatnonzero(self.comorb[idx])]
        eth = self.rng.choice(len(ETHNICITY[0]), p=ETHNICITY[1])
        blood = self.rng.choice(len(BLOOD[0]), p=BLOOD[1])
        return {
            "patient_id": pid, "sex": "F" if self.sex_female[idx] else "M",
            "birth_date": date.fromordinal(int(self.birth_ord[idx])).isoformat(),
            "age_at_first_admission": round(age, 2), "age_group_at_first_admission": age_group(age),
            "is_pediatric_at_first_admission": age < 18,
            "insurance_regime": self.ins_labels[self.insurance[idx]],
            "ethnicity_sim": ETHNICITY[0][eth], "blood_type_sim": BLOOD[0][blood],
            "chronic_comorbidities": "|".join(com), "n_chronic_comorbidities": len(com),
            "first_seen_at": first_seen.isoformat(sep=" ", timespec="minutes"), "is_synthetic": True,
        }

    def residence_row(self, idx: int, pid: str, first_seen: datetime) -> dict:
        name, code, _, dist, _ = MUNICIPALITIES[self.muni[idx]]
        is_urban = bool(self.urban[idx])
        loc = ""
        if name == "Cartagena de Indias":
            names = [l[0] for l in CARTAGENA_LOCALIDADES]
            loc = names[self.rng.choice(len(names), p=[l[1] for l in CARTAGENA_LOCALIDADES])]
        return {
            "patient_id": pid, "department": "Bolívar" if code != "99999" else "Otro",
            "municipality": name, "dane_code_ref": code, "localidad": loc,
            "zone": "Urbana" if is_urban else "Rural", "socioeconomic_stratum": int(self.stratum[idx]),
            "distance_km_sim": round(float(dist * self.rng.uniform(0.8, 1.2)), 1),
            "valid_from": first_seen.date().isoformat(), "is_simulated_geography": True,
        }

    def compatible_families(self, idx: int, age: float) -> np.ndarray:
        ok = np.ones(len(FAMILY_KEYS), dtype=bool)
        for j, f in enumerate(FAMILIES):
            if f.get("female_only") and (not self.sex_female[idx] or not (f["age_min"] <= age <= f["age_max"])):
                ok[j] = False
            if f["key"] == "pediatrico" and age >= 18:
                ok[j] = False
            if f["key"] != "pediatrico" and age < 1 and f["key"] not in ("infeccioso", "respiratorio", "otro"):
                ok[j] = False
        return ok
