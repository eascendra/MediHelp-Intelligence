"""Dataset validation: integrity, temporal consistency, physiology, clinical coherence, bed logic, outcomes,
readmissions, leakage, missingness mechanisms and seasonality. Used by the CLI, the report and pytest."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ..catalogs.clinical import LABS, PEDIATRIC_AGE_GROUPS, VITALS, age_group
from ..catalogs.units import BOARDING_LOCATION, UNIT_CODES
from ..features import ADMISSION_CATEGORICAL, ADMISSION_NUMERIC, VITAL_KEYS
from ..schema import rel_path

CHUNK = 1_000_000


@dataclass
class Check:
    category: str
    name: str
    passed: bool
    detail: str = ""
    metrics: dict = field(default_factory=dict)


class DatasetValidator:
    def __init__(self, data_dir: str | Path, leakage_sample: int = 300, seed: int = 0):
        self.d = Path(data_dir)
        self.results: list[Check] = []
        self.leakage_sample = leakage_sample
        self.rng = np.random.default_rng(seed)
        self._cache: dict[str, pd.DataFrame] = {}
        meta = self.read("dataset_metadata")
        self.meta = dict(zip(meta["key"], meta["value"]))
        self.cutoff = pd.Timestamp(self.meta["period_end_cutoff"])

    # ------------------------------------------------------------------ io
    def path(self, table: str) -> Path:
        return self.d / rel_path(table)

    def read(self, table: str, **kw) -> pd.DataFrame:
        key = table + json.dumps(kw, sort_keys=True, default=str)
        if key not in self._cache:
            self._cache[key] = pd.read_csv(self.path(table), low_memory=False, **kw)
        return self._cache[key]

    def chunks(self, table: str, **kw):
        return pd.read_csv(self.path(table), chunksize=CHUNK, low_memory=False, **kw)

    def add(self, category, name, passed, detail="", **metrics):
        self.results.append(Check(category, name, bool(passed), detail, {k: _py(v) for k, v in metrics.items()}))

    # ------------------------------------------------------------------ checks
    def check_uniqueness(self):
        for table, col in [("patients", "patient_id"), ("admissions", "admission_id"), ("diagnoses", "diagnosis_id"),
                           ("procedures", "procedure_id"), ("clinical_evolution", "evolution_id"),
                           ("hospital_stays", "stay_id"), ("operational_events", "event_id"), ("alerts", "alert_id"),
                           ("prediction_snapshots", "prediction_id"), ("feedback", "feedback_id"),
                           ("admissions_consolidated", "admission_id"), ("stay_snapshots", "snapshot_id"),
                           ("admission_outcomes", "admission_id"), ("labels_admission", "admission_id")]:
            s = self.read(table, usecols=[col])[col]
            dup = int(s.duplicated().sum())
            self.add("Unicidad", f"{table}.{col} único", dup == 0, f"{dup} duplicados", rows=len(s), duplicates=dup)
        for table in ("vitals", "lab_results"):
            ids = pd.concat([c["measurement_id"] for c in self.chunks(table, usecols=["measurement_id"])])
            dup = int(ids.duplicated().sum())
            self.add("Unicidad", f"{table}.measurement_id único", dup == 0, f"{dup} duplicados", rows=len(ids))

    def check_referential(self):
        pats = set(self.read("patients", usecols=["patient_id"])["patient_id"])
        adms = set(self.read("admissions", usecols=["admission_id"])["admission_id"])
        res = self.read("patient_residence", usecols=["patient_id"])["patient_id"]
        self.add("Integridad referencial", "patient_residence 1:1 patients", set(res) == pats and not res.duplicated().any(),
                 f"{len(res)} residencias / {len(pats)} pacientes")
        a_p = set(self.read("admissions", usecols=["patient_id"])["patient_id"])
        self.add("Integridad referencial", "admissions.patient_id ⊆ patients", a_p <= pats, f"{len(a_p - pats)} huérfanos")
        self.add("Integridad referencial", "todo paciente tiene ≥1 atención", pats <= a_p, f"{len(pats - a_p)} sin atención")
        for table in ("diagnoses", "procedures", "clinical_evolution", "hospital_stays", "anthropometry",
                      "admission_outcomes", "admissions_consolidated", "stay_snapshots", "prediction_snapshots", "vitals",
                      "lab_results", "labels_admission"):
            ids = set()
            for c in self.chunks(table, usecols=["admission_id"]):
                ids |= set(c["admission_id"].dropna())
            orphans = len(ids - adms)
            self.add("Integridad referencial", f"{table}.admission_id ⊆ admissions", orphans == 0, f"{orphans} huérfanos")
        ev = self.read("operational_events", usecols=["admission_id"])["admission_id"].dropna()
        self.add("Integridad referencial", "operational_events.admission_id ⊆ admissions", set(ev) <= adms,
                 f"{len(set(ev) - adms)} huérfanos")
        fb = self.read("feedback", usecols=["prediction_id"])["prediction_id"]
        preds = set(self.read("prediction_snapshots", usecols=["prediction_id"])["prediction_id"])
        self.add("Integridad referencial", "feedback.prediction_id ⊆ prediction_snapshots", set(fb) <= preds,
                 f"{len(set(fb) - preds)} huérfanos")
        snaps = set(self.read("stay_snapshots", usecols=["snapshot_id"])["snapshot_id"])
        ls = set(self.read("labels_stay_snapshots", usecols=["snapshot_id"])["snapshot_id"])
        self.add("Integridad referencial", "labels_stay_snapshots ↔ stay_snapshots", snaps == ls, f"{len(snaps ^ ls)} diferencias")

    def check_dates(self):
        a = self.read("admissions", parse_dates=["arrival_time", "triage_time", "bed_request_time", "first_bed_time",
                                                 "discharge_order_time", "discharge_time"])
        p = self.read("patients", parse_dates=["birth_date"])
        a2 = a.merge(p[["patient_id", "birth_date"]], on="patient_id")
        bad = {
            "triage >= llegada": (a["triage_time"] < a["arrival_time"]).sum(),
            "solicitud_cama >= llegada": (a["bed_request_time"] < a["arrival_time"]).sum(),
            "primera_cama >= solicitud": (a["first_bed_time"] < a["bed_request_time"]).sum(),
            "orden_egreso <= salida": (a["discharge_order_time"] > a["discharge_time"]).sum(),
            "salida > llegada": (a["discharge_time"] <= a["arrival_time"]).sum(),
            "nacimiento <= llegada": (a2["birth_date"] > a2["arrival_time"]).sum(),
            "llegada <= corte": (a["arrival_time"] > self.cutoff).sum(),
            "salida <= corte": (a["discharge_time"] > self.cutoff).sum(),
        }
        los = (a["discharge_time"] - a["arrival_time"]).dt.total_seconds() / 3600
        bad["los_hours = salida - llegada"] = int((np.abs(los - a["los_hours"]) > 0.02).sum())
        cens = a["discharge_time"].isna()
        bad["censurados marcados hospitalizado_al_corte"] = int((cens != (a["status_at_cutoff"] == "hospitalizado_al_corte")).sum())
        for k, v in bad.items():
            self.add("Consistencia temporal", k, int(v) == 0, f"{int(v)} violaciones")
        st = self.read("hospital_stays", parse_dates=["start_time", "end_time"]).merge(
            a[["admission_id", "arrival_time", "discharge_time"]], on="admission_id")
        v1 = int((st["start_time"] < st["arrival_time"]).sum())
        v2 = int((st["end_time"] < st["start_time"]).sum())
        v3 = int((st["end_time"] > st["discharge_time"] + pd.Timedelta(seconds=1)).sum())
        self.add("Consistencia temporal", "estancias dentro de la atención", v1 + v2 + v3 == 0, f"{v1}/{v2}/{v3} violaciones")
        st = st.sort_values(["admission_id", "seq"])
        prev_end = st.groupby("admission_id")["end_time"].shift(1)
        gap = (st["start_time"] - prev_end).dt.total_seconds().abs()
        v4 = int((gap > 1).sum())
        self.add("Consistencia temporal", "segmentos de estancia contiguos", v4 == 0, f"{v4} discontinuidades")
        viol = 0
        arr_map = a.set_index("admission_id")["arrival_time"]
        dis_map = a.set_index("admission_id")["discharge_time"].fillna(self.cutoff)
        for c in self.chunks("vitals", usecols=["admission_id", "measured_at", "available_at"],
                             parse_dates=["measured_at", "available_at"]):
            viol += int(((c["measured_at"] < c["admission_id"].map(arr_map)) |
                         (c["measured_at"] > c["admission_id"].map(dis_map)) |
                         (c["available_at"] < c["measured_at"])).sum())
        self.add("Consistencia temporal", "signos vitales dentro de la atención y disponibles después de medirse", viol == 0,
                 f"{viol} violaciones")
        viol = 0
        for c in self.chunks("lab_results", usecols=["taken_at", "available_at"], parse_dates=["taken_at", "available_at"]):
            viol += int((c["available_at"] < c["taken_at"]).sum())
        self.add("Consistencia temporal", "laboratorio: resultado disponible >= toma", viol == 0, f"{viol} violaciones")

    def check_physiology(self):
        viol, n = {}, 0
        for c in self.chunks("vitals", usecols=["variable", "value"]):
            c = c.dropna(subset=["value"])
            n += len(c)
            for var, spec in VITALS.items():
                lo, hi = spec["abs"]
                s = c.loc[c["variable"] == var, "value"]
                viol[var] = viol.get(var, 0) + int(((s < lo) | (s > hi)).sum())
        self.add("Rangos fisiológicos", "signos vitales en límites fisiológicos absolutos", sum(viol.values()) == 0,
                 f"{sum(viol.values())} fuera de rango de {n}", **viol)
        # pair systolic/diastolic by admission+time from ground truth
        vt2 = self.read("vitals_true", usecols=["admission_id", "measured_at", "variable", "true_value"])
        bp = vt2[vt2["variable"].isin(["pas", "pad"])].pivot_table(index=["admission_id", "measured_at"], columns="variable",
                                                                    values="true_value", aggfunc="first")
        bad_bp = int((bp["pad"] >= bp["pas"]).sum())
        self.add("Rangos fisiológicos", "PAD < PAS en todas las mediciones", bad_bp == 0, f"{bad_bp} violaciones", n=len(bp))
        lviol = 0
        for c in self.chunks("lab_results", usecols=["test_code", "value"]):
            c = c.dropna(subset=["value"])
            for lab, spec in LABS.items():
                lo, hi = spec["abs"]
                s = c.loc[c["test_code"] == lab, "value"]
                lviol += int(((s < lo) | (s > hi)).sum())
        self.add("Rangos fisiológicos", "laboratorios en límites plausibles", lviol == 0, f"{lviol} fuera de rango")
        an = self.read("anthropometry_true")
        bad = int(((an["bmi"] < 8) | (an["bmi"] > 80) | (an["weight_kg"] <= 0) | (an["height_cm"] < 30)).sum())
        self.add("Rangos fisiológicos", "antropometría plausible (IMC 8-80)", bad == 0, f"{bad} violaciones",
                 bmi_mean_adult=float(an["bmi"].mean()))

    def _admission_frame(self) -> pd.DataFrame:
        a = self.read("admissions")
        c = self.read("admissions_consolidated")
        return a.merge(c[["admission_id", "age_years", "sex", "age_group", "is_pediatric", "v_spo2", "v_fc", "lab_plaquetas",
                          "lab_lactato", "lab_troponina", "lab_creatinina", "lab_glucosa"]], on="admission_id", how="left")

    def check_coherence(self):
        f = self._admission_frame()
        ob = f[f["clinical_family"] == "obstetrico"]
        bad = int(((ob["sex"] != "F") | (ob["age_years"] < 14) | (ob["age_years"] > 49)).sum())
        self.add("Coherencia diagnóstico-variables", "obstétrico ⇒ mujer 14-48 años", bad == 0, f"{bad} violaciones", n=len(ob))
        pe = f[f["clinical_family"] == "pediatrico"]
        bad = int((pe["age_years"] >= 18).sum())
        self.add("Coherencia diagnóstico-variables", "familia pediátrica ⇒ edad < 18", bad == 0, f"{bad} violaciones", n=len(pe))
        lab = self.read("lab_results", usecols=["admission_id", "test_code", "value"]).dropna(subset=["value"])
        lab = lab.merge(f[["admission_id", "primary_icd10", "clinical_family"]], on="admission_id")

        def med(code, mask):
            s = lab.loc[(lab["test_code"] == code) & mask, "value"]
            return float(s.median()) if len(s) else np.nan

        rules = [
            ("dengue (A90/A91) ⇒ plaquetas más bajas", "plaquetas", lab["primary_icd10"].isin(["A90", "A91"]), "<"),
            ("sepsis (A41.9) ⇒ lactato más alto", "lactato", lab["primary_icd10"] == "A41.9", ">"),
            ("IAM (I21.9) ⇒ troponina más alta", "troponina", lab["primary_icd10"] == "I21.9", ">"),
            ("ERC estadio 5 (N18.5) ⇒ creatinina más alta", "creatinina", lab["primary_icd10"] == "N18.5", ">"),
            ("cetoacidosis (E10.1) ⇒ glucosa más alta", "glucosa", lab["primary_icd10"] == "E10.1", ">"),
            ("hemorragia GI (K92.2) ⇒ hemoglobina más baja", "hemoglobina", lab["primary_icd10"] == "K92.2", "<"),
        ]
        for name, code, mask, op in rules:
            g, o = med(code, mask), med(code, ~mask)
            ok = (g < o) if op == "<" else (g > o)
            if np.isnan(g):
                self.add("Coherencia diagnóstico-variables", name, True, "sin casos en la muestra (no evaluable)")
            else:
                self.add("Coherencia diagnóstico-variables", name, bool(ok), f"mediana grupo={g:.2f} vs resto={o:.2f}",
                         group_median=g, rest_median=o)
        resp = f.loc[f["clinical_family"] == "respiratorio", "v_spo2"].mean()
        rest = f.loc[~f["clinical_family"].isin(["respiratorio"]), "v_spo2"].mean()
        self.add("Coherencia diagnóstico-variables", "respiratorio ⇒ SpO2 de ingreso más baja", resp < rest,
                 f"{resp:.1f} vs {rest:.1f}")

    def check_pediatrics(self):
        f = self._admission_frame()
        f = f[f["age_years"].notna()]  # admissions arriving < observation window before the cut-off have no features
        exp = f["age_years"].map(age_group)
        bad = int((exp != f["age_group"]).dropna().sum())
        self.add("Pediatría", "grupo etario coherente con la edad", bad == 0, f"{bad} violaciones")
        bad = int(((f["age_years"] < 18).astype(int) != f["is_pediatric"]).dropna().sum())
        self.add("Pediatría", "is_pediatric ⇔ edad < 18", bad == 0, f"{bad} violaciones")
        ga = f["age_group"].isin(PEDIATRIC_AGE_GROUPS)
        bad = int((ga != (f["age_years"] < 18)).dropna().sum())
        self.add("Pediatría", "grupos pediátricos ⇔ edad < 18", bad == 0, f"{bad} violaciones")
        st = self.read("hospital_stays").merge(f[["admission_id", "age_years"]], on="admission_id")
        bad = int(((st["care_unit"] == "Pediatría") & (st["age_years"] >= 18)).sum())
        self.add("Pediatría", "adultos nunca ubicados en Pediatría", bad == 0, f"{bad} violaciones")
        bad = int(((st["care_unit"] == "UCI adultos") & (st["age_years"] < 14)).sum())
        self.add("Pediatría", "menores de 14 años nunca en UCI adultos", bad == 0, f"{bad} violaciones")
        ob = st.merge(self.read("patients", usecols=["patient_id", "sex"]), on="patient_id")
        bad = int(((ob["care_unit"] == "Obstetricia") & (ob["sex"] != "F")).sum())
        self.add("Pediatría", "Obstetricia solo pacientes de sexo femenino", bad == 0, f"{bad} violaciones")

    def check_beds(self):
        st = self.read("hospital_stays", parse_dates=["start_time", "end_time"])
        real = st[(st["bed_id"].notna()) & (st["bed_id"] != "URG-CAMILLA") & (st["care_unit"] != BOARDING_LOCATION)].copy()
        real["end_time"] = real["end_time"].fillna(self.cutoff + pd.Timedelta(days=3650))
        real = real.sort_values(["bed_id", "start_time"])
        prev_end = real.groupby("bed_id")["end_time"].shift(1)
        overlap = int((real["start_time"] < prev_end - pd.Timedelta(seconds=1)).sum())
        self.add("Asignación de camas", "ninguna cama ocupada por dos pacientes a la vez", overlap == 0, f"{overlap} solapamientos",
                 stays=len(real))
        code_of = {v: k for k, v in UNIT_CODES.items()}
        mism = int((real["bed_id"].str[:3].map(code_of) != real["care_unit"]).sum())
        self.add("Asignación de camas", "cama pertenece a la unidad registrada", mism == 0, f"{mism} inconsistencias")
        occ = self.read("bed_occupancy")
        over = int((occ["beds_occupied"] > occ["beds_total"]).sum())
        tot = int((occ["beds_occupied"] + occ["beds_cleaning"] + occ["beds_maintenance"] + occ["beds_available"]
                   != occ["beds_total"]).sum())
        self.add("Asignación de camas", "ocupadas <= capacidad", over == 0, f"{over} violaciones")
        self.add("Asignación de camas", "estados de cama suman la capacidad", tot == 0, f"{tot} violaciones")
        ov = st[st["is_overflow"] == True]  # noqa: E712
        self.add("Asignación de camas", "sobrecupo registrado con unidad requerida distinta",
                 bool((ov["care_unit"] != ov["required_unit_at_time"]).all()), f"{len(ov)} segmentos en sobrecupo",
                 overflow_share=len(ov) / max(1, len(st)))

    def check_outcomes(self):
        a = self.read("admissions", parse_dates=["arrival_time", "discharge_time"])
        o = self.read("admission_outcomes")
        dead = a[a["discharge_disposition"] == "Fallecido"]
        later = a.merge(dead[["patient_id", "discharge_time"]].rename(columns={"discharge_time": "death_time"}), on="patient_id")
        bad = int((later["arrival_time"] > later["death_time"]).sum())
        self.add("Desenlaces", "sin atenciones posteriores al fallecimiento", bad == 0, f"{bad} violaciones")
        m = a.merge(o[["admission_id", "died", "disposition_true"]], on="admission_id")
        obs = m[m["discharge_disposition"].notna()]
        bad = int(((obs["discharge_disposition"] == "Fallecido") != obs["died"].astype(bool)).sum())
        self.add("Desenlaces", "disposición Fallecido ⇔ died", bad == 0, f"{bad} violaciones")
        hosp = m[m["was_hospitalized"] == True]  # noqa: E712
        mort = float(hosp["died"].mean())
        self.add("Desenlaces", "mortalidad intrahospitalaria plausible (1%-15%)", 0.01 <= mort <= 0.15, f"{mort:.1%}",
                 mortality=mort)
        hr = float(a["was_hospitalized"].mean())
        self.add("Desenlaces", "tasa de hospitalización plausible (50%-90%)", 0.5 <= hr <= 0.9, f"{hr:.1%}", rate=hr)
        los = a.loc[a["was_hospitalized"] == True, "los_hours"].dropna()  # noqa: E712
        self.add("Desenlaces", "estancia hospitalizados plausible (mediana 48-240 h)", 48 <= los.median() <= 240,
                 f"mediana {los.median():.1f} h, media {los.mean():.1f} h", median=float(los.median()), mean=float(los.mean()))
        pats = a.groupby("patient_id").size()
        self.add("Desenlaces", "pacientes con atenciones repetidas", (pats > 1).mean() > 0.1,
                 f"{(pats > 1).mean():.1%} de pacientes con >1 atención; máx {pats.max()}",
                 repeat_share=float((pats > 1).mean()), max_admissions=int(pats.max()))

    def check_readmissions(self):
        lab = self.read("labels_admission", parse_dates=["label_available_at"])
        tl = self.read("patient_timeline", parse_dates=["arrival_time", "discharge_time"]).sort_values(["patient_id", "arrival_time"])
        tl["next_arrival"] = tl.groupby("patient_id")["arrival_time"].shift(-1)
        tl["gap_days"] = (tl["next_arrival"] - tl["discharge_time"]).dt.total_seconds() / 86400
        m = lab.merge(tl[["admission_id", "gap_days"]], on="admission_id")
        known = m[m["readmission_within_30d"].notna()]
        recomputed = (known["gap_days"] <= 30).astype(int)
        bad = int((recomputed != known["readmission_within_30d"].astype(int)).sum())
        self.add("Reingresos", "etiqueta readmission_within_30d = brecha observada <= 30 días", bad == 0,
                 f"{bad} discrepancias de {len(known)}", rate=float(known["readmission_within_30d"].mean()))
        late = int((known["label_available_at"] > self.cutoff).sum())
        self.add("Reingresos", "etiquetas conocidas solo si son observables al corte", late == 0, f"{late} etiquetas futuras")
        o = self.read("admission_outcomes", usecols=["admission_id", "died"])
        mm = lab.merge(o, on="admission_id")
        bad = int((mm["died"].astype(bool) & mm["readmission_within_30d"].notna()).sum())
        self.add("Reingresos", "sin etiqueta de reingreso para fallecidos", bad == 0, f"{bad} violaciones")

    def check_leakage(self):
        cons = self.read("admissions_consolidated", parse_dates=["observation_time", "arrival_time"])
        forbidden = {"los_hours", "discharge_time", "discharge_disposition", "clinically_required_unit",
                     "hospitalization_required", "died", "readmission_within_30d", "severity_latent_admission",
                     "actual_unit", "was_hospitalized", "predicted_unit"}
        bad_cols = sorted(set(cons.columns) & forbidden)
        self.add("Sin fuga de información", "consolidado sin columnas de desenlace", not bad_cols, ", ".join(bad_cols) or "ok")
        expected = set(ADMISSION_NUMERIC + ADMISSION_CATEGORICAL)
        missing = expected - set(cons.columns)
        self.add("Sin fuga de información", "consolidado contiene exactamente las variables declaradas", not missing,
                 f"{len(missing)} faltantes")
        late = int((cons["observation_time"] > self.cutoff).sum())
        self.add("Sin fuga de información", "hora de observación <= corte", late == 0, f"{late} violaciones")
        # recompute point-in-time vitals for a sample from the observed table
        ids = cons["admission_id"].sample(min(self.leakage_sample, len(cons)), random_state=0)
        vit = self.read("vitals", usecols=["admission_id", "measured_at", "available_at", "variable", "value"],
                        parse_dates=["measured_at", "available_at"])
        vit = vit[vit["admission_id"].isin(set(ids))].merge(cons[["admission_id", "observation_time"]], on="admission_id")
        ok_rows = vit[(vit["measured_at"] <= vit["observation_time"]) & (vit["available_at"] <= vit["observation_time"])
                      & vit["value"].notna()]
        last = ok_rows.sort_values("measured_at").groupby(["admission_id", "variable"])["value"].last().unstack()
        sub = cons.set_index("admission_id").loc[ids]
        mism = 0
        compared = 0
        for var in VITAL_KEYS:
            col = f"v_{var}"
            exp_v = last[var].reindex(sub.index) if var in last.columns else pd.Series(np.nan, index=sub.index)
            got = sub[col]
            both_nan = exp_v.isna() & got.isna()
            eq = np.isclose(exp_v.astype(float), got.astype(float), atol=1e-6) | both_nan
            mism += int((~eq).sum())
            compared += len(sub)
        self.add("Sin fuga de información", "vitales consolidados = último valor observado y disponible antes de la observación",
                 mism == 0, f"{mism} discrepancias en {compared} comparaciones", sample=len(ids))
        labs = self.read("lab_results", usecols=["admission_id", "taken_at", "available_at", "test_code", "value"],
                         parse_dates=["taken_at", "available_at"])
        labs = labs[labs["admission_id"].isin(set(ids))].merge(cons[["admission_id", "observation_time"]], on="admission_id")
        future = labs[(labs["available_at"] > labs["observation_time"]) & labs["value"].notna()]
        # any lab only available after observation must not appear in features unless an earlier value exists
        leaks = 0
        for _, r in future.iterrows():
            prior = labs[(labs["admission_id"] == r["admission_id"]) & (labs["test_code"] == r["test_code"]) &
                         (labs["available_at"] <= labs["observation_time"]) & labs["value"].notna()]
            val = sub.loc[r["admission_id"], f"lab_{r['test_code']}"]
            if prior.empty and not pd.isna(val):
                leaks += 1
        self.add("Sin fuga de información", "laboratorios con resultado posterior a la observación no se filtran", leaks == 0,
                 f"{leaks} filtraciones en {len(future)} resultados tardíos")
        snaps = self.read("stay_snapshots", usecols=["snapshot_id", "admission_id", "snapshot_time", "hours_since_arrival",
                                                     "arrival_time"], parse_dates=["snapshot_time", "arrival_time"])
        lbl = self.read("labels_stay_snapshots", usecols=["snapshot_id", "label_available_at"], parse_dates=["label_available_at"])
        mm = snaps.merge(lbl, on="snapshot_id")
        bad = int((mm["label_available_at"] < mm["snapshot_time"]).sum())
        hrs = (mm["snapshot_time"] - mm["arrival_time"]).dt.total_seconds() / 3600
        bad2 = int((np.abs(hrs - mm["hours_since_arrival"]) > 0.02).sum())
        self.add("Sin fuga de información", "etiquetas de fotografías posteriores a la fotografía", bad == 0, f"{bad} violaciones")
        self.add("Sin fuga de información", "hours_since_arrival coherente", bad2 == 0, f"{bad2} violaciones")

    def check_missingness(self):
        tot = {"n": 0, "miss": 0, "bad_flag": 0, "no_reason": 0}
        reasons = {}
        for c in self.chunks("vitals", usecols=["value", "is_missing", "missing_reason"]):
            tot["n"] += len(c)
            tot["miss"] += int(c["is_missing"].sum())
            tot["bad_flag"] += int((c["is_missing"] != c["value"].isna()).sum())
            tot["no_reason"] += int((c["is_missing"] & c["missing_reason"].isna()).sum())
            for k, v in c["missing_reason"].value_counts().items():
                reasons[k] = reasons.get(k, 0) + int(v)
        self.add("Faltantes", "is_missing ⇔ valor vacío (vitales)", tot["bad_flag"] == 0, f"{tot['bad_flag']} inconsistencias")
        self.add("Faltantes", "todo faltante tiene mecanismo", tot["no_reason"] == 0, f"{tot['no_reason']} sin motivo")
        mech = {m: sum(v for k, v in reasons.items() if str(k).startswith(m)) for m in ("MCAR", "MAR", "MNAR")}
        lab_reasons = {}
        for c in self.chunks("lab_results", usecols=["missing_reason"]):
            for k, v in c["missing_reason"].value_counts().items():
                lab_reasons[k] = lab_reasons.get(k, 0) + int(v)
        for m in ("MCAR", "MAR", "MNAR"):
            mech[m] += sum(v for k, v in lab_reasons.items() if str(k).startswith(m))
        self.add("Faltantes", "presentes los tres mecanismos MCAR, MAR y MNAR", all(v > 0 for v in mech.values()),
                 json.dumps(mech), missing_rate_vitals=tot["miss"] / max(1, tot["n"]), **mech)
        obs = self.read("vitals", usecols=["measurement_id", "variable", "is_missing"])
        tru = self.read("vitals_true", usecols=["measurement_id", "true_value"])
        t = obs[obs["variable"] == "temp"].merge(tru, on="measurement_id")
        normal = t["true_value"].between(36.0, 37.4)
        r_norm, r_abn = float(t.loc[normal, "is_missing"].mean()), float(t.loc[~normal, "is_missing"].mean())
        self.add("Faltantes", "MNAR: temperatura normal se registra menos que la anormal", r_norm > r_abn,
                 f"faltante normal={r_norm:.1%} vs anormal={r_abn:.1%}")
        tl = self.read("lab_results_true", usecols=["measurement_id", "test_code", "true_value"])
        ol = self.read("lab_results", usecols=["measurement_id", "ordered"])
        lac = tl[tl["test_code"] == "lactato"].merge(ol, on="measurement_id")
        if len(lac) > 20:
            hi, lo = lac.loc[lac["true_value"] > 2, "ordered"].mean(), lac.loc[lac["true_value"] <= 2, "ordered"].mean()
            self.add("Faltantes", "MNAR: lactato se ordena más cuando está realmente elevado", hi > lo,
                     f"ordenado alto={hi:.1%} vs normal={lo:.1%}")

    def check_seasonality(self):
        ctx = self.read("temporal_context")
        ctx["week"] = pd.to_datetime(ctx["date"]).dt.to_period("W").astype(str)
        wk = ctx.groupby("week")[["expected_arrivals", "realized_arrivals"]].sum().iloc[1:-1]  # drop partial weeks
        r = float(np.corrcoef(wk["expected_arrivals"], wk["realized_arrivals"])[0, 1]) if len(wk) > 5 else np.nan
        rd = float(np.corrcoef(ctx["expected_arrivals"], ctx["realized_arrivals"])[0, 1]) if len(ctx) > 10 else np.nan
        self.add("Estacionalidad", "llegadas semanales realizadas siguen la intensidad esperada", r > 0.3,
                 f"r semanal = {r:.2f} (r diario = {rd:.2f}; ruido Poisson/NegBin)", corr_weekly=r, corr_daily=rd)
        a = self.read("admissions", parse_dates=["arrival_time"])
        hourly = a["arrival_time"].dt.hour.value_counts(normalize=True).sort_index()
        day = hourly.reindex(range(8, 20)).sum()
        self.add("Estacionalidad", "patrón horario: mayoría de llegadas entre 08-20 h", day > 0.5, f"{day:.1%} entre 08-20 h")
        ev = ctx[ctx["active_events"].fillna("").str.len() > 0]
        if len(ev):
            dates = set(ev["date"])
            a["date"] = a["arrival_time"].dt.date.astype(str)
            in_ev = a[a["date"].isin(dates)]
            out_ev = a[~a["date"].isin(dates)]
            fam = ev["active_events"].str.contains("dengue").any()
            share_in = (in_ev["clinical_family"] == "infeccioso").mean() if fam else np.nan
            share_out = (out_ev["clinical_family"] == "infeccioso").mean() if fam else np.nan
            if fam:
                self.add("Estacionalidad", "brote simulado eleva la proporción de su familia", share_in > share_out,
                         f"infeccioso en brote={share_in:.1%} vs fuera={share_out:.1%}")

    def check_targets(self):
        lab = self.read("labels_admission")
        s = self.read("labels_stay_snapshots")
        rows = {
            "hospitalization_required": lab["hospitalization_required"].notna().sum(),
            "length_of_stay_hours": lab["length_of_stay_hours"].notna().sum(),
            "clinically_required_unit": (lab["clinically_required_unit"].fillna("") != "").sum(),
            "readmission_within_30d": lab["readmission_within_30d"].notna().sum(),
            "discharge_within_24h": s["discharge_within_24h"].notna().sum(),
            "deterioration_within_24h": s["deterioration_within_24h"].notna().sum(),
            "icu_transfer_within_24h": s["icu_transfer_within_24h"].notna().sum(),
            "remaining_stay_hours": s["remaining_stay_hours"].notna().sum(),
        }
        dc = self.read("daily_census")
        rows["daily_admissions (días)"] = len(dc)
        rows["future_bed_occupancy (días)"] = len(dc)
        self.add("Objetivos ML", "etiquetas disponibles para los 10 objetivos", all(v > 0 for v in rows.values()),
                 json.dumps({k: int(v) for k, v in rows.items()}, ensure_ascii=False), **{k: int(v) for k, v in rows.items()})

    def run(self) -> list[Check]:
        for fn in (self.check_uniqueness, self.check_referential, self.check_dates, self.check_physiology,
                   self.check_coherence, self.check_pediatrics, self.check_beds, self.check_outcomes,
                   self.check_readmissions, self.check_leakage, self.check_missingness, self.check_seasonality,
                   self.check_targets):
            try:
                fn()
            except Exception as exc:  # a crashing check is reported as failed, never silently skipped
                self.add("Errores", fn.__name__, False, f"{type(exc).__name__}: {exc}")
        return self.results


def _py(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    return v


def run_validation(data_dir, leakage_sample: int = 300) -> list[Check]:
    return DatasetValidator(data_dir, leakage_sample).run()


def write_validation_report(results: list[Check], data_dir, out_md, out_json=None) -> dict:
    data_dir = Path(data_dir)
    meta = pd.read_csv(data_dir / rel_path("dataset_metadata"))
    meta = dict(zip(meta["key"], meta["value"]))
    n_pass = sum(r.passed for r in results)
    lines = [
        "# Reporte de validación del dataset sintético Medihelp", "",
        f"> {meta.get('disclaimer', 'Datos sintéticos.')}", "",
        f"- Dataset: `{meta.get('dataset_name')}` — directorio `{data_dir.name}/`",
        f"- Generado: {meta.get('generated_at')} — semilla {meta.get('seed')} — hash de configuración `{meta.get('config_hash')}`",
        f"- Validado: {datetime.now():%Y-%m-%d %H:%M}",
        f"- Resultado: **{n_pass}/{len(results)} verificaciones superadas**", "",
    ]
    cats = []
    for r in results:
        if r.category not in cats:
            cats.append(r.category)
    for c in cats:
        lines += [f"## {c}", "", "| Verificación | Estado | Detalle |", "|---|---|---|"]
        for r in results:
            if r.category == c:
                lines.append(f"| {r.name} | {'✅ OK' if r.passed else '❌ FALLA'} | {r.detail.replace('|', '/')} |")
        lines.append("")
    Path(out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(out_md).write_text("\n".join(lines), encoding="utf-8")
    payload = {"passed": n_pass, "total": len(results), "results": [asdict(r) for r in results]}
    if out_json:
        Path(out_json).write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return payload
