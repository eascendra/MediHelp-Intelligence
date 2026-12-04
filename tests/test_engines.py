"""Unit tests of the individual engines."""
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from medihelp.catalogs.clinical import COMORBIDITIES, FAMILIES, family_by_key
from medihelp.config import load_config
from medihelp.ml.capacity import BedAssignmentOptimizer
from medihelp.synth.clinical_state import ClinicalStateEngine, early_warning_score
from medihelp.synth.missingness import MissingnessEngine
from medihelp.synth.resources import BedManager, DischargeEngine
from medihelp.synth.temporal import TemporalEngine, easter_sunday

from .conftest import ROOT

CFG = load_config(ROOT / "configs" / "demo.yaml")


def test_twelve_clinical_families_complete():
    assert len(FAMILIES) == 12
    for f in FAMILIES:
        for k in ("diagnoses", "symptoms", "vital_fx", "lab_fx", "complications", "treatments", "care_needs", "procedures"):
            assert f[k] is not None, (f["key"], k)
        assert len(f["diagnoses"]) >= 6
        assert all(d["icd10"] for d in f["diagnoses"])


def test_temporal_engine():
    assert easter_sunday(2025) == date(2025, 4, 20)
    te = TemporalEngine(CFG, np.random.default_rng(0))
    outbreak = te.day_profile(date(2025, 3, 20))["family_mix"]
    normal = te.day_profile(date(2025, 2, 10))["family_mix"]
    i = [f["key"] for f in FAMILIES].index("infeccioso")
    assert outbreak[i] > normal[i] * 1.4
    assert "brote_dengue_simulado" in te.day_profile(date(2025, 3, 20))["events"]
    te.calibrate(875)
    tot = sum(te.expected_arrivals(d) for d in te.days)
    assert abs(tot - 875) < 1e-6
    hours = [te.sample_arrival_hour("otro", False, False) for _ in range(2000)]
    assert np.mean([(8 <= h < 20) for h in hours]) > 0.55
    prog = [te.sample_arrival_hour("oncologico", True, False) for _ in range(300)]
    assert max(prog) < 15


def _build(eng, fam, age, female, adm_type="Urgencias", n_com=0):
    com = np.zeros(len(COMORBIDITIES), dtype=bool)
    com[:n_com] = True
    return eng.build(fam, age, female, com, 1.0, adm_type)


def test_clinical_engine_physiology_and_coherence():
    eng = ClinicalStateEngine(CFG, np.random.default_rng(1))
    sepsis_lac, other_lac, kid_hr, adult_hr = [], [], [], []
    for _ in range(250):
        e = _build(eng, "infeccioso", 60, False)
        lac = eng.true_lab(e, "lactato", np.array([1.0]))[0]
        (sepsis_lac if e.dx["icd10"] == "A41.9" else other_lac).append(lac)
        v = eng.true_vitals(e, np.linspace(0, 48, 10))
        assert (v["pad"] < v["pas"]).all()
        assert v["spo2"].max() <= 100 and v["glasgow"].min() >= 3 and v["glasgow"].max() <= 15
    for _ in range(150):
        kid_hr.append(eng.true_vitals(_build(eng, "pediatrico", 0.5, True), np.array([1.0]))["fc"][0])
        adult_hr.append(eng.true_vitals(_build(eng, "otro", 45, True), np.array([1.0]))["fc"][0])
    assert np.median(sepsis_lac) > np.median(other_lac)
    assert np.mean(kid_hr) > np.mean(adult_hr) + 20


def test_soft_unit_rules_not_deterministic():
    eng = ClinicalStateEngine(CFG, np.random.default_rng(2))
    units = [_build(eng, "cardiovascular", 70, False, n_com=2).required_unit for _ in range(300)]
    assert len(set(units)) >= 3  # same family/age yields several units (probabilistic, not disease=ICU)
    peds = [_build(eng, "pediatrico", 3, True) for _ in range(200)]
    assert all(e.required_unit in ("Observación", "Pediatría") for e in peds)
    ob = [_build(eng, "obstetrico", 28, True) for _ in range(200)]
    assert all(e.required_unit in ("Observación", "Obstetricia", "Cuidados intermedios", "UCI adultos") for e in ob)


def test_plan_segments_contiguous_and_consistent():
    eng = ClinicalStateEngine(CFG, np.random.default_rng(3))
    for _ in range(400):
        e = _build(eng, ["neurologico", "respiratorio", "trauma", "oncologico"][_ % 4], 65, bool(_ % 2), n_com=_ % 4)
        for a, b in zip(e.plan, e.plan[1:]):
            assert abs(a["end"] - b["start"]) < 1e-9
        assert all(p["end"] > p["start"] for p in e.plan)
        if e.death_time is not None:
            assert e.disposition == "Fallecido" and abs(e.death_time - e.plan[-1]["end"]) < 1e-9


def test_missingness_mnar_and_mar():
    m = MissingnessEngine(CFG, np.random.default_rng(4))
    n = 20000
    vals = np.r_[np.full(n // 2, 36.8), np.full(n // 2, 39.5)]
    zeros, false = np.zeros(n), np.zeros(n, dtype=bool)
    miss, reasons, _ = m.vitals("temp", vals, np.full(n, 12), false, false, false, zeros)
    assert miss[: n // 2].mean() > miss[n // 2:].mean() + 0.05  # MNAR: normal temperature charted less
    night, _, _ = m.vitals("fc", np.full(n, 80.0), np.full(n, 2), false, false, false, zeros)
    day, _, _ = m.vitals("fc", np.full(n, 80.0), np.full(n, 12), false, false, false, zeros)
    assert night.mean() > day.mean()  # MAR: night shift
    assert set(reasons[miss]) <= {"MCAR_perdida_aleatoria", "MAR_turno_o_baja_agudeza", "MNAR_valor_normal_no_registrado"}


def test_bed_manager_state_machine():
    bm = BedManager(CFG)
    bid = bm.free_bed("UCI adultos")
    t = datetime(2025, 1, 1)
    bm.occupy(bid, "ADM-1", t)
    with pytest.raises(AssertionError):
        bm.occupy(bid, "ADM-2", t)
    assert bm.counts("UCI adultos")["ocupada"] == 1
    bm.release(bid, t)
    assert bm.beds[bid]["state"] == "limpieza"
    bm.ready(bid, t)
    assert bm.free_bed("UCI adultos") is not None
    total = sum(bm.counts("UCI adultos").values())
    assert total == CFG["hospital"]["bed_capacity"]["UCI adultos"]


def test_discharge_engine_rounds_and_weekend():
    de = DischargeEngine(CFG, np.random.default_rng(5))
    night_ready = datetime(2025, 3, 4, 2, 0)  # Tuesday 02:00
    order, dep, delay = de.discharge_times(night_ready, False, "Casa", "Contributivo")
    assert order.hour >= CFG["operations"]["rounds_start_hour"] and dep > order and delay > 0
    cs, ce = de.cleaning("UCI adultos", dep)
    assert ce > cs >= dep


def test_early_warning_score():
    assert early_warning_score(75, 16, 120, 36.8, 98, 15)[0] == 0
    assert early_warning_score(135, 28, 85, 39.5, 88, 12)[0] >= 12
    assert early_warning_score(np.nan, 16, np.nan, 36.8, 98, 15)[1] == 4


def test_bed_assignment_optimizer():
    opt = BedAssignmentOptimizer()
    free = pd.DataFrame({"bed_id": ["UCI-001", "HGN-001", "PED-001"], "unit": ["UCI adultos", "Hospitalización general", "Pediatría"]})
    pats = [{"id": "child", "required_unit": "Pediatría", "age_years": 6, "sex": "M", "priority": 2},
            {"id": "icu", "required_unit": "UCI adultos", "age_years": 70, "sex": "F", "priority": 3},
            {"id": "male_obst", "required_unit": "Obstetricia", "age_years": 30, "sex": "M", "priority": 1}]
    rec = opt.recommend(pats, free).set_index("patient")
    assert rec.loc["child", "bed_id"] == "PED-001"
    assert rec.loc["icu", "bed_id"] == "UCI-001"
    assert opt.cost({"required_unit": "Hospitalización general", "age_years": 8}, "UCI adultos")[0] >= opt.FORBIDDEN
