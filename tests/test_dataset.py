"""Dataset-level tests: files, integrity, dates, physiology, coherence, pediatrics, beds, outcomes,
readmissions, leakage, missingness and reproducibility."""
import hashlib

import pandas as pd
import pytest

from medihelp.schema import TABLES, rel_path

from .conftest import small_config


def _category(results, cat):
    return [r for r in results if r.category == cat]


def _assert_category(results, cat):
    rs = _category(results, cat)
    assert rs, f"no checks for {cat}"
    failed = [(r.name, r.detail) for r in rs if not r.passed]
    assert not failed, failed


def test_all_tables_exist_and_open(small_data):
    d, meta = small_data
    for t in TABLES:
        p = d / rel_path(t)
        assert p.exists(), t
        df = pd.read_csv(p, nrows=50, encoding="utf-8")
        assert list(df.columns), t
    for sub in ("raw", "observed", "ground_truth", "consolidated", "longitudinal", "metadata"):
        assert (d / sub).is_dir()
    assert (d / "consolidated" / "admissions_consolidated.parquet").exists()
    assert pd.read_parquet(d / "consolidated" / "admissions_consolidated.parquet").shape[0] == meta["rows"]["admissions_consolidated"]


def test_volume_targets(small_data):
    _, meta = small_data
    assert 240 <= meta["rows"]["admissions"] <= 380
    assert meta["rows"]["patients"] <= meta["rows"]["admissions"]
    assert meta["rows"]["patients"] >= 120


def test_no_execution_errors(validation_results):
    errs = [r for r in validation_results if r.category == "Errores"]
    assert not errs, [(r.name, r.detail) for r in errs]


@pytest.mark.parametrize("category", ["Unicidad", "Integridad referencial", "Consistencia temporal", "Rangos fisiológicos",
                                      "Coherencia diagnóstico-variables", "Pediatría", "Asignación de camas", "Reingresos",
                                      "Sin fuga de información", "Faltantes", "Objetivos ML"])
def test_validation_category(validation_results, category):
    _assert_category(validation_results, category)


def test_outcomes_core(validation_results):
    rs = {r.name: r for r in _category(validation_results, "Desenlaces")}
    assert rs["sin atenciones posteriores al fallecimiento"].passed
    assert rs["disposición Fallecido ⇔ died"].passed
    assert rs["pacientes con atenciones repetidas"].passed


def test_ground_truth_kept_separate(small_data):
    d, _ = small_data
    vit = pd.read_csv(d / rel_path("vitals"), nrows=5)
    assert "true_value" not in vit.columns
    cons = pd.read_csv(d / rel_path("admissions_consolidated"), nrows=5)
    for c in ("los_hours", "clinically_required_unit", "died", "readmission_within_30d", "severity_latent_admission", "actual_unit"):
        assert c not in cons.columns
    gt = pd.read_csv(d / rel_path("vitals_true"), nrows=5)
    assert "true_value" in gt.columns


def test_three_unit_notions_are_distinct(small_data):
    d, _ = small_data
    a = pd.read_csv(d / rel_path("admissions"))
    o = pd.read_csv(d / rel_path("admission_outcomes"))
    m = a.merge(o, on="admission_id")
    assert {"predicted_unit", "actual_unit"} <= set(a.columns)
    assert "clinically_required_unit" in o.columns
    assert (m["predicted_unit"] != m["clinically_required_unit"]).any()
    hosp = m[m["was_hospitalized"]]
    assert (hosp["predicted_unit"] == hosp["clinically_required_unit"]).any()


def test_missingness_columns_and_mechanisms(small_data):
    d, _ = small_data
    v = pd.read_csv(d / rel_path("vitals"))
    for c in ("is_missing", "missing_reason", "ordered", "available_at", "measurement_status"):
        assert c in v.columns
    lab = pd.read_csv(d / rel_path("lab_results"))
    reasons = pd.concat([v["missing_reason"], lab["missing_reason"]]).dropna().astype(str)
    for mech in ("MCAR", "MAR", "MNAR"):
        assert reasons.str.startswith(mech).any(), mech
    assert set(lab["measurement_status"]) >= {"resultado_disponible", "no_ordenado"}


def test_pediatric_and_obstetric_references(small_data):
    d, _ = small_data
    c = pd.read_csv(d / rel_path("admissions_consolidated"))
    kids = c[c["age_years"] < 5]["v_fc"].mean()
    adults = c[c["age_years"] >= 18]["v_fc"].mean()
    assert kids > adults  # age-specific heart-rate references
    ob = c[c["clinical_family"] == "obstetrico"]
    assert (ob["sex"] == "F").all()


def _hash(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_reproducibility_and_batching(tmp_path):
    """Same seed -> byte-identical tables, independently of the batch size; different seed -> different data."""
    from medihelp.synth.engine import generate
    ov = {"scale.n_admissions": 120, "scale.n_patients": 80, "period.end_date": "2025-02-28", "scale.write_parquet": False}
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    generate(small_config(a, **ov, **{"scale.batch_size": 5000}), a, verbose=False)
    generate(small_config(b, **ov, **{"scale.batch_size": 37}), b, verbose=False)
    generate(small_config(c, **ov, **{"project.seed": 778}), c, verbose=False)
    for t in ("admissions", "vitals", "lab_results", "admissions_consolidated", "hospital_stays"):
        assert _hash(a / rel_path(t)) == _hash(b / rel_path(t)), t
    assert _hash(a / rel_path("admissions")) != _hash(c / rel_path("admissions"))


def test_scale_configs_are_config_driven():
    from medihelp.config import load_config
    expected = {"scale_10k.yaml": 10_000, "scale_100k.yaml": 100_000, "scale_500k.yaml": 500_000, "scale_1m.yaml": 1_000_000}
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "configs"
    for name, n in expected.items():
        cfg = load_config(root / name)
        assert cfg["scale"]["n_admissions"] == n
        assert cfg["scale"]["batch_size"] >= 20_000
        assert sum(cfg["hospital"]["bed_capacity"].values()) > 100
        assert "clinical" in cfg and "missingness" in cfg  # inherited from base.yaml
