"""Model behaviour tests: training produces real metrics, sane predictions, uncertainty, routing, registry,
feedback, drift, survival, temporal models and retraining."""
import numpy as np
import pandas as pd

from medihelp.features import ADMISSION_CATEGORICAL, ADMISSION_NUMERIC
from medihelp.ml.common import concordance_index, load_admission_dataset, load_snapshot_dataset
from medihelp.ml.drift import DriftDetector
from medihelp.ml.feedback import FeedbackEngine
from medihelp.ml.registry import ModelRegistry
from medihelp.ml.retraining import IncrementalLearner, RetrainingEngine
from medihelp.ml.router import MedihelpOrchestrator
from medihelp.ml.survival import WeibullAFT


def test_training_reports_real_metrics(trained):
    _, _, reports, res = trained
    t = res["tasks"]
    h = t["hospitalization_required"]["test_metrics"]
    assert 0.5 < h["roc_auc"] <= 1.0 and 0 <= h["brier"] < 0.25
    los = t["length_of_stay_hours"]["test_metrics"]
    assert los["mae_h"] > 0 and 0 <= los["interval_coverage_80"] <= 1
    assert t["clinically_required_unit"]["test_metrics"]["accuracy"] > 0.3
    assert t["daily_admissions"]["test_metrics"]["mae"] >= 0
    assert set(t["future_bed_occupancy"]["horizons"]) == {"h1", "h2", "h3"}
    assert (reports / "model_metrics.json").exists()
    assert "survival" in t["length_of_stay_hours"] and t["length_of_stay_hours"]["survival"]["weibull_aft"]["c_index"] > 0.5


def test_orchestrator_predictions_are_sane(trained):
    data, models, _, _ = trained
    orch = MedihelpOrchestrator(ModelRegistry(models, None, use_mlflow=False))
    cons = pd.read_csv(data / "consolidated" / "admissions_consolidated.csv")
    row = cons.iloc[-1].to_dict()
    out = orch.predict(row, "admission")
    assert "disclaimer" in out and "consejo médico" in out["disclaimer"]
    r = out["results"]
    assert 0 <= r["hospitalization_required"]["probability"] <= 1
    los = r["length_of_stay_hours"]
    assert los["lower"] <= los["prediction"] <= los["upper"]
    assert abs(sum(r["clinically_required_unit"]["distribution"].values()) - 1) < 1e-6
    assert r["hospitalization_required"]["model_version"].startswith("hospitalization_required-v")
    row2 = dict(row, v_spo2=np.nan, v_fc=np.nan, n_labs_available=0)
    w = orch.predict(row2, "admission")["warnings"]
    assert any("signos vitales" in x for x in w) and any("laboratorio" in x for x in w)


def test_model_behaviour_severity_increases_risk(trained):
    data, models, _, _ = trained
    reg = ModelRegistry(models, None, use_mlflow=False)
    m = reg.load("hospitalization_required")
    cons = pd.read_csv(data / "consolidated" / "admissions_consolidated.csv")
    base = cons[cons["age_years"] >= 18].head(60).copy()
    sick, well = base.copy(), base.copy()
    sick[["triage_level", "v_spo2", "v_fc", "v_pas", "v_fr", "ews_score", "arrival_mode"]] = [1, 84, 128, 86, 30, 11, "Ambulancia"]
    well[["triage_level", "v_spo2", "v_fc", "v_pas", "v_fr", "ews_score", "arrival_mode"]] = [5, 98, 76, 122, 15, 0, "Propios medios"]
    sick["admission_type"] = well["admission_type"] = "Urgencias"
    assert m.predict_proba(sick).mean() > m.predict_proba(well).mean()


def test_registry_versioning_and_promotion(tmp_path):
    reg = ModelRegistry(tmp_path, None, use_mlflow=False)
    v1 = reg.register("demo", {"w": 1}, {"auc": 0.7}, "lr", 10, primary_metric="auc")
    v2 = reg.register("demo", {"w": 2}, {"auc": 0.8}, "rf", 10, stage="staging", primary_metric="auc")
    assert reg.production_version("demo") == v1
    reg.promote("demo", v2)
    assert reg.production_version("demo") == v2 and reg.load("demo") == {"w": 2}
    assert set(reg.table()["stage"]) == {"archived", "production"}


def test_feedback_engine_roundtrip(small_data, tmp_path):
    import shutil
    d = tmp_path / "d"
    shutil.copytree(small_data[0], d)
    fe = FeedbackEngine(d)
    pid = fe.log_prediction("ADM-0000001", "PAC-0000001", "hospitalization_required", 1, 0.8, model_version="x-v001")
    fid = fe.record(pid, "ADM-0000001", "hospitalization_required", 1, 0, "incorrecta", "Gestor de camas", 2, "test")
    assert fid.startswith("FBK-APP")
    s = fe.summary()
    assert ((s["source"] == "app") & (s["target"] == "hospitalization_required")).any()
    corr = fe.validated_corrections("hospitalization_required")
    assert "ADM-0000001" in set(corr["admission_id"])
    al = pd.read_csv(d / "raw" / "alerts.csv")
    assert fe.update_alert(al["alert_id"].iloc[0], "atendida")


def test_drift_detector_flags_shift(small_data):
    df = load_admission_dataset(small_data[0])
    det = DriftDetector(df, ADMISSION_NUMERIC, ADMISSION_CATEGORICAL)
    same = det.summary(df)
    shifted = df.copy()
    shifted["v_spo2"] = shifted["v_spo2"] - 10
    shifted["age_years"] = shifted["age_years"] + 25
    rep = det.feature_report(shifted).set_index("feature")
    assert not same["drift_detected"]
    assert rep.loc["v_spo2", "level"] == "alto" and rep.loc["age_years", "level"] in ("alto", "moderado")


def test_survival_and_cindex(small_data):
    snap = load_snapshot_dataset(small_data[0])
    w = WeibullAFT("snapshot").fit(snap, "remaining_duration_hours", "remaining_event_observed")
    ev = w.evaluate(snap, "remaining_duration_hours", "remaining_event_observed")
    assert ev["c_index"] > 0.55 and ev["converged"]
    t = np.array([1, 2, 3, 4.0])
    assert concordance_index(t, t, np.ones(4)) == 1.0
    assert concordance_index(t, -t, np.ones(4)) == 0.0


def test_retraining_champion_challenger(trained):
    data, models, _, _ = trained
    reg = ModelRegistry(models, data_dir=None, use_mlflow=False)
    before = reg.production_version("hospitalization_required")
    r = RetrainingEngine(data, models, reg).retrain("hospitalization_required", fast=True)
    assert r["challenger_version"] != before and "roc_auc" in r["challenger"]
    assert (reg.production_version("hospitalization_required") == r["challenger_version"]) == r["promoted"]


def test_incremental_learning_sklearn_backend(small_data):
    df = load_admission_dataset(small_data[0])
    df = df[df["hospitalization_required"].notna()]
    out = IncrementalLearner(backend="sklearn").run(df)
    assert len(out) >= 3 and out["n"].sum() == len(df)
    assert out["auc_prequential_cumulative"].dropna().iloc[-1] > 0.5
