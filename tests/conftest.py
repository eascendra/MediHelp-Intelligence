import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("MEDIHELP_DISABLE_MLFLOW", "1")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from medihelp.config import load_config  # noqa: E402

SMALL = {"scale.n_patients": 180, "scale.n_admissions": 300, "scale.batch_size": 700, "scale.write_parquet": True,
         "period.start_date": "2025-01-01", "period.end_date": "2025-04-30", "project.seed": 777}


def small_config(out_dir, **extra):
    ov = dict(SMALL)
    ov["project.output_dir"] = str(out_dir)
    ov.update(extra)
    return load_config(ROOT / "configs" / "demo.yaml", ov)


@pytest.fixture(scope="session")
def small_data(tmp_path_factory):
    from medihelp.synth.engine import generate
    out = tmp_path_factory.mktemp("medihelp_small")
    meta = generate(small_config(out), out, verbose=False)
    return out, meta


@pytest.fixture(scope="session")
def validation_results(small_data):
    from medihelp.validation import run_validation
    return run_validation(small_data[0], leakage_sample=200)


@pytest.fixture(scope="session")
def trained(small_data, tmp_path_factory):
    from medihelp.ml.train import train_all
    data = small_data[0]
    models = tmp_path_factory.mktemp("models")
    reports = tmp_path_factory.mktemp("reports")
    res = train_all(data, models, reports, verbose=False, fast=True,
                    tasks=["hospitalization_required", "length_of_stay_hours", "clinically_required_unit",
                           "discharge_within_24h", "deterioration_within_24h", "daily_admissions", "future_bed_occupancy"])
    return data, models, reports, res
