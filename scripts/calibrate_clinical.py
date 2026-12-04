"""Calibration helper: samples encounters from ClinicalStateEngine without capacity constraints and
summarises hospitalisation, LOS, unit need, deterioration, mortality and bed-hours demand per unit."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medihelp.catalogs.clinical import FAMILY_KEYS, family_by_key  # noqa: E402
from medihelp.config import load_config  # noqa: E402
from medihelp.synth.clinical_state import ClinicalStateEngine  # noqa: E402
from medihelp.synth.population import PatientPool  # noqa: E402


def main(n: int = 4000, config: str = "configs/demo.yaml") -> pd.DataFrame:
    cfg = load_config(config)
    rng = np.random.default_rng(1)
    pool = PatientPool(cfg | {"scale": {**cfg["scale"], "n_patients": n}}, rng)
    eng = ClinicalStateEngine(cfg, rng)
    props = np.array([cfg["clinical"]["family_proportions"][f] for f in FAMILY_KEYS])
    props /= props.sum()
    from datetime import datetime
    rows = []
    for _ in range(n):
        fam = FAMILY_KEYS[rng.choice(len(FAMILY_KEYS), p=props)]
        i = pool.create(family_by_key(fam), datetime(2025, 3, 1))
        age = pool.age_at(i, datetime(2025, 3, 1))
        atype = rng.choice(["Urgencias", "Programada", "Remisión"], p=[0.78, 0.14, 0.08])
        e = eng.build(fam, age, bool(pool.sex_female[i]), pool.comorb[i], float(pool.frailty[i]), str(atype))
        hosp = e.hosp_required or e.social_admission
        bed_h = {}
        for p in e.plan:
            bed_h[p["unit"]] = bed_h.get(p["unit"], 0) + p["end"] - p["start"]
        rows.append({"family": fam, "age": age, "hosp": hosp, "los": e.los_total_h, "unit": e.required_unit,
                     "s0": e.s0, "det": e.det_time is not None, "died": e.death_time is not None,
                     "icu_t": e.icu_transfer_planned, **{f"bh_{k}": v for k, v in bed_h.items()}})
    df = pd.DataFrame(rows)
    h = df[df.hosp]
    print("hosp rate", round(df.hosp.mean(), 3), "| LOS median/mean (h)", round(h.los.median(), 1), round(h.los.mean(), 1))
    print("death", round(h.died.mean(), 3), "| det", round(h.det.mean(), 3), "| icu transfer", round(h.icu_t.mean(), 3))
    print("unit need:", h.unit.value_counts(normalize=True).round(3).to_dict())
    print("death by family:", h.groupby("family").died.mean().round(3).to_dict())
    print("LOS median by family:", h.groupby("family").los.median().round(0).to_dict())
    bh = df.filter(like="bh_").sum() / n
    print("bed-hours per encounter by unit:", bh.round(1).to_dict())
    return df


if __name__ == "__main__":
    main()
