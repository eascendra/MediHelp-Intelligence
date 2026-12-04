"""Print headline realism statistics of a generated dataset: python scripts/quick_stats.py [data_dir]"""
import sys

import pandas as pd

d = (sys.argv[1] if len(sys.argv) > 1 else "data").rstrip("/\\") + "/"
a = pd.read_csv(d + "raw/admissions.csv")
o = pd.read_csv(d + "ground_truth/admission_outcomes.csv")
occ = pd.read_csv(d + "raw/bed_occupancy.csv")
h = o.merge(a[["admission_id", "was_hospitalized", "clinical_family", "wait_for_bed_hours", "predicted_unit", "actual_unit"]],
            on="admission_id")
hh = h[h.was_hospitalized]
print("patients", a.patient_id.nunique(), "| admissions", len(a), "| hospitalized", round(a.was_hospitalized.mean(), 3))
print("in-hospital death (hosp)", round(hh.died.mean(), 3))
print("LOS true median/mean (h)", round(hh.los_hours_true.median(), 1), round(hh.los_hours_true.mean(), 1))
print("wait for bed median/mean/p90 (h)", round(hh.wait_for_bed_hours.median(), 2), round(hh.wait_for_bed_hours.mean(), 2),
      round(hh.wait_for_bed_hours.quantile(0.9), 2))
print("required unit", o.clinically_required_unit.value_counts().to_dict())
print("actual unit", a.actual_unit.value_counts().to_dict())
print("triage predicted==required", round((h.predicted_unit == h.clinically_required_unit).mean(), 3))
print("mean occupancy by unit", occ.groupby("unit").occupancy_rate.mean().round(2).to_dict())
print("deterioration", round(o.deterioration_time.notna().mean(), 3), "| ICU transfer", round(o.icu_transfer_time.notna().mean(), 3),
      "| complication", round(o.complication.notna().mean(), 3))
lab = pd.read_csv(d + "ground_truth/labels_admission.csv")
print("readmission_30d rate", round(lab.readmission_within_30d.mean(), 3), "known n", int(lab.readmission_within_30d.notna().sum()))
s = pd.read_csv(d + "ground_truth/labels_stay_snapshots.csv")
print("snapshot label rates", s[["discharge_within_24h", "deterioration_within_24h", "icu_transfer_within_24h"]].mean().round(3).to_dict())
print("alerts", pd.read_csv(d + "raw/alerts.csv").alert_type.value_counts().to_dict())
