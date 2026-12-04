"""Shared helpers for the Streamlit app: paths, cached loaders, styling, feature building from forms."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from medihelp import DISCLAIMER  # noqa: E402
from medihelp.catalogs.clinical import COMORBIDITIES, FAMILIES, LABS, VITALS, age_group  # noqa: E402
from medihelp.features import admission_features, comorbidity_burden, prepare_series  # noqa: E402
from medihelp.schema import rel_path  # noqa: E402

DATA_DIR = Path(os.environ.get("MEDIHELP_DATA_DIR", ROOT / "data"))
MODELS_DIR = Path(os.environ.get("MEDIHELP_MODELS_DIR", ROOT / "models"))
REPORTS_DIR = ROOT / "reports"

INK, TEAL, SAND, CORAL, AMBER, GREEN, SLATE = "#10242B", "#0E7C7B", "#F6F4EF", "#E4572E", "#E9A23B", "#3A8D5D", "#5B6B70"
PALETTE = [TEAL, "#1F4E5F", AMBER, CORAL, "#7A9E7E", "#8C6A5D", "#4A7C9D", "#B5838D", "#6D597A", "#9C8F6A", "#3D5A80", "#C47F5A"]
STATE_COLORS = {"ocupada": CORAL, "limpieza": AMBER, "mantenimiento": SLATE, "disponible": GREEN}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@300;400;500;600&family=Instrument+Serif:ital@0;1&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, p, li, label, .stSelectbox, .stTextInput { font-family: 'IBM Plex Sans', sans-serif; }
h1, h2, h3 { font-family: 'Instrument Serif', serif !important; font-weight: 400 !important; letter-spacing: -0.01em; color: #10242B; }
h1 { font-size: 2.6rem !important; }
.block-container { padding-top: 2.2rem; max-width: 1350px; }
[data-testid="stSidebar"] { background: #10242B; }
[data-testid="stSidebar"] * { color: #E8E4DA !important; }
[data-testid="stSidebar"] .stRadio label { font-size: 0.95rem; padding: 2px 0; }
.mh-brand { font-family: 'Instrument Serif', serif; font-size: 2rem; line-height: 1; color: #F6F4EF; }
.mh-brand small { display:block; font-family:'IBM Plex Mono', monospace; font-size: .68rem; letter-spacing:.18em; color:#7FC4C2; margin-top:.4rem; text-transform: uppercase;}
.mh-eyebrow { font-family:'IBM Plex Mono', monospace; font-size:.72rem; letter-spacing:.2em; text-transform:uppercase; color:#0E7C7B; margin-bottom:-.6rem; }
.mh-card { background:#FFFFFF; border:1px solid #E2DCCF; border-left:4px solid #0E7C7B; border-radius:6px; padding:14px 16px 12px; height:100%;
           animation: mhfade .5s ease both; }
.mh-card.alert { border-left-color:#E4572E; } .mh-card.warn { border-left-color:#E9A23B; } .mh-card.ok { border-left-color:#3A8D5D; }
.mh-card .lbl { font-size:.74rem; text-transform:uppercase; letter-spacing:.08em; color:#5B6B70; }
.mh-card .val { font-family:'IBM Plex Mono', monospace; font-size:1.65rem; font-weight:500; color:#10242B; margin-top:2px; }
.mh-card .sub { font-size:.78rem; color:#5B6B70; margin-top:2px; }
.mh-disclaimer { background:#FFF6E8; border:1px solid #F0D3A1; color:#6B4A12; padding:8px 12px; border-radius:6px; font-size:.82rem; }
.mh-bed { display:inline-block; width:86px; margin:3px; padding:6px 6px; border-radius:5px; font-family:'IBM Plex Mono', monospace;
          font-size:.68rem; color:#fff; line-height:1.25; vertical-align:top; box-shadow: 0 1px 0 rgba(0,0,0,.08);}
.mh-bed b { font-size:.74rem; }
.mh-unit { font-family:'Instrument Serif', serif; font-size:1.25rem; margin: 8px 0 2px; }
.mh-pill { display:inline-block; padding:1px 8px; border-radius:20px; font-size:.72rem; font-family:'IBM Plex Mono', monospace; }
@keyframes mhfade { from { opacity:0; transform: translateY(6px);} to {opacity:1; transform:none;} }
div[data-testid="stMetricValue"] { font-family:'IBM Plex Mono', monospace; }
</style>
"""


def setup_page() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def header(eyebrow: str, title: str, subtitle: str = "") -> None:
    st.markdown(f"<div class='mh-eyebrow'>{eyebrow}</div>", unsafe_allow_html=True)
    st.title(title)
    if subtitle:
        st.caption(subtitle)


def disclaimer() -> None:
    st.markdown(f"<div class='mh-disclaimer'>⚠️ {DISCLAIMER}</div>", unsafe_allow_html=True)


def card(label: str, value, sub: str = "", kind: str = "") -> str:
    return f"<div class='mh-card {kind}'><div class='lbl'>{label}</div><div class='val'>{value}</div><div class='sub'>{sub}</div></div>"


def cards(items: list[tuple]) -> None:
    cols = st.columns(len(items))
    for c, it in zip(cols, items):
        c.markdown(card(*it), unsafe_allow_html=True)


def plot_style(fig, height: int = 320):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="#FFFFFF", font=dict(family="IBM Plex Sans", color=INK, size=12),
                      legend=dict(orientation="h", y=-0.2), colorway=PALETTE)
    fig.update_xaxes(gridcolor="#EEE9DF")
    fig.update_yaxes(gridcolor="#EEE9DF")
    return fig


def data_ready() -> bool:
    return (DATA_DIR / rel_path("admissions")).exists()


def models_ready() -> bool:
    return (MODELS_DIR / "registry.json").exists()


@st.cache_data(show_spinner=False)
def load(table: str, parse_dates: tuple = (), _mtime: float = 0.0) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / rel_path(table), low_memory=False, parse_dates=list(parse_dates))


def table(name: str, parse_dates: tuple = ()) -> pd.DataFrame:
    p = DATA_DIR / rel_path(name)
    return load(name, parse_dates, p.stat().st_mtime if p.exists() else 0.0)


@st.cache_resource(show_spinner=False)
def registry(_mtime: float = 0.0):
    from medihelp.ml.registry import ModelRegistry
    return ModelRegistry(MODELS_DIR, DATA_DIR, use_mlflow=False)


def get_registry():
    p = MODELS_DIR / "registry.json"
    return registry(p.stat().st_mtime if p.exists() else 0.0)


def orchestrator():
    from medihelp.ml.router import MedihelpOrchestrator
    return MedihelpOrchestrator(get_registry())


@st.cache_resource(show_spinner=False)
def hospital_state(_mtime: float = 0.0):
    from medihelp.ml.capacity import HospitalState
    return HospitalState(DATA_DIR)


def get_hospital_state():
    p = DATA_DIR / rel_path("hospital_stays")
    return hospital_state(p.stat().st_mtime)


def feedback_engine():
    from medihelp.ml.feedback import FeedbackEngine
    return FeedbackEngine(DATA_DIR)


def family_options() -> dict:
    return {f["key"]: f["name"] for f in FAMILIES}


def diagnoses_for(family_key: str) -> list[tuple[str, str]]:
    f = next(f for f in FAMILIES if f["key"] == family_key)
    return [(d["icd10"], d["name"]) for d in f["diagnoses"]]


def symptoms_for(family_key: str) -> list[str]:
    return next(f for f in FAMILIES if f["key"] == family_key)["symptoms"]


def build_admission_features(form: dict, context: dict) -> dict:
    """Converts a 'Nuevo paciente' form into the exact admission feature row used for training (same code path)."""
    age = float(form["age_years"])
    flags = {c["code"]: (c["code"] in form.get("comorbidities", [])) for c in COMORBIDITIES}
    static = {
        "age_years": age, "sex_female": int(form["sex"] == "F"), "is_pediatric": int(age < 18),
        "triage_level": np.nan if form["admission_type"] == "Programada" else float(form["triage_level"]),
        "distance_km_sim": float(form.get("distance_km", 10)), "socioeconomic_stratum": int(form.get("stratum", 2)),
        "n_comorbidities": int(sum(flags.values())), "comorbidity_burden": comorbidity_burden(flags),
        **{f"cm_{k}": int(v) for k, v in flags.items()},
        "prior_admissions": int(form.get("prior_admissions", 0)), "prior_admissions_365d": int(form.get("prior_admissions_365d", 0)),
        "days_since_last_discharge": form.get("days_since_last_discharge") if form.get("prior_admissions") else np.nan,
        "last_los_hours": form.get("last_los_hours") if form.get("prior_admissions") else np.nan,
        "prior_icu_count": int(form.get("prior_icu_count", 0)),
        "arrival_hour": int(form["arrival_hour"]), "arrival_weekday": int(form["arrival_weekday"]),
        "arrival_month": int(form["arrival_month"]), "is_weekend": int(form["arrival_weekday"] >= 5),
        "is_holiday": int(form.get("is_holiday", False)), "is_night": int(form["arrival_hour"] < 7 or form["arrival_hour"] >= 19),
        "demand_multiplier": float(context.get("demand_multiplier", 1.0)), "active_event": int(context.get("active_event", 0)),
        "occupancy_at_arrival": float(context.get("occupancy", np.nan)), "icu_occupancy_at_arrival": float(context.get("icu_occupancy", np.nan)),
        "waiting_at_arrival": int(context.get("waiting", 0)),
        "weight_kg": form.get("weight_kg") or np.nan, "height_cm": form.get("height_cm") or np.nan,
        "bmi": form.get("bmi") or np.nan, "sex": form["sex"], "age_group": age_group(age),
        "insurance_regime": form["insurance_regime"], "zone": form["zone"], "admission_type": form["admission_type"],
        "arrival_mode": form["arrival_mode"], "clinical_family": form["clinical_family"], "primary_icd10": form["primary_icd10"],
        "chief_complaint": form["chief_complaint"],
    }
    vit = {k: (np.array([0.5]), np.array([0.6]), np.array([float(v)])) for k, v in form.get("vitals", {}).items()
           if v is not None and not (isinstance(v, float) and np.isnan(v))}
    labs = {k: (np.array([0.5]), np.array([1.5]), np.array([float(v)])) for k, v in form.get("labs", {}).items()
            if v is not None and not (isinstance(v, float) and np.isnan(v))}
    return admission_features(static, prepare_series(vit), prepare_series(labs), 3.0)


def current_context() -> dict:
    """Operational context at the latest snapshot of the dataset (known information)."""
    occ = table("bed_occupancy", ("snapshot_time",))
    last = occ[occ["snapshot_time"] == occ["snapshot_time"].max()]
    inp = last[last["unit"] != "Observación"]
    ctx = table("temporal_context")
    lc = ctx.iloc[-1]
    return {"occupancy": float(inp["beds_occupied"].sum() / max(1, inp["beds_total"].sum())),
            "icu_occupancy": float(last.loc[last["unit"] == "UCI adultos", "occupancy_rate"].mean()),
            "waiting": int(last["patients_waiting"].sum()), "demand_multiplier": float(lc["demand_multiplier"]),
            "active_event": int(isinstance(lc["active_events"], str) and len(lc["active_events"]) > 0),
            "snapshot_time": str(occ["snapshot_time"].max())}


def fmt_pct(x) -> str:
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}%"


def fmt_h(x) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:.0f} h ({x / 24:.1f} d)"


VITAL_DEFAULTS = {"fc": 88, "pas": 124, "pad": 76, "fr": 18, "temp": 37.0, "spo2": 96, "glasgow": 15, "dolor": 3}
LAB_DEFAULTS = {k: v["center"] for k, v in LABS.items()}
VITAL_SPECS = VITALS
