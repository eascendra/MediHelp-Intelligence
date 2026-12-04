"""Medihelp Capacity Intelligence — Streamlit prototype (100% synthetic data, decision support only).

Run:  .\\.venv\\Scripts\\python -m streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

st.set_page_config(page_title="Medihelp Capacity Intelligence", page_icon="🏥", layout="wide",
                   initial_sidebar_state="expanded")

import common  # noqa: E402
from views import (alerts, beds, dashboard, evolution, feedback, generator, models, new_patient,  # noqa: E402
                   prediction)

common.setup_page()

PAGES = {
    "Dashboard": dashboard.render,
    "Nuevo paciente": new_patient.render,
    "Predicción": prediction.render,
    "Evolución del paciente": evolution.render,
    "Gestión de camas": beds.render,
    "Alertas": alerts.render,
    "Feedback": feedback.render,
    "Modelos": models.render,
    "Generador de datos": generator.render,
}

with st.sidebar:
    st.markdown("<div class='mh-brand'>Medihelp<small>Capacity Intelligence</small></div>", unsafe_allow_html=True)
    st.write("")
    page = st.radio("Navegación", list(PAGES), key="nav", label_visibility="collapsed")
    st.divider()
    st.caption(f"Datos: `{common.DATA_DIR.name}/` · Modelos: `{common.MODELS_DIR.name}/`")
    st.caption("Datos 100% sintéticos · Bolívar (referencia simulada) · Prototipo de apoyo a la decisión, no consejo médico.")

if not common.data_ready() and page != "Generador de datos":
    common.header("Configuración", "No hay datos generados")
    st.warning("No se encontró el dataset. Genere los datos desde **Generador de datos** o con "
               "`.\\.venv\\Scripts\\medihelp generate --config configs/demo.yaml`.")
    st.stop()

PAGES[page]()
