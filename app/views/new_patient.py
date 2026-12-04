from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

import common as C
from medihelp.catalogs.clinical import COMORBIDITIES, LABS, VITALS


def render() -> None:
    C.header("Ingreso", "Nuevo paciente", "Registro de un paciente hipotético para estimar sus necesidades. El IMC se calcula automáticamente.")
    st.info("Los datos ingresados aquí son hipotéticos y se almacenan localmente en `data/app/new_patients.csv`.", icon="ℹ️")
    fams = C.family_options()
    c1, c2, c3, c4 = st.columns(4)
    age = c1.number_input("Edad (años)", 0.0, 105.0, 58.0, 1.0)
    sex = c2.selectbox("Sexo", ["F", "M"], index=1)
    fam_key = c3.selectbox("Familia clínica", list(fams), format_func=lambda k: fams[k], index=list(fams).index("respiratorio"))
    dxs = C.diagnoses_for(fam_key)
    dx = c4.selectbox("Diagnóstico principal (CIE-10)", dxs, format_func=lambda d: f"{d[0]} · {d[1]}")
    if fam_key == "obstetrico" and (sex != "F" or not 14 <= age <= 48):
        st.warning("La familia obstétrica requiere paciente de sexo femenino entre 14 y 48 años.")
    if fam_key == "pediatrico" and age >= 18:
        st.warning("La familia pediátrica aplica a menores de 18 años.")
    c1, c2, c3, c4 = st.columns(4)
    atype = c1.selectbox("Tipo de atención", ["Urgencias", "Programada", "Remisión"])
    mode_opts = {"Urgencias": ["Propios medios", "Ambulancia"], "Programada": ["Programada (ingreso electivo)"],
                 "Remisión": ["Ambulancia (remisión)"]}[atype]
    mode = c2.selectbox("Modo de llegada", mode_opts)
    triage = c3.select_slider("Triage", options=[1, 2, 3, 4, 5], value=3, disabled=atype == "Programada")
    complaint = c4.selectbox("Motivo de consulta", C.symptoms_for(fam_key))
    c1, c2, c3, c4 = st.columns(4)
    insurance = c1.selectbox("Régimen", ["Contributivo", "Subsidiado", "Especial", "Particular"])
    zone = c2.selectbox("Zona de residencia", ["Urbana", "Rural"])
    stratum = c3.selectbox("Estrato (simulado)", [1, 2, 3, 4, 5, 6], index=1)
    dist = c4.number_input("Distancia a la sede (km)", 0.0, 500.0, 12.0)

    st.markdown("#### Antropometría")
    a1, a2, a3 = st.columns(3)
    w = a1.number_input("Peso (kg)", 0.0, 250.0, 72.0 if age >= 18 else max(3.0, 2.3 * age + 8), 0.5,
                        help="Deje 0 si no fue medido (faltante).")
    h = a2.number_input("Talla (cm)", 0.0, 220.0, 168.0 if age >= 18 else min(170.0, 75 + 6 * age), 0.5)
    bmi = round(w / (h / 100) ** 2, 1) if w > 0 and h > 0 else None
    cat = "—" if bmi is None else ("Bajo peso" if bmi < 18.5 else "Normal" if bmi < 25 else "Sobrepeso" if bmi < 30 else "Obesidad")
    a3.markdown(C.card("IMC (automático)", "—" if bmi is None else f"{bmi:.1f}", cat,
                       "warn" if bmi and (bmi >= 30 or bmi < 18.5) else "ok"), unsafe_allow_html=True)

    st.markdown("#### Comorbilidades e historia")
    com = st.multiselect("Comorbilidades crónicas", [c["code"] for c in COMORBIDITIES],
                         format_func=lambda k: next(c["name"] for c in COMORBIDITIES if c["code"] == k))
    h1, h2, h3, h4 = st.columns(4)
    prior = h1.number_input("Atenciones previas", 0, 50, 0)
    prior365 = h2.number_input("Atenciones previas (365 d)", 0, 50, 0)
    days_last = h3.number_input("Días desde último egreso", 0.0, 3650.0, 90.0, disabled=prior == 0)
    last_los = h4.number_input("Estancia previa (h)", 0.0, 3000.0, 96.0, disabled=prior == 0)

    st.markdown("#### Signos vitales (primeras 3 h)")
    vcols = st.columns(8)
    vitals = {}
    for col, (k, spec) in zip(vcols, VITALS.items()):
        lo, hi = spec["abs"]
        val = col.number_input(f"{k.upper()} ({spec['unit']})", float(lo), float(hi), float(C.VITAL_DEFAULTS[k]),
                               0.1 if k == "temp" else 1.0, key=f"np_v_{k}")
        vitals[k] = val
    miss_v = st.multiselect("Marcar signos vitales NO medidos (faltantes)", list(VITALS))
    for k in miss_v:
        vitals[k] = np.nan
    with st.expander("Laboratorios disponibles (opcional)"):
        sel = st.multiselect("Exámenes con resultado disponible", list(LABS), default=["hemoglobina", "leucocitos", "creatinina", "glucosa"],
                             format_func=lambda k: LABS[k]["name"])
        labs = {}
        lcols = st.columns(4)
        for i, k in enumerate(sel):
            lo, hi = LABS[k]["abs"]
            labs[k] = lcols[i % 4].number_input(f"{LABS[k]['name']} ({LABS[k]['unit']})", float(lo), float(hi),
                                                float(C.LAB_DEFAULTS[k]), key=f"np_l_{k}")
    now = datetime.now()
    form = {"age_years": age, "sex": sex, "clinical_family": fam_key, "primary_icd10": dx[0], "admission_type": atype,
            "arrival_mode": mode, "triage_level": triage, "chief_complaint": complaint, "insurance_regime": insurance,
            "zone": zone, "stratum": stratum, "distance_km": dist, "weight_kg": w or None, "height_cm": h or None, "bmi": bmi,
            "comorbidities": com, "prior_admissions": prior, "prior_admissions_365d": prior365,
            "days_since_last_discharge": days_last, "last_los_hours": last_los, "vitals": vitals, "labs": labs,
            "arrival_hour": now.hour, "arrival_weekday": now.weekday(), "arrival_month": now.month}
    st.write("")
    b1, b2 = st.columns([1, 3])
    if b1.button("Guardar y preparar predicción", type="primary"):
        ctx = C.current_context()
        feats = C.build_admission_features(form, ctx)
        pid = f"NUEVO-{now:%Y%m%d%H%M%S}"
        st.session_state["new_patient"] = {"id": pid, "form": form, "features": feats, "dx_name": dx[1]}
        out = C.DATA_DIR / "app" / "new_patients.csv"
        out.parent.mkdir(exist_ok=True)
        row = {"patient_ref": pid, "created_at": now.strftime("%Y-%m-%d %H:%M:%S"), **{k: v for k, v in feats.items()}}
        pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False, encoding="utf-8")
        b2.success(f"Paciente {pid} guardado. Abra **Predicción** → 'Paciente nuevo'.")
    if "new_patient" in st.session_state:
        with st.expander("Vector de variables generado (mismo código que el entrenamiento)"):
            st.dataframe(pd.DataFrame([st.session_state["new_patient"]["features"]]).T.rename(columns={0: "valor"}).astype(str))
    C.disclaimer()
