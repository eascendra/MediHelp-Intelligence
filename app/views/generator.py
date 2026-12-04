from __future__ import annotations

import io
import json
import zipfile
from datetime import date

import pandas as pd
import plotly.express as px
import streamlit as st
import yaml

import common as C
from medihelp.config import CONFIG_DIR, load_config

SANDBOX = C.ROOT / "data_sandbox"


def render() -> None:
    C.header("Simulación", "Generador de datos", "Genere datasets sintéticos longitudinales configurables (YAML) y valídelos.")
    base = load_config(CONFIG_DIR / "demo.yaml")
    st.markdown("##### Parámetros principales (se aplican sobre `configs/demo.yaml`)")
    c1, c2, c3, c4 = st.columns(4)
    n_pat = c1.number_input("Pacientes únicos", 50, 3000, 300, 50)
    n_adm = c2.number_input("Atenciones", 50, 3000, 520, 10, help="Máximo 3.000 en la interfaz; use la CLI y configs de escala para más.")
    seed = c3.number_input("Semilla", 0, 2_147_483_647, int(base["project"]["seed"]))
    batch = c4.number_input("Tamaño de lote", 100, 100_000, 5000, 100)
    c1, c2, c3, c4 = st.columns(4)
    start = c1.date_input("Inicio", date.fromisoformat(base["period"]["start_date"]))
    end = c2.date_input("Corte", date.fromisoformat(base["period"]["end_date"]))
    season = c3.slider("Intensidad estacional", 0.0, 2.5, 1.0, 0.1)
    mcar = c4.slider("Tasa MCAR", 0.0, 0.3, float(base["missingness"]["mcar_rate"]), 0.01)
    c1, c2, c3, c4 = st.columns(4)
    mar = c1.slider("Fuerza MAR", 0.0, 3.0, 1.0, 0.1)
    mnar = c2.slider("Fuerza MNAR", 0.0, 3.0, 1.0, 0.1)
    comp = c3.slider("Multiplicador complicaciones", 0.2, 3.0, 1.0, 0.1)
    readm = c4.slider("Prob. base reingreso 30 d", 0.0, 0.4, float(base["clinical"]["readmission_30d_base_prob"]), 0.005)
    c1, c2, c3 = st.columns(3)
    bed_scale = c1.slider("Escala de camas (×)", 0.4, 3.0, 1.0, 0.1)
    outbreak = c2.slider("Multiplicador brote de dengue simulado", 1.0, 4.0, 1.9, 0.1)
    fam_obs = c3.checkbox("Escribir Parquet", value=False)
    ov = {
        "project.output_dir": str(SANDBOX), "project.name": "medihelp_sandbox", "project.seed": int(seed),
        "scale.n_patients": int(n_pat), "scale.n_admissions": int(n_adm), "scale.batch_size": int(batch),
        "scale.write_parquet": bool(fam_obs), "period.start_date": start.isoformat(), "period.end_date": end.isoformat(),
        "temporal.season_intensity": float(season), "missingness.mcar_rate": float(mcar), "missingness.mar_strength": float(mar),
        "missingness.mnar_strength": float(mnar), "clinical.complication_prob_multiplier": float(comp),
        "clinical.readmission_30d_base_prob": float(readm),
        "hospital.bed_capacity": {u: max(1, round(v * bed_scale)) for u, v in base["hospital"]["bed_capacity"].items()},
    }
    evs = [dict(e) for e in base["temporal"]["extraordinary_events"]]
    for e in evs:
        if "dengue" in e["name"]:
            e["multiplier"] = float(outbreak)
    ov["temporal.extraordinary_events"] = evs
    cfg = load_config(CONFIG_DIR / "demo.yaml", ov)
    with st.expander("YAML efectivo"):
        st.code(yaml.safe_dump({k: v for k, v in cfg.items() if not k.startswith("_")}, allow_unicode=True, sort_keys=False), language="yaml")
    if end <= start:
        st.error("La fecha de corte debe ser posterior al inicio.")
        return
    if st.button("Generar dataset en `data_sandbox/`", type="primary"):
        from medihelp.synth.engine import generate
        with st.spinner("Simulando hospital (eventos discretos)..."):
            meta = generate(cfg, SANDBOX, verbose=False)
        st.session_state["sandbox_meta"] = meta
        st.success(f"Generado en {meta['elapsed_seconds']} s: {meta['rows']['patients']:,} pacientes, {meta['rows']['admissions']:,} atenciones.")
    meta = st.session_state.get("sandbox_meta")
    if meta:
        rows = pd.DataFrame({"tabla": list(meta["rows"]), "filas": list(meta["rows"].values())})
        c1, c2 = st.columns([2, 3])
        c1.dataframe(rows, hide_index=True, height=360)
        a = pd.read_csv(SANDBOX / "raw" / "admissions.csv", parse_dates=["arrival_time"])
        d = a.groupby(a["arrival_time"].dt.date).size().reset_index(name="llegadas")
        c2.plotly_chart(C.plot_style(px.line(d, x="arrival_time", y="llegadas", title="Llegadas diarias (sandbox)",
                                             color_discrete_sequence=[C.TEAL]), 360))
        b1, b2 = st.columns(2)
        if b1.button("Validar dataset sandbox"):
            from medihelp.validation import run_validation
            with st.spinner("Validando..."):
                res = run_validation(SANDBOX, leakage_sample=150)
            ok = sum(r.passed for r in res)
            st.metric("Verificaciones superadas", f"{ok}/{len(res)}")
            st.dataframe(pd.DataFrame([{"categoría": r.category, "verificación": r.name, "ok": r.passed, "detalle": r.detail} for r in res]),
                         hide_index=True)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for p in SANDBOX.rglob("*.csv"):
                z.write(p, p.relative_to(SANDBOX))
        b2.download_button("Descargar CSV (zip)", buf.getvalue(), "medihelp_sandbox.zip", "application/zip")
        st.markdown("##### Vista previa")
        tname = st.selectbox("Tabla", sorted(p.stem for p in SANDBOX.rglob("*.csv")))
        path = next(SANDBOX.rglob(f"{tname}.csv"))
        st.dataframe(pd.read_csv(path, nrows=200), hide_index=True)
    st.markdown("##### Escala grande (CLI, escritura por lotes)")
    st.code(".\\.venv\\Scripts\\medihelp generate --config configs/scale_10k.yaml\n"
            ".\\.venv\\Scripts\\medihelp generate --config configs/scale_100k.yaml\n"
            ".\\.venv\\Scripts\\medihelp generate --config configs/scale_500k.yaml\n"
            ".\\.venv\\Scripts\\medihelp generate --config configs/scale_1m.yaml", language="powershell")
    bp = C.REPORTS_DIR / "scale_benchmarks.json"
    if bp.exists():
        st.dataframe(pd.DataFrame(json.loads(bp.read_text(encoding="utf-8"))).T, )
