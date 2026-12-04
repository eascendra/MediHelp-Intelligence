from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import common as C


def render() -> None:
    C.header("Vigilancia", "Alertas", "Alertas clínicas, operativas y del modelo; gestión de estado (atender / descartar).")
    al = C.table("alerts", ("created_at", "resolved_at"))
    c1, c2, c3, c4 = st.columns(4)
    types = c1.multiselect("Tipo", sorted(al["alert_type"].unique()))
    sev = c2.multiselect("Severidad", ["alta", "media", "baja"])
    status = c3.multiselect("Estado", ["activa", "atendida", "descartada"], default=["activa"])
    unit = c4.multiselect("Unidad", sorted(al["unit"].dropna().unique()))
    f = al.copy()
    if types:
        f = f[f["alert_type"].isin(types)]
    if sev:
        f = f[f["severity"].isin(sev)]
    if status:
        f = f[f["status"].isin(status)]
    if unit:
        f = f[f["unit"].isin(unit)]
    C.cards([("Alertas filtradas", f"{len(f):,}", f"de {len(al):,}"),
             ("Activas", int((al["status"] == "activa").sum()), "requieren gestión", "alert"),
             ("Severidad alta", int((f["severity"] == "alta").sum()), "en el filtro", "warn"),
             ("Tiempo medio de resolución", f"{(al['resolved_at'] - al['created_at']).dt.total_seconds().div(3600).mean():.1f} h", "históricas")])
    st.write("")
    c1, c2 = st.columns([3, 2])
    daily = al.groupby([al["created_at"].dt.date, "alert_type"]).size().reset_index(name="n")
    c1.plotly_chart(C.plot_style(px.bar(daily, x="created_at", y="n", color="alert_type", title="Alertas por día"), 280))
    c2.plotly_chart(C.plot_style(px.pie(al, names="status", hole=0.55, title="Estado",
                                        color_discrete_sequence=[C.TEAL, C.AMBER, C.CORAL]), 280))
    show = f.sort_values("created_at", ascending=False).head(500)
    st.dataframe(show[["alert_id", "created_at", "severity", "alert_type", "unit", "admission_id", "message", "status", "source"]],
                 hide_index=True, height=320)
    st.markdown("### Gestionar alerta")
    c1, c2, c3 = st.columns([2, 1, 1])
    aid = c1.selectbox("Alerta", show["alert_id"].tolist() or ["—"])
    new = c2.selectbox("Nuevo estado", ["atendida", "descartada", "activa"])
    if c3.button("Actualizar estado", type="primary") and aid != "—":
        ok = C.feedback_engine().update_alert(aid, new)
        st.success(f"Alerta {aid} → {new}") if ok else st.error("No encontrada")
        st.cache_data.clear()
    st.markdown("### Alertas del modelo (pacientes hospitalizados al corte)")
    if C.models_ready():
        thr = st.slider("Umbral de riesgo de deterioro 24 h", 0.05, 0.9, 0.25, 0.05)
        if st.button("Evaluar pacientes y generar alertas"):
            snaps = C.table("stay_snapshots", ("snapshot_time",))
            last_t = snaps["snapshot_time"].max()
            cur = snaps[snaps["snapshot_time"] >= last_t - pd.Timedelta(hours=1)]
            m = C.get_registry().load("deterioration_within_24h")
            if m is None or cur.empty:
                st.info("Sin modelo o sin pacientes en la última fotografía.")
            else:
                p = m.predict_proba(cur)
                cur = cur.assign(riesgo=p).sort_values("riesgo", ascending=False)
                hits = cur[cur["riesgo"] >= thr]
                fe = C.feedback_engine()
                for _, r in hits.iterrows():
                    fe.add_alert(r["admission_id"], r["current_unit"], "modelo", "alta" if r["riesgo"] >= 2 * thr else "media",
                                 f"Riesgo de deterioro 24 h = {r['riesgo']:.0%} (modelo {C.get_registry().production_version('deterioration_within_24h')}).")
                st.success(f"{len(hits)} alertas del modelo creadas de {len(cur)} pacientes evaluados en {last_t:%Y-%m-%d %H:%M}.")
                st.dataframe(cur[["admission_id", "current_unit", "age_years", "clinical_family", "riesgo"]].head(15).round(3), hide_index=True)
                st.cache_data.clear()
    with st.expander("Crear alerta manual"):
        c1, c2, c3 = st.columns(3)
        adm = c1.text_input("Atención (opcional)")
        unit_m = c2.selectbox("Unidad", ["Hospitalización general", "UCI adultos", "Cuidados intermedios", "Observación",
                                         "Aislamiento", "Pediatría", "Obstetricia"])
        sev_m = c3.selectbox("Severidad ", ["alta", "media", "baja"])
        msg = st.text_input("Mensaje", "Requiere valoración de gestor de camas.")
        if st.button("Crear alerta"):
            aid = C.feedback_engine().add_alert(adm, unit_m, "manual", sev_m, msg)
            st.success(f"Alerta {aid} creada.")
            st.cache_data.clear()
    C.disclaimer()
