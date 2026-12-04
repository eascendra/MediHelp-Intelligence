from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

import common as C


def render() -> None:
    C.header("Aprendizaje", "Feedback", "Retroalimentación del personal sobre predicciones; las correcciones validadas alimentan el reentrenamiento.")
    fe = C.feedback_engine()
    preds = fe.predictions()
    src = st.radio("Predicciones", ["Registradas en la app", "Históricas simuladas (heurística v0)"], horizontal=True)
    p = preds[preds["source"] == ("app" if src.startswith("Registradas") else "simulacion_historica")].sort_values("predicted_at", ascending=False)
    if p.empty:
        st.info("Aún no hay predicciones registradas en la app. Use **Predicción → Registrar predicciones**.")
    else:
        p = p.head(400)
        labels = dict(zip(p["prediction_id"], p["prediction_id"] + " · " + p["target"] + " · " + p["admission_id"].astype(str) +
                          " · valor " + p["predicted_value"].astype(str)))
        default = st.session_state.get("last_prediction_ids", [None])[0]
        opts = p["prediction_id"].tolist()
        sel = st.selectbox("Predicción", opts, index=opts.index(default) if default in opts else 0, format_func=labels.get)
        r = p.set_index("prediction_id").loc[sel]
        st.markdown(f"**Objetivo:** `{r['target']}` · **valor predicho:** `{r['predicted_value']}` · prob. `{r['predicted_proba']}` · "
                    f"modelo `{r['model_version']}`")
        with st.form("fb"):
            c1, c2, c3 = st.columns(3)
            ftype = c1.selectbox("Evaluación", ["correcta", "parcialmente_correcta", "incorrecta"])
            actual = c2.text_input("Valor real observado", help="Ej.: 1/0, unidad real, horas de estancia")
            role = c3.selectbox("Rol", ["Médico hospitalista", "Enfermería jefe", "Gestor de camas", "Coordinación de urgencias"])
            c1, c2 = st.columns([1, 3])
            rating = c1.slider("Utilidad (1-5)", 1, 5, 4)
            comment = c2.text_input("Comentario", "")
            validated = st.checkbox("Validado para reentrenamiento", value=True)
            if st.form_submit_button("Enviar feedback", type="primary"):
                fid = fe.record(sel, r["admission_id"], r["target"], r["predicted_value"], actual or "", ftype, role, rating, comment, validated)
                st.success(f"Feedback {fid} guardado en `raw/feedback.csv`.")
    st.markdown("### Resumen de retroalimentación")
    s = fe.summary()
    if s.empty:
        st.info("Sin feedback todavía.")
        return
    st.dataframe(s.round(3), hide_index=True)
    fb = fe.load()
    c1, c2 = st.columns(2)
    c1.plotly_chart(C.plot_style(px.histogram(fb, x="target", color="feedback_type", barmode="group", title="Evaluaciones por objetivo",
                                              color_discrete_map={"correcta": C.GREEN, "parcialmente_correcta": C.AMBER,
                                                                  "incorrecta": C.CORAL}), 300))
    c2.plotly_chart(C.plot_style(px.histogram(fb, x="rating", color="source", title="Distribución de utilidad"), 300))
    st.dataframe(fb.sort_values("created_at", ascending=False).head(50), hide_index=True)
