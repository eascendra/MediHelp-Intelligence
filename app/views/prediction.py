from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import common as C


def prob_bar(p: float, thr: float, title: str):
    fig = go.Figure(go.Bar(x=[p * 100], y=[""], orientation="h", marker_color=C.CORAL if p >= thr else C.TEAL,
                           text=[f"{p:.0%}"], textposition="inside"))
    fig.add_vline(x=thr * 100, line_dash="dash", line_color=C.INK, annotation_text=f"umbral {thr:.0%}")
    fig.update_xaxes(range=[0, 100], ticksuffix="%")
    fig.update_layout(title=title, showlegend=False)
    return C.plot_style(fig, 150)


def show_results(out: dict, key: str = "") -> None:
    res = out["results"]
    if not res:
        st.error("No hay modelos entrenados. Ejecute `medihelp train` o use la sección **Modelos**.")
        return
    cols = st.columns(2)
    i = 0
    for task, r in res.items():
        col = cols[i % 2]
        i += 1
        with col.container(border=True):
            st.markdown(f"**{r['label']}** · <span class='mh-pill' style='background:#E3EFEE'>{r['algorithm']}</span> "
                        f"<span class='mh-pill' style='background:#EEE9DF'>{r['model_version']}</span>", unsafe_allow_html=True)
            if "probability" in r and "threshold" in r:
                st.plotly_chart(prob_bar(r["probability"], r["threshold"], ""), key=f"pb_{key}_{task}")
                st.caption(f"Predicción: **{'Sí' if r['prediction'] else 'No'}** · confianza {r['confidence']} · segmento {r['segment']} "
                           f"({'especialista' if r['route'] == 'specialist' else 'modelo global'})")
            elif "distribution" in r:
                d = pd.DataFrame({"Unidad": list(r["distribution"]), "p": list(r["distribution"].values())})
                fig = go.Figure(go.Bar(x=d["p"] * 100, y=d["Unidad"], orientation="h",
                                       marker_color=[C.TEAL if u == r["prediction"] else "#B9D7D5" for u in d["Unidad"]]))
                fig.update_yaxes(autorange="reversed")
                st.plotly_chart(C.plot_style(fig.update_layout(title=""), 230), key=f"ub_{key}_{task}")
                st.caption(f"Unidad más probable: **{r['prediction']}** ({r['probability']:.0%}) · confianza {r['confidence']}")
            else:
                st.markdown(C.card(r["label"], C.fmt_h(r["prediction"]),
                                   f"intervalo {r['interval']}: {r['lower']:.0f}–{r['upper']:.0f} h · segmento {r['segment']}"),
                            unsafe_allow_html=True)
            for w in r["warnings"]:
                st.warning(w, icon="⚠️")
    if out["warnings"]:
        st.markdown("##### Advertencias generales")
        for w in out["warnings"]:
            st.warning(w, icon="⚠️")
    st.markdown(f"<div class='mh-disclaimer'>⚠️ {out['disclaimer']}</div>", unsafe_allow_html=True)


def render() -> None:
    C.header("Inferencia", "Predicción", "Hospitalización, estancia, unidad requerida y reingreso con incertidumbre y versión del modelo.")
    if not C.models_ready():
        st.error("No hay modelos entrenados. Ejecute `.\\.venv\\Scripts\\medihelp train --data-dir data`.")
        return
    orch = C.orchestrator()
    src = st.radio("Fuente", ["Atención existente (dataset)", "Paciente nuevo (formulario)"], horizontal=True)
    feats, meta = None, {}
    if src.startswith("Paciente nuevo"):
        npat = st.session_state.get("new_patient")
        if not npat:
            st.info("Primero registre un paciente en **Nuevo paciente**.")
            return
        feats = npat["features"]
        meta = {"admission_id": npat["id"], "patient_id": npat["id"]}
        st.markdown(f"Paciente **{npat['id']}** · {feats['age_years']:.0f} años · {feats['sex']} · {npat['dx_name']} "
                    f"({feats['primary_icd10']}) · triage {feats['triage_level']}")
    else:
        cons = C.table("admissions_consolidated")
        adm = C.table("admissions")
        lab = C.table("labels_admission")
        df = cons.merge(adm[["admission_id", "primary_dx_name", "was_hospitalized", "los_hours", "actual_unit"]], on="admission_id")
        c1, c2 = st.columns([1, 3])
        recent = c1.toggle("Solo periodo de prueba (no visto en entrenamiento)", value=True)
        if recent:
            df = df.sort_values("arrival_time").tail(max(30, int(len(df) * 0.15)))
        opts = df.sort_values("arrival_time", ascending=False)
        labels = dict(zip(opts["admission_id"], opts["admission_id"] + " · " + opts["arrival_time"].astype(str).str[:16] + " · " +
                          opts["age_years"].round(0).astype(int).astype(str) + "a " + opts["sex"].astype(str) + " · " +
                          opts["primary_dx_name"].astype(str)))
        sel = c2.selectbox("Atención", opts["admission_id"], format_func=labels.get)
        row = opts.set_index("admission_id").loc[sel]
        feats = {k: (None if pd.isna(v) else v) for k, v in row.items()}
        feats = {k: (float("nan") if v is None and k not in ("sex",) else v) for k, v in feats.items()}
        meta = {"admission_id": sel, "patient_id": row["patient_id"]}
        lr = lab.set_index("admission_id").loc[sel]
        with st.expander("Desenlace real (solo visible porque los datos son sintéticos)"):
            st.write({"hospitalizado": row["was_hospitalized"], "estancia_h": row["los_hours"], "unidad_real": row["actual_unit"],
                      "unidad_requerida": lr["clinically_required_unit"], "reingreso_30d": lr["readmission_within_30d"]})
    out = orch.predict(feats, "admission")
    show_results(out, key="adm")
    st.write("")
    if st.button("Registrar predicciones (para retroalimentación)", type="primary"):
        fe = C.feedback_engine()
        ids = []
        for task, r in out["results"].items():
            ids.append(fe.log_prediction(meta["admission_id"], meta["patient_id"], task, r["prediction"], r.get("probability"),
                                         r.get("lower"), r.get("upper"), r["algorithm"], r["model_version"],
                                         {"segment": r["segment"], "warnings": r["warnings"]}))
        st.session_state["last_prediction_ids"] = ids
        st.success(f"{len(ids)} predicciones registradas en `raw/prediction_snapshots.csv` (source=app). "
                   "Puede calificarlas en **Feedback**.")
