from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import common as C
from medihelp.features import EVOLUTION_STATUS_CODE, OXYGEN_CODE
from medihelp.synth.clinical_state import early_warning_score

EVENTS = {
    "Desaturación aguda": {"v_spo2": -9, "v_fr": 8, "v_fc": 15, "oxygen_support_code": 2, "evolution_status_code": 3},
    "Hipotensión / choque": {"v_pas": -35, "v_pad": -20, "v_fc": 30, "lab_lactato": 2.5, "evolution_status_code": 4},
    "Fiebre / sospecha de sepsis": {"v_temp": 1.8, "v_fc": 22, "v_fr": 5, "lab_pcr": 80, "lab_leucocitos": 6, "evolution_status_code": 3},
    "Deterioro neurológico": {"v_glasgow": -4, "v_pas": 25, "evolution_status_code": 3},
    "Complicación registrada": {"complication_recorded": 1, "evolution_status_code": 3, "v_fc": 10},
    "Mejoría clínica": {"v_spo2": 3, "v_fr": -4, "v_fc": -12, "oxygen_support_code": -1, "evolution_status_code": -2},
}
BOUNDS = {"v_spo2": (55, 100), "v_glasgow": (3, 15), "oxygen_support_code": (0, 4), "evolution_status_code": (0, 4)}


def apply_event(f: dict, event: str) -> dict:
    g = dict(f)
    for k, d in EVENTS[event].items():
        base = g.get(k)
        base = 0.0 if base is None or (isinstance(base, float) and np.isnan(base)) else float(base)
        if k == "complication_recorded":
            g[k] = 1
            continue
        v = base + d
        if k in BOUNDS:
            v = float(np.clip(v, *BOUNDS[k]))
        g[k] = v
    for k in ("fc", "spo2", "pas", "fr", "temp"):
        if f"delta24_v_{k}" in g and f"v_{k}" in EVENTS[event]:
            prev = g.get(f"delta24_v_{k}")
            g[f"delta24_v_{k}"] = (0 if prev is None or np.isnan(prev) else prev) + EVENTS[event][f"v_{k}"]
    s, n = early_warning_score(g.get("v_fc"), g.get("v_fr"), g.get("v_pas"), g.get("v_temp"), g.get("v_spo2"), g.get("v_glasgow"),
                               float(g.get("age_years") or 40))
    if n >= 3:
        g["ews_score"] = float(s)
        g["max_ews_24h"] = max(float(s), float(g.get("max_ews_24h") or 0))
    return g


def render() -> None:
    C.header("Seguimiento", "Evolución del paciente", "Trayectoria de signos vitales, laboratorios, unidades y riesgos diarios; simulación de eventos clínicos.")
    adm = C.table("admissions")
    snaps = C.table("stay_snapshots", ("snapshot_time",))
    have = snaps["admission_id"].value_counts()
    cand = adm[adm["admission_id"].isin(have[have >= 2].index)].sort_values("arrival_time", ascending=False)
    labels = dict(zip(cand["admission_id"], cand["admission_id"] + " · " + cand["arrival_time"].str[:16] + " · " +
                      cand["primary_dx_name"] + " · " + cand["clinical_family"]))
    sel = st.selectbox("Atención hospitalizada (con ≥2 fotografías diarias)", cand["admission_id"], format_func=labels.get)
    a = adm.set_index("admission_id").loc[sel]
    vit = C.table("vitals", ("measured_at",))
    v = vit[vit["admission_id"] == sel]
    st_ = C.table("hospital_stays", ("start_time", "end_time"))
    s = st_[st_["admission_id"] == sel].copy()
    evo = C.table("clinical_evolution", ("recorded_at",))
    e = evo[evo["admission_id"] == sel]
    C.cards([("Llegada", a["arrival_time"][:16], f"{a['admission_type']} · triage {a['triage_level'] if pd.notna(a['triage_level']) else '—'}"),
             ("Diagnóstico", a["primary_icd10"], a["primary_dx_name"][:40]),
             ("Unidad inicial", a["actual_unit"], f"predicha triage: {a['predicted_unit']}"),
             ("Estancia", C.fmt_h(a["los_hours"]) if pd.notna(a["los_hours"]) else "en curso", str(a["discharge_disposition"]) if pd.notna(a["discharge_disposition"]) else "al corte",
              "alert" if a["discharge_disposition"] == "Fallecido" else "")])
    st.write("")
    if len(s):
        s["end_plot"] = s["end_time"].fillna(s["start_time"].max() + pd.Timedelta(hours=12))
        fig = px.timeline(s, x_start="start_time", x_end="end_plot", y="care_unit", color="transfer_reason",
                          hover_data=["bed_id", "required_unit_at_time", "is_overflow", "wait_before_hours"])
        st.plotly_chart(C.plot_style(fig.update_layout(title="Recorrido por unidades"), 230), key="tl")
    var = st.multiselect("Signos vitales", ["fc", "pas", "pad", "fr", "temp", "spo2", "glasgow", "dolor"], default=["fc", "spo2", "pas", "fr"])
    vv = v[v["variable"].isin(var)]
    fig = go.Figure()
    for k in var:
        d = vv[vv["variable"] == k]
        fig.add_scatter(x=d["measured_at"], y=d["value"], mode="lines+markers", name=k, connectgaps=False)
        miss = d[d["is_missing"]]
        if len(miss):
            fig.add_scatter(x=miss["measured_at"], y=[d["value"].median()] * len(miss), mode="markers", name=f"{k} faltante",
                            marker=dict(symbol="x", color=C.SLATE, size=7), showlegend=False)
    st.plotly_chart(C.plot_style(fig.update_layout(title="Signos vitales observados (× = no registrado)"), 320), key="vit")
    # ---------------- daily risk trajectory from the snapshot models
    sn = snaps[snaps["admission_id"] == sel].sort_values("snapshot_time")
    if C.models_ready():
        orch = C.orchestrator()
        rows = []
        for _, r in sn.iterrows():
            f = {k: (np.nan if pd.isna(val) else val) for k, val in r.items()}
            out = orch.predict(f, "snapshot")["results"]
            rows.append({"snapshot_time": r["snapshot_time"],
                         "Egreso 24 h": out.get("discharge_within_24h", {}).get("probability"),
                         "Deterioro 24 h": out.get("deterioration_within_24h", {}).get("probability"),
                         "Traslado UCI 24 h": out.get("icu_transfer_within_24h", {}).get("probability"),
                         "Estancia restante (h)": out.get("remaining_stay_hours", {}).get("prediction")})
        rk = pd.DataFrame(rows)
        c1, c2 = st.columns(2)
        f1 = go.Figure()
        for col, colr in [("Egreso 24 h", C.TEAL), ("Deterioro 24 h", C.CORAL), ("Traslado UCI 24 h", C.AMBER)]:
            f1.add_scatter(x=rk["snapshot_time"], y=rk[col], name=col, mode="lines+markers", line=dict(color=colr))
        f1.update_yaxes(range=[0, 1], tickformat=".0%")
        c1.plotly_chart(C.plot_style(f1.update_layout(title="Riesgos diarios (modelos de fotografía)"), 300), key="risk")
        c2.plotly_chart(C.plot_style(px.bar(rk, x="snapshot_time", y="Estancia restante (h)", title="Estancia restante estimada",
                                            color_discrete_sequence=[C.TEAL]), 300), key="rem")
        # ---------------- clinical event simulation
        st.markdown("### Simular evento clínico")
        c1, c2 = st.columns([1, 1])
        snap_t = c1.selectbox("Fotografía base", sn["snapshot_time"].dt.strftime("%Y-%m-%d %H:%M").tolist(), index=len(sn) - 1)
        event = c2.selectbox("Evento", list(EVENTS))
        base_row = sn[sn["snapshot_time"].dt.strftime("%Y-%m-%d %H:%M") == snap_t].iloc[0]
        base_f = {k: (np.nan if pd.isna(val) else val) for k, val in base_row.items()}
        new_f = apply_event(base_f, event)
        before, after = orch.predict(base_f, "snapshot"), orch.predict(new_f, "snapshot")
        comp = []
        for t, rb in before["results"].items():
            ra = after["results"].get(t, {})
            key = "probability" if "probability" in rb else "prediction"
            comp.append({"Objetivo": rb["label"], "Antes": rb.get(key), "Después": ra.get(key),
                         "Cambio": (ra.get(key) or 0) - (rb.get(key) or 0), "Modelo": rb["model_version"]})
        cdf = pd.DataFrame(comp)
        st.dataframe(cdf.style.format({"Antes": "{:.3f}", "Después": "{:.3f}", "Cambio": "{:+.3f}"}), hide_index=True)
        changed = {k: (base_f.get(k), new_f.get(k)) for k in EVENTS[event]}
        st.caption("Variables modificadas: " + ", ".join(f"{k}: {b if b is None or isinstance(b, str) else round(float(b), 2)} → {round(float(n_), 2)}"
                                                         for k, (b, n_) in changed.items() if n_ is not None))
        det = after["results"].get("deterioration_within_24h", {})
        if det and st.button("Crear alerta clínica con este escenario"):
            aid = C.feedback_engine().add_alert(sel, str(base_row.get("current_unit")), "modelo", "alta" if det["probability"] > 0.3 else "media",
                                                f"Escenario simulado '{event}': riesgo de deterioro 24 h = {det['probability']:.0%}.")
            st.success(f"Alerta {aid} creada (ver **Alertas**).")
    else:
        st.info("Entrene los modelos para ver riesgos diarios y simular eventos.")
    st.markdown("### Notas de evolución")
    st.dataframe(e[["recorded_at", "care_unit", "clinical_status", "early_warning_score", "oxygen_support", "consciousness", "event", "note"]],
                 hide_index=True, height=260)
    lab = C.table("lab_results", ("taken_at",))
    l = lab[(lab["admission_id"] == sel)]
    with st.expander("Laboratorios (observados, con estado y mecanismo de faltante)"):
        st.dataframe(l[["taken_at", "test_name", "value", "unit_of_measure", "abnormal_flag", "measurement_status", "missing_reason",
                        "available_at"]], hide_index=True)
    C.disclaimer()
