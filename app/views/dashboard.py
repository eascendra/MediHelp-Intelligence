from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import common as C


def render() -> None:
    C.header("Centro de mando", "Dashboard de capacidad hospitalaria",
             "Indicadores de demanda, ocupación, estancia y alertas del dataset sintético.")
    a = C.table("admissions", ("arrival_time", "discharge_time"))
    occ = C.table("bed_occupancy", ("snapshot_time",))
    al = C.table("alerts", ("created_at",))
    ctx = C.table("temporal_context")
    pats = C.table("patients")
    dmin, dmax = a["arrival_time"].min().date(), a["arrival_time"].max().date()
    c1, c2 = st.columns([3, 1])
    rng = c1.slider("Periodo", min_value=dmin, max_value=dmax, value=(dmin, dmax), format="YYYY-MM-DD")
    unit_f = c2.selectbox("Unidad (ocupación)", ["Todas (hospitalización)"] + sorted(occ["unit"].unique().tolist()))
    m = (a["arrival_time"].dt.date >= rng[0]) & (a["arrival_time"].dt.date <= rng[1])
    aa = a[m]
    om = (occ["snapshot_time"].dt.date >= rng[0]) & (occ["snapshot_time"].dt.date <= rng[1])
    oo = occ[om]
    last_t = oo["snapshot_time"].max()
    last = oo[oo["snapshot_time"] == last_t]
    inp_last = last[last["unit"] != "Observación"]
    occ_now = inp_last["beds_occupied"].sum() / max(1, inp_last["beds_total"].sum())
    hosp = aa[aa["was_hospitalized"]]
    active_alerts = al[(al["status"] == "activa")]
    deaths = (hosp["discharge_disposition"] == "Fallecido").mean() if len(hosp) else 0
    C.cards([
        ("Pacientes únicos", f"{aa['patient_id'].nunique():,}", f"{len(pats):,} en total"),
        ("Atenciones", f"{len(aa):,}", f"{len(aa) / max(1, (rng[1] - rng[0]).days + 1):.1f} por día"),
        ("Hospitalizados", C.fmt_pct(aa["was_hospitalized"].mean()), f"{len(hosp):,} atenciones"),
        ("Ocupación actual", C.fmt_pct(occ_now), f"corte {last_t:%d-%b %H:%M}", "alert" if occ_now >= 0.9 else ("warn" if occ_now >= 0.8 else "ok")),
        ("Estancia mediana", f"{hosp['los_hours'].median() / 24:.1f} d", f"media {hosp['los_hours'].mean() / 24:.1f} d"),
        ("Alertas activas", f"{len(active_alerts):,}", f"{len(al):,} históricas", "alert" if len(active_alerts) else "ok"),
    ])
    st.write("")
    left, right = st.columns([3, 2])
    daily = aa.groupby(aa["arrival_time"].dt.date).size().rename("Llegadas").reset_index().rename(columns={"arrival_time": "date"})
    ctx["date"] = pd.to_datetime(ctx["date"]).dt.date
    daily = daily.merge(ctx[["date", "expected_arrivals", "active_events"]], on="date", how="left")
    fig = go.Figure()
    fig.add_bar(x=daily["date"], y=daily["Llegadas"], name="Llegadas reales", marker_color="#9FC9C7")
    fig.add_scatter(x=daily["date"], y=daily["Llegadas"].rolling(7, min_periods=1).mean(), name="Media móvil 7 d",
                    line=dict(color=C.TEAL, width=2.5))
    fig.add_scatter(x=daily["date"], y=daily["expected_arrivals"], name="Intensidad esperada (estacionalidad)",
                    line=dict(color=C.AMBER, dash="dot"))
    ev = daily[daily["active_events"].fillna("").str.len() > 0]
    if len(ev):
        fig.add_scatter(x=ev["date"], y=ev["Llegadas"], mode="markers", name="Evento simulado activo",
                        marker=dict(color=C.CORAL, size=7, symbol="diamond"))
    left.plotly_chart(C.plot_style(fig.update_layout(title="Demanda diaria"), 340))
    fam = aa["clinical_family"].value_counts().reset_index()
    fam.columns = ["Familia", "Atenciones"]
    right.plotly_chart(C.plot_style(px.bar(fam, x="Atenciones", y="Familia", orientation="h", title="Familias clínicas",
                                           color_discrete_sequence=[C.TEAL]).update_yaxes(categoryorder="total ascending"), 340),
                       width="stretch")
    l2, r2 = st.columns([3, 2])
    if unit_f.startswith("Todas"):
        s = oo[oo["unit"] != "Observación"].groupby("snapshot_time")[["beds_occupied", "beds_total", "patients_waiting"]].sum()
        s["occupancy"] = s["beds_occupied"] / s["beds_total"]
    else:
        s = oo[oo["unit"] == unit_f].set_index("snapshot_time")
        s["occupancy"] = s["occupancy_rate"]
    f2 = go.Figure()
    f2.add_scatter(x=s.index, y=100 * s["occupancy"], fill="tozeroy", name="Ocupación %", line=dict(color=C.TEAL))
    f2.add_scatter(x=s.index, y=s["patients_waiting"], name="Pacientes en espera", yaxis="y2", line=dict(color=C.CORAL, width=1))
    f2.add_hline(y=90, line_dash="dash", line_color=C.CORAL, annotation_text="umbral 90%")
    f2.update_layout(title=f"Ocupación — {unit_f}", yaxis=dict(title="%"),
                     yaxis2=dict(overlaying="y", side="right", title="espera", showgrid=False))
    l2.plotly_chart(C.plot_style(f2, 320))
    by_unit = oo.groupby("unit")["occupancy_rate"].mean().mul(100).round(1).reset_index()
    r2.plotly_chart(C.plot_style(px.bar(by_unit, x="unit", y="occupancy_rate", title="Ocupación media por unidad (%)",
                                        color="occupancy_rate", color_continuous_scale=["#CFE5E4", C.TEAL, C.CORAL]), 320)
                    .update_layout(coloraxis_showscale=False, xaxis_title="", yaxis_title="%"))
    l3, r3 = st.columns(2)
    los = hosp.dropna(subset=["los_hours"]).copy()
    los["Estancia (días)"] = los["los_hours"] / 24
    l3.plotly_chart(C.plot_style(px.histogram(los, x="Estancia (días)", nbins=40, title="Distribución de estancia (hospitalizados)",
                                              color_discrete_sequence=[C.TEAL]), 300))
    alm = al[(al["created_at"].dt.date >= rng[0]) & (al["created_at"].dt.date <= rng[1])]
    at = alm.groupby(["alert_type", "severity"]).size().reset_index(name="n")
    r3.plotly_chart(C.plot_style(px.bar(at, x="n", y="alert_type", color="severity", orientation="h", title="Alertas por tipo",
                                        color_discrete_map={"alta": C.CORAL, "media": C.AMBER, "baja": "#9FC9C7"}), 300),
                    width="stretch")
    with st.expander("Disposición de egreso y tipo de atención"):
        c1, c2 = st.columns(2)
        c1.dataframe(aa["discharge_disposition"].value_counts(dropna=False).rename("atenciones"))
        c2.dataframe(aa["admission_type"].value_counts().rename("atenciones"))
        st.caption(f"Mortalidad intrahospitalaria en el periodo: {C.fmt_pct(deaths)} (hospitalizados).")
    C.disclaimer()
