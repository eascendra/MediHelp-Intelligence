from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import common as C
from medihelp.catalogs.units import UNITS
from medihelp.ml.capacity import BedAssignmentOptimizer, project_occupancy
from medihelp.ml.timeseries import load_daily


def _remaining_hours(t: pd.Timestamp, beds: pd.DataFrame) -> pd.Series:
    """Model-predicted remaining stay at t for every occupied bed (latest daily snapshot <= t, else LOS model)."""
    snaps = C.table("stay_snapshots", ("snapshot_time",))
    occ_ids = beds.loc[beds["state"] == "ocupada", "admission_id"].dropna().unique()
    sub = snaps[snaps["admission_id"].isin(occ_ids) & (snaps["snapshot_time"] <= t)].sort_values("snapshot_time")
    latest = sub.groupby("admission_id").tail(1)
    out = {}
    reg = C.get_registry()
    rem_m = reg.load("remaining_stay_hours")
    if rem_m is not None and len(latest):
        pred = rem_m.predict_regression(latest)[0]
        for aid, p, st_ in zip(latest["admission_id"], pred, latest["snapshot_time"]):
            out[aid] = max(0.0, float(p) - (t - st_).total_seconds() / 3600)
    missing = [a for a in occ_ids if a not in out]
    los_m = reg.load("length_of_stay_hours")
    if los_m is not None and missing:
        cons = C.table("admissions_consolidated", ("arrival_time",))
        c = cons[cons["admission_id"].isin(missing)]
        if len(c):
            pred = los_m.predict_regression(c)[0]
            for aid, p, arr in zip(c["admission_id"], pred, c["arrival_time"]):
                out[aid] = max(1.0, float(p) - (t - arr).total_seconds() / 3600)
    return pd.Series(out, dtype=float)


def bed_map(beds: pd.DataFrame) -> None:
    for u in UNITS:
        b = beds[beds["unit"] == u]
        if b.empty:
            continue
        n_occ = int((b["state"] == "ocupada").sum())
        st.markdown(f"<div class='mh-unit'>{u} <span class='mh-pill' style='background:#EEE9DF'>{n_occ}/{len(b)} ocupadas</span></div>",
                    unsafe_allow_html=True)
        html = ""
        for _, r in b.iterrows():
            color = C.STATE_COLORS[r["state"]]
            if r["state"] == "ocupada":
                age = f"{r['age_years']:.0f}a" if pd.notna(r["age_years"]) else ""
                info = f"{age} {r['sex'] if pd.notna(r['sex']) else ''}<br>{str(r['clinical_family'])[:11]}<br>{r['hours_in_hospital'] / 24:.1f} d"
                if r.get("is_overflow") is True:
                    info += "<br>⚑ sobrecupo"
            else:
                info = r["state"]
            html += f"<div class='mh-bed' style='background:{color}' title='{r.get('admission_id') or ''}'><b>{r['bed_id']}</b><br>{info}</div>"
        st.markdown(html, unsafe_allow_html=True)


def render() -> None:
    C.header("Operación", "Gestión de camas", "Estado de camas en cualquier momento, proyección a 24/48/72 h y recomendación óptima de asignación.")
    hs = C.get_hospital_state()
    occ = C.table("bed_occupancy", ("snapshot_time",))
    times = [pd.Timestamp(x) for x in sorted(occ["snapshot_time"].unique())]
    c1, c2 = st.columns([2, 1])
    t = pd.Timestamp(c1.select_slider("Momento", options=times, value=times[-1], format_func=lambda x: x.strftime("%Y-%m-%d %H:%M")))
    beds, waiting = hs.at(t)
    summ = hs.summary(beds)
    tot_inp = summ[summ["unit"] != "Observación"]
    occ_rate = tot_inp["ocupada"].sum() / max(1, tot_inp["total"].sum())
    C.cards([("Ocupación hospitalización", C.fmt_pct(occ_rate), f"{int(tot_inp['ocupada'].sum())}/{int(tot_inp['total'].sum())} camas",
              "alert" if occ_rate >= 0.9 else ("warn" if occ_rate >= 0.8 else "ok")),
             ("Disponibles", int((beds["state"] == "disponible").sum()), "todas las unidades", "ok"),
             ("En limpieza", int((beds["state"] == "limpieza").sum()), "desinfección / alistamiento", "warn"),
             ("Mantenimiento", int((beds["state"] == "mantenimiento").sum()), "bloqueadas"),
             ("Esperando cama", int(len(waiting)), "urgencias / observación", "alert" if len(waiting) else "ok")])
    c2.markdown("<br>" + " ".join(f"<span class='mh-pill' style='background:{v};color:white'>{k}</span>" for k, v in C.STATE_COLORS.items()),
                unsafe_allow_html=True)
    tab1, tab2, tab3 = st.tabs(["Mapa de camas", "Proyección 24/48/72 h", "Asignación recomendada"])
    with tab1:
        bed_map(beds)
        st.dataframe(summ, hide_index=True)
    with tab2:
        rem = _remaining_hours(t, beds)
        daily = load_daily(C.DATA_DIR)
        hist = daily[pd.to_datetime(daily["date"]) <= t.normalize()]
        reg = C.get_registry()
        fc = reg.load("daily_admissions")
        if fc is not None and len(hist) > 30:
            f = fc.forecast_next(hist)
            arrivals = f["prediction"]
            st.caption(f"Llegadas esperadas/día (modelo `{f['model']}`): {arrivals:.1f} [{f['lower']:.1f}–{f['upper']:.1f}]")
        else:
            arrivals = float(hist["arrivals"].tail(14).mean()) if len(hist) else 0.0
            st.caption(f"Llegadas esperadas/día (media 14 días): {arrivals:.1f}")
        a = C.table("admissions", ("arrival_time",))
        past = a[a["arrival_time"] <= t]
        hosp_share = float(past["was_hospitalized"].mean()) if len(past) else 0.7
        mix_src = C.table("hospital_stays")
        first = mix_src[(mix_src["seq"] == 1) | (mix_src["transfer_reason"] == "ingreso")]
        mix = first[first["care_unit"] != "Observación"]["care_unit"].value_counts(normalize=True).to_dict()
        mix["Observación"] = 1.0
        proj = project_occupancy(beds, rem, arrivals, hosp_share, mix)
        fig = go.Figure()
        fig.add_bar(x=proj["unit"], y=proj["occupied_now"], name="Ahora", marker_color="#9FC9C7")
        for h, col in [(24, C.TEAL), (48, "#1F4E5F"), (72, C.AMBER)]:
            fig.add_bar(x=proj["unit"], y=proj[f"projected_{h}h"], name=f"+{h} h", marker_color=col)
        fig.add_scatter(x=proj["unit"], y=proj["beds_total"], mode="markers", name="Capacidad",
                        marker=dict(symbol="line-ew-open", size=28, color=C.CORAL, line=dict(width=3)))
        st.plotly_chart(C.plot_style(fig.update_layout(barmode="group", title="Ocupación proyectada por unidad"), 360))
        show = proj[["unit", "beds_total", "occupied_now", "departures_24h", "admissions_24h", "projected_24h", "projected_free_24h",
                     "projected_48h", "projected_72h", "projected_occupancy_72h_%"]]
        st.dataframe(show, hide_index=True)
        if len(rem):
            soon = beds[beds["state"] == "ocupada"].assign(remaining_h=lambda d: d["admission_id"].map(rem)).sort_values("remaining_h")
            st.markdown("##### Egresos más próximos (estimados)")
            st.dataframe(soon[["bed_id", "unit", "admission_id", "age_years", "clinical_family", "hours_in_hospital", "remaining_h"]]
                         .head(12).round(1), hide_index=True)
        st.caption("Proyección = ocupadas − egresos previstos (modelo de estancia restante) + ingresos esperados (pronóstico diario × "
                   "proporción hospitalizada × mezcla por unidad). No incluye tiempos de limpieza.")
    with tab3:
        free = beds[beds["state"] == "disponible"][["bed_id", "unit"]]
        pats = []
        for _, w in waiting.iterrows():
            pats.append({"id": w["admission_id"], "required_unit": w["required_unit_at_time"], "age_years": w["age_years"],
                         "sex": w["sex"], "isolation": w["required_unit_at_time"] == "Aislamiento",
                         "priority": 3 if w["required_unit_at_time"] == "UCI adultos" else (6 - (w["triage_level"] if pd.notna(w["triage_level"]) else 3)) / 2})
        with st.expander("Agregar paciente hipotético a la cola"):
            c1, c2, c3, c4 = st.columns(4)
            ru = c1.selectbox("Unidad requerida", [u for u in UNITS if u != "Observación"])
            ag = c2.number_input("Edad", 0, 105, 60)
            sx = c3.selectbox("Sexo", ["F", "M"])
            pr = c4.slider("Prioridad", 1, 3, 2)
            if st.checkbox("Incluir paciente hipotético"):
                pats.append({"id": "HIPOTETICO", "required_unit": ru, "age_years": ag, "sex": sx, "isolation": ru == "Aislamiento",
                             "priority": pr})
        if not pats:
            st.success("No hay pacientes esperando cama en este momento.")
        else:
            rec = BedAssignmentOptimizer().recommend(pats, free)
            st.dataframe(rec, hide_index=True)
            st.caption("Asignación de costo mínimo (algoritmo húngaro): 0 = unidad requerida, 4+ = sobrecupo aceptable, "
                       "combinaciones incompatibles prohibidas; la prioridad clínica define quién espera si faltan camas.")
        if len(waiting):
            st.markdown("##### Pacientes en espera")
            st.dataframe(waiting[["admission_id", "care_unit", "required_unit_at_time", "hours_waiting", "age_years", "primary_dx_name"]].round(1),
                         hide_index=True)
    C.disclaimer()
