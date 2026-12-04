from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import common as C
from medihelp.ml.tasks import TASK_SPECS


def _calibration(df: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    df = df.copy()
    df["bin"] = pd.qcut(df["y_proba"], q=min(bins, max(2, df["y_proba"].nunique() // 3)), duplicates="drop")
    return df.groupby("bin", observed=True).agg(pred=("y_proba", "mean"), obs=("y_true", "mean"), n=("y_true", "size")).reset_index()


def render() -> None:
    C.header("MLOps", "Modelos", "Registro de versiones, métricas reales de prueba, deriva, reentrenamiento champion/challenger y aprendizaje continuo.")
    if not C.models_ready():
        st.error("No hay modelos. Ejecute `.\\.venv\\Scripts\\medihelp train --data-dir data`.")
        return
    reg = C.get_registry()
    mp = C.REPORTS_DIR / "model_metrics.json"
    metrics = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {"tasks": {}}
    tab1, tab2, tab3, tab4 = st.tabs(["Registro y métricas", "Diagnóstico por objetivo", "Deriva y reentrenamiento", "Aprendizaje continuo"])
    with tab1:
        tbl = reg.table()
        st.dataframe(tbl, hide_index=True, height=300)
        libs = metrics.get("libraries", {})
        st.caption("Librerías: " + " · ".join(f"{k} {'✓' if v else '✗'}" for k, v in libs.items()) +
                   " — versiones registradas en `models/registry.json` (+ MLflow en `models/mlruns` si está instalado).")
        rows = []
        for t, s in TASK_SPECS.items():
            r = metrics["tasks"].get(t, {})
            tm = r.get("test_metrics") or (r.get("horizons", {}).get("h1", {}).get("test_metrics"))
            if not tm:
                continue
            pm = s["primary"]
            rows.append({"objetivo": t, "tipo": s["task"], "métrica": pm, "valor prueba": tm.get(pm),
                         "n prueba": tm.get("n", tm.get("n_days")),
                         "modelo": r.get("selection", {}).get("best_algorithm", r.get("best_algorithm", r.get("horizons", {}).get("h1", {}).get("best_algorithm")))})
        st.dataframe(pd.DataFrame(rows).round(4), hide_index=True)
    with tab2:
        t = st.selectbox("Objetivo", [k for k in TASK_SPECS if k in metrics["tasks"]])
        r = metrics["tasks"][t]
        st.caption(TASK_SPECS[t]["definition"])
        pred_p = C.REPORTS_DIR / "predictions" / f"{t}_test.csv"
        c1, c2 = st.columns(2)
        if "selection" in r:
            vs = {k: v for k, v in r["selection"]["valid_scores"].items() if isinstance(v, (int, float))}
            d = pd.DataFrame({"candidato": list(vs), "validación": list(vs.values())}).sort_values("validación")
            c1.plotly_chart(C.plot_style(px.bar(d, x="validación", y="candidato", orientation="h",
                                                title="Selección en validación (mayor = mejor)", color_discrete_sequence=[C.TEAL]), 300))
            c1.json({k: v for k, v in r["test_metrics"].items()}, expanded=False)
        if pred_p.exists():
            pdf = pd.read_csv(pred_p)
            if "y_proba" in pdf:
                cal = _calibration(pdf)
                fig = go.Figure()
                fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color=C.SLATE), name="perfecta")
                fig.add_scatter(x=cal["pred"], y=cal["obs"], mode="lines+markers", name="modelo", line=dict(color=C.TEAL),
                                text=cal["n"], hovertemplate="pred %{x:.2f} · obs %{y:.2f} · n %{text}")
                c2.plotly_chart(C.plot_style(fig.update_layout(title="Calibración en prueba", xaxis_title="probabilidad predicha",
                                                               yaxis_title="frecuencia observada"), 300))
            elif "y_pred" in pdf and "date" in pdf:
                fig = go.Figure()
                fig.add_scatter(x=pdf["date"], y=pdf["y_true"], name="real", line=dict(color=C.INK))
                fig.add_scatter(x=pdf["date"], y=pdf["y_pred"], name="pronóstico", line=dict(color=C.TEAL))
                c2.plotly_chart(C.plot_style(fig.update_layout(title="Prueba temporal"), 300))
            else:
                fig = px.scatter(pdf, x="y_true", y="y_pred", opacity=0.6, title="Real vs. predicho (prueba)",
                                 color_discrete_sequence=[C.TEAL])
                mx = float(max(pdf["y_true"].max(), pdf["y_pred"].max()))
                fig.add_scatter(x=[0, mx], y=[0, mx], mode="lines", line=dict(dash="dash", color=C.SLATE), name="y=x")
                c2.plotly_chart(C.plot_style(fig, 300))
        if r.get("permutation_importance_test"):
            imp = pd.DataFrame(r["permutation_importance_test"]).head(12)
            st.plotly_chart(C.plot_style(px.bar(imp, x="importance", y="feature", orientation="h", title="Importancia por permutación (prueba)",
                                                color_discrete_sequence=[C.AMBER]).update_yaxes(autorange="reversed"), 330))
        if "router" in r:
            st.markdown("##### ModelRouter por segmento")
            st.dataframe(pd.DataFrame(r["router"]["decisions"]).T, )
        if "survival" in r:
            st.markdown("##### Supervivencia (censura al corte)")
            st.json(r["survival"], expanded=False)
        if "horizons" in r:
            st.dataframe(pd.DataFrame({h: v["test_metrics"] for h, v in r["horizons"].items()}).T)
        if "confusion_matrix" in r:
            cm = r["confusion_matrix"]
            st.plotly_chart(C.plot_style(px.imshow(np.array(cm["matrix"]), x=cm["labels_pred"], y=cm["labels_real"], text_auto=True,
                                                   color_continuous_scale=["#F6F4EF", C.TEAL], title="Matriz de confusión (prueba)"), 380))
    with tab3:
        from medihelp.features import ADMISSION_CATEGORICAL, ADMISSION_NUMERIC
        from medihelp.ml.common import load_admission_dataset
        from medihelp.ml.drift import DriftDetector
        df = load_admission_dataset(C.DATA_DIR)
        df["_m"] = pd.to_datetime(df["arrival_time"]).dt.to_period("M").astype(str)
        months = sorted(df["_m"].unique())
        c1, c2 = st.columns(2)
        ref_m = c1.multiselect("Periodo de referencia", months, default=months[:2])
        cur_m = c2.selectbox("Periodo actual", months, index=len(months) - 1)
        if ref_m:
            det = DriftDetector(df[df["_m"].isin(ref_m)], ADMISSION_NUMERIC, ADMISSION_CATEGORICAL)
            rep = det.feature_report(df[df["_m"] == cur_m])
            summ = det.summary(df[df["_m"] == cur_m])
            C.cards([("Variables evaluadas", summ["n_features"], "PSI + KS"), ("Deriva alta", summ["n_high"], "PSI > 0.25", "alert" if summ["n_high"] else "ok"),
                     ("Deriva moderada", summ["n_moderate"], "0.1 < PSI ≤ 0.25", "warn"), ("PSI máximo", f"{summ['max_psi']:.3f}", ", ".join(summ["top_drifting"][:3]))])
            top = rep.dropna(subset=["psi"]).head(15)
            st.plotly_chart(C.plot_style(px.bar(top, x="psi", y="feature", color="level", orientation="h", title="Top PSI",
                                                color_discrete_map={"alto": C.CORAL, "moderado": C.AMBER, "sin deriva": C.TEAL})
                                         .update_yaxes(autorange="reversed"), 360))
        st.markdown("##### Reentrenamiento champion / challenger")
        c1, c2 = st.columns([2, 1])
        task = c1.selectbox("Objetivo a reentrenar", [k for k, s in TASK_SPECS.items() if s["task"] != "timeseries"])
        promote = c2.checkbox("Promover si mejora", value=True)
        if st.button("Reentrenar ahora (modo rápido)", type="primary"):
            from medihelp.ml.retraining import RetrainingEngine
            with st.spinner("Entrenando retador con etiquetas disponibles y feedback validado..."):
                res = RetrainingEngine(C.DATA_DIR, C.MODELS_DIR, reg).retrain(task, promote_if_better=promote, fast=True)
            pm = res["primary_metric"]
            ch = (res["champion"] or {}).get(pm)
            st.success(f"Retador {res['challenger_version']}: {pm}={res['challenger'][pm]:.4f} vs campeón {ch if ch is None else round(ch, 4)} "
                       f"en holdout reciente (n={res['holdout_rows']}). {'PROMOVIDO a producción' if res['promoted'] else 'Queda en staging'}.")
            st.cache_resource.clear()
    with tab4:
        tl_p = C.REPORTS_DIR / "continuous_learning" / "continuous_learning_timeline.csv"
        inc_p = C.REPORTS_DIR / "continuous_learning" / "incremental_learning_prequential.csv"
        if not tl_p.exists():
            st.info("Ejecute `.\\.venv\\Scripts\\medihelp simulate --data-dir data` para la simulación de aprendizaje continuo.")
        else:
            tl = pd.read_csv(tl_p)
            st.dataframe(tl, hide_index=True)
            fig = go.Figure()
            col = [c for c in tl.columns if c.startswith("live_") and c != "live_brier"][0]
            fig.add_scatter(x=tl["period"], y=tl[col], name="AUC en vivo (campeón)", mode="lines+markers", line=dict(color=C.TEAL))
            if "challenger_holdout" in tl:
                fig.add_scatter(x=tl["period"], y=tl["challenger_holdout"], name="Retador (holdout)", mode="markers",
                                marker=dict(color=C.AMBER, size=10))
            if inc_p.exists():
                inc = pd.read_csv(inc_p)
                fig.add_scatter(x=inc["period"], y=inc["auc_prequential_cumulative"], name=f"Incremental ({inc['backend'].iloc[0]})",
                                line=dict(color=C.CORAL, dash="dot"))
            st.plotly_chart(C.plot_style(fig.update_layout(title="Desempeño mensual"), 320))
