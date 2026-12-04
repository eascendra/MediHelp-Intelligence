"""Markdown report writers: data dictionary, generation report and model evaluation report (all from real files)."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .catalogs.clinical import FAMILIES, LABS, VITALS
from .features import ADMISSION_CATEGORICAL, ADMISSION_NUMERIC, SNAPSHOT_DYNAMIC_NUMERIC
from .ml.tasks import TASK_SPECS
from .schema import TABLES, rel_path


def _fmt(v, nd=3):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


# ====================================================================================== data dictionary
FEATURE_DOC = {
    "age_years": "Edad en años al llegar.", "sex_female": "1 = femenino.", "is_pediatric": "1 si edad < 18.",
    "triage_level": "Triage I-V (vacío en programadas).", "distance_km_sim": "Distancia simulada a la sede.",
    "socioeconomic_stratum": "Estrato 1-6 simulado.", "n_comorbidities": "Número de comorbilidades crónicas.",
    "comorbidity_burden": "Carga ponderada de comorbilidad (tipo Charlson simplificado).",
    "prior_admissions": "Atenciones previas del paciente.", "prior_admissions_365d": "Atenciones previas en 365 días.",
    "days_since_last_discharge": "Días desde el último egreso (vacío si primera atención).",
    "last_los_hours": "Estancia de la atención previa.", "prior_icu_count": "Estancias previas en UCI.",
    "arrival_hour": "Hora de llegada.", "arrival_weekday": "Día de la semana (0=lunes).", "arrival_month": "Mes.",
    "is_weekend": "Fin de semana.", "is_holiday": "Festivo.", "is_night": "Llegada nocturna (19-07 h).",
    "demand_multiplier": "Multiplicador de demanda planificado (contexto temporal).", "active_event": "Evento extraordinario activo.",
    "occupancy_at_arrival": "Ocupación de hospitalización en la última fotografía antes de llegar.",
    "icu_occupancy_at_arrival": "Ocupación UCI al llegar.", "waiting_at_arrival": "Pacientes esperando cama al llegar.",
    "weight_kg": "Peso observado (puede faltar).", "height_cm": "Talla observada.", "bmi": "IMC observado.",
    "v_map": "Presión arterial media del último par PAS/PAD observado.", "ews_score": "Puntaje de alerta temprana (≥3 componentes).",
    "n_vitals_obs": "Número de mediciones de signos vitales disponibles.", "n_labs_available": "Laboratorios con resultado disponible.",
}


def write_data_dictionary(path) -> None:
    lines = ["# Diccionario de datos — Medihelp (datos 100% sintéticos)", "",
             "Todas las tablas se escriben en CSV UTF-8 (y Parquet cuando `scale.write_parquet: true`).",
             "Las marcas de tiempo usan el formato `YYYY-MM-DD HH:MM:SS` (hora local simulada).", "",
             "## Estructura de carpetas", "",
             "| Carpeta | Contenido |", "|---|---|",
             "| `raw/` | Tablas operativas/administrativas tal como las registraría el HIS (identidad, atenciones, diagnósticos, procedimientos, evolución, estancias, eventos, recursos, ocupación, contexto temporal, tablas de IA). |",
             "| `observed/` | Mediciones observadas con faltantes MCAR/MAR/MNAR (signos vitales, laboratorios, antropometría). |",
             "| `ground_truth/` | Valores verdaderos y desenlaces completos + etiquetas. **Nunca se usan como variables predictoras.** |",
             "| `consolidated/` | `admissions_consolidated`: una fila por atención a la hora de observación (sin fuga). |",
             "| `longitudinal/` | Fotografías diarias de estancia, línea de tiempo por paciente y serie diaria del censo. |",
             "| `metadata/` | Metadatos, manifiesto de tablas, configuración usada, resumen de generación. |", ""]
    groups = []
    for t, s in TABLES.items():
        if s["group"] not in groups:
            groups.append(s["group"])
    for g in groups:
        lines += [f"## {g}", ""]
        for t, s in TABLES.items():
            if s["group"] != g:
                continue
            lines += [f"### `{rel_path(t)}`", "", s["description"], ""]
            if t in ("admissions_consolidated", "stay_snapshots"):
                lines += ["| Columna | Descripción |", "|---|---|"]
                base_cols = [c for c in s["columns"] if not s["columns"][c].startswith("Variable predictora")]
                for c in base_cols:
                    lines.append(f"| `{c}` | {s['columns'][c]} |")
                lines += ["", "Variables predictoras (ver sección *Variables de modelado*).", ""]
                continue
            lines += ["| Columna | Descripción |", "|---|---|"]
            for c, desc in s["columns"].items():
                lines.append(f"| `{c}` | {desc} |")
            lines.append("")
    lines += ["## Variables de modelado", "",
              "Calculadas con `medihelp.features` usando solo información con `measured_at <= t` y `available_at <= t`.", "",
              "| Variable | Tipo | Descripción |", "|---|---|---|"]
    for c in ADMISSION_NUMERIC:
        if c.startswith("v_") and c[2:] in VITALS:
            d = f"Último valor observado de {VITALS[c[2:]]['name']} ({VITALS[c[2:]]['unit']})."
        elif c.startswith("lab_") and c[4:] in LABS:
            d = f"Último resultado disponible de {LABS[c[4:]]['name']} ({LABS[c[4:]]['unit']})."
        elif c.startswith("cm_"):
            d = f"Comorbilidad crónica `{c[3:]}` (0/1)."
        else:
            d = FEATURE_DOC.get(c, "")
        lines.append(f"| `{c}` | numérica | {d} |")
    for c in ADMISSION_CATEGORICAL:
        lines.append(f"| `{c}` | categórica | |")
    for c in SNAPSHOT_DYNAMIC_NUMERIC + ["current_unit"]:
        lines.append(f"| `{c}` | fotografía | Variable dinámica de la estancia en el momento de la fotografía. |")
    lines += ["", "## Objetivos (definiciones operativas)", "", "| # | Objetivo | Definición |", "|---|---|---|"]
    for i, (t, s) in enumerate(TASK_SPECS.items(), 1):
        lines.append(f"| {i} | `{t}` | {s['definition']} |")
    lines += ["", "## Familias clínicas", "", "| Clave | Nombre | CIE-10 incluidos |", "|---|---|---|"]
    for f in FAMILIES:
        lines.append(f"| `{f['key']}` | {f['name']} | {', '.join(d['icd10'] for d in f['diagnoses'])} |")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


# ====================================================================================== generation report
def write_generation_report(data_dir, path, scale_benchmarks: dict | None = None) -> dict:
    d = Path(data_dir)
    meta = pd.read_csv(d / rel_path("dataset_metadata"))
    meta = dict(zip(meta["key"], meta["value"]))
    summ = json.loads((d / "metadata" / "generation_summary.json").read_text(encoding="utf-8"))
    a = pd.read_csv(d / rel_path("admissions"), parse_dates=["arrival_time"])
    p = pd.read_csv(d / rel_path("patients"))
    o = pd.read_csv(d / rel_path("admission_outcomes"))
    occ = pd.read_csv(d / rel_path("bed_occupancy"))
    lab = pd.read_csv(d / rel_path("labels_admission"))
    snap = pd.read_csv(d / rel_path("labels_stay_snapshots"))
    vit = pd.read_csv(d / rel_path("vitals"), usecols=["variable", "is_missing", "missing_reason"])
    labs = pd.read_csv(d / rel_path("lab_results"), usecols=["measurement_status", "missing_reason"])
    ctx = pd.read_csv(d / rel_path("temporal_context"))
    m = a.merge(o[["admission_id", "died", "clinically_required_unit", "los_hours_true", "deterioration_time",
                   "icu_transfer_time", "complication"]], on="admission_id")
    hosp = m[m["was_hospitalized"]]
    pats = a.groupby("patient_id").size()
    stats = {
        "patients": int(len(p)), "admissions": int(len(a)), "hospitalized_share": float(a["was_hospitalized"].mean()),
        "repeat_patients_share": float((pats > 1).mean()), "max_admissions_per_patient": int(pats.max()),
        "pediatric_patients_share": float(p["is_pediatric_at_first_admission"].mean()),
        "female_share": float((p["sex"] == "F").mean()), "mortality_hospitalized": float(hosp["died"].mean()),
        "los_median_h": float(hosp["los_hours"].median()), "los_mean_h": float(hosp["los_hours"].mean()),
        "censored_at_cutoff": int((a["status_at_cutoff"] == "hospitalizado_al_corte").sum()),
        "readmission_30d_rate": float(lab["readmission_within_30d"].mean()),
        "deterioration_share": float(o["deterioration_time"].notna().mean()),
        "icu_transfer_share": float(o["icu_transfer_time"].notna().mean()),
        "complication_share": float(o["complication"].notna().mean()),
        "vitals_missing_rate": float(vit["is_missing"].mean()),
    }
    L = ["# Reporte de generación — Medihelp Synthetic Data Engine", "",
         f"> {meta.get('disclaimer')}", "",
         "## Parámetros", "",
         f"- Configuración: `{Path(meta.get('config_path', '')).name}` (hash `{meta.get('config_hash')}`), semilla **{meta.get('seed')}**",
         f"- Periodo: {meta.get('period_start')} → corte {meta.get('period_end_cutoff')}",
         f"- Hospital: {meta.get('hospital')} — complejidad {meta.get('complexity')} — geografía {meta.get('geography')}",
         f"- Capacidad de camas: `{meta.get('bed_capacity')}`",
         f"- Hora de observación del consolidado: llegada + {meta.get('observation_hours_after_arrival')} h",
         f"- Tiempo de generación: {meta.get('elapsed_seconds')} s, {int(float(meta.get('simulation_events', 0))):,} eventos de simulación", "",
         "## Volumen por tabla", "", "| Tabla | Capa | Filas |", "|---|---|---|"]
    for t, n in summ["rows"].items():
        if t in TABLES:
            L.append(f"| `{t}` | {TABLES[t]['layer']} | {int(n):,} |")
    L += ["", "## Indicadores principales", "", "| Indicador | Valor |", "|---|---|"]
    labels = {"patients": "Pacientes únicos", "admissions": "Atenciones", "hospitalized_share": "Proporción hospitalizada",
              "repeat_patients_share": "Pacientes con >1 atención", "max_admissions_per_patient": "Máx. atenciones por paciente",
              "pediatric_patients_share": "Pacientes pediátricos", "female_share": "Proporción femenina",
              "mortality_hospitalized": "Mortalidad intrahospitalaria (hospitalizados)", "los_median_h": "Estancia mediana (h)",
              "los_mean_h": "Estancia media (h)", "censored_at_cutoff": "Hospitalizados al corte (censurados)",
              "readmission_30d_rate": "Reingreso ≤30 días (etiquetas conocibles)",
              "deterioration_share": "Atenciones con deterioro", "icu_transfer_share": "Traslados a UCI",
              "complication_share": "Atenciones con complicación", "vitals_missing_rate": "Faltantes en signos vitales"}
    for k, v in stats.items():
        vv = f"{v:.1%}" if isinstance(v, float) and v <= 1 and "los" not in k else (f"{v:.1f}" if isinstance(v, float) else f"{v:,}")
        L.append(f"| {labels[k]} | {vv} |")
    fam = a["clinical_family"].value_counts()
    L += ["", "## Distribución por familia clínica", "", "| Familia | Atenciones | % | Mortalidad hosp. | Estancia mediana (h) |", "|---|---|---|---|---|"]
    for f_, n in fam.items():
        h = hosp[hosp["clinical_family"] == f_]
        L.append(f"| {f_} | {n} | {n / len(a):.1%} | {_fmt(h['died'].mean() if len(h) else np.nan)} | {_fmt(h['los_hours'].median(), 1)} |")
    L += ["", "## Unidades: requerida vs. predicha (triage) vs. real", "",
          "| Unidad | Requerida (latente) | Predicha triage v0 | Primera unidad real | Ocupación media |", "|---|---|---|---|---|"]
    req, pre, act = m["clinically_required_unit"].value_counts(), a["predicted_unit"].value_counts(), a["actual_unit"].value_counts()
    om = occ.groupby("unit")["occupancy_rate"].mean()
    for u in ["Observación", "Hospitalización general", "Cuidados intermedios", "UCI adultos", "Aislamiento", "Pediatría", "Obstetricia",
              "Urgencias (espera de cama)"]:
        L.append(f"| {u} | {int(req.get(u, 0))} | {int(pre.get(u, 0))} | {int(act.get(u, 0))} | {_fmt(om.get(u), 2)} |")
    agree = (m["predicted_unit"] == m["clinically_required_unit"]).mean()
    L += ["", f"Concordancia triage v0 vs. unidad requerida: **{agree:.1%}**. "
              f"Espera por cama (hospitalizados): mediana {hosp['wait_for_bed_hours'].median():.1f} h, "
              f"p90 {hosp['wait_for_bed_hours'].quantile(0.9):.1f} h.", ""]
    L += ["## Faltantes (MCAR / MAR / MNAR)", "", "| Variable vital | % faltante |", "|---|---|"]
    for v, r in vit.groupby("variable")["is_missing"].mean().items():
        L.append(f"| {v} | {r:.1%} |")
    mech = pd.concat([vit["missing_reason"], labs["missing_reason"]]).dropna().value_counts()
    L += ["", "| Mecanismo / motivo | Registros |", "|---|---|"] + [f"| `{k}` | {v:,} |" for k, v in mech.items()]
    L += ["", "| Estado de laboratorio | Registros |", "|---|---|"] + [
        f"| {k} | {v:,} |" for k, v in labs["measurement_status"].value_counts().items()]
    a["month"] = a["arrival_time"].dt.to_period("M").astype(str)
    a["wd"] = a["arrival_time"].dt.weekday
    L += ["", "## Estacionalidad y eventos (simulados)", "", "| Mes | Llegadas |", "|---|---|"] + [
        f"| {k} | {v} |" for k, v in a.groupby("month").size().items()]
    wd = a.groupby("wd").size()
    L += ["", "Llegadas por día de la semana (0=lunes): " + ", ".join(f"{k}: {v}" for k, v in wd.items()), ""]
    ev = ctx[ctx["active_events"].fillna("").str.len() > 0]
    if len(ev):
        L += ["Eventos extraordinarios simulados activos: " + ", ".join(sorted(set("|".join(ev["active_events"]).split("|")))), ""]
    L += ["## Etiquetas disponibles", "", "| Objetivo | Filas con etiqueta | Tasa / media |", "|---|---|---|",
          f"| hospitalization_required | {lab['hospitalization_required'].notna().sum()} | {lab['hospitalization_required'].mean():.1%} |",
          f"| length_of_stay_hours | {lab['length_of_stay_hours'].notna().sum()} | {lab['length_of_stay_hours'].mean():.1f} h |",
          f"| clinically_required_unit | {(lab['clinically_required_unit'].fillna('') != '').sum()} | 7 clases |",
          f"| readmission_within_30d | {lab['readmission_within_30d'].notna().sum()} | {lab['readmission_within_30d'].mean():.1%} |",
          f"| discharge_within_24h | {snap['discharge_within_24h'].notna().sum()} | {snap['discharge_within_24h'].mean():.1%} |",
          f"| deterioration_within_24h | {snap['deterioration_within_24h'].notna().sum()} | {snap['deterioration_within_24h'].mean():.1%} |",
          f"| icu_transfer_within_24h | {snap['icu_transfer_within_24h'].notna().sum()} | {snap['icu_transfer_within_24h'].mean():.1%} |",
          f"| remaining_stay_hours | {snap['remaining_stay_hours'].notna().sum()} | {snap['remaining_stay_hours'].mean():.1f} h |",
          f"| daily_admissions / future_bed_occupancy | {len(ctx)} días | — |", ""]
    if scale_benchmarks:
        L += ["## Escalabilidad (mediciones reales en esta máquina)", "",
              "| Config | Atenciones | Pacientes | Tiempo (s) | Atenciones/s | Tamaño en disco (MB) |", "|---|---|---|---|---|---|"]
        for name, b in scale_benchmarks.items():
            L.append(f"| `{name}` | {b['admissions']:,} | {b['patients']:,} | {b['seconds']:.0f} | {b['admissions'] / b['seconds']:.0f} | {b['disk_mb']:.0f} |")
        L += ["", "Las configuraciones `scale_100k`, `scale_500k` y `scale_1m` usan el mismo camino de código (escritura por lotes, "
              "estado acotado en memoria); el tiempo esperado escala aproximadamente lineal con el número de atenciones "
              "y la frecuencia de mediciones configurada.", ""]
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")
    return stats


# ====================================================================================== model report
def write_model_report(reports_dir, path) -> None:
    rd = Path(reports_dir)
    res = json.loads((rd / "model_metrics.json").read_text(encoding="utf-8"))
    sim_p = rd / "continuous_learning" / "continuous_learning_summary.json"
    sim = json.loads(sim_p.read_text(encoding="utf-8")) if sim_p.exists() else None
    L = ["# Reporte de evaluación de modelos — Medihelp AI Prototype", "",
         "> Métricas REALES calculadas sobre el conjunto de prueba temporal (último 15% cronológico de las filas con "
         "etiqueta conocida) de datos 100% sintéticos. No son métricas clínicas ni de desempeño en pacientes reales.", "",
         f"- Generado: {res['generated_at']} — datos: `{res['data_dir']}` — tiempo total de entrenamiento: {res.get('total_seconds')} s",
         f"- Filas: {res['datasets']['admission_rows']} atenciones, {res['datasets']['snapshot_rows']} fotografías diarias",
         "- Librerías disponibles: " + ", ".join(f"{k}={'sí' if v else 'no'}" for k, v in res["libraries"].items()),
         "- Protocolo: split temporal 70/15/15 por tarea; selección del algoritmo en validación; calibración Platt e "
         "umbral F1 en validación (binarias); intervalos split-conformal 80% (regresión); evaluación única en prueba.", "",
         "## Resumen", "", "| # | Objetivo | Mejor modelo | Métrica principal (prueba) | Línea base | n prueba |", "|---|---|---|---|---|---|"]
    for i, (t, spec) in enumerate(TASK_SPECS.items(), 1):
        r = res["tasks"].get(t)
        if not r:
            continue
        if "status" in r:
            L.append(f"| {i} | `{t}` | — | {r['status']} | — | — |")
            continue
        if t == "future_bed_occupancy":
            h1 = r["horizons"]["h1"]
            nv = h1["all_models"].get("persistence_lag1", {}).get("mae")
            L.append(f"| {i} | `{t}` (+1/+2/+3 d) | {h1['best_algorithm']} | MAE +1d = {_fmt(h1['test_metrics']['mae'], 2)} camas; "
                     f"+2d = {_fmt(r['horizons']['h2']['test_metrics']['mae'], 2)}; +3d = {_fmt(r['horizons']['h3']['test_metrics']['mae'], 2)} "
                     f"| persistencia MAE {_fmt(nv, 2)} | {h1['test_metrics']['n_days']} días |")
            continue
        if t == "daily_admissions":
            nv = r["all_models"].get("seasonal_naive_lag7", {}).get("mae")
            L.append(f"| {i} | `{t}` | {r['best_algorithm']} | MAE = {_fmt(r['test_metrics']['mae'], 2)} llegadas/día | "
                     f"naive estacional MAE {_fmt(nv, 2)} | {r['test_metrics']['n_days']} días |")
            continue
        tm = r["test_metrics"]
        alg = r["selection"]["best_algorithm"] + (" + router" if any(v == "specialist" for v in r.get("router", {}).get("routing", {}).values()) else "")
        if spec["task"] == "binary":
            base = r["baselines"].get("heuristic_triage_v0", {}).get("roc_auc")
            bs = f"heurística AUC {_fmt(base)}" if base is not None else f"Brier prevalencia {_fmt(r['baselines']['prevalence_brier'])}"
            L.append(f"| {i} | `{t}` | {alg} | ROC-AUC {_fmt(tm['roc_auc'])} · PR-AUC {_fmt(tm['pr_auc'])} · Brier {_fmt(tm['brier'])} | {bs} | {tm['n']} |")
        elif spec["task"] == "multiclass":
            hb = r["baselines"].get("heuristic_triage_v0", {})
            L.append(f"| {i} | `{t}` | {alg} | macro-F1 {_fmt(tm['macro_f1'])} · exactitud {_fmt(tm['accuracy'])} | "
                     f"heurística macro-F1 {_fmt(hb.get('macro_f1'))} / exactitud {_fmt(hb.get('accuracy'))} | {tm['n']} |")
        else:
            hb = r["baselines"].get("heuristic_triage_v0", {}).get("mae_h")
            extra = f"; heurística {_fmt(hb, 1)}" if hb is not None else ""
            L.append(f"| {i} | `{t}` | {alg} | MAE {_fmt(tm['mae_h'], 1)} h · cobertura IC80 {_fmt(tm.get('interval_coverage_80'))} | "
                     f"mediana MAE {_fmt(r['baselines']['median_train_mae_h'], 1)} h{extra} | {tm['n']} |")
    L.append("")
    for t, spec in TASK_SPECS.items():
        r = res["tasks"].get(t)
        if not r or "status" in r:
            continue
        L += [f"## `{t}`", "", f"*Definición:* {spec['definition']}", ""]
        if spec["task"] == "timeseries":
            blocks = {"": r} if t == "daily_admissions" else {f" (+{k[1:]} d)": v for k, v in r["horizons"].items()}
            for suf, b in blocks.items():
                L += [f"| Modelo{suf} | MAE | RMSE | sMAPE % |", "|---|---|---|---|"]
                for name, mm in b["all_models"].items():
                    L.append(f"| {name}{' **(seleccionado)**' if name == b['best_algorithm'] else ''} | {_fmt(mm.get('mae'), 2)} | "
                             f"{_fmt(mm.get('rmse'), 2)} | {_fmt(mm.get('smape_pct'), 1)} |")
                L.append("")
            continue
        L += [f"Filas: train {r['rows']['train']}, valid {r['rows']['valid']}, test {r['rows']['test']}. "
              f"Algoritmo seleccionado: **{r['selection']['best_algorithm']}**.", "",
              "| Candidato | Puntaje validación (mayor = mejor) | Segundos |", "|---|---|---|"]
        for name, sc in r["selection"]["valid_scores"].items():
            L.append(f"| {name} | {_fmt(sc, 4) if isinstance(sc, (int, float)) else sc} | {r['selection']['fit_seconds'].get(name, '—')} |")
        L += ["", "Métricas en prueba:", "", "| Métrica | Valor |", "|---|---|"]
        for k, v in r["test_metrics"].items():
            L.append(f"| {k} | {_fmt(v, 4)} |")
        if "router" in r:
            L += ["", "ModelRouter por segmento (decisión basada en validación):", "", "| Segmento | Decisión | Filas train |", "|---|---|---|"]
            for seg, dct in r["router"]["decisions"].items():
                L.append(f"| {seg} | {dct.get('decision')} | {dct.get('train_rows')} |")
        if "survival" in r:
            s = r["survival"]
            L += ["", "Modelos de supervivencia (censura por corte de datos):", "", "| Modelo | C-index | Detalle |", "|---|---|---|"]
            w = s.get("weibull_aft", {})
            L.append(f"| Weibull AFT (propio) | {_fmt(w.get('c_index'))} | MAE eventos {_fmt(w.get('mae_h_observed'), 1)} h; "
                     f"cobertura IC80 {_fmt(w.get('interval_coverage_80_observed'))} |")
            c = s.get("cox_ph_lifelines", {})
            L.append(f"| Cox PH (lifelines) | {_fmt(c.get('c_index'))} | {c.get('status') or c.get('error') or 'penalizer=0.1'} |")
            L.append(f"\nTasa de censura en prueba: {_fmt(s.get('censoring_rate_test'))}")
        if "baselines" in r:
            L += ["", "Líneas base: `" + json.dumps(r["baselines"], ensure_ascii=False, default=str)[:600] + "`"]
        if r.get("permutation_importance_test"):
            L += ["", "Importancia por permutación (prueba, top 8):", "", "| Variable | Caída de la métrica |", "|---|---|"]
            for it in r["permutation_importance_test"][:8]:
                L.append(f"| `{it['feature']}` | {_fmt(it['importance'], 4)} |")
        if "confusion_matrix" in r:
            cm = r["confusion_matrix"]
            L += ["", "Matriz de confusión (filas = real, columnas = predicha):", "",
                  "| real \\ pred | " + " | ".join(cm["labels_pred"]) + " |", "|---" * (len(cm["labels_pred"]) + 1) + "|"]
            for lab_, row in zip(cm["labels_real"], cm["matrix"]):
                L.append(f"| {lab_} | " + " | ".join(str(x) for x in row) + " |")
        L.append("")
    if sim:
        L += ["## Aprendizaje continuo (simulación cronológica)", "",
              f"Tarea: `{sim['task']}`; periodos mensuales: {sim['periods']}. Cada mes: el modelo en producción predice las "
              "atenciones nuevas, se mide deriva (PSI/KS) contra la referencia de entrenamiento, y si hay disparadores "
              "(deriva, degradación o ≥40 etiquetas nuevas) el RetrainingEngine entrena un retador con etiquetas ya "
              "disponibles y lo compara con el campeón en un holdout reciente.", "",
              "| Periodo | n | Versión campeón | AUC en vivo | PSI máx | Reentrena | Retador AUC | Campeón AUC | Promovido |",
              "|---|---|---|---|---|---|---|---|---|"]
        for row in sim["timeline"]:
            L.append(f"| {row['period']} | {row['n_live']} | {row['champion_version']} | {_fmt(row.get('live_roc_auc'))} | "
                     f"{_fmt(row.get('drift_max_psi'))} | {'sí' if row['retrain_triggered'] else 'no'} | "
                     f"{_fmt(row.get('challenger_holdout'))} | {_fmt(row.get('champion_holdout'))} | "
                     f"{'sí' if row.get('promoted') else ('no' if row['retrain_triggered'] else '—')} |")
        L += ["", f"Aprendizaje incremental ({sim.get('incremental_backend')}): AUC precuencial acumulado final = "
                  f"{_fmt(sim.get('incremental_final_auc'))}.", ""]
    L += ["## Limitaciones", "",
          "- Conjunto demo pequeño (~900 atenciones, 6 meses): varianza alta de métricas, especialmente en eventos raros "
          "(deterioro, traslado a UCI) y en reingreso. Con `configs/scale_10k.yaml` las estimaciones son más estables.",
          "- Las relaciones son las codificadas en el simulador: un buen desempeño aquí NO implica validez clínica.",
          "- La regresión de estancia excluye las últimas 3 semanas (censura administrativa); los modelos de supervivencia "
          "usan todas las filas con censura.", ""]
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")
