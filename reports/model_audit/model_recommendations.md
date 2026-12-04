# Recomendaciones de modelos — Auditoría Medihelp

Generado: 2026-12-04 14:01:49

> Experimentos independientes. **No se promovió automáticamente ningún modelo.**
> Los resultados originales en `reports/model_metrics.json` se conservan intactos.

## 1. Hallazgos de datos / leakage

- No se detectaron FALLAS duras de solapamiento feature↔target ni nombres prohibidos.

Advertencias relevantes:
- **WARN** `proxy_watchlist` / admission: proxies_clínicos_legítimos=['demand_multiplier', 'ews_score', 'n_labs_available', 'n_vitals_obs', 'occupancy_at_arrival', 'triage_level']
- **WARN** `proxy_watchlist` / snapshot: proxies_clínicos_legítimos=['complication_recorded', 'demand_multiplier', 'evolution_status_code', 'ews_score', 'in_icu_now', 'max_ews_24h', 'n_labs_available', 'n_vitals_obs', 'occupancy_at_arrival', 'oxygen_support_code', 'triage_level', 'waiting_for_bed_now']
- **WARN** `patient_overlap_train_test` / hospitalization_required: pacientes en train∩test=59, valid∩test=9. Split actual es temporal por llegada, no por paciente.
- **WARN** `patient_overlap_train_test` / length_of_stay_hours: pacientes en train∩test=35, valid∩test=7. Split actual es temporal por llegada, no por paciente.
- **WARN** `patient_overlap_train_test` / clinically_required_unit: pacientes en train∩test=59, valid∩test=9. Split actual es temporal por llegada, no por paciente.
- **WARN** `patient_overlap_train_test` / discharge_within_24h: pacientes en train∩test=36, valid∩test=9. Split actual es temporal por llegada, no por paciente.
- **WARN** `patient_overlap_train_test` / deterioration_within_24h: pacientes en train∩test=35, valid∩test=9. Split actual es temporal por llegada, no por paciente.
- **WARN** `patient_overlap_train_test` / icu_transfer_within_24h: pacientes en train∩test=34, valid∩test=9. Split actual es temporal por llegada, no por paciente.
- **WARN** `patient_overlap_train_test` / readmission_within_30d: pacientes en train∩test=48, valid∩test=5. Split actual es temporal por llegada, no por paciente.
- **WARN** `patient_overlap_train_test` / remaining_stay_hours: pacientes en train∩test=35, valid∩test=7. Split actual es temporal por llegada, no por paciente.

### Interpretación del split

- El protocolo original usa **split temporal 70/15/15** por tiempo de llegada.
- **No** garantiza separación estricta por `patient_id`: un mismo paciente puede aparecer en train y test
  si tiene ingresos en ventanas distintas. Esto no es leakage de futuro dentro del ingreso, pero sí
  correlación intra-paciente entre particiones.
- Las features de `admissions_consolidated` / `stay_snapshots` están definidas point-in-time;
  variables proxy clínicas (`triage_level`, `ews_score`, `n_labs_available`, etc.) son legítimas en t
  pero concentran señal y deben interpretarse con cautela.

## 2. Comparación original vs optimizado

| Tarea | Métrica | Original | Optimizado | Δ | Lectura |
|---|---|---:|---:|---:|---|
| `hospitalization_required` | roc_auc | 0.86082 | 0.88273 | 0.02191 | Δ dentro del ruido esperado del demo → no hay evidencia sólida de mejora real |
| `length_of_stay_hours` | mae | 57.46965 | 58.48509 | 1.01544 | Δ dentro del ruido esperado del demo → no hay evidencia sólida de mejora real |
| `clinically_required_unit` | macro_f1 | 0.44979 | 0.49226 | 0.04247 | mejora en test; verificar estabilidad CV y calibración antes de considerar promoción manual |
| `discharge_within_24h` | roc_auc | 0.74324 | 0.76582 | 0.02258 | Δ dentro del ruido esperado del demo → no hay evidencia sólida de mejora real |
| `deterioration_within_24h` | roc_auc | 0.70913 | 0.73942 | 0.03029 | mejora en test; verificar estabilidad CV y calibración antes de considerar promoción manual |
| `icu_transfer_within_24h` | roc_auc | 0.79431 | 0.7872 | -0.00711 | Δ dentro del ruido esperado del demo → no hay evidencia sólida de mejora real |
| `readmission_within_30d` | roc_auc | 0.65308 | 0.63532 | -0.01776 | Δ dentro del ruido esperado del demo → no hay evidencia sólida de mejora real |
| `remaining_stay_hours` | mae | 52.1873 | 51.68422 | -0.50308 | Δ dentro del ruido esperado del demo → no hay evidencia sólida de mejora real |

## 3. Mejoras reales vs posible sobreajuste

- **Mejora real** solo si: (a) el test temporal no se usó en la búsqueda, (b) CV temporal estable,
  (c) ganancia > ruido esperado dado n de prueba pequeño del demo.
- El dataset demo (~480 pacientes / ~860 ingresos) produce **intervalos amplios**; ganancias < 0.02 AUC
  o < 5% MAE suelen ser ruido o sobreajuste a la ventana de prueba.
- Calibración Platt y umbral F1 se ajustan en validación: pueden mejorar Brier/F1 sin mejorar discriminación.
- Selección MI top-25 reduce varianza pero puede perder rare-event signal (deterioro / UCI).
- **No promover** un modelo optimizado si empeora calibración (Brier) o especificidad crítica,
  aunque mejore AUC marginalmente.

## 4. Recomendaciones por tarea

### `hospitalization_required`
- Conservar original: **True**
- Candidato experimental: `logistic_regression__all`
- Motivo: Conservar original; ganancia no supera ruido muestral.

### `length_of_stay_hours`
- Conservar original: **True**
- Candidato experimental: `random_forest__all`
- Motivo: Conservar original; ganancia no supera ruido muestral.

### `clinically_required_unit`
- Conservar original: **True**
- Candidato experimental: `xgboost__all`
- Motivo: Candidato experimental `xgboost__all` mejora macro_f1 en test, pero n de prueba es limitado: no promover automáticamente; repetir en dataset mayor.

### `discharge_within_24h`
- Conservar original: **True**
- Candidato experimental: `catboost__all`
- Motivo: Conservar original; ganancia no supera ruido muestral.

### `deterioration_within_24h`
- Conservar original: **True**
- Candidato experimental: `xgboost__mi_top25`
- Motivo: Candidato experimental `xgboost__mi_top25` mejora roc_auc en test, pero n de prueba es limitado: no promover automáticamente; repetir en dataset mayor.

### `icu_transfer_within_24h`
- Conservar original: **True**
- Candidato experimental: `logistic_regression__all`
- Motivo: Conservar original; ganancia no supera ruido muestral.

### `readmission_within_30d`
- Conservar original: **True**
- Candidato experimental: `random_forest__all`
- Motivo: Conservar original; ganancia no supera ruido muestral.

### `remaining_stay_hours`
- Conservar original: **True**
- Candidato experimental: `xgboost__all`
- Motivo: Conservar original; ganancia no supera ruido muestral.

## 5. Subgrupos

- Filas de subgrupo con n insuficiente (no fiables): **128**.
- Umbral mínimo usado: n ≥ 30.
- No usar diferencias entre subgrupos pequeños como evidencia de sesgo clínico real.

## 6. Robustez

- Escenarios aplicados como **perturbaciones controladas** sobre el test (no regeneración completa).
- Caídas grandes bajo `missingness_up` o `more_critical` indican dependencia de completitud / triage.
- Para promoción futura: exigir no-degradación material en baseline + capacity_stress + missingness_up.

## 7. Limitaciones del experimento de auditoría

- Búsqueda de hiperparámetros con `RandomizedSearchCV` + `TimeSeriesSplit(n_splits=2)` y rejillas reducidas (memoria).
- CatBoost **no** se buscó en la tarea multiclase `clinically_required_unit` (coste de memoria en Windows demo).
- Escenarios de robustez = perturbaciones del test, no regeneración completa del hospital sintético.
- El refit usado para matrices/subgrupos desactiva ensambles; la referencia oficial de “original” es `reports/model_metrics.json`.

## 8. Acción

- Artefactos en `reports/model_audit/`.
- Metadatos experimentales en `reports/model_audit/experimental_models/` (`promoted: false`).
- Registro de producción (`models/`) **sin cambios**.
- Re-ejecutar: `medihelp audit --data-dir data --n-iter 4`
