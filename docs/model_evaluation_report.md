# Reporte de evaluación de modelos — Medihelp AI Prototype

> Métricas REALES calculadas sobre el conjunto de prueba temporal (último 15% cronológico de las filas con etiqueta conocida) de datos 100% sintéticos. No son métricas clínicas ni de desempeño en pacientes reales.

- Generado: 2026-12-04 13:00:07 — datos: `data` — tiempo total de entrenamiento: 442.5 s
- Filas: 861 atenciones, 3958 fotografías diarias
- Librerías disponibles: xgboost=sí, lightgbm=sí, catboost=sí, lifelines=sí, river=sí, mlflow=sí
- Protocolo: split temporal 70/15/15 por tarea; selección del algoritmo en validación; calibración Platt e umbral F1 en validación (binarias); intervalos split-conformal 80% (regresión); evaluación única en prueba.

## Resumen

| # | Objetivo | Mejor modelo | Métrica principal (prueba) | Línea base | n prueba |
|---|---|---|---|---|---|
| 1 | `hospitalization_required` | random_forest | ROC-AUC 0.861 · PR-AUC 0.941 · Brier 0.113 | heurística AUC 0.834 | 129 |
| 2 | `length_of_stay_hours` | random_forest + router | MAE 57.5 h · cobertura IC80 0.880 | mediana MAE 64.1 h; heurística 54.3 | 83 |
| 3 | `clinically_required_unit` | stacking_top3 | macro-F1 0.450 · exactitud 0.605 | heurística macro-F1 0.544 / exactitud 0.504 | 129 |
| 4 | `discharge_within_24h` | lightgbm | ROC-AUC 0.743 · PR-AUC 0.309 · Brier 0.117 | Brier prevalencia 0.127 | 521 |
| 5 | `deterioration_within_24h` | soft_voting_top3 | ROC-AUC 0.709 · PR-AUC 0.072 · Brier 0.030 | Brier prevalencia 0.029 | 508 |
| 6 | `icu_transfer_within_24h` | soft_voting_top3 | ROC-AUC 0.794 · PR-AUC 0.168 · Brier 0.017 | Brier prevalencia 0.017 | 465 |
| 7 | `readmission_within_30d` | catboost | ROC-AUC 0.653 · PR-AUC 0.183 · Brier 0.100 | Brier prevalencia 0.100 | 98 |
| 8 | `remaining_stay_hours` | stacking_top3 | MAE 52.2 h · cobertura IC80 0.861 | mediana MAE 61.0 h | 388 |
| 9 | `daily_admissions` | lightgbm | MAE = 2.20 llegadas/día | naive estacional MAE 3.17 | 41 días |
| 10 | `future_bed_occupancy` (+1/+2/+3 d) | persistence_lag1 | MAE +1d = 1.68 camas; +2d = 2.61; +3d = 3.27 | persistencia MAE 1.68 | 41 días |

## `hospitalization_required`

*Definición:* 1 si la atención terminó en hospitalización (cama de hospitalización asignada/solicitada); 0 si egresó desde urgencias/observación. Conocible al solicitar cama o al egreso de urgencias.

Filas: train 602, valid 129, test 129. Algoritmo seleccionado: **random_forest**.

| Candidato | Puntaje validación (mayor = mejor) | Segundos |
|---|---|---|
| logistic_regression | 0.8274 | 0.13 |
| random_forest | 0.8675 | 1.19 |
| xgboost | 0.8486 | 1.15 |
| lightgbm | 0.8225 | 0.48 |
| catboost | 0.8392 | 4.0 |
| soft_voting_top3 | 0.8578 | — |
| stacking_top3 | 0.8611 | 20.06 |

Métricas en prueba:

| Métrica | Valor |
|---|---|
| n | 129 |
| prevalence | 0.7519 |
| brier | 0.1133 |
| brier_baseline_prevalence | 0.1865 |
| log_loss | 0.3783 |
| threshold | 0.4750 |
| roc_auc | 0.8608 |
| pr_auc | 0.9408 |
| f1 | 0.9091 |
| accuracy | 0.8605 |
| sensitivity | 0.9278 |
| specificity | 0.6562 |

ModelRouter por segmento (decisión basada en validación):

| Segmento | Decisión | Filas train |
|---|---|---|
| pediatrico | global (datos insuficientes para especialista) | 61 |
| obstetrico | global (datos insuficientes para especialista) | 52 |
| adulto_mayor | global (especialista no superó al global en validación) | 193 |
| adulto | global (especialista no superó al global en validación) | 296 |

Líneas base: `{"prevalence_brier": 0.18653, "heuristic_triage_v0": {"n": 129, "prevalence": 0.75194, "brier": 0.13636, "brier_baseline_prevalence": 0.18653, "log_loss": 0.43579, "threshold": 0.5, "roc_auc": 0.83425, "pr_auc": 0.91078, "f1": 0.86957, "accuracy": 0.81395, "sensitivity": 0.82474, "specificity": 0.78125}}`

Importancia por permutación (prueba, top 8):

| Variable | Caída de la métrica |
|---|---|
| `n_labs_available` | 0.0243 |
| `triage_level` | 0.0158 |
| `lab_bun` | 0.0069 |
| `n_vitals_obs` | 0.0055 |
| `arrival_mode` | 0.0048 |
| `ews_score` | 0.0045 |
| `v_pad` | 0.0040 |
| `lab_plaquetas` | 0.0034 |

## `length_of_stay_hours`

*Definición:* Horas entre llegada y salida física (discharge_time - arrival_time) en hospitalizados con egreso observado antes del corte; los no egresados son censurados (supervivencia).

Filas: train 384, valid 82, test 83. Algoritmo seleccionado: **random_forest**.

| Candidato | Puntaje validación (mayor = mejor) | Segundos |
|---|---|---|
| ridge | -127.2593 | 0.03 |
| random_forest | -107.9504 | 0.71 |
| xgboost | -108.3567 | 0.93 |
| lightgbm | -110.8004 | 0.32 |
| catboost | -110.4357 | 2.64 |
| soft_voting_top3 | -108.0377 | — |
| stacking_top3 | -110.1127 | 13.11 |

Métricas en prueba:

| Métrica | Valor |
|---|---|
| n | 83 |
| mae_h | 57.4697 |
| median_ae_h | 42.3122 |
| rmse_h | 76.4321 |
| r2 | 0.1958 |
| mae_baseline_median_h | 63.9412 |
| interval_coverage_80 | 0.8795 |
| interval_mean_width_h | 314.8171 |

ModelRouter por segmento (decisión basada en validación):

| Segmento | Decisión | Filas train |
|---|---|---|
| pediatrico | global (datos insuficientes para especialista) | 27 |
| obstetrico | global (datos insuficientes para especialista) | 27 |
| adulto_mayor | especialista | 150 |
| adulto | global (especialista no superó al global en validación) | 180 |

Modelos de supervivencia (censura por corte de datos):

| Modelo | C-index | Detalle |
|---|---|---|
| Weibull AFT (propio) | 0.649 | MAE eventos 99.1 h; cobertura IC80 0.676 |
| Cox PH (lifelines) | 0.650 | penalizer=0.1 |

Tasa de censura en prueba: 0.221

Líneas base: `{"median_train_mae_h": 64.07843, "heuristic_triage_v0": {"n": 83, "mae_h": 54.29205, "median_ae_h": 39.72, "rmse_h": 74.15943, "r2": 0.24295, "mae_baseline_median_h": 63.9412}}`

Importancia por permutación (prueba, top 8):

| Variable | Caída de la métrica |
|---|---|
| `triage_level` | 2.6784 |
| `bmi` | 1.6314 |
| `clinical_family` | 0.8975 |
| `demand_multiplier` | 0.8871 |
| `v_glasgow` | 0.7685 |
| `socioeconomic_stratum` | 0.4910 |
| `arrival_hour` | 0.4838 |
| `last_los_hours` | 0.3735 |

## `clinically_required_unit`

*Definición:* Unidad que el estado clínico requiere (latente), independiente de la disponibilidad de camas. Distinta de predicted_unit (triage) y actual_unit (asignación real).

Filas: train 602, valid 129, test 129. Algoritmo seleccionado: **stacking_top3**.

| Candidato | Puntaje validación (mayor = mejor) | Segundos |
|---|---|---|
| logistic_regression | -1.5944 | 0.15 |
| random_forest | -1.1817 | 1.34 |
| xgboost | -1.1258 | 3.73 |
| lightgbm | -1.5385 | 2.0 |
| catboost | -1.0742 | 10.3 |
| soft_voting_top3 | -1.0697 | — |
| stacking_top3 | -1.0552 | 47.22 |

Métricas en prueba:

| Métrica | Valor |
|---|---|
| n | 129 |
| accuracy | 0.6047 |
| balanced_accuracy | 0.4458 |
| macro_f1 | 0.4498 |
| weighted_f1 | 0.5506 |
| log_loss | 1.0197 |

Líneas base: `{"majority_class": "Hospitalización general", "majority_accuracy": 0.37984, "heuristic_triage_v0": {"n": 129, "accuracy": 0.50388, "macro_f1": 0.54415}}`

Importancia por permutación (prueba, top 8):

| Variable | Caída de la métrica |
|---|---|
| `clinical_family` | 0.0850 |
| `triage_level` | 0.0494 |
| `n_labs_available` | 0.0273 |
| `v_pas` | 0.0271 |
| `age_years` | 0.0253 |
| `v_map` | 0.0151 |
| `lab_lactato` | 0.0136 |
| `ews_score` | 0.0127 |

Matriz de confusión (filas = real, columnas = predicha):

| real \ pred | Cuidados intermedios | Hospitalización general | Observación | Obstetricia | Pediatría | UCI adultos |
|---|---|---|---|---|---|---|
| Aislamiento | 0 | 2 | 0 | 0 | 0 | 0 |
| Cuidados intermedios | 0 | 15 | 1 | 0 | 0 | 3 |
| Hospitalización general | 0 | 42 | 3 | 0 | 0 | 4 |
| Observación | 0 | 8 | 23 | 0 | 1 | 1 |
| Obstetricia | 0 | 0 | 3 | 2 | 0 | 0 |
| Pediatría | 0 | 0 | 1 | 0 | 2 | 0 |
| UCI adultos | 1 | 8 | 0 | 0 | 0 | 9 |

## `discharge_within_24h`

*Definición:* En la fotografía diaria de las 08:00, 1 si la salida física (cualquier condición) ocurre en (t, t+24h].

Filas: train 2773, valid 645, test 521. Algoritmo seleccionado: **lightgbm**.

| Candidato | Puntaje validación (mayor = mejor) | Segundos |
|---|---|---|
| logistic_regression | 0.6888 | 0.29 |
| random_forest | 0.7018 | 1.63 |
| xgboost | 0.7245 | 1.71 |
| lightgbm | 0.7370 | 0.7 |
| catboost | 0.7164 | 3.43 |
| soft_voting_top3 | 0.7315 | — |
| stacking_top3 | 0.7223 | 21.67 |

Métricas en prueba:

| Métrica | Valor |
|---|---|
| n | 521 |
| prevalence | 0.1497 |
| brier | 0.1172 |
| brier_baseline_prevalence | 0.1273 |
| log_loss | 0.3764 |
| threshold | 0.2500 |
| roc_auc | 0.7432 |
| pr_auc | 0.3092 |
| f1 | 0.3226 |
| accuracy | 0.7985 |
| sensitivity | 0.3205 |
| specificity | 0.8826 |

Líneas base: `{"prevalence_brier": 0.1273}`

Importancia por permutación (prueba, top 8):

| Variable | Caída de la métrica |
|---|---|
| `hours_since_arrival` | 0.0314 |
| `evolution_status_code` | 0.0187 |
| `v_fr` | 0.0134 |
| `primary_icd10` | 0.0120 |
| `n_procedures_so_far` | 0.0120 |
| `snapshot_weekday` | 0.0098 |
| `v_dolor` | 0.0097 |
| `in_icu_now` | 0.0097 |

## `deterioration_within_24h`

*Definición:* 1 si ocurre un evento de deterioro clínico (incremento agudo de severidad registrado) en (t, t+24h].

Filas: train 2782, valid 646, test 508. Algoritmo seleccionado: **soft_voting_top3**.

| Candidato | Puntaje validación (mayor = mejor) | Segundos |
|---|---|---|
| logistic_regression | 0.7240 | 0.35 |
| random_forest | 0.8473 | 1.53 |
| xgboost | 0.8366 | 1.68 |
| lightgbm | 0.7746 | 0.87 |
| catboost | 0.8344 | 3.27 |
| soft_voting_top3 | 0.8607 | — |
| stacking_top3 | 0.8555 | 24.2 |

Métricas en prueba:

| Métrica | Valor |
|---|---|
| n | 508 |
| prevalence | 0.0295 |
| brier | 0.0305 |
| brier_baseline_prevalence | 0.0287 |
| log_loss | 0.1341 |
| threshold | 0.1250 |
| roc_auc | 0.7091 |
| pr_auc | 0.0717 |
| f1 | 0.1277 |
| accuracy | 0.9193 |
| sensitivity | 0.2000 |
| specificity | 0.9412 |

Líneas base: `{"prevalence_brier": 0.02866}`

Importancia por permutación (prueba, top 8):

| Variable | Caída de la métrica |
|---|---|
| `v_spo2` | 0.0230 |
| `complication_recorded` | 0.0206 |
| `primary_icd10` | 0.0170 |
| `lab_sodio` | 0.0136 |
| `lab_plaquetas` | 0.0135 |
| `lab_creatinina` | 0.0132 |
| `hours_since_arrival` | 0.0131 |
| `v_fc` | 0.0131 |

## `icu_transfer_within_24h`

*Definición:* 1 si el paciente (no en UCI en t) ingresa a UCI adultos en (t, t+24h]. No definida si ya está en UCI.

Filas: train 2440, valid 562, test 465. Algoritmo seleccionado: **soft_voting_top3**.

| Candidato | Puntaje validación (mayor = mejor) | Segundos |
|---|---|---|
| logistic_regression | 0.6770 | 0.23 |
| random_forest | 0.7121 | 1.39 |
| xgboost | 0.7194 | 1.65 |
| lightgbm | 0.6506 | 0.67 |
| catboost | 0.6018 | 3.15 |
| soft_voting_top3 | 0.7355 | — |
| stacking_top3 | 0.7220 | 11.96 |

Métricas en prueba:

| Métrica | Valor |
|---|---|
| n | 465 |
| prevalence | 0.0172 |
| brier | 0.0169 |
| brier_baseline_prevalence | 0.0169 |
| log_loss | 0.0816 |
| threshold | 0.0750 |
| roc_auc | 0.7943 |
| pr_auc | 0.1677 |
| f1 | 0.0930 |
| accuracy | 0.9161 |
| sensitivity | 0.2500 |
| specificity | 0.9278 |

Líneas base: `{"prevalence_brier": 0.01691}`

## `readmission_within_30d`

*Definición:* 1 si el paciente egresado vivo vuelve a llegar dentro de 30 días tras la salida. Conocible al reingreso o a los 30 días del egreso; vacía si no es conocible al corte o si falleció.

Filas: train 455, valid 97, test 98. Algoritmo seleccionado: **catboost**.

| Candidato | Puntaje validación (mayor = mejor) | Segundos |
|---|---|---|
| logistic_regression | 0.5646 | 0.07 |
| random_forest | 0.5449 | 0.98 |
| xgboost | 0.5126 | 0.9 |
| lightgbm | 0.5126 | 0.37 |
| catboost | 0.5843 | 2.68 |
| soft_voting_top3 | 0.5562 | — |
| stacking_top3 | 0.4171 | 13.25 |

Métricas en prueba:

| Métrica | Valor |
|---|---|
| n | 98 |
| prevalence | 0.1122 |
| brier | 0.1002 |
| brier_baseline_prevalence | 0.0997 |
| log_loss | 0.3540 |
| threshold | 0.1750 |
| roc_auc | 0.6531 |
| pr_auc | 0.1829 |
| f1 | 0.0000 |
| accuracy | 0.8878 |
| sensitivity | 0.0000 |
| specificity | 1.0000 |

Líneas base: `{"prevalence_brier": 0.09965}`

## `remaining_stay_hours`

*Definición:* Horas desde la fotografía hasta la salida física; censurada si la salida ocurre después del corte.

Filas: train 2395, valid 655, test 388. Algoritmo seleccionado: **stacking_top3**.

| Candidato | Puntaje validación (mayor = mejor) | Segundos |
|---|---|---|
| ridge | -155.5574 | 0.11 |
| random_forest | -123.2007 | 4.97 |
| xgboost | -125.0223 | 1.61 |
| lightgbm | -124.5594 | 0.73 |
| catboost | -123.5948 | 2.59 |
| soft_voting_top3 | -123.7300 | — |
| stacking_top3 | -115.3378 | 27.05 |

Métricas en prueba:

| Métrica | Valor |
|---|---|
| n | 388 |
| mae_h | 52.1873 |
| median_ae_h | 39.6452 |
| rmse_h | 70.9723 |
| r2 | 0.2309 |
| mae_baseline_median_h | 59.7406 |
| interval_coverage_80 | 0.8608 |
| interval_mean_width_h | 403.5118 |

Modelos de supervivencia (censura por corte de datos):

| Modelo | C-index | Detalle |
|---|---|---|
| Weibull AFT (propio) | 0.649 | MAE eventos 125.3 h; cobertura IC80 0.623 |
| Cox PH (lifelines) | 0.660 | penalizer=0.1 |

Tasa de censura en prueba: 0.278

Líneas base: `{"median_train_mae_h": 60.9924}`

## `daily_admissions`

*Definición:* Número de llegadas (atenciones) por día calendario; pronóstico a 1 día con información hasta el día previo.

| Modelo | MAE | RMSE | sMAPE % |
|---|---|---|---|
| persistence_lag1 | 2.32 | 2.78 | 54.1 |
| seasonal_naive_lag7 | 3.17 | 3.83 | 65.0 |
| poisson_glm | 2.48 | 3.27 | 53.5 |
| ridge | 2.65 | 3.56 | 59.2 |
| gradient_boosting | 2.55 | 3.29 | 58.3 |
| lightgbm **(seleccionado)** | 2.20 | 2.78 | 48.7 |

## `future_bed_occupancy`

*Definición:* Camas de hospitalización ocupadas a las 00:00 (excluye Observación), pronóstico a +1, +2 y +3 días.

| Modelo (+1 d) | MAE | RMSE | sMAPE % |
|---|---|---|---|
| persistence_lag1 **(seleccionado)** | 1.68 | 2.20 | 6.9 |
| seasonal_naive_lag7 | 4.95 | 6.35 | 20.0 |
| poisson_glm | 3.51 | 4.12 | 14.1 |
| ridge | 3.72 | 4.31 | 15.0 |
| gradient_boosting | 5.80 | 6.61 | 24.2 |
| lightgbm | 4.03 | 4.66 | 16.2 |

| Modelo (+2 d) | MAE | RMSE | sMAPE % |
|---|---|---|---|
| persistence_lag1 **(seleccionado)** | 2.61 | 3.23 | 10.8 |
| seasonal_naive_lag7 | 4.88 | 6.29 | 19.7 |
| poisson_glm | 5.53 | 6.42 | 23.1 |
| ridge | 5.51 | 6.37 | 23.0 |
| gradient_boosting | 7.12 | 8.08 | 30.9 |
| lightgbm | 5.53 | 6.33 | 23.1 |

| Modelo (+3 d) | MAE | RMSE | sMAPE % |
|---|---|---|---|
| persistence_lag1 **(seleccionado)** | 3.27 | 4.24 | 13.5 |
| seasonal_naive_lag7 | 4.73 | 6.13 | 19.0 |
| poisson_glm | 6.46 | 7.43 | 27.5 |
| ridge | 6.39 | 7.34 | 27.2 |
| gradient_boosting | 6.42 | 7.32 | 27.3 |
| lightgbm | 5.29 | 6.14 | 22.0 |

## Aprendizaje continuo (simulación cronológica)

Tarea: `hospitalization_required`; periodos mensuales: 6. Cada mes: el modelo en producción predice las atenciones nuevas, se mide deriva (PSI/KS) contra la referencia de entrenamiento, y si hay disparadores (deriva, degradación o ≥40 etiquetas nuevas) el RetrainingEngine entrena un retador con etiquetas ya disponibles y lo compara con el campeón en un holdout reciente.

| Periodo | n | Versión campeón | AUC en vivo | PSI máx | Reentrena | Retador AUC | Campeón AUC | Promovido |
|---|---|---|---|---|---|---|---|---|
| 2025-03 | 143 | hospitalization_required-v001 | 0.653 | 5.953 | sí | 0.895 | 0.635 | sí |
| 2025-04 | 136 | hospitalization_required-v002 | 0.831 | 2.851 | sí | 0.749 | 0.888 | no |
| 2025-05 | 186 | hospitalization_required-v002 | 0.846 | 5.873 | sí | 0.831 | 0.827 | sí |
| 2025-06 | 141 | hospitalization_required-v004 | 0.835 | 2.413 | sí | 0.853 | 0.837 | sí |

Aprendizaje incremental (river): AUC precuencial acumulado final = 0.798.

## Limitaciones

- Conjunto demo pequeño (~900 atenciones, 6 meses): varianza alta de métricas, especialmente en eventos raros (deterioro, traslado a UCI) y en reingreso. Con `configs/scale_10k.yaml` las estimaciones son más estables.
- Las relaciones son las codificadas en el simulador: un buen desempeño aquí NO implica validez clínica.
- La regresión de estancia excluye las últimas 3 semanas (censura administrativa); los modelos de supervivencia usan todas las filas con censura.

