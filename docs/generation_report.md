# Reporte de generación — Medihelp Synthetic Data Engine

> DATOS 100% SINTETICOS - no corresponden a pacientes reales. Geografia simulada con referencia a Bolivar, Colombia.

## Parámetros

- Configuración: `demo.yaml` (hash `8d8db892e2736133`), semilla **20261204**
- Periodo: 2025-01-01 → corte 2025-06-30 23:59:59
- Hospital: Clinica Medihelp (simulada) — complejidad muy_alta — geografía Bolívar, Colombia (simulada, solo referencia)
- Capacidad de camas: `{"Observación": 4, "Hospitalización general": 17, "Cuidados intermedios": 4, "UCI adultos": 4, "Aislamiento": 2, "Pediatría": 3, "Obstetricia": 2}`
- Hora de observación del consolidado: llegada + 3.0 h
- Tiempo de generación: 15.3 s, 7,168 eventos de simulación

## Volumen por tabla

| Tabla | Capa | Filas |
|---|---|---|
| `patients` | raw | 480 |
| `patient_residence` | raw | 480 |
| `admissions` | raw | 862 |
| `diagnoses` | raw | 1,931 |
| `procedures` | raw | 2,344 |
| `clinical_evolution` | raw | 8,210 |
| `hospital_stays` | raw | 1,299 |
| `operational_events` | raw | 8,387 |
| `hospital_resources` | raw | 1,267 |
| `bed_occupancy` | raw | 5,068 |
| `prediction_snapshots` | raw | 2,583 |
| `alerts` | raw | 1,815 |
| `feedback` | raw | 363 |
| `vitals` | observed | 155,240 |
| `lab_results` | observed | 32,259 |
| `anthropometry` | observed | 862 |
| `admission_outcomes` | ground_truth | 862 |
| `vitals_true` | ground_truth | 162,392 |
| `lab_results_true` | ground_truth | 33,817 |
| `anthropometry_true` | ground_truth | 862 |
| `clinical_state_true` | ground_truth | 8,711 |
| `admissions_consolidated` | consolidated | 861 |
| `stay_snapshots` | longitudinal | 3,958 |
| `labels_stay_snapshots` | ground_truth | 3,958 |
| `labels_admission` | ground_truth | 861 |
| `patient_timeline` | longitudinal | 862 |
| `daily_census` | longitudinal | 181 |
| `temporal_context` | raw | 181 |
| `model_versions` | raw | 1 |
| `dataset_metadata` | metadata | 21 |

## Indicadores principales

| Indicador | Valor |
|---|---|
| Pacientes únicos | 480 |
| Atenciones | 862 |
| Proporción hospitalizada | 72.9% |
| Pacientes con >1 atención | 51.2% |
| Máx. atenciones por paciente | 6 |
| Pacientes pediátricos | 10.8% |
| Proporción femenina | 50.0% |
| Mortalidad intrahospitalaria (hospitalizados) | 5.4% |
| Estancia mediana (h) | 105.0 |
| Estancia media (h) | 153.9 |
| Hospitalizados al corte (censurados) | 25 |
| Reingreso ≤30 días (etiquetas conocibles) | 8.3% |
| Atenciones con deterioro | 13.7% |
| Traslados a UCI | 4.4% |
| Atenciones con complicación | 16.1% |
| Faltantes en signos vitales | 11.2% |

## Distribución por familia clínica

| Familia | Atenciones | % | Mortalidad hosp. | Estancia mediana (h) |
|---|---|---|---|---|
| trauma | 118 | 13.7% | 0.048 | 137.9 |
| infeccioso | 97 | 11.3% | 0.027 | 126.4 |
| digestivo | 97 | 11.3% | 0.000 | 96.3 |
| respiratorio | 86 | 10.0% | 0.099 | 118.0 |
| cardiovascular | 83 | 9.6% | 0.123 | 136.1 |
| oncologico | 80 | 9.3% | 0.071 | 138.1 |
| obstetrico | 71 | 8.2% | 0.000 | 51.4 |
| metabolico | 62 | 7.2% | 0.024 | 68.2 |
| renal | 53 | 6.1% | 0.073 | 111.7 |
| neurologico | 43 | 5.0% | 0.083 | 164.2 |
| pediatrico | 38 | 4.4% | 0.000 | 62.5 |
| otro | 34 | 3.9% | 0.000 | 72.6 |

## Unidades: requerida vs. predicha (triage) vs. real

| Unidad | Requerida (latente) | Predicha triage v0 | Primera unidad real | Ocupación media |
|---|---|---|---|---|
| Observación | 239 | 189 | 234 | 0.25 |
| Hospitalización general | 316 | 267 | 306 | 0.79 |
| Cuidados intermedios | 123 | 127 | 116 | 0.73 |
| UCI adultos | 93 | 105 | 102 | 0.65 |
| Aislamiento | 11 | 20 | 21 | 0.41 |
| Pediatría | 37 | 83 | 38 | 0.30 |
| Obstetricia | 43 | 71 | 41 | 0.23 |
| Urgencias (espera de cama) | 0 | 0 | 2 | — |

Concordancia triage v0 vs. unidad requerida: **48.6%**. Espera por cama (hospitalizados): mediana 0.0 h, p90 29.7 h.

## Faltantes (MCAR / MAR / MNAR)

| Variable vital | % faltante |
|---|---|
| dolor | 15.0% |
| fc | 8.2% |
| fr | 8.1% |
| glasgow | 15.6% |
| pad | 8.1% |
| pas | 8.0% |
| spo2 | 10.9% |
| temp | 15.8% |

| Mecanismo / motivo | Registros |
|---|---|
| `MAR_no_ordenado_por_criterio_clinico` | 8,490 |
| `MAR_turno_o_baja_agudeza` | 8,018 |
| `MNAR_valor_normal_no_registrado` | 4,897 |
| `MCAR_perdida_aleatoria` | 4,469 |
| `MCAR_muestra_rechazada` | 468 |
| `MNAR_orden_dependiente_del_valor` | 14 |
| `pendiente_al_corte` | 14 |

| Estado de laboratorio | Registros |
|---|---|
| resultado_disponible | 23,273 |
| no_ordenado | 8,504 |
| muestra_rechazada | 468 |
| pendiente | 14 |

## Estacionalidad y eventos (simulados)

| Mes | Llegadas |
|---|---|
| 2025-01 | 151 |
| 2025-02 | 103 |
| 2025-03 | 143 |
| 2025-04 | 136 |
| 2025-05 | 186 |
| 2025-06 | 143 |

Llegadas por día de la semana (0=lunes): 0: 128, 1: 127, 2: 130, 3: 114, 4: 109, 5: 126, 6: 128

Eventos extraordinarios simulados activos: brote_dengue_simulado, brote_respiratorio_simulado, evento_masivo_simulado

## Etiquetas disponibles

| Objetivo | Filas con etiqueta | Tasa / media |
|---|---|---|
| hospitalization_required | 860 | 72.9% |
| length_of_stay_hours | 604 | 153.9 h |
| clinically_required_unit | 860 | 7 clases |
| readmission_within_30d | 650 | 8.3% |
| discharge_within_24h | 3939 | 15.1% |
| deterioration_within_24h | 3936 | 2.1% |
| icu_transfer_within_24h | 3467 | 1.2% |
| remaining_stay_hours | 3783 | 145.8 h |
| daily_admissions / future_bed_occupancy | 181 días | — |

## Escalabilidad (mediciones reales en esta máquina)

| Config | Atenciones | Pacientes | Tiempo (s) | Atenciones/s | Tamaño en disco (MB) |
|---|---|---|---|---|---|
| `demo` | 862 | 480 | 17 | 50 | 54 |

Las configuraciones `scale_100k`, `scale_500k` y `scale_1m` usan el mismo camino de código (escritura por lotes, estado acotado en memoria); el tiempo esperado escala aproximadamente lineal con el número de atenciones y la frecuencia de mediciones configurada.

