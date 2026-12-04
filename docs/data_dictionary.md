# Diccionario de datos — Medihelp (datos 100% sintéticos)

Todas las tablas se escriben en CSV UTF-8 (y Parquet cuando `scale.write_parquet: true`).
Las marcas de tiempo usan el formato `YYYY-MM-DD HH:MM:SS` (hora local simulada).

## Estructura de carpetas

| Carpeta | Contenido |
|---|---|
| `raw/` | Tablas operativas/administrativas tal como las registraría el HIS (identidad, atenciones, diagnósticos, procedimientos, evolución, estancias, eventos, recursos, ocupación, contexto temporal, tablas de IA). |
| `observed/` | Mediciones observadas con faltantes MCAR/MAR/MNAR (signos vitales, laboratorios, antropometría). |
| `ground_truth/` | Valores verdaderos y desenlaces completos + etiquetas. **Nunca se usan como variables predictoras.** |
| `consolidated/` | `admissions_consolidated`: una fila por atención a la hora de observación (sin fuga). |
| `longitudinal/` | Fotografías diarias de estancia, línea de tiempo por paciente y serie diaria del censo. |
| `metadata/` | Metadatos, manifiesto de tablas, configuración usada, resumen de generación. |

## Identidad

### `raw/patients.csv`

Un registro por paciente sintético único.

| Columna | Descripción |
|---|---|
| `patient_id` | Identificador seudónimo del paciente (PAC-xxxxxxx). PK. |
| `sex` | Sexo biológico (F/M). |
| `birth_date` | Fecha de nacimiento simulada. |
| `age_at_first_admission` | Edad (años) en la primera atención. |
| `age_group_at_first_admission` | Grupo etario en la primera atención. |
| `is_pediatric_at_first_admission` | Edad < 18 años en la primera atención. |
| `insurance_regime` | Régimen de aseguramiento simulado (Contributivo/Subsidiado/Especial/Particular). |
| `ethnicity_sim` | Pertenencia étnica simulada. |
| `blood_type_sim` | Grupo sanguíneo simulado. |
| `chronic_comorbidities` | Comorbilidades crónicas (códigos separados por |). |
| `n_chronic_comorbidities` | Número de comorbilidades crónicas. |
| `first_seen_at` | Primera atención timestamp (YYYY-MM-DD HH:MM:SS). |
| `is_synthetic` | Siempre True. |

### `raw/patient_residence.csv`

Residencia simulada (referencia Bolívar).

| Columna | Descripción |
|---|---|
| `patient_id` | FK patients. |
| `department` | Departamento. |
| `municipality` | Municipio (referencia). |
| `dane_code_ref` | Código de referencia del municipio (no autoritativo). |
| `localidad` | Localidad (solo Cartagena). |
| `zone` | Urbana/Rural. |
| `socioeconomic_stratum` | Estrato 1-6 simulado. |
| `distance_km_sim` | Distancia simulada al hospital (km). |
| `valid_from` | Fecha desde la que aplica. |
| `is_simulated_geography` | Siempre True. |

## Clínica

### `raw/admissions.csv`

Una fila por atención (urgencias/programada/remisión). Censurada al corte.

| Columna | Descripción |
|---|---|
| `admission_id` | PK (ADM-xxxxxxx). |
| `patient_id` | FK patients. |
| `admission_number` | Número de atención del paciente (1 = primera). |
| `arrival_time` | Llegada timestamp (YYYY-MM-DD HH:MM:SS). |
| `admission_type` | Urgencias / Programada / Remisión. |
| `arrival_mode` | Modo de llegada. |
| `triage_level` | Triage I-V (1 más urgente; vacío en programadas). |
| `triage_time` | Hora de triage timestamp (YYYY-MM-DD HH:MM:SS). |
| `chief_complaint` | Motivo de consulta. |
| `clinical_family` | Familia clínica (12). |
| `primary_icd10` | CIE-10 principal. |
| `primary_dx_name` | Descripción del diagnóstico principal. |
| `was_hospitalized` | Si fue hospitalizado (decisión observada). |
| `bed_request_time` | Solicitud de cama timestamp (YYYY-MM-DD HH:MM:SS) (hospitalizados). |
| `first_bed_time` | Asignación de la primera cama definitiva timestamp (YYYY-MM-DD HH:MM:SS). |
| `wait_for_bed_hours` | Horas entre solicitud y asignación de cama. |
| `predicted_unit` | Unidad estimada en triage (heurística v0, sin información futura). |
| `actual_unit` | Primera unidad real asignada por el gestor de camas. |
| `n_unit_changes` | Número de cambios de unidad (al corte). |
| `icu_admission` | Pasó por UCI adultos (al corte). |
| `discharge_order_time` | Orden de egreso timestamp (YYYY-MM-DD HH:MM:SS) (vacío si no ocurrió antes del corte). |
| `discharge_time` | Salida física timestamp (YYYY-MM-DD HH:MM:SS) (vacío si sigue hospitalizado al corte). |
| `discharge_disposition` | Condición de egreso (vacío si no egresó al corte). |
| `los_hours` | Estancia total (h) = discharge_time - arrival_time (vacío si censurado). |
| `status_at_cutoff` | egresado / hospitalizado_al_corte. |
| `insurance_regime` | Régimen de aseguramiento. |
| `municipality` | Municipio de residencia. |
| `is_synthetic` | Siempre True. |

### `raw/diagnoses.csv`

Diagnósticos CIE-10 por atención.

| Columna | Descripción |
|---|---|
| `diagnosis_id` | PK. |
| `admission_id` | FK admissions. |
| `patient_id` | FK patients. |
| `icd10` | Código CIE-10. |
| `description` | Descripción. |
| `diagnosis_type` | principal / comorbilidad / complicación. |
| `clinical_family` | Familia clínica asociada. |
| `recorded_at` | Registro timestamp (YYYY-MM-DD HH:MM:SS). |

### `observed/vitals.csv`

Signos vitales OBSERVADOS (formato largo) con faltantes MCAR/MAR/MNAR.

| Columna | Descripción |
|---|---|
| `measurement_id` | PK (compartida con ground_truth/vitals_true). |
| `admission_id` | FK. |
| `patient_id` | FK. |
| `measured_at` | Momento programado de medición timestamp (YYYY-MM-DD HH:MM:SS). |
| `variable` | fc, pas, pad, fr, temp, spo2, glasgow, dolor. |
| `value` | Valor observado (vacío si falta). |
| `unit_of_measure` | Unidad de medida. |
| `care_unit` | Unidad hospitalaria al medir. |
| `is_missing` | True si no se registró. |
| `missing_reason` | Mecanismo: MCAR_/MAR_/MNAR_ + motivo. |
| `ordered` | Medición programada (siempre True para vitales). |
| `available_at` | Momento en que el dato queda disponible en la historia timestamp (YYYY-MM-DD HH:MM:SS). |
| `measurement_status` | registrado / no_registrado. |

### `observed/lab_results.csv`

Laboratorios OBSERVADOS con orden, rechazo, tiempo de resultado y faltantes.

| Columna | Descripción |
|---|---|
| `measurement_id` | PK (compartida con ground_truth/lab_results_true). |
| `admission_id` | FK. |
| `patient_id` | FK. |
| `taken_at` | Toma de muestra timestamp (YYYY-MM-DD HH:MM:SS). |
| `test_code` | Código del examen. |
| `test_name` | Nombre. |
| `value` | Resultado observado (vacío si falta/pendiente). |
| `unit_of_measure` | Unidad. |
| `is_missing` | True si no hay resultado. |
| `missing_reason` | MAR_no_ordenado.., MNAR_orden_dependiente.., MCAR_muestra_rechazada, pendiente_al_corte. |
| `ordered` | Si el examen fue ordenado. |
| `available_at` | Resultado disponible timestamp (YYYY-MM-DD HH:MM:SS). |
| `measurement_status` | resultado_disponible / no_ordenado / muestra_rechazada / pendiente. |
| `is_admission_panel` | Panel de ingreso. |
| `abnormal_flag` | L/H/N según rango de referencia simple. |

### `observed/anthropometry.csv`

Peso/talla/IMC observados por atención (MNAR en obesidad).

| Columna | Descripción |
|---|---|
| `admission_id` | FK. |
| `patient_id` | FK. |
| `measured_at` | timestamp (YYYY-MM-DD HH:MM:SS). |
| `weight_kg` | Peso observado. |
| `height_cm` | Talla observada. |
| `bmi` | IMC calculado si hay peso y talla. |
| `weight_missing` | Peso faltante. |
| `height_missing` | Talla faltante. |
| `missing_reason` | Mecanismo de faltante. |

### `raw/procedures.csv`

Procedimientos (códigos simulados PRC-*, no CUPS reales).

| Columna | Descripción |
|---|---|
| `procedure_id` | PK. |
| `admission_id` | FK. |
| `patient_id` | FK. |
| `procedure_code` | Código simulado. |
| `procedure_name` | Nombre. |
| `performed_at` | timestamp (YYYY-MM-DD HH:MM:SS). |
| `care_unit` | Unidad. |
| `clinical_family` | Familia clínica. |

## Evolución

### `raw/clinical_evolution.csv`

Notas de evolución periódicas (cada 12 h por defecto).

| Columna | Descripción |
|---|---|
| `evolution_id` | PK. |
| `admission_id` | FK. |
| `patient_id` | FK. |
| `recorded_at` | timestamp (YYYY-MM-DD HH:MM:SS). |
| `care_unit` | Unidad. |
| `clinical_status` | Mejorando/Estable/Sin cambios/Deteriorando/Crítico. |
| `early_warning_score` | Puntaje de alerta temprana tipo NEWS2 (ajustado por edad). |
| `oxygen_support` | Soporte de oxígeno. |
| `consciousness` | Estado de conciencia. |
| `treatment` | Tratamiento principal en curso. |
| `care_needs` | Necesidades de cuidado (|). |
| `event` | Evento clínico en la ventana (deterioro/complicación/traslado). |
| `note` | Nota de evolución en texto (plantilla). |

### `raw/hospital_stays.csv`

Segmentos de estancia por unidad/cama (incluye espera en urgencias).

| Columna | Descripción |
|---|---|
| `stay_id` | PK. |
| `admission_id` | FK. |
| `patient_id` | FK. |
| `seq` | Orden del segmento. |
| `care_unit` | Unidad real (actual_unit) o 'Urgencias (espera de cama)'. |
| `bed_id` | Cama. |
| `start_time` | timestamp (YYYY-MM-DD HH:MM:SS). |
| `end_time` | timestamp (YYYY-MM-DD HH:MM:SS) (vacío si abierto al corte). |
| `duration_hours` | Duración (vacío si abierto). |
| `transfer_reason` | ingreso / traslado_deterioro / descenso_de_nivel / desaislamiento / espera_cama / observacion_urgencias. |
| `required_unit_at_time` | Unidad clínicamente requerida para el segmento. |
| `is_overflow` | Ubicado fuera de la unidad requerida. |
| `wait_before_hours` | Espera previa (h). |

### `raw/operational_events.csv`

Eventos operativos (llegada, triage, camas, egreso, limpieza).

| Columna | Descripción |
|---|---|
| `event_id` | PK. |
| `admission_id` | FK (vacío para eventos de cama sin paciente). |
| `event_type` | Tipo de evento. |
| `event_time` | timestamp (YYYY-MM-DD HH:MM:SS). |
| `care_unit` | Unidad. |
| `bed_id` | Cama. |
| `duration_minutes` | Duración asociada (si aplica). |
| `details` | Detalle. |

## Operación

### `raw/hospital_resources.csv`

Recursos diarios por unidad.

| Columna | Descripción |
|---|---|
| `date` | Fecha. |
| `unit` | Unidad. |
| `beds_total` | Camas instaladas. |
| `beds_blocked_maintenance` | Camas bloqueadas por mantenimiento (00h). |
| `beds_operational` | Camas operativas. |
| `nurses_scheduled_per_shift` | Enfermería programada. |
| `nurses_on_shift` | Enfermería presente (ausentismo simulado). |
| `census_00h` | Pacientes en cama a las 00h. |
| `patients_per_nurse` | Razón paciente/enfermera. |
| `isolation_rooms` | Habitaciones de aislamiento. |
| `ventilators_total` | Ventiladores (UCI). |
| `ventilators_available` | Ventiladores disponibles. |
| `monitors_total` | Monitores asignados. |

### `raw/bed_occupancy.csv`

Fotografías periódicas de ocupación por unidad.

| Columna | Descripción |
|---|---|
| `snapshot_time` | timestamp (YYYY-MM-DD HH:MM:SS). |
| `unit` | Unidad. |
| `beds_total` | Camas. |
| `beds_occupied` | Ocupadas. |
| `beds_cleaning` | En limpieza. |
| `beds_maintenance` | En mantenimiento. |
| `beds_available` | Disponibles. |
| `patients_waiting` | Pacientes esperando cama de esta unidad. |
| `overflow_patients` | Pacientes ubicados aquí sin requerir esta unidad. |
| `occupancy_rate` | Ocupadas / total. |
| `effective_occupancy_rate` | (Ocupadas+limpieza+mantenimiento)/total. |

### `raw/temporal_context.csv`

Contexto temporal diario (planificado + realizado).

| Columna | Descripción |
|---|---|
| `date` | Fecha. |
| `year` | Año. |
| `month` | Mes. |
| `week_of_year` | Semana ISO. |
| `weekday` | 0=lunes. |
| `weekday_name` | Nombre del día. |
| `is_weekend` | Fin de semana. |
| `is_holiday` | Festivo (calendario simplificado). |
| `holiday_name` | Nombre del festivo. |
| `season_label` | alta/media/baja. |
| `season_windows` | Ventanas estacionales activas. |
| `active_events` | Eventos extraordinarios simulados activos. |
| `rainy_season_sim` | Temporada de lluvias simulada. |
| `general_multiplier` | Multiplicador general. |
| `demand_multiplier` | Multiplicador total de demanda. |
| `expected_arrivals` | Llegadas esperadas. |
| `sim_temperature_c` | Temperatura simulada. |
| `sim_rain_mm` | Lluvia simulada. |
| `realized_arrivals` | Llegadas realizadas. |
| `congestion_index` | Ocupación media de hospitalización del día. |

## IA

### `raw/prediction_snapshots.csv`

Predicciones registradas (heurística histórica simulada + app).

| Columna | Descripción |
|---|---|
| `prediction_id` | PK. |
| `admission_id` | FK. |
| `patient_id` | FK. |
| `predicted_at` | timestamp (YYYY-MM-DD HH:MM:SS). |
| `model_name` | Modelo/tarea. |
| `model_version` | Versión. |
| `target` | Objetivo predicho. |
| `predicted_value` | Valor predicho. |
| `predicted_proba` | Probabilidad (si aplica). |
| `lower_bound` | Límite inferior del intervalo. |
| `upper_bound` | Límite superior. |
| `source` | simulacion_historica / app. |
| `context` | JSON con contexto adicional. |

### `raw/alerts.csv`

Alertas operativas y clínicas.

| Columna | Descripción |
|---|---|
| `alert_id` | PK. |
| `created_at` | timestamp (YYYY-MM-DD HH:MM:SS). |
| `admission_id` | FK (opcional). |
| `unit` | Unidad. |
| `alert_type` | deterioro_clinico / vigilancia_clinica / ocupacion_critica / espera_prolongada / estancia_prolongada / egreso_demorado / modelo. |
| `severity` | alta/media/baja. |
| `message` | Mensaje. |
| `source` | regla_simulada / modelo / app. |
| `status` | activa / atendida / descartada. |
| `resolved_at` | timestamp (YYYY-MM-DD HH:MM:SS). |

### `raw/model_versions.csv`

Versiones de modelos registradas.

| Columna | Descripción |
|---|---|
| `model_version` | PK. |
| `model_name` | Tarea. |
| `algorithm` | Algoritmo. |
| `created_at` | timestamp (YYYY-MM-DD HH:MM:SS). |
| `stage` | production/staging/archived/baseline. |
| `train_rows` | Filas de entrenamiento. |
| `metric_name` | Métrica principal. |
| `metric_value` | Valor. |
| `artifact_path` | Ruta del artefacto. |
| `notes` | Notas. |

### `raw/feedback.csv`

Retroalimentación del personal sobre predicciones.

| Columna | Descripción |
|---|---|
| `feedback_id` | PK. |
| `prediction_id` | FK prediction_snapshots. |
| `admission_id` | FK. |
| `created_at` | timestamp (YYYY-MM-DD HH:MM:SS). |
| `user_role` | Rol. |
| `feedback_type` | correcta / incorrecta / parcialmente_correcta. |
| `target` | Objetivo. |
| `predicted_value` | Valor predicho. |
| `actual_value` | Valor real reportado. |
| `rating` | 1-5. |
| `comment` | Comentario. |
| `validated` | Validado para reentrenamiento. |
| `source` | simulacion_historica / app. |

## Verdad

### `ground_truth/admission_outcomes.csv`

Desenlaces verdaderos completos (sin censura) por atención.

| Columna | Descripción |
|---|---|
| `admission_id` | PK/FK. |
| `patient_id` | FK. |
| `arrival_time` | timestamp (YYYY-MM-DD HH:MM:SS). |
| `hospitalization_required` | Necesidad clínica latente de hospitalización. |
| `social_admission` | Ingreso sin necesidad clínica. |
| `clinically_required_unit` | Unidad requerida latente. |
| `unit_need_probabilities` | Probabilidades del modelo blando de unidad (JSON). |
| `severity_latent_admission` | Severidad latente 0-1 al ingreso. |
| `clinical_ready_time` | Listo para egreso clínico timestamp (YYYY-MM-DD HH:MM:SS). |
| `discharge_time_true` | timestamp (YYYY-MM-DD HH:MM:SS). |
| `los_hours_true` | Estancia verdadera (h). |
| `deterioration_time` | timestamp (YYYY-MM-DD HH:MM:SS) o vacío. |
| `icu_transfer_time` | Primer ingreso a UCI posterior al ingreso inicial timestamp (YYYY-MM-DD HH:MM:SS). |
| `complication` | Complicación (si hubo). |
| `died` | Fallecimiento intrahospitalario. |
| `disposition_true` | Condición de egreso. |
| `long_stay_component` | Componente de estancia larga. |
| `frailty` | Fragilidad latente del paciente. |
| `is_readmission_scheduled` | Llegada generada por reingreso programado. |
| `beyond_cutoff` | Egreso posterior al corte. |

### `ground_truth/vitals_true.csv`

Valores verdaderos de signos vitales (sin faltantes).

| Columna | Descripción |
|---|---|
| `measurement_id` | PK. |
| `admission_id` | FK. |
| `measured_at` | timestamp (YYYY-MM-DD HH:MM:SS). |
| `variable` | Variable. |
| `true_value` | Valor verdadero. |

### `ground_truth/lab_results_true.csv`

Valores verdaderos de laboratorio (incluye no ordenados).

| Columna | Descripción |
|---|---|
| `measurement_id` | PK. |
| `admission_id` | FK. |
| `taken_at` | timestamp (YYYY-MM-DD HH:MM:SS). |
| `test_code` | Examen. |
| `true_value` | Valor verdadero. |

### `ground_truth/anthropometry_true.csv`

Peso/talla/IMC verdaderos.

| Columna | Descripción |
|---|---|
| `admission_id` | FK. |
| `weight_kg` | Peso. |
| `height_cm` | Talla. |
| `bmi` | IMC. |

### `ground_truth/clinical_state_true.csv`

Severidad latente en cada evolución.

| Columna | Descripción |
|---|---|
| `evolution_id` | FK clinical_evolution. |
| `admission_id` | FK. |
| `recorded_at` | timestamp (YYYY-MM-DD HH:MM:SS). |
| `severity_latent` | Severidad latente 0-1. |

## Etiquetas

### `ground_truth/labels_admission.csv`

Etiquetas por atención (solo cuando el desenlace es conocible al corte).

| Columna | Descripción |
|---|---|
| `admission_id` | PK/FK. |
| `observation_time` | timestamp (YYYY-MM-DD HH:MM:SS). |
| `hospitalization_required` | Objetivo 1 (binario). |
| `length_of_stay_hours` | Objetivo 2 (h, solo hospitalizados con egreso observado). |
| `los_event_observed` | 1 si el egreso se observó; 0 censurado. |
| `los_duration_hours` | Duración para supervivencia (egreso o corte). |
| `clinically_required_unit` | Objetivo 3 (multiclase). |
| `readmission_within_30d` | Objetivo 7 (binario; vacío si no es conocible). |
| `label_available_at` | Cuándo la etiqueta es conocible timestamp (YYYY-MM-DD HH:MM:SS). |
| `split_hint` | train/valid/test temporal. |

### `ground_truth/labels_stay_snapshots.csv`

Etiquetas por fotografía diaria de estancia.

| Columna | Descripción |
|---|---|
| `snapshot_id` | PK/FK. |
| `admission_id` | FK. |
| `snapshot_time` | timestamp (YYYY-MM-DD HH:MM:SS). |
| `discharge_within_24h` | Objetivo 4. |
| `deterioration_within_24h` | Objetivo 5. |
| `icu_transfer_within_24h` | Objetivo 6 (vacío si ya está en UCI). |
| `remaining_stay_hours` | Objetivo 8 (vacío si censurado). |
| `remaining_event_observed` | 1 si el egreso se observó. |
| `remaining_duration_hours` | Duración para supervivencia. |
| `departure_is_death` | Egreso por fallecimiento. |
| `label_available_at` | timestamp (YYYY-MM-DD HH:MM:SS). |

## Consolidado

### `consolidated/admissions_consolidated.csv`

Una fila por atención con variables disponibles a la hora de observación (sin fuga).

| Columna | Descripción |
|---|---|
| `admission_id` | PK. |
| `patient_id` | FK. |
| `arrival_time` | timestamp (YYYY-MM-DD HH:MM:SS). |
| `observation_time` | timestamp (YYYY-MM-DD HH:MM:SS) (= llegada + observation_hours_after_arrival). |

Variables predictoras (ver sección *Variables de modelado*).

## Longitudinal

### `longitudinal/stay_snapshots.csv`

Fotografía diaria (08:00) de cada estancia con variables disponibles a esa hora.

| Columna | Descripción |
|---|---|
| `snapshot_id` | PK. |
| `admission_id` | FK. |
| `patient_id` | FK. |
| `snapshot_time` | timestamp (YYYY-MM-DD HH:MM:SS). |
| `arrival_time` | timestamp (YYYY-MM-DD HH:MM:SS). |

Variables predictoras (ver sección *Variables de modelado*).

### `longitudinal/patient_timeline.csv`

Historia longitudinal: atenciones por paciente.

| Columna | Descripción |
|---|---|
| `patient_id` | FK. |
| `admission_id` | FK. |
| `admission_number` | N.º de atención. |
| `arrival_time` | timestamp (YYYY-MM-DD HH:MM:SS). |
| `discharge_time` | timestamp (YYYY-MM-DD HH:MM:SS). |
| `clinical_family` | Familia. |
| `primary_icd10` | CIE-10. |
| `was_hospitalized` | Hospitalizado. |
| `los_hours` | Estancia. |
| `days_since_previous_discharge` | Días desde el egreso previo. |
| `is_readmission_30d` | Llegada dentro de 30 días tras egreso previo (observado). |

### `longitudinal/daily_census.csv`

Serie diaria: llegadas, ingresos y censo 00h por unidad.

| Columna | Descripción |
|---|---|
| `date` | Fecha. |
| `arrivals` | Llegadas (objetivo 9: daily_admissions). |
| `hospitalizations` | Atenciones hospitalizadas. |
| `census_total_00h` | Ocupación total 00h (objetivo 10). |
| `occupancy_rate_00h` | Ocupación hospitalización 00h. |

## Meta

### `metadata/dataset_metadata.csv`

Metadatos de la generación.

| Columna | Descripción |
|---|---|
| `key` | Clave. |
| `value` | Valor. |

## Variables de modelado

Calculadas con `medihelp.features` usando solo información con `measured_at <= t` y `available_at <= t`.

| Variable | Tipo | Descripción |
|---|---|---|
| `age_years` | numérica | Edad en años al llegar. |
| `sex_female` | numérica | 1 = femenino. |
| `is_pediatric` | numérica | 1 si edad < 18. |
| `triage_level` | numérica | Triage I-V (vacío en programadas). |
| `distance_km_sim` | numérica | Distancia simulada a la sede. |
| `socioeconomic_stratum` | numérica | Estrato 1-6 simulado. |
| `n_comorbidities` | numérica | Número de comorbilidades crónicas. |
| `comorbidity_burden` | numérica | Carga ponderada de comorbilidad (tipo Charlson simplificado). |
| `cm_hta` | numérica | Comorbilidad crónica `hta` (0/1). |
| `cm_dm2` | numérica | Comorbilidad crónica `dm2` (0/1). |
| `cm_epoc` | numérica | Comorbilidad crónica `epoc` (0/1). |
| `cm_erc` | numérica | Comorbilidad crónica `erc` (0/1). |
| `cm_icc` | numérica | Comorbilidad crónica `icc` (0/1). |
| `cm_cancer` | numérica | Comorbilidad crónica `cancer` (0/1). |
| `cm_vih` | numérica | Comorbilidad crónica `vih` (0/1). |
| `cm_cirrosis` | numérica | Comorbilidad crónica `cirrosis` (0/1). |
| `cm_asma` | numérica | Comorbilidad crónica `asma` (0/1). |
| `cm_acv_previo` | numérica | Comorbilidad crónica `acv_previo` (0/1). |
| `cm_fa` | numérica | Comorbilidad crónica `fa` (0/1). |
| `prior_admissions` | numérica | Atenciones previas del paciente. |
| `prior_admissions_365d` | numérica | Atenciones previas en 365 días. |
| `days_since_last_discharge` | numérica | Días desde el último egreso (vacío si primera atención). |
| `last_los_hours` | numérica | Estancia de la atención previa. |
| `prior_icu_count` | numérica | Estancias previas en UCI. |
| `arrival_hour` | numérica | Hora de llegada. |
| `arrival_weekday` | numérica | Día de la semana (0=lunes). |
| `arrival_month` | numérica | Mes. |
| `is_weekend` | numérica | Fin de semana. |
| `is_holiday` | numérica | Festivo. |
| `is_night` | numérica | Llegada nocturna (19-07 h). |
| `demand_multiplier` | numérica | Multiplicador de demanda planificado (contexto temporal). |
| `active_event` | numérica | Evento extraordinario activo. |
| `occupancy_at_arrival` | numérica | Ocupación de hospitalización en la última fotografía antes de llegar. |
| `icu_occupancy_at_arrival` | numérica | Ocupación UCI al llegar. |
| `waiting_at_arrival` | numérica | Pacientes esperando cama al llegar. |
| `weight_kg` | numérica | Peso observado (puede faltar). |
| `height_cm` | numérica | Talla observada. |
| `bmi` | numérica | IMC observado. |
| `v_fc` | numérica | Último valor observado de Frecuencia cardiaca (lpm). |
| `v_pas` | numérica | Último valor observado de Presión arterial sistólica (mmHg). |
| `v_pad` | numérica | Último valor observado de Presión arterial diastólica (mmHg). |
| `v_fr` | numérica | Último valor observado de Frecuencia respiratoria (rpm). |
| `v_temp` | numérica | Último valor observado de Temperatura (°C). |
| `v_spo2` | numérica | Último valor observado de Saturación de oxígeno (%). |
| `v_glasgow` | numérica | Último valor observado de Escala de Glasgow (puntos). |
| `v_dolor` | numérica | Último valor observado de Dolor (EVA) (0-10). |
| `v_map` | numérica | Presión arterial media del último par PAS/PAD observado. |
| `ews_score` | numérica | Puntaje de alerta temprana (≥3 componentes). |
| `n_vitals_obs` | numérica | Número de mediciones de signos vitales disponibles. |
| `lab_hemoglobina` | numérica | Último resultado disponible de Hemoglobina (g/dL). |
| `lab_leucocitos` | numérica | Último resultado disponible de Leucocitos (x10^3/uL). |
| `lab_plaquetas` | numérica | Último resultado disponible de Plaquetas (x10^3/uL). |
| `lab_creatinina` | numérica | Último resultado disponible de Creatinina (mg/dL). |
| `lab_bun` | numérica | Último resultado disponible de Nitrógeno ureico (BUN) (mg/dL). |
| `lab_sodio` | numérica | Último resultado disponible de Sodio (mEq/L). |
| `lab_potasio` | numérica | Último resultado disponible de Potasio (mEq/L). |
| `lab_glucosa` | numérica | Último resultado disponible de Glucosa (mg/dL). |
| `lab_lactato` | numérica | Último resultado disponible de Lactato (mmol/L). |
| `lab_pcr` | numérica | Último resultado disponible de Proteína C reactiva (mg/L). |
| `lab_troponina` | numérica | Último resultado disponible de Troponina I alta sensibilidad (ng/L). |
| `lab_procalcitonina` | numérica | Último resultado disponible de Procalcitonina (ng/mL). |
| `lab_bilirrubina` | numérica | Último resultado disponible de Bilirrubina total (mg/dL). |
| `lab_alt` | numérica | Último resultado disponible de ALT (TGP) (U/L). |
| `lab_inr` | numérica | Último resultado disponible de INR (). |
| `lab_hba1c` | numérica | Último resultado disponible de Hemoglobina glicosilada (%). |
| `n_labs_available` | numérica | Laboratorios con resultado disponible. |
| `sex` | categórica | |
| `age_group` | categórica | |
| `insurance_regime` | categórica | |
| `zone` | categórica | |
| `admission_type` | categórica | |
| `arrival_mode` | categórica | |
| `clinical_family` | categórica | |
| `primary_icd10` | categórica | |
| `chief_complaint` | categórica | |
| `hours_since_arrival` | fotografía | Variable dinámica de la estancia en el momento de la fotografía. |
| `snapshot_hour` | fotografía | Variable dinámica de la estancia en el momento de la fotografía. |
| `snapshot_weekday` | fotografía | Variable dinámica de la estancia en el momento de la fotografía. |
| `n_unit_changes` | fotografía | Variable dinámica de la estancia en el momento de la fotografía. |
| `in_icu_now` | fotografía | Variable dinámica de la estancia en el momento de la fotografía. |
| `waiting_for_bed_now` | fotografía | Variable dinámica de la estancia en el momento de la fotografía. |
| `delta24_v_fc` | fotografía | Variable dinámica de la estancia en el momento de la fotografía. |
| `delta24_v_spo2` | fotografía | Variable dinámica de la estancia en el momento de la fotografía. |
| `delta24_v_pas` | fotografía | Variable dinámica de la estancia en el momento de la fotografía. |
| `delta24_v_fr` | fotografía | Variable dinámica de la estancia en el momento de la fotografía. |
| `delta24_v_temp` | fotografía | Variable dinámica de la estancia en el momento de la fotografía. |
| `max_ews_24h` | fotografía | Variable dinámica de la estancia en el momento de la fotografía. |
| `delta_lab_creatinina` | fotografía | Variable dinámica de la estancia en el momento de la fotografía. |
| `delta_lab_pcr` | fotografía | Variable dinámica de la estancia en el momento de la fotografía. |
| `complication_recorded` | fotografía | Variable dinámica de la estancia en el momento de la fotografía. |
| `n_procedures_so_far` | fotografía | Variable dinámica de la estancia en el momento de la fotografía. |
| `occupancy_now` | fotografía | Variable dinámica de la estancia en el momento de la fotografía. |
| `icu_occupancy_now` | fotografía | Variable dinámica de la estancia en el momento de la fotografía. |
| `evolution_status_code` | fotografía | Variable dinámica de la estancia en el momento de la fotografía. |
| `oxygen_support_code` | fotografía | Variable dinámica de la estancia en el momento de la fotografía. |
| `current_unit` | fotografía | Variable dinámica de la estancia en el momento de la fotografía. |

## Objetivos (definiciones operativas)

| # | Objetivo | Definición |
|---|---|---|
| 1 | `hospitalization_required` | 1 si la atención terminó en hospitalización (cama de hospitalización asignada/solicitada); 0 si egresó desde urgencias/observación. Conocible al solicitar cama o al egreso de urgencias. |
| 2 | `length_of_stay_hours` | Horas entre llegada y salida física (discharge_time - arrival_time) en hospitalizados con egreso observado antes del corte; los no egresados son censurados (supervivencia). |
| 3 | `clinically_required_unit` | Unidad que el estado clínico requiere (latente), independiente de la disponibilidad de camas. Distinta de predicted_unit (triage) y actual_unit (asignación real). |
| 4 | `discharge_within_24h` | En la fotografía diaria de las 08:00, 1 si la salida física (cualquier condición) ocurre en (t, t+24h]. |
| 5 | `deterioration_within_24h` | 1 si ocurre un evento de deterioro clínico (incremento agudo de severidad registrado) en (t, t+24h]. |
| 6 | `icu_transfer_within_24h` | 1 si el paciente (no en UCI en t) ingresa a UCI adultos en (t, t+24h]. No definida si ya está en UCI. |
| 7 | `readmission_within_30d` | 1 si el paciente egresado vivo vuelve a llegar dentro de 30 días tras la salida. Conocible al reingreso o a los 30 días del egreso; vacía si no es conocible al corte o si falleció. |
| 8 | `remaining_stay_hours` | Horas desde la fotografía hasta la salida física; censurada si la salida ocurre después del corte. |
| 9 | `daily_admissions` | Número de llegadas (atenciones) por día calendario; pronóstico a 1 día con información hasta el día previo. |
| 10 | `future_bed_occupancy` | Camas de hospitalización ocupadas a las 00:00 (excluye Observación), pronóstico a +1, +2 y +3 días. |

## Familias clínicas

| Clave | Nombre | CIE-10 incluidos |
|---|---|---|
| `trauma` | Accidentes y trauma | S06.0, S06.5, S72.0, S82.2, S52.5, S22.4, S36.1, T07, T31.2 |
| `infeccioso` | Enfermedades infecciosas | A90, A91, A41.9, A09, N39.0, L03.1, A15.0, A27.9, B54 |
| `respiratorio` | Enfermedades respiratorias | J18.9, J44.1, J45.9, J96.0, J10.1, U07.1, J90, J81 |
| `cardiovascular` | Enfermedades cardiovasculares | I21.9, I20.0, I50.9, I48, I67.4, I26.9, I80.2, I47.1 |
| `digestivo` | Enfermedades digestivas | K35.8, K80.0, K85.9, K92.2, K56.6, K74.6, K65.0, K25.9 |
| `metabolico` | Enfermedades metabólicas y endocrinas | E10.1, E11.0, E16.2, E87.1, E86, E87.6, E05.5 |
| `renal` | Enfermedades renales y urológicas | N17.9, N18.5, N20.0, N10, E87.5, N04.9 |
| `neurologico` | Enfermedades neurológicas | I63.9, I61.9, G40.9, G41.9, G03.9, G61.0, R55, G93.4 |
| `obstetrico` | Condiciones obstétricas | O80, O82, O14.1, O15.0, O72.1, O42.0, O23.1, O21.1, O47.0 |
| `oncologico` | Enfermedades oncológicas | C34.9, C50.9, C18.9, C16.9, C61, C53.9, C91.0, C92.0, D70 |
| `pediatrico` | Condiciones pediátricas | J21.9, A09, J18.9, P59.9, P07.3, R56.0, J05.0, E43, D57.0 |
| `otro` | Otras condiciones | R50.9, R10.4, T78.3, F10.0, T42.4, L89.9, D64.9 |
