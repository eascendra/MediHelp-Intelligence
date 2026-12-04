# Reporte de validación del dataset sintético Medihelp

> DATOS 100% SINTETICOS - no corresponden a pacientes reales. Geografia simulada con referencia a Bolivar, Colombia.

- Dataset: `medihelp_demo` — directorio `data/`
- Generado: 2026-12-04 12:59:23 — semilla 20261204 — hash de configuración `8d8db892e2736133`
- Validado: 2026-12-04 12:59
- Resultado: **97/97 verificaciones superadas**

## Unicidad

| Verificación | Estado | Detalle |
|---|---|---|
| patients.patient_id único | ✅ OK | 0 duplicados |
| admissions.admission_id único | ✅ OK | 0 duplicados |
| diagnoses.diagnosis_id único | ✅ OK | 0 duplicados |
| procedures.procedure_id único | ✅ OK | 0 duplicados |
| clinical_evolution.evolution_id único | ✅ OK | 0 duplicados |
| hospital_stays.stay_id único | ✅ OK | 0 duplicados |
| operational_events.event_id único | ✅ OK | 0 duplicados |
| alerts.alert_id único | ✅ OK | 0 duplicados |
| prediction_snapshots.prediction_id único | ✅ OK | 0 duplicados |
| feedback.feedback_id único | ✅ OK | 0 duplicados |
| admissions_consolidated.admission_id único | ✅ OK | 0 duplicados |
| stay_snapshots.snapshot_id único | ✅ OK | 0 duplicados |
| admission_outcomes.admission_id único | ✅ OK | 0 duplicados |
| labels_admission.admission_id único | ✅ OK | 0 duplicados |
| vitals.measurement_id único | ✅ OK | 0 duplicados |
| lab_results.measurement_id único | ✅ OK | 0 duplicados |

## Integridad referencial

| Verificación | Estado | Detalle |
|---|---|---|
| patient_residence 1:1 patients | ✅ OK | 480 residencias / 480 pacientes |
| admissions.patient_id ⊆ patients | ✅ OK | 0 huérfanos |
| todo paciente tiene ≥1 atención | ✅ OK | 0 sin atención |
| diagnoses.admission_id ⊆ admissions | ✅ OK | 0 huérfanos |
| procedures.admission_id ⊆ admissions | ✅ OK | 0 huérfanos |
| clinical_evolution.admission_id ⊆ admissions | ✅ OK | 0 huérfanos |
| hospital_stays.admission_id ⊆ admissions | ✅ OK | 0 huérfanos |
| anthropometry.admission_id ⊆ admissions | ✅ OK | 0 huérfanos |
| admission_outcomes.admission_id ⊆ admissions | ✅ OK | 0 huérfanos |
| admissions_consolidated.admission_id ⊆ admissions | ✅ OK | 0 huérfanos |
| stay_snapshots.admission_id ⊆ admissions | ✅ OK | 0 huérfanos |
| prediction_snapshots.admission_id ⊆ admissions | ✅ OK | 0 huérfanos |
| vitals.admission_id ⊆ admissions | ✅ OK | 0 huérfanos |
| lab_results.admission_id ⊆ admissions | ✅ OK | 0 huérfanos |
| labels_admission.admission_id ⊆ admissions | ✅ OK | 0 huérfanos |
| operational_events.admission_id ⊆ admissions | ✅ OK | 0 huérfanos |
| feedback.prediction_id ⊆ prediction_snapshots | ✅ OK | 0 huérfanos |
| labels_stay_snapshots ↔ stay_snapshots | ✅ OK | 0 diferencias |

## Consistencia temporal

| Verificación | Estado | Detalle |
|---|---|---|
| triage >= llegada | ✅ OK | 0 violaciones |
| solicitud_cama >= llegada | ✅ OK | 0 violaciones |
| primera_cama >= solicitud | ✅ OK | 0 violaciones |
| orden_egreso <= salida | ✅ OK | 0 violaciones |
| salida > llegada | ✅ OK | 0 violaciones |
| nacimiento <= llegada | ✅ OK | 0 violaciones |
| llegada <= corte | ✅ OK | 0 violaciones |
| salida <= corte | ✅ OK | 0 violaciones |
| los_hours = salida - llegada | ✅ OK | 0 violaciones |
| censurados marcados hospitalizado_al_corte | ✅ OK | 0 violaciones |
| estancias dentro de la atención | ✅ OK | 0/0/0 violaciones |
| segmentos de estancia contiguos | ✅ OK | 0 discontinuidades |
| signos vitales dentro de la atención y disponibles después de medirse | ✅ OK | 0 violaciones |
| laboratorio: resultado disponible >= toma | ✅ OK | 0 violaciones |

## Rangos fisiológicos

| Verificación | Estado | Detalle |
|---|---|---|
| signos vitales en límites fisiológicos absolutos | ✅ OK | 0 fuera de rango de 137856 |
| PAD < PAS en todas las mediciones | ✅ OK | 0 violaciones |
| laboratorios en límites plausibles | ✅ OK | 0 fuera de rango |
| antropometría plausible (IMC 8-80) | ✅ OK | 0 violaciones |

## Coherencia diagnóstico-variables

| Verificación | Estado | Detalle |
|---|---|---|
| obstétrico ⇒ mujer 14-48 años | ✅ OK | 0 violaciones |
| familia pediátrica ⇒ edad < 18 | ✅ OK | 0 violaciones |
| dengue (A90/A91) ⇒ plaquetas más bajas | ✅ OK | mediana grupo=110.50 vs resto=246.00 |
| sepsis (A41.9) ⇒ lactato más alto | ✅ OK | mediana grupo=3.50 vs resto=1.50 |
| IAM (I21.9) ⇒ troponina más alta | ✅ OK | mediana grupo=257.60 vs resto=9.00 |
| ERC estadio 5 (N18.5) ⇒ creatinina más alta | ✅ OK | mediana grupo=6.00 vs resto=0.83 |
| cetoacidosis (E10.1) ⇒ glucosa más alta | ✅ OK | mediana grupo=356.00 vs resto=102.00 |
| hemorragia GI (K92.2) ⇒ hemoglobina más baja | ✅ OK | mediana grupo=11.10 vs resto=12.60 |
| respiratorio ⇒ SpO2 de ingreso más baja | ✅ OK | 89.3 vs 96.2 |

## Pediatría

| Verificación | Estado | Detalle |
|---|---|---|
| grupo etario coherente con la edad | ✅ OK | 0 violaciones |
| is_pediatric ⇔ edad < 18 | ✅ OK | 0 violaciones |
| grupos pediátricos ⇔ edad < 18 | ✅ OK | 0 violaciones |
| adultos nunca ubicados en Pediatría | ✅ OK | 0 violaciones |
| menores de 14 años nunca en UCI adultos | ✅ OK | 0 violaciones |
| Obstetricia solo pacientes de sexo femenino | ✅ OK | 0 violaciones |

## Asignación de camas

| Verificación | Estado | Detalle |
|---|---|---|
| ninguna cama ocupada por dos pacientes a la vez | ✅ OK | 0 solapamientos |
| cama pertenece a la unidad registrada | ✅ OK | 0 inconsistencias |
| ocupadas <= capacidad | ✅ OK | 0 violaciones |
| estados de cama suman la capacidad | ✅ OK | 0 violaciones |
| sobrecupo registrado con unidad requerida distinta | ✅ OK | 123 segmentos en sobrecupo |

## Desenlaces

| Verificación | Estado | Detalle |
|---|---|---|
| sin atenciones posteriores al fallecimiento | ✅ OK | 0 violaciones |
| disposición Fallecido ⇔ died | ✅ OK | 0 violaciones |
| mortalidad intrahospitalaria plausible (1%-15%) | ✅ OK | 5.4% |
| tasa de hospitalización plausible (50%-90%) | ✅ OK | 72.9% |
| estancia hospitalizados plausible (mediana 48-240 h) | ✅ OK | mediana 105.0 h, media 153.9 h |
| pacientes con atenciones repetidas | ✅ OK | 51.2% de pacientes con >1 atención; máx 6 |

## Reingresos

| Verificación | Estado | Detalle |
|---|---|---|
| etiqueta readmission_within_30d = brecha observada <= 30 días | ✅ OK | 0 discrepancias de 650 |
| etiquetas conocidas solo si son observables al corte | ✅ OK | 0 etiquetas futuras |
| sin etiqueta de reingreso para fallecidos | ✅ OK | 0 violaciones |

## Sin fuga de información

| Verificación | Estado | Detalle |
|---|---|---|
| consolidado sin columnas de desenlace | ✅ OK | ok |
| consolidado contiene exactamente las variables declaradas | ✅ OK | 0 faltantes |
| hora de observación <= corte | ✅ OK | 0 violaciones |
| vitales consolidados = último valor observado y disponible antes de la observación | ✅ OK | 0 discrepancias en 2400 comparaciones |
| laboratorios con resultado posterior a la observación no se filtran | ✅ OK | 0 filtraciones en 5783 resultados tardíos |
| etiquetas de fotografías posteriores a la fotografía | ✅ OK | 0 violaciones |
| hours_since_arrival coherente | ✅ OK | 0 violaciones |

## Faltantes

| Verificación | Estado | Detalle |
|---|---|---|
| is_missing ⇔ valor vacío (vitales) | ✅ OK | 0 inconsistencias |
| todo faltante tiene mecanismo | ✅ OK | 0 sin motivo |
| presentes los tres mecanismos MCAR, MAR y MNAR | ✅ OK | {"MCAR": 4937, "MAR": 16508, "MNAR": 4911} |
| MNAR: temperatura normal se registra menos que la anormal | ✅ OK | faltante normal=17.6% vs anormal=6.9% |
| MNAR: lactato se ordena más cuando está realmente elevado | ✅ OK | ordenado alto=95.0% vs normal=68.2% |

## Estacionalidad

| Verificación | Estado | Detalle |
|---|---|---|
| llegadas semanales realizadas siguen la intensidad esperada | ✅ OK | r semanal = 0.56 (r diario = 0.21; ruido Poisson/NegBin) |
| patrón horario: mayoría de llegadas entre 08-20 h | ✅ OK | 67.9% entre 08-20 h |
| brote simulado eleva la proporción de su familia | ✅ OK | infeccioso en brote=13.8% vs fuera=9.2% |

## Objetivos ML

| Verificación | Estado | Detalle |
|---|---|---|
| etiquetas disponibles para los 10 objetivos | ✅ OK | {"hospitalization_required": 860, "length_of_stay_hours": 604, "clinically_required_unit": 860, "readmission_within_30d": 650, "discharge_within_24h": 3939, "deterioration_within_24h": 3936, "icu_transfer_within_24h": 3467, "remaining_stay_hours": 3783, "daily_admissions (días)": 181, "future_bed_occupancy (días)": 181} |
