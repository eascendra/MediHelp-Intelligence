# Reglas de simulación — Medihelp Synthetic Data Engine

> Todos los parámetros son **supuestos de simulación configurables** (`configs/base.yaml`). No representan la
> epidemiología real de Bolívar ni guías clínicas. Los códigos CIE-10 se usan solo como etiquetas estándar.

## 1. Arquitectura del simulador

El `SyntheticDataEngine` (`src/medihelp/synth/engine.py`) es una **simulación de eventos discretos** con una cola de
prioridad (`heapq`). Eventos: inicio de día, fotografía de ocupación, llegada, solicitud de cama, fin de segmento,
fallecimiento, salida, cama lista (fin de limpieza), revisión de sobrecupo e inicio/fin de mantenimiento.

| Motor | Archivo | Responsabilidad |
|---|---|---|
| `TemporalEngine` | `synth/temporal.py` | Estacionalidad mensual/semanal/horaria, temporadas alta/baja, festivos, brotes y eventos especiales, conteos diarios NegBin |
| `PatientPool` | `synth/population.py` | Pacientes únicos con rasgos persistentes (fragilidad, comorbilidades, antropometría z, residencia) y selección de reingresos |
| `ClinicalStateEngine` | `synth/clinical_state.py` | Diagnóstico, severidad latente, signos vitales, laboratorios, deterioro, complicaciones, unidad requerida, trayectoria, muerte |
| `MissingnessEngine` | `synth/missingness.py` | Observación de mediciones con MCAR/MAR/MNAR, orden de exámenes, rechazo de muestras, tiempos de resultado |
| `BedManager` | `synth/resources.py` | Máquina de estados de cada cama (disponible → ocupada → limpieza → disponible; mantenimiento) y colas por unidad |
| `UnitAssignmentEngine` | `synth/resources.py` | Unidad predicha (triage v0), reglas de sobrecupo y espera; separa requerida / predicha / real |
| `DischargeEngine` | `synth/resources.py` | Listo clínico → orden en ronda → demora administrativa → salida → limpieza |
| `OccupancyEngine` | `synth/resources.py` | Fotografías periódicas por unidad y serie en memoria para variables operativas |
| `ResourceEngine` | `synth/resources.py` | Recursos diarios: camas operativas, bloqueos, enfermería con ausentismo, ventiladores, monitores |

Memoria acotada: solo se mantienen pacientes activos, la cola de eventos, las colas de espera y arreglos compactos
por paciente. Cada atención se escribe al egresar mediante escritores por lotes (`scale.batch_size`).

## 2. Tiempo y demanda (TemporalEngine)

* Intensidad diaria = `monthly[m]^I × weekly[d]^I × temporadas^I × festivo^I × Σ_f prop_f × mult_f(d)`, con
  `I = temporal.season_intensity`. Los eventos extraordinarios (brotes) multiplican su familia sin amortiguar.
* La intensidad se calibra para que la suma esperada sea `n_admissions / (1 + 0.62·p_reingreso)`; los reingresos a
  30 días se agregan causalmente.
* Conteo diario ~ **Binomial negativa** (media = intensidad, dispersión `overdispersion_k`).
* Hora de llegada ~ perfil horario categórico; trauma desplazado a la noche (más en fines de semana);
  programadas 06–14 h en días hábiles no festivos.
* Festivos: calendario fijo simplificado + Jueves/Viernes Santo (algoritmo de Pascua). No se trasladan festivos Emiliani.

## 3. Pacientes y reingresos

* Edad ~ mezcla por bandas (pesos globales × perfil etario de la familia). Obstetricia: mujeres 14–48 años; pediatría: < 18.
* Sexo con sesgo logit por familia. Fragilidad ~ lognormal(0, `frailty_sigma`) persistente.
* Comorbilidades: logística por edad (`base_logit + age_slope·(edad−50)/10`), persistentes entre atenciones.
* Antropometría con z-scores persistentes; curvas de crecimiento aproximadas en pediatría; IMC adulto ~ normal truncada.
* Selección de paciente para una llegada espontánea: nuevo con probabilidad `pacientes_restantes / llegadas_restantes`;
  si no, paciente conocido muestreado por rechazo con peso ∝ fragilidad × historia × comorbilidad × (1 − e^{−días/60})
  (los recién egresados casi no se re-seleccionan; vuelven por el mecanismo causal de reingreso).
* **Reingreso 30 días (causal):** al egresar vivo, `logit p = logit(base) + 0.18·n_com + 0.9·(s0−0.4) + 0.5·ln(fragilidad)
  + sesgo_familia + 0.5·Σ readmit_com + 0.6·[alta voluntaria] + 0.35·[ocupación>90%] + 0.3·[estancia larga]
  + 0.25·[complicación] − 0.9·[solo observación] − 0.7·[obstétrico]`. El intervalo ~ Weibull(1.1, 12 d) truncada a 30 d.

## 4. Estado clínico (ClinicalStateEngine)

* Diagnóstico ~ categórica ponderada dentro de la familia (restricciones pediátricas/adultas/programadas).
* Severidad latente `s0 ~ Beta(a,b) + desplazamiento_dx + 0.06·ln(fragilidad) + 0.0025·(edad−50) + 0.02·n_com`
  (−0.12 programadas, +0.10 remisiones). Triage I–V = cortes de `s0 + N(0, 0.07)`.
* **Necesidad de hospitalización:** logística de severidad, edad, comorbilidad, fragilidad, diagnóstico y tipo de atención
  (+3 programadas). Ingreso social sin necesidad clínica con probabilidad 3% (6% ≥ 75 años).
* **Unidad clínicamente requerida:** softmax (regla blanda) — adultos: general / intermedios / UCI / aislamiento según
  severidad, sesgos de familia/diagnóstico y comorbilidad; obstétricas: Obstetricia/intermedios/UCI; < 18: Pediatría
  (UCI adultos solo ≥ 14 años y muy grave). Nunca hay mapeo determinista enfermedad → UCI.
* **Estancia clínica:** mezcla lognormal (componente rutinario + componente de estancia larga `long_stay_factor`),
  mediana = `los_scale × mediana_familia × mult_dx × e^{(s0−0.35)} × (1+0.04·n_com) × fragilidad^0.5 × 1.12[edad≥70]`.
* **Complicaciones:** como máximo una, probabilidad `p_base × mult × e^{1.3(s0−0.4)} × fragilidad^0.5`; multiplican la estancia.
* **Deterioro:** Bernoulli logístico; tiempo ~ Weibull(1.2, 0.4·L) truncada en 0.85·L; salto de severidad 0.2–0.4.
  Consecuencias: traslado a UCI (logística de severidad posterior, solo adultos/obstétricas ≥ 15), escalamiento a
  intermedios, extensión en el mismo nivel, o remisión externa en pediatría (30%).
* **Muerte:** logística de severidad pico, edad, comorbilidades y deterioro; el plan se trunca en el momento de la muerte.
* **Curva de severidad s(t):** decaimiento exponencial hacia un piso; tras el deterioro, nuevo pico con recuperación;
  rampa a 1 en las 24 h previas a la muerte. **Todos** los signos vitales y laboratorios se derivan de s(t)
  (consistencia temporal).
* **Signos vitales:** referencia por edad (pediatría distinta), desplazamientos de familia/diagnóstico escalados por
  `(0.15 + s(t))`, efectos constantes de comorbilidades, ritmo circadiano, ruido normal; recorte a límites absolutos,
  PAD < PAS − 12, Glasgow entero 3–15, SpO2 ≤ 100.
* **Laboratorios:** normal o lognormal según el examen; centro por sexo/pediatría; efecto aleatorio por atención;
  desplazamientos de diagnóstico escalados por `(0.45 + 0.55·s(t))`.

## 5. Camas y operación

* Hospitalizados solicitan cama al decidir (mediana 2.2 h en urgencias). Si no hay cama: sobrecupo inmediato con
  probabilidad `overflow_accept_prob`, si no cola FIFO; a las `max_wait_hours_before_overflow` se fuerza sobrecupo
  compatible. Mientras esperan ocupan una cama de Observación si existe, o camilla de urgencias.
* Traslados entre unidades: el paciente conserva su cama hasta obtener la nueva (bloqueo de camas realista).
* Reglas de compatibilidad: menores de 14 nunca en unidades de adultos; adultos nunca en Pediatría; Obstetricia solo mujeres.
* **Egreso:** la orden se escribe en ronda (08–13 h; 25% de órdenes vespertinas); fines de semana 35% esperan al lunes;
  demora administrativa lognormal (×2.5 remisiones, ×1.15 subsidiado). Limpieza lognormal por unidad (UCI 90 min,
  aislamiento 120 min; +20% nocturna). Mantenimiento aleatorio por cama-día.

## 6. Faltantes (MissingnessEngine)

| Mecanismo | Implementación | `missing_reason` |
|---|---|---|
| MCAR | pérdida aleatoria `mcar_rate`; muestras rechazadas `lab_rejection_rate` | `MCAR_perdida_aleatoria`, `MCAR_muestra_rechazada` |
| MAR | turno nocturno, fin de semana, baja agudeza en sala, espera en urgencias; laboratorios no ordenados por criterio clínico | `MAR_turno_o_baja_agudeza`, `MAR_no_ordenado_por_criterio_clinico`, `MAR_paciente_critico` |
| MNAR | temperatura normal / Glasgow 15 / dolor bajo / SpO2 normal se registran menos; lactato, troponina y procalcitonina se ordenan más cuando el valor verdadero es anormal; obesidad severa no pesada | `MNAR_valor_normal_no_registrado`, `MNAR_orden_dependiente_del_valor`, `MNAR_obesidad_no_pesado` |

Además: `available_at` = toma + tiempo de resultado (lognormal por examen); un resultado posterior al corte queda
`pendiente`. Los valores verdaderos se escriben solo en `ground_truth/`.

## 7. Censura, etiquetas y no fuga

* El corte de datos es el final de `period.end_date`. La simulación continúa internamente hasta el egreso de todos
  (verdad completa en `ground_truth/admission_outcomes`), pero las tablas observadas/operativas solo contienen hechos
  con marca de tiempo ≤ corte (estancias abiertas, salidas vacías, resultados pendientes).
* Variables del consolidado = información con `measured_at ≤ t_obs` y `available_at ≤ t_obs`
  (`t_obs = llegada + consolidation.observation_hours_after_arrival`). Fotografías diarias a las 08:00 con la misma regla.
* Etiquetas solo cuando el desenlace es conocible al corte (`label_available_at`); reingreso a 30 días requiere
  seguimiento completo de 30 días (evita sesgo de disponibilidad de etiqueta).

## 8. Tablas de IA simuladas

* `prediction_snapshots`: heurística histórica `heuristic-triage-v0` (unidad por triage/familia, probabilidad de
  hospitalización por triage, estancia por mediana de familia) — sirve como línea base.
* `alerts`: reglas (EWS cruza umbral 5/7, ocupación ≥ 90% con antirrebote de 24 h, espera ≥ 6 h, egreso demorado > 4 h,
  estancia > 2× esperada).
* `feedback`: 15% de las predicciones históricas con egreso observado reciben evaluación simulada del personal.
* La app agrega filas con `source = app`.
