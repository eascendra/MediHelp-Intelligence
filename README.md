# Medihelp Capacity Intelligence

Prototipo de **predicción, optimización y gestión de la capacidad hospitalaria** compuesto por dos módulos:

1. **Medihelp Synthetic Data Engine** — generador configurable (YAML) de datos hospitalarios longitudinales sintéticos:
   pacientes únicos con atenciones repetidas, 12 familias clínicas, signos vitales y laboratorios con faltantes
   MCAR/MAR/MNAR, simulación de eventos discretos de camas/unidades/egresos, estacionalidad y eventos extraordinarios.
2. **Medihelp AI Prototype** — modelos para 10 objetivos (hospitalización, estancia, unidad requerida, egreso 24 h,
   deterioro, traslado a UCI, reingreso, estancia restante, llegadas diarias y ocupación futura), `ModelRouter`,
   `MedihelpOrchestrator`, `FeedbackEngine`, `DriftDetector`, `RetrainingEngine`, `ModelRegistry` e interfaz Streamlit.

> ⚠️ **Todos los datos son 100% sintéticos.** No corresponden a pacientes reales. La geografía (Bolívar, Colombia) es
> solo una referencia simulada y los parámetros no representan epidemiología real. Las salidas del sistema son apoyo
> a la gestión operativa y **no constituyen consejo médico**.

## Instalación (Windows / PowerShell)

Se recomienda Python 3.12 en un entorno virtual (todas las dependencias opcionales tienen *wheels*). Con
[`uv`](https://docs.astral.sh/uv/):

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements.txt catboost lifelines river mlflow
uv pip install --python .venv\Scripts\python.exe -e .
```

Con `pip` estándar:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt catboost lifelines river mlflow
.\.venv\Scripts\python -m pip install -e .
```

Las librerías `catboost`, `lifelines`, `river` y `mlflow` son **opcionales** y se detectan en tiempo de ejecución
(sin ellas: CatBoost se omite, la supervivencia usa el Weibull AFT propio, el aprendizaje incremental usa
`SGDClassifier.partial_fit` y el versionado usa el registro de archivos `models/registry.json`).

> Nota Python 3.15: `catboost` no tiene *wheel* y la instalación de `lifelines`/`streamlit` puede degradar pandas a una
> versión compilada que falla con fechas. Si usa 3.15, mantenga `pandas>=3.1` y omita `catboost`.

## Uso (comandos exactos)

```powershell
$env:MLFLOW_DISABLE_AGENT_HINT = "1"                                 # opcional: silencia un aviso de MLflow
.\.venv\Scripts\medihelp generate --config configs/demo.yaml          # 1. generar dataset demo en data/
.\.venv\Scripts\medihelp validate --data-dir data                     # 2. validar -> docs/validation_report.md
.\.venv\Scripts\medihelp train    --data-dir data                     # 3. entrenar 10 objetivos -> models/, reports/
.\.venv\Scripts\medihelp simulate --data-dir data                     # 4. aprendizaje continuo (deriva + reentrenamiento)
.\.venv\Scripts\medihelp reports  --data-dir data                     # 5. diccionario + reportes en docs/
.\.venv\Scripts\medihelp audit    --data-dir data                     # 5b. auditoría/optimización experimental -> reports/model_audit/
.\.venv\Scripts\medihelp app                                          # 6. interfaz en http://localhost:8501
.\.venv\Scripts\python -m pytest                                      # pruebas automatizadas
```

Todo el flujo en un comando: `.\.venv\Scripts\medihelp all`. Sin instalar el paquete:
`$env:PYTHONPATH="src"; python -m medihelp <comando>`. La app también se inicia con
`.\.venv\Scripts\python -m streamlit run app/streamlit_app.py`.

Otras opciones:

```powershell
# sobrescribir parámetros del YAML desde la CLI
.\.venv\Scripts\medihelp generate --config configs/demo.yaml --output-dir data_alt --set scale.n_admissions=1500 project.seed=7
# escenario hipotético (what-if): +20% demanda y limpieza 50% más lenta, comparado contra data/
.\.venv\Scripts\medihelp scenario --name demanda_mas20 --demand-factor 1.2 --cleaning-factor 1.5
# entrenamiento rápido (menos candidatos, sin ensambles)
.\.venv\Scripts\medihelp train --data-dir data --fast
```

## Escala (solo YAML)

| Config | Atenciones | Pacientes | Periodo | Camas | Salida |
|---|---|---|---|---|---|
| `configs/demo.yaml` | 875 (objetivo) | 500 | 6 meses | 36 | `data/` |
| `configs/scale_10k.yaml` | 10.000 | 6.500 | 1 año | 188 | `data_scale/10k/` |
| `configs/scale_100k.yaml` | 100.000 | 62.000 | 3 años | 607 | `data_scale/100k/` |
| `configs/scale_500k.yaml` | 500.000 | 300.000 | 5 años | 1.817 | `data_scale/500k/` |
| `configs/scale_1m.yaml` | 1.000.000 | 600.000 | 8 años | 2.260 | `data_scale/1m/` |

El generador escribe CSV por lotes (`scale.batch_size`) y mantiene en memoria solo el estado activo (pacientes
hospitalizados, cola de eventos y arreglos compactos por paciente); la conversión a Parquet se hace por bloques con
`pyarrow`. Los tiempos medidos están en `docs/generation_report.md` (sección *Escalabilidad*).

## Estructura

```
MediHelp-Intelligence/
├── configs/            base.yaml (todos los parámetros), demo.yaml, scale_10k|100k|500k|1m.yaml
├── src/medihelp/
│   ├── catalogs/       12 familias clínicas (CIE-10, síntomas, vitales, laboratorios, complicaciones, tratamientos,
│   │                   procedimientos, necesidades), comorbilidades, unidades, geografía simulada
│   ├── synth/          TemporalEngine, PatientPool, ClinicalStateEngine, MissingnessEngine, BedManager,
│   │                   UnitAssignmentEngine, DischargeEngine, OccupancyEngine, ResourceEngine, SyntheticDataEngine
│   ├── ml/             SpecialistModel, ModelRouter, MedihelpOrchestrator, survival (Weibull AFT / Cox),
│   │                   timeseries, ModelRegistry, FeedbackEngine, DriftDetector, RetrainingEngine,
│   │                   IncrementalLearner, capacity (estado de camas, proyección, optimizador)
│   ├── validation/     DatasetValidator (97 verificaciones)
│   ├── features.py     variables punto-en-el-tiempo (compartidas generador / app)
│   ├── schema.py       registro de tablas y diccionario de columnas
│   ├── reports.py      diccionario de datos y reportes
│   └── cli.py          comandos medihelp
├── app/                Streamlit (streamlit_app.py + views/)
├── data/               raw/ observed/ ground_truth/ consolidated/ longitudinal/ metadata/
├── models/             artefactos joblib + registry.json (+ mlruns/ si MLflow)
├── reports/            métricas JSON, predicciones de prueba, simulación de aprendizaje continuo, benchmarks
├── docs/               data_dictionary, generation_report, validation_report, model_evaluation_report, simulation_rules
├── scripts/            calibración del motor clínico y estadísticas rápidas
└── tests/              pytest (integridad, fechas, fisiología, coherencia, camas, desenlaces, reingresos, fuga,
                        reproducibilidad, motores y comportamiento de modelos)
```

## Datos

Capas en `data/` (ver `docs/data_dictionary.md`):

* `raw/` — `patients`, `patient_residence`, `admissions`, `diagnoses`, `procedures`, `clinical_evolution`,
  `hospital_stays`, `operational_events`, `hospital_resources`, `bed_occupancy`, `temporal_context`,
  `prediction_snapshots`, `alerts`, `model_versions`, `feedback`
* `observed/` — `vitals`, `lab_results`, `anthropometry` (con `is_missing`, `missing_reason`, `ordered`,
  `available_at`, `measurement_status`)
* `ground_truth/` — valores verdaderos, desenlaces completos y etiquetas (`labels_admission`, `labels_stay_snapshots`)
* `consolidated/` — `admissions_consolidated` (una fila por atención a la hora de observación, sin fuga)
* `longitudinal/` — `stay_snapshots` (fotografía diaria 08:00), `patient_timeline`, `daily_census`
* `metadata/` — `dataset_metadata`, `tables_manifest`, `config_snapshot.yaml`, `generation_summary.json`

Se distinguen `predicted_unit` (triage), `clinically_required_unit` (necesidad latente, verdad) y `actual_unit`
(asignación real por disponibilidad).

## Interfaz

Secciones: **Dashboard**, **Nuevo paciente** (IMC automático), **Predicción** (incertidumbre, advertencias,
modelo/versión, aviso de no consejo médico), **Evolución del paciente** (riesgos diarios + simulación de eventos
clínicos), **Gestión de camas** (mapa, proyección 24/48/72 h, asignación óptima), **Alertas**, **Feedback**,
**Modelos** (registro, calibración, deriva, reentrenamiento champion/challenger, aprendizaje continuo) y
**Generador de datos** (sandbox configurable + validación + descarga).

## Documentación

* `docs/simulation_rules.md` — reglas de simulación y supuestos
* `docs/data_dictionary.md` — tablas, columnas, variables y definiciones operativas de objetivos
* `docs/generation_report.md` — volumen, distribuciones, faltantes, estacionalidad y escalabilidad
* `docs/validation_report.md` — resultado de las verificaciones automáticas
* `docs/model_evaluation_report.md` — métricas reales de prueba, líneas base, supervivencia, router, aprendizaje continuo

## Limitaciones conocidas

* El dataset demo es pequeño (≈860 atenciones en 6 meses, capacidad escalada a 36 camas); las métricas de eventos
  raros (deterioro, UCI) y de reingreso tienen alta varianza. Para estimaciones estables use `scale_10k`.
* Las relaciones clínicas son reglas de simulación: un buen desempeño de los modelos aquí no implica validez clínica.
* Calendario de festivos simplificado (sin traslados Ley Emiliani); geografía y distancias simuladas.
* La proyección de camas no modela tiempos de limpieza futuros ni cirugías programadas futuras; el optimizador usa
  costos heurísticos (no un modelo de programación entera completo).
* Generar 500k–1M atenciones toma horas en un solo proceso (el código es lineal en el número de atenciones y de
  mediciones configuradas; se puede reducir la frecuencia de vitales en el YAML).
