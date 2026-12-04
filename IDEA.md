# Medihelp Capacity Intelligence

Plataforma Inteligente de Predicción, Optimización y Gestión de la Capacidad Hospitalaria.

## Descripción general y arquitectura de la propuesta

Medihelp Capacity Intelligence sera una plataforma tecnológica basada en Inteligencia Artificial, Ciencia de Datos y Optimización Matemática, diseñada para mejorar la gestión de la capacidad instalada hospitalaria mediante la predicción de estancias, anticipación de egresos, disponibilidad real de habitaciones y asignación inteligente de camas. Esta solución debera integrar información histórica y operativa de la institución, incluyendo ingresos, egresos, diagnósticos, características de los pacientes, procedimientos, cirugías programadas, tiempos de facturación, limpieza, desinfección y alistamiento de habitaciones. A partir de esta información, desarrolla modelos predictivos capaces de estimar la duración de la hospitalización, calcular probabilidades de egreso en diferentes horizontes temporales y anticipar cuándo una cama estará realmente disponible para recibir a un nuevo paciente.

La plataforma estará compuesta por los siguientes módulos:

**1. Predicción de estancia hospitalaria:** mediante modelos de Machine Learning, podra estimar la duración probable de hospitalización de cada paciente, considerando variables clínicas, demográficas y operativas. Generará predicciones acompañadas de probabilidades e intervalos de incertidumbre, permitiendo anticipar posibles egresos y actualizar las estimaciones conforme evoluciona la hospitalización.

**2. Predicción de disponibilidad real de camas:** integrará los tiempos estimados de egreso con los procesos posteriores de traslado, facturación, limpieza, desinfección, inspección y alistamiento, para calcular cuándo una habitación podrá ser ocupada nuevamente. Generará proyecciones de disponibilidad a 24, 48 y 72 horas.

**3. Optimización inteligente de asignación de camas:** mediante algoritmos de optimización matemática, recomendará asignaciones de pacientes a habitaciones considerando disponibilidad proyectada, servicios hospitalarios, compatibilidad, restricciones operativas, requerimientos de aislamiento, reservas quirúrgicas y demanda de remisiones, buscando reducir tiempos de espera y mejorar la utilización de la capacidad instalada.

**4. Simulación de escenarios operativos:** permitirá evaluar escenarios hipotéticos, como incrementos en la demanda, cirugías adicionales, cambios en tiempos de limpieza, retrasos en egresos o modificaciones en la disponibilidad de camas, con el propósito de anticipar impactos y apoyar la planificación hospitalaria.

**5. Dashboard de gestión y alertas inteligentes:** ofrecerá una interfaz gráfica centralizada con indicadores de ocupación, habitaciones disponibles, ocupadas, en limpieza o mantenimiento, pacientes con egreso próximo, proyecciones de disponibilidad, alertas de procesos pendientes y recomendaciones operativas.

**6. Aprendizaje continuo (Continuous Learning):** los nuevos registros y resultados reales de hospitalización y operación se incorporarán progresivamente a un repositorio histórico de aprendizaje. Los modelos serán evaluados y reentrenados periódicamente con datos validados, comparando su desempeño frente a versiones anteriores para mejorar su capacidad predictiva y adaptarse a los patrones particulares de la institución.

El alcance inicial será el desarrollo de un prototipo que demuestre las funcionalidades principales utilizando datos históricos anonimizados o datos sintéticos realistas, con posibilidad de evolucionar hacia una implementación piloto e integración con los sistemas de información hospitalaria. La solución funcionará como sistema de apoyo a la toma de decisiones operativas y administrativas, manteniendo la supervisión del personal responsable y sin sustituir el criterio clínico ni las decisiones médicas.

## Ventajas y beneficios de la solución propuesta

Medihelp Capacity Intelligence propone un enfoque diferencial al pasar de una gestión reactiva de camas a una gestión predictiva, anticipada y basada en datos, integrando Inteligencia Artificial con optimización matemática y simulación de escenarios.

Sus principales ventajas y beneficios son:

- **Anticipación de egresos:** estimar con mayor precisión qué pacientes podrían egresar y cuándo, facilitando la planificación de los recursos hospitalarios.

- **Predicción de disponibilidad real:** considerar no solamente el egreso del paciente, sino también los procesos administrativos y operativos necesarios para habilitar nuevamente la habitación.

- **Mejor aprovechamiento de la capacidad instalada:** identificar oportunidades de incrementar la rotación de camas y utilizar más eficientemente los recursos existentes, sin depender exclusivamente de ampliar la infraestructura física.

- **Asignación inteligente de camas:** recomendar alternativas de asignación considerando restricciones clínicas, operativas, administrativas y de disponibilidad temporal.

- **Reducción de tiempos de espera:** anticipar la disponibilidad de habitaciones y facilitar la coordinación de ingresos, remisiones y procedimientos programados.

- **Gestión anticipada de cirugías y remisiones:** proyectar escenarios de demanda y detectar posibles conflictos de capacidad antes de que ocurran.

- **Identificación de cuellos de botella:** analizar tiempos de egreso, facturación, limpieza, desinfección y alistamiento, identificando procesos que afectan la rotación hospitalaria.

- **Simulación y planificación estratégica:** evaluar decisiones antes de implementarlas, estimando sus posibles impactos sobre ocupación, disponibilidad, tiempos de espera y utilización de recursos.

- **Aprendizaje continuo:** mejorar progresivamente los modelos mediante la incorporación de nuevos registros y resultados reales, permitiendo que las predicciones se adapten a las dinámicas específicas de la institución.

- **Centralización de la información:** disponer de una plataforma visual que facilite la coordinación entre áreas clínicas, administrativas y operativas.

- **Trazabilidad y toma de decisiones basada en datos:** registrar predicciones, resultados reales, alertas y acciones para evaluar el desempeño de la operación y de los modelos.

- **Potencial impacto financiero y asistencial:** contribuir a una operación más eficiente, mayor capacidad de respuesta, reducción de recursos ociosos y una mejor experiencia del paciente.

El principal factor diferencial es la integración de predicción, optimización, simulación y aprendizaje continuo en una única plataforma orientada a convertir la capacidad hospitalaria existente en capacidad anticipada, coordinada e inteligente.

## Recursos necesarios

**Recursos humanos**

- Líder del proyecto: responsable de arquitectura, coordinación técnica, definición del alcance y desarrollo de la solución.
- Desarrollador de Ciencia de Datos / Machine Learning: procesamiento de datos, desarrollo, entrenamiento, validación y monitoreo de modelos predictivos.
- Desarrollador de software Backend: implementación de API, lógica de negocio, integración de datos y almacenamiento.
- Desarrollador Frontend: construcción del dashboard, visualizaciones, mapas de habitaciones, alertas y herramientas de interacción.
- Asesor o enlace clínico: acompañamiento en la definición de variables, restricciones, validación conceptual y pertinencia de los resultados.
- Enlace operativo hospitalario: conocimiento de procesos de admisión, egreso, limpieza, facturación, asignación y gestión de camas.

**Equipos e infraestructura**

- Computadores de desarrollo con capacidad para procesamiento de datos y entrenamiento de modelos.
- Base de datos para registros históricos, eventos operativos y resultados.
- Ambiente de pruebas con datos anonimizados o sintéticos.

**Software y herramientas**

- Python para análisis de datos, Machine Learning y optimización.
- Pandas, NumPy y Scikit-learn para procesamiento y modelado.
- CatBoost, XGBoost y técnicas de análisis de supervivencia para predicción.
- OR-Tools para optimización matemática de asignación.
- SimPy para simulación de procesos y escenarios hospitalarios.
- FastAPI para servicios backend y API.
- PostgreSQL para almacenamiento de información.
- React o Streamlit para desarrollo de la interfaz gráfica.
- Git y GitHub para control de versiones y trabajo colaborativo.
- MLflow para gestión, seguimiento, evaluación y versionamiento de modelos.

**Recursos de información**

- Registros históricos anonimizados de hospitalización, ingresos y egresos.
- Variables demográficas y clínicas pertinentes.
- Registros de procedimientos, cirugías y servicios hospitalarios.
- Historial de tiempos administrativos y operativos de liberación de habitaciones.
- Información sobre capacidad instalada, tipos de cama, restricciones y reservas.
- Registros de demanda, remisiones y ocupación.

**Recursos financieros**

Se priorizará el uso de tecnologías de código abierto y recursos computacionales existentes para reducir los costos iniciales. Los principales costos potenciales estarán asociados a infraestructura de despliegue, almacenamiento, integración con sistemas institucionales, disponibilidad de datos, pruebas y eventual acompañamiento especializado.

## Tiempo y plazos

Se estima un período inicial de **16 semanas (4 meses)** para desarrollar un prototipo interactivo de la solución, estructurado en las siguientes fases:

**Fase 1. Definición y estructuración de datos (Semanas 1–3)**  
Definición de requerimientos, identificación de variables, diseño de arquitectura, estructuración del conjunto de datos y construcción de una base histórica de entrenamiento.

**Fase 2. Desarrollo de modelos predictivos (Semanas 4–7)**  
Construcción y evaluación de modelos para predicción de estancia hospitalaria, probabilidad de egreso y estimación de tiempos operativos, estableciendo métricas de desempeño y análisis de incertidumbre.

**Fase 3. Optimización y simulación (Semanas 8–10)**  
Desarrollo del motor de asignación de camas, definición de restricciones y construcción del simulador de escenarios operativos.

**Fase 4. Desarrollo de plataforma (Semanas 11–13)**  
Construcción del dashboard, visualización de habitaciones, indicadores de ocupación, proyecciones de disponibilidad, alertas, reservas y herramientas de simulación.

**Fase 5. Integración y validación (Semanas 14–16)**  
Integración de módulos, pruebas funcionales, evaluación con datos históricos o sintéticos, validación de escenarios, ajustes técnicos y preparación de demostración.

El cronograma corresponde al desarrollo del prototipo. Una implementación piloto con datos reales, integración con sistemas institucionales, validación operativa y despliegue en ambiente hospitalario requeriría una fase posterior, cuyo alcance y duración dependerían de la disponibilidad de información, los requerimientos de seguridad y la infraestructura de la institución.

## Nivel del prototipo de la solución propuesta

El prototipo busca simular la experiencia de uso de la plataforma final mediante una interfaz interactiva que permita explorar los principales módulos de la solución, visualizar indicadores hospitalarios, consultar estados de habitaciones, revisar predicciones de egreso y disponibilidad, interactuar con alertas operativas y evaluar escenarios hipotéticos de gestión de capacidad.

Se contempla la integración progresiva de modelos predictivos y algoritmos de optimización utilizando datos de prueba, anonimizados o sintéticos, con el objetivo de demostrar la lógica tecnológica y el funcionamiento integral de la propuesta.

El prototipo permitirá demostrar la interacción entre la información hospitalaria, los modelos de Inteligencia Artificial, la optimización de asignación de camas y la toma de decisiones operativas.

## Experiencia del equipo solucionador

El equipo solucionador está conformado por estudiantes universitarios con formación e interés en áreas de Ingeniería, Ciencia de Datos, Inteligencia Artificial, desarrollo de software, análisis estadístico y resolución de problemas mediante tecnologías emergentes.

Los lideres de la propuesta cuentan con formación en Ingeniería Mecatrónica, Ingenieria en Sistemas y Ciencia de Datos. Esta formación interdisciplinaria permite abordar el reto desde una perspectiva integral, combinando el análisis de información, la modelación predictiva, la optimización matemática y el desarrollo de soluciones de software. El equipo tiene interés en desarrollar soluciones tecnológicas orientadas a problemas reales de la región y del sector salud, utilizando metodologías de desarrollo iterativo, experimentación, evaluación de modelos y validación de resultados. Lo que nos ha llevado a participar en la solucion de retos como el de Incapacidades.ai, teniendo siempre presente el bienestar y comodidad de las personas

La propuesta representa una oportunidad para aplicar y fortalecer las capacidades técnicas del equipo en un reto de alto impacto, integrando Ingeniería, Inteligencia Artificial y Ciencia de Datos para contribuir al mejoramiento de la eficiencia hospitalaria y la experiencia del paciente.