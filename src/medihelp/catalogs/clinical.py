"""Clinical catalogs: 12 clinical families, comorbidities, vital signs and laboratory definitions.

ICD-10 codes are standard public codes used as *labels*. Every effect size, probability and
distribution parameter below is a SIMULATION PARAMETER (soft probabilistic rule), not a clinical
guideline and not derived from real Bolívar data.

Effect conventions (applied by ``ClinicalStateEngine``):
  * ``vital_fx`` : additive shift at latent severity 1.0 (scaled by severity).
  * ``lab_fx``   : for lognormal labs, additive shift on the log scale (+0.69 ~ x2);
                   for normal labs, additive shift in native units.
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# Vital signs
# ---------------------------------------------------------------------------
VITALS = {
    "fc": {"name": "Frecuencia cardiaca", "unit": "lpm", "abs": (25, 230), "decimals": 0},
    "pas": {"name": "Presión arterial sistólica", "unit": "mmHg", "abs": (40, 260), "decimals": 0},
    "pad": {"name": "Presión arterial diastólica", "unit": "mmHg", "abs": (20, 160), "decimals": 0},
    "fr": {"name": "Frecuencia respiratoria", "unit": "rpm", "abs": (4, 80), "decimals": 0},
    "temp": {"name": "Temperatura", "unit": "°C", "abs": (32.0, 42.5), "decimals": 1},
    "spo2": {"name": "Saturación de oxígeno", "unit": "%", "abs": (55, 100), "decimals": 0},
    "glasgow": {"name": "Escala de Glasgow", "unit": "puntos", "abs": (3, 15), "decimals": 0},
    "dolor": {"name": "Dolor (EVA)", "unit": "0-10", "abs": (0, 10), "decimals": 0},
}
VITAL_KEYS = list(VITALS)

# Age-specific reference centres (pediatric references differ from adults).
# (max_age_exclusive, fc, fr, pas)
VITAL_AGE_REFERENCE = [
    (1, 135, 38, 78),
    (5, 115, 28, 92),
    (12, 95, 22, 102),
    (18, 82, 17, 112),
    (200, 78, 16, 120),
]

# ---------------------------------------------------------------------------
# Laboratory tests
# ---------------------------------------------------------------------------
LABS = {
    "hemoglobina": {"name": "Hemoglobina", "unit": "g/dL", "dist": "normal", "center": 13.8, "spread": 1.3,
                    "female": 12.9, "ped": 12.0, "abs": (3.0, 22.0), "decimals": 1},
    "leucocitos": {"name": "Leucocitos", "unit": "x10^3/uL", "dist": "lognormal", "center": 7.5, "spread": 0.25,
                   "ped": 10.0, "abs": (0.1, 150.0), "decimals": 2},
    "plaquetas": {"name": "Plaquetas", "unit": "x10^3/uL", "dist": "lognormal", "center": 260, "spread": 0.25,
                  "abs": (2, 1500), "decimals": 0},
    "creatinina": {"name": "Creatinina", "unit": "mg/dL", "dist": "lognormal", "center": 0.9, "spread": 0.2,
                   "female": 0.72, "ped": 0.45, "abs": (0.1, 20.0), "decimals": 2},
    "bun": {"name": "Nitrógeno ureico (BUN)", "unit": "mg/dL", "dist": "lognormal", "center": 14, "spread": 0.3,
            "abs": (1, 250), "decimals": 1},
    "sodio": {"name": "Sodio", "unit": "mEq/L", "dist": "normal", "center": 139, "spread": 2.3,
              "abs": (100, 180), "decimals": 0},
    "potasio": {"name": "Potasio", "unit": "mEq/L", "dist": "normal", "center": 4.1, "spread": 0.35,
                "abs": (1.5, 9.5), "decimals": 1},
    "glucosa": {"name": "Glucosa", "unit": "mg/dL", "dist": "lognormal", "center": 95, "spread": 0.13,
                "abs": (15, 1500), "decimals": 0},
    "lactato": {"name": "Lactato", "unit": "mmol/L", "dist": "lognormal", "center": 1.1, "spread": 0.3,
                "abs": (0.2, 25.0), "decimals": 1},
    "pcr": {"name": "Proteína C reactiva", "unit": "mg/L", "dist": "lognormal", "center": 3.0, "spread": 0.9,
            "abs": (0.1, 500), "decimals": 1},
    "troponina": {"name": "Troponina I alta sensibilidad", "unit": "ng/L", "dist": "lognormal", "center": 6.0,
                  "spread": 0.6, "abs": (0.5, 50000), "decimals": 1},
    "procalcitonina": {"name": "Procalcitonina", "unit": "ng/mL", "dist": "lognormal", "center": 0.05,
                       "spread": 0.6, "abs": (0.01, 200), "decimals": 2},
    "bilirrubina": {"name": "Bilirrubina total", "unit": "mg/dL", "dist": "lognormal", "center": 0.7, "spread": 0.3,
                    "abs": (0.1, 40), "decimals": 2},
    "alt": {"name": "ALT (TGP)", "unit": "U/L", "dist": "lognormal", "center": 24, "spread": 0.35,
            "abs": (3, 8000), "decimals": 0},
    "inr": {"name": "INR", "unit": "", "dist": "lognormal", "center": 1.0, "spread": 0.07,
            "abs": (0.7, 12), "decimals": 2},
    "hba1c": {"name": "Hemoglobina glicosilada", "unit": "%", "dist": "normal", "center": 5.5, "spread": 0.45,
              "abs": (3.5, 18), "decimals": 1},
}
LAB_KEYS = list(LABS)
BASE_LAB_PANEL = ["hemoglobina", "leucocitos", "plaquetas", "creatinina", "bun", "sodio", "potasio", "glucosa"]

# ---------------------------------------------------------------------------
# Comorbidities (age-dependent logistic prevalence; simulated)
# ---------------------------------------------------------------------------
COMORBIDITIES = [
    {"code": "hta", "name": "Hipertensión arterial", "icd10": "I10", "base_logit": -1.0, "age_slope": 0.55,
     "min_age": 18, "los_mult": 1.03, "mort": 0.10, "readmit": 0.10, "vital_fx": {"pas": 14, "pad": 7}, "lab_fx": {}},
    {"code": "dm2", "name": "Diabetes mellitus tipo 2", "icd10": "E11.9", "base_logit": -2.0, "age_slope": 0.45,
     "min_age": 18, "los_mult": 1.08, "mort": 0.15, "readmit": 0.25, "vital_fx": {},
     "lab_fx": {"glucosa": 0.45, "hba1c": 2.4}},
    {"code": "epoc", "name": "EPOC", "icd10": "J44.9", "base_logit": -3.6, "age_slope": 0.55, "min_age": 40,
     "los_mult": 1.10, "mort": 0.30, "readmit": 0.40, "vital_fx": {"spo2": -3, "fr": 2}, "lab_fx": {}},
    {"code": "erc", "name": "Enfermedad renal crónica", "icd10": "N18.9", "base_logit": -3.4, "age_slope": 0.45,
     "min_age": 18, "los_mult": 1.12, "mort": 0.35, "readmit": 0.45, "vital_fx": {"pas": 6},
     "lab_fx": {"creatinina": 0.9, "bun": 0.6, "hemoglobina": -1.6, "potasio": 0.4}},
    {"code": "icc", "name": "Insuficiencia cardiaca", "icd10": "I50.0", "base_logit": -4.0, "age_slope": 0.6,
     "min_age": 30, "los_mult": 1.12, "mort": 0.40, "readmit": 0.50, "vital_fx": {"spo2": -1.5, "fc": 4}, "lab_fx": {}},
    {"code": "cancer", "name": "Cáncer activo", "icd10": "C80.9", "base_logit": -3.8, "age_slope": 0.40, "min_age": 0,
     "los_mult": 1.15, "mort": 0.60, "readmit": 0.55, "vital_fx": {}, "lab_fx": {"hemoglobina": -1.2}},
    {"code": "vih", "name": "Infección por VIH", "icd10": "B24", "base_logit": -4.6, "age_slope": -0.05, "min_age": 15,
     "los_mult": 1.12, "mort": 0.35, "readmit": 0.35, "vital_fx": {}, "lab_fx": {"leucocitos": -0.3}},
    {"code": "cirrosis", "name": "Cirrosis hepática", "icd10": "K74.6", "base_logit": -4.8, "age_slope": 0.35,
     "min_age": 25, "los_mult": 1.12, "mort": 0.50, "readmit": 0.45, "vital_fx": {},
     "lab_fx": {"bilirrubina": 0.8, "inr": 0.2, "plaquetas": -0.5}},
    {"code": "asma", "name": "Asma", "icd10": "J45.9", "base_logit": -2.8, "age_slope": -0.05, "min_age": 2,
     "los_mult": 1.02, "mort": 0.05, "readmit": 0.15, "vital_fx": {}, "lab_fx": {}},
    {"code": "acv_previo", "name": "Secuela de enfermedad cerebrovascular", "icd10": "I69.4", "base_logit": -4.4,
     "age_slope": 0.6, "min_age": 30, "los_mult": 1.10, "mort": 0.25, "readmit": 0.30, "vital_fx": {"glasgow": -0.5},
     "lab_fx": {}},
    {"code": "fa", "name": "Fibrilación auricular", "icd10": "I48", "base_logit": -4.5, "age_slope": 0.7, "min_age": 30,
     "los_mult": 1.05, "mort": 0.20, "readmit": 0.20, "vital_fx": {"fc": 10}, "lab_fx": {"inr": 0.15}},
]
COMORBIDITY_CODES = [c["code"] for c in COMORBIDITIES]
OBESITY = {"code": "obesidad", "name": "Obesidad", "icd10": "E66.9"}

# ---------------------------------------------------------------------------
# Clinical families
# ---------------------------------------------------------------------------
def _dx(icd, name, w=1.0, sev=0.0, vital_fx=None, lab_fx=None, isolation=False, programmed=False, los=1.0,
        icu=0.0, ped_only=False, adult_only=False):
    return {"icd10": icd, "name": name, "weight": w, "sev_shift": sev, "vital_fx": vital_fx or {},
            "lab_fx": lab_fx or {}, "isolation": isolation, "programmed": programmed, "los_mult": los,
            "icu_shift": icu, "ped_only": ped_only, "adult_only": adult_only}


FAMILIES = [
    {
        "key": "trauma", "name": "Accidentes y trauma",
        "age_profile": [0.2, 0.5, 0.6, 0.9, 1.6, 1.3, 1.0, 0.8, 0.8, 0.5], "male_logodds": 0.7,
        "severity_beta": (2.0, 4.2), "hosp_logit": 0.3, "los_median_h": 110, "los_sigma": 0.65,
        "icu_bias": 0.3, "imc_bias": 0.2, "mort_logit": -0.3, "det_logit": 0.0, "readmit_logit": -0.2,
        "programmed_weight": 0.8,
        "vital_fx": {"fc": 22, "pas": -18, "fr": 5, "dolor": 6, "glasgow": -2.5, "spo2": -2},
        "lab_fx": {"hemoglobina": -2.5, "lactato": 0.7, "leucocitos": 0.35},
        "lab_panel": ["lactato", "inr"],
        "symptoms": ["Dolor en extremidad", "Herida abierta", "Trauma craneoencefálico", "Caída de altura",
                     "Accidente de tránsito en motocicleta", "Dolor torácico postraumático", "Quemadura"],
        "diagnoses": [
            _dx("S06.0", "Concusión", 1.2, -0.05, {"glasgow": -2}),
            _dx("S06.5", "Hemorragia subdural traumática", 0.4, 0.30, {"glasgow": -6}, icu=0.8),
            _dx("S72.0", "Fractura del cuello del fémur", 1.3, 0.05, {"dolor": 2}, los=1.3, programmed=True),
            _dx("S82.2", "Fractura de la diáfisis de la tibia", 1.0, 0.0, {"dolor": 2}, programmed=True),
            _dx("S52.5", "Fractura de la epífisis inferior del radio", 1.0, -0.12, {"dolor": 1}, los=0.6),
            _dx("S22.4", "Fracturas múltiples de costillas", 0.6, 0.15, {"spo2": -3, "fr": 4}),
            _dx("S36.1", "Traumatismo del hígado", 0.35, 0.30, {"pas": -15}, {"hemoglobina": -2, "alt": 1.2}, icu=0.5),
            _dx("T07", "Traumatismos múltiples no especificados", 0.6, 0.30, {"pas": -12}, icu=0.6, los=1.3),
            _dx("T31.2", "Quemaduras que afectan 20-29% de la superficie corporal", 0.25, 0.30, {"dolor": 3},
                isolation=True, los=1.6),
        ],
        "complications": [("Infección del sitio operatorio", "T81.4", 0.06, 1.35), ("Tromboembolismo pulmonar", "I26.9", 0.02, 1.4),
                          ("Choque hipovolémico", "R57.1", 0.03, 1.3), ("Neumonía intrahospitalaria", "J18.9", 0.04, 1.35)],
        "procedures": [("PRC-TRA-01", "Osteosíntesis", 0.35, 0.2), ("PRC-TRA-02", "Tomografía de cráneo", 0.45, 0.3),
                       ("PRC-TRA-03", "Laparotomía exploratoria", 0.06, 0.4), ("PRC-GEN-01", "Transfusión de glóbulos rojos", 0.10, 0.5),
                       ("PRC-TRA-04", "Sutura y lavado quirúrgico", 0.30, 0.0)],
        "treatments": ["Analgesia multimodal", "Inmovilización", "Profilaxis antitrombótica", "Antibioticoterapia profiláctica",
                       "Reanimación con cristaloides"],
        "care_needs": ["Manejo del dolor", "Movilización asistida", "Curaciones", "Vigilancia neurológica"],
    },
    {
        "key": "infeccioso", "name": "Enfermedades infecciosas",
        "age_profile": [0.6, 0.8, 0.6, 0.5, 0.9, 0.9, 1.0, 1.2, 1.3, 0.8], "male_logodds": 0.0,
        "severity_beta": (2.2, 3.8), "hosp_logit": 0.4, "los_median_h": 120, "los_sigma": 0.6,
        "icu_bias": 0.2, "imc_bias": 0.3, "mort_logit": 0.2, "det_logit": 0.3, "readmit_logit": 0.0,
        "programmed_weight": 0.05,
        "vital_fx": {"fc": 26, "pas": -16, "fr": 6, "temp": 1.9, "spo2": -3, "glasgow": -1},
        "lab_fx": {"leucocitos": 0.6, "pcr": 2.6, "procalcitonina": 2.4, "lactato": 0.6},
        "lab_panel": ["pcr", "procalcitonina", "lactato"],
        "symptoms": ["Fiebre", "Escalofríos", "Diarrea", "Disuria", "Malestar general", "Dolor retroocular", "Lesión cutánea eritematosa"],
        "diagnoses": [
            _dx("A90", "Fiebre del dengue", 1.4, -0.05, {"temp": 0.4}, {"plaquetas": -1.3, "leucocitos": -0.8, "alt": 0.8, "pcr": -1.5,
                                                              "procalcitonina": -1.5}),
            _dx("A91", "Fiebre del dengue hemorrágico", 0.35, 0.30, {"pas": -15}, {"plaquetas": -2.2, "leucocitos": -0.7, "alt": 1.2,
                                                                       "hemoglobina": 1.5}, icu=0.5),
            _dx("A41.9", "Sepsis no especificada", 1.0, 0.33, {"pas": -22, "fc": 12}, {"lactato": 0.9, "procalcitonina": 1.0,
                                                                  "creatinina": 0.4}, icu=0.9),
            _dx("A09", "Diarrea y gastroenteritis de presunto origen infeccioso", 1.2, -0.12, {}, {"sodio": -3, "potasio": -0.6,
                                                                                         "bun": 0.4}, los=0.6),
            _dx("N39.0", "Infección de vías urinarias", 1.2, -0.05, {}, {}, los=0.8),
            _dx("L03.1", "Celulitis de otras partes de los miembros", 0.9, -0.05, {"dolor": 2}),
            _dx("A15.0", "Tuberculosis pulmonar", 0.3, 0.10, {"spo2": -3}, {}, isolation=True, los=1.6, adult_only=True),
            _dx("A27.9", "Leptospirosis", 0.25, 0.18, {}, {"bilirrubina": 1.2, "creatinina": 0.8, "plaquetas": -0.7}),
            _dx("B54", "Paludismo (malaria) no especificado", 0.2, 0.10, {"temp": 0.6}, {"plaquetas": -0.8, "hemoglobina": -1.5}),
        ],
        "complications": [("Choque séptico", "R57.2", 0.07, 1.5), ("Lesión renal aguda", "N17.9", 0.06, 1.3),
                          ("Infección asociada a catéter", "T80.2", 0.03, 1.3)],
        "procedures": [("PRC-INF-01", "Hemocultivos", 0.65, 0.3), ("PRC-INF-02", "Urocultivo", 0.40, 0.0),
                       ("PRC-GEN-02", "Acceso venoso central", 0.10, 0.6), ("PRC-GEN-03", "Ecografía abdominal", 0.25, 0.1)],
        "treatments": ["Antibioticoterapia empírica", "Hidratación intravenosa", "Antipiréticos", "Soporte vasopresor", "Antipalúdicos"],
        "care_needs": ["Control de temperatura", "Balance de líquidos", "Precauciones estándar", "Monitoreo hemodinámico"],
    },
    {
        "key": "respiratorio", "name": "Enfermedades respiratorias",
        "age_profile": [0.6, 0.8, 0.5, 0.3, 0.4, 0.5, 0.8, 1.4, 1.7, 1.0], "male_logodds": 0.1,
        "severity_beta": (2.3, 3.6), "hosp_logit": 0.5, "los_median_h": 115, "los_sigma": 0.6,
        "icu_bias": 0.4, "imc_bias": 0.4, "mort_logit": 0.2, "det_logit": 0.35, "readmit_logit": 0.25,
        "programmed_weight": 0.02,
        "vital_fx": {"fr": 11, "spo2": -10, "fc": 18, "temp": 0.8},
        "lab_fx": {"leucocitos": 0.35, "pcr": 1.8, "lactato": 0.4},
        "lab_panel": ["pcr", "lactato", "procalcitonina"],
        "symptoms": ["Disnea", "Tos productiva", "Dolor pleurítico", "Sibilancias", "Fiebre y tos"],
        "diagnoses": [
            _dx("J18.9", "Neumonía no especificada", 1.6, 0.05, {}, {"procalcitonina": 0.8}),
            _dx("J44.1", "EPOC con exacerbación aguda", 1.1, 0.08, {"spo2": -3}, {}, adult_only=True),
            _dx("J45.9", "Asma (crisis)", 0.7, -0.12, {"fr": 3}, {}, los=0.6),
            _dx("J96.0", "Insuficiencia respiratoria aguda", 0.6, 0.35, {"spo2": -8, "fr": 6}, {"lactato": 0.4}, icu=1.0),
            _dx("J10.1", "Influenza con otras manifestaciones respiratorias", 0.6, -0.05, {"temp": 0.6}, {}, isolation=True),
            _dx("U07.1", "COVID-19, virus identificado", 0.5, 0.05, {}, {}, isolation=True, los=1.2),
            _dx("J90", "Derrame pleural", 0.35, 0.05, {"spo2": -2}, {}, los=1.2),
            _dx("J81", "Edema pulmonar", 0.3, 0.25, {"spo2": -6}, {}, icu=0.4),
        ],
        "complications": [("Falla ventilatoria", "J96.0", 0.07, 1.6), ("Empiema", "J86.9", 0.02, 1.5),
                          ("Neumotórax", "J93.9", 0.01, 1.3)],
        "procedures": [("PRC-RES-01", "Radiografía de tórax", 0.85, 0.0), ("PRC-RES-02", "Ventilación mecánica invasiva", 0.06, 1.0),
                       ("PRC-RES-03", "Ventilación no invasiva", 0.10, 0.6), ("PRC-RES-04", "Toracentesis", 0.05, 0.2),
                       ("PRC-RES-05", "Gases arteriales", 0.55, 0.4)],
        "treatments": ["Oxigenoterapia", "Broncodilatadores", "Corticoides sistémicos", "Antibioticoterapia", "Terapia respiratoria"],
        "care_needs": ["Oxigenoterapia", "Fisioterapia respiratoria", "Posición prono vigil", "Monitoreo de saturación"],
    },
    {
        "key": "cardiovascular", "name": "Enfermedades cardiovasculares",
        "age_profile": [0.0, 0.0, 0.02, 0.05, 0.15, 0.4, 1.0, 1.8, 2.0, 1.0], "male_logodds": 0.35,
        "severity_beta": (2.3, 3.8), "hosp_logit": 0.6, "los_median_h": 100, "los_sigma": 0.6,
        "icu_bias": 0.6, "imc_bias": 0.8, "mort_logit": 0.2, "det_logit": 0.3, "readmit_logit": 0.35,
        "programmed_weight": 0.5,
        "vital_fx": {"fc": 18, "pas": 10, "fr": 4, "spo2": -3, "dolor": 4},
        "lab_fx": {"troponina": 1.5, "bun": 0.2},
        "lab_panel": ["troponina", "inr"],
        "symptoms": ["Dolor torácico opresivo", "Palpitaciones", "Disnea de esfuerzo", "Edema de miembros inferiores", "Síncope"],
        "diagnoses": [
            _dx("I21.9", "Infarto agudo de miocardio", 1.0, 0.25, {"dolor": 3}, {"troponina": 4.5}, icu=0.9, programmed=True),
            _dx("I20.0", "Angina inestable", 0.9, 0.05, {"dolor": 2}, {"troponina": 0.8}, programmed=True),
            _dx("I50.9", "Insuficiencia cardiaca", 1.4, 0.12, {"spo2": -4, "fr": 4}, {"bun": 0.3, "sodio": -2}, los=1.2),
            _dx("I48", "Fibrilación y aleteo auricular", 0.8, -0.05, {"fc": 35}, {}),
            _dx("I67.4", "Encefalopatía hipertensiva", 0.4, 0.15, {"pas": 55, "pad": 28, "glasgow": -2}, {}),
            _dx("I26.9", "Embolia pulmonar", 0.4, 0.30, {"spo2": -8, "fc": 20}, {"troponina": 1.5}, icu=0.6),
            _dx("I80.2", "Trombosis venosa profunda", 0.5, -0.12, {"dolor": 2}, {}),
            _dx("I47.1", "Taquicardia supraventricular", 0.35, -0.15, {"fc": 60}, {}, los=0.5),
        ],
        "complications": [("Choque cardiogénico", "R57.0", 0.04, 1.6), ("Arritmia ventricular", "I47.2", 0.03, 1.3),
                          ("Edema pulmonar agudo", "J81", 0.03, 1.3)],
        "procedures": [("PRC-CAR-01", "Electrocardiograma", 0.95, 0.0), ("PRC-CAR-02", "Ecocardiograma transtorácico", 0.55, 0.2),
                       ("PRC-CAR-03", "Cateterismo cardiaco", 0.18, 0.6), ("PRC-CAR-04", "Angioplastia coronaria", 0.08, 0.8),
                       ("PRC-CAR-05", "Cardioversión eléctrica", 0.04, 0.4)],
        "treatments": ["Antiagregación dual", "Anticoagulación", "Diuréticos de asa", "Betabloqueadores", "Nitratos", "Vasopresores"],
        "care_needs": ["Monitoreo cardiaco continuo", "Control de balance hídrico", "Restricción de sodio", "Reposo relativo"],
    },
    {
        "key": "digestivo", "name": "Enfermedades digestivas",
        "age_profile": [0.1, 0.3, 0.4, 0.5, 0.9, 1.1, 1.2, 1.2, 1.0, 0.5], "male_logodds": 0.0,
        "severity_beta": (2.0, 4.3), "hosp_logit": 0.4, "los_median_h": 95, "los_sigma": 0.6,
        "icu_bias": 0.0, "imc_bias": 0.2, "mort_logit": -0.2, "det_logit": 0.0, "readmit_logit": 0.05,
        "programmed_weight": 0.9,
        "vital_fx": {"fc": 18, "pas": -10, "dolor": 6, "temp": 0.6},
        "lab_fx": {"leucocitos": 0.4, "pcr": 1.6, "bilirrubina": 0.3},
        "lab_panel": ["bilirrubina", "alt", "pcr"],
        "symptoms": ["Dolor abdominal", "Vómito", "Hematemesis", "Melenas", "Ictericia", "Distensión abdominal"],
        "diagnoses": [
            _dx("K35.8", "Apendicitis aguda", 1.3, -0.05, {"dolor": 2}, {"leucocitos": 0.3}, los=0.7),
            _dx("K80.0", "Colelitiasis con colecistitis aguda", 1.2, -0.05, {}, {"bilirrubina": 0.6, "alt": 0.6}, programmed=True, los=0.8),
            _dx("K85.9", "Pancreatitis aguda", 0.7, 0.18, {}, {"leucocitos": 0.3, "glucosa": 0.3}, los=1.3),
            _dx("K92.2", "Hemorragia gastrointestinal", 0.8, 0.20, {"pas": -18, "fc": 15}, {"hemoglobina": -4.0, "bun": 0.7}, icu=0.4),
            _dx("K56.6", "Obstrucción intestinal", 0.6, 0.12, {}, {"potasio": -0.5}, los=1.2),
            _dx("K74.6", "Cirrosis hepática descompensada", 0.5, 0.20, {"glasgow": -1}, {"bilirrubina": 1.4, "inr": 0.35,
                                                                    "plaquetas": -0.7, "sodio": -4}, los=1.3, adult_only=True),
            _dx("K65.0", "Peritonitis aguda", 0.35, 0.30, {}, {"lactato": 0.5}, icu=0.5, los=1.4),
            _dx("K25.9", "Úlcera gástrica", 0.4, -0.10, {}, {"hemoglobina": -1.0}),
        ],
        "complications": [("Íleo postoperatorio", "K91.8", 0.05, 1.3), ("Absceso intraabdominal", "K65.1", 0.03, 1.5),
                          ("Resangrado digestivo", "K92.2", 0.03, 1.4)],
        "procedures": [("PRC-DIG-01", "Colecistectomía laparoscópica", 0.22, 0.0), ("PRC-DIG-02", "Apendicectomía", 0.22, 0.0),
                       ("PRC-DIG-03", "Endoscopia digestiva alta", 0.25, 0.3), ("PRC-GEN-03", "Ecografía abdominal", 0.55, 0.0),
                       ("PRC-GEN-01", "Transfusión de glóbulos rojos", 0.08, 0.6)],
        "treatments": ["Nada vía oral", "Inhibidor de bomba de protones", "Analgesia", "Antibioticoterapia", "Hidratación intravenosa"],
        "care_needs": ["Ayuno y reinicio progresivo de dieta", "Control de drenes", "Manejo del dolor", "Soporte nutricional"],
    },
    {
        "key": "metabolico", "name": "Enfermedades metabólicas y endocrinas",
        "age_profile": [0.05, 0.2, 0.3, 0.4, 0.6, 0.8, 1.2, 1.5, 1.3, 0.7], "male_logodds": -0.05,
        "severity_beta": (2.0, 4.2), "hosp_logit": 0.2, "los_median_h": 80, "los_sigma": 0.55,
        "icu_bias": 0.2, "imc_bias": 0.6, "mort_logit": -0.4, "det_logit": -0.1, "readmit_logit": 0.3,
        "programmed_weight": 0.05,
        "vital_fx": {"fc": 18, "fr": 5, "glasgow": -2, "pas": -8},
        "lab_fx": {"glucosa": 0.4, "bun": 0.3},
        "lab_panel": ["hba1c", "lactato"],
        "symptoms": ["Poliuria y polidipsia", "Alteración del estado de conciencia", "Debilidad generalizada", "Deshidratación", "Temblor y sudoración"],
        "diagnoses": [
            _dx("E10.1", "Diabetes con cetoacidosis", 0.9, 0.20, {"fr": 8}, {"glucosa": 1.4, "potasio": 0.8, "lactato": 0.4, "hba1c": 4}, icu=0.5),
            _dx("E11.0", "Diabetes tipo 2 con estado hiperosmolar", 0.6, 0.25, {"glasgow": -2}, {"glucosa": 1.9, "sodio": 6, "hba1c": 4,
                                                                         "creatinina": 0.4}, adult_only=True, icu=0.4),
            _dx("E16.2", "Hipoglucemia no especificada", 0.7, -0.08, {"glasgow": -2}, {"glucosa": -1.0}, los=0.5),
            _dx("E87.1", "Hiposmolaridad e hiponatremia", 0.8, 0.05, {"glasgow": -1}, {"sodio": -15}),
            _dx("E86", "Depleción del volumen (deshidratación)", 1.0, -0.10, {"pas": -8}, {"bun": 0.5, "sodio": 3}, los=0.6),
            _dx("E87.6", "Hipopotasemia", 0.6, -0.08, {}, {"potasio": -1.4}),
            _dx("E05.5", "Crisis tirotóxica", 0.2, 0.25, {"fc": 35, "temp": 1.2}, {}, icu=0.4),
        ],
        "complications": [("Edema cerebral", "G93.6", 0.01, 1.6), ("Hipoglucemia iatrogénica", "E16.0", 0.05, 1.15),
                          ("Lesión renal aguda", "N17.9", 0.04, 1.3)],
        "procedures": [("PRC-MET-01", "Infusión continua de insulina", 0.30, 0.7), ("PRC-RES-05", "Gases arteriales", 0.45, 0.5),
                       ("PRC-CAR-01", "Electrocardiograma", 0.60, 0.0)],
        "treatments": ["Insulinoterapia", "Reposición hidroelectrolítica", "Dextrosa intravenosa", "Corrección de sodio", "Educación en diabetes"],
        "care_needs": ["Glucometrías seriadas", "Control de electrolitos", "Educación al paciente", "Balance hídrico"],
    },
    {
        "key": "renal", "name": "Enfermedades renales y urológicas",
        "age_profile": [0.05, 0.1, 0.15, 0.2, 0.5, 0.8, 1.2, 1.6, 1.4, 0.7], "male_logodds": 0.2,
        "severity_beta": (2.1, 4.0), "hosp_logit": 0.4, "los_median_h": 120, "los_sigma": 0.6,
        "icu_bias": 0.1, "imc_bias": 0.4, "mort_logit": 0.0, "det_logit": 0.1, "readmit_logit": 0.5,
        "programmed_weight": 0.3,
        "vital_fx": {"pas": 10, "fr": 4, "dolor": 3},
        "lab_fx": {"creatinina": 1.0, "bun": 0.8, "potasio": 0.8, "hemoglobina": -1.0},
        "lab_panel": ["pcr"],
        "symptoms": ["Oliguria", "Dolor lumbar", "Hematuria", "Edema generalizado", "Náuseas y astenia"],
        "diagnoses": [
            _dx("N17.9", "Insuficiencia renal aguda", 1.3, 0.18, {}, {"creatinina": 1.2, "potasio": 0.5}),
            _dx("N18.5", "Enfermedad renal crónica estadio 5", 1.0, 0.15, {"pas": 15}, {"creatinina": 1.9, "bun": 0.8,
                                                                     "hemoglobina": -2.0, "potasio": 0.6}, los=1.2, adult_only=True),
            _dx("N20.0", "Cálculo del riñón", 1.0, -0.20, {"dolor": 4}, {"creatinina": -0.4, "potasio": -0.6}, los=0.5, programmed=True),
            _dx("N10", "Pielonefritis aguda", 1.0, 0.0, {"temp": 1.5, "fc": 10}, {"leucocitos": 0.5, "pcr": 2.0, "creatinina": -0.5}),
            _dx("E87.5", "Hiperpotasemia", 0.5, 0.15, {"fc": -15}, {"potasio": 2.0}),
            _dx("N04.9", "Síndrome nefrótico", 0.3, 0.0, {}, {"creatinina": -0.3}),
        ],
        "complications": [("Edema pulmonar por sobrecarga", "J81", 0.03, 1.4), ("Infección de catéter de diálisis", "T82.7", 0.03, 1.4),
                          ("Acidosis metabólica", "E87.2", 0.04, 1.2)],
        "procedures": [("PRC-REN-01", "Hemodiálisis", 0.22, 0.6), ("PRC-REN-02", "Inserción de catéter de diálisis", 0.10, 0.4),
                       ("PRC-GEN-03", "Ecografía renal", 0.60, 0.0), ("PRC-REN-03", "Ureteroscopia", 0.08, 0.0)],
        "treatments": ["Terapia de reemplazo renal", "Diuréticos", "Quelantes de potasio", "Antibioticoterapia", "Ajuste de dosis renal"],
        "care_needs": ["Control estricto de diuresis", "Restricción hídrica", "Cuidado de acceso vascular", "Dieta renal"],
    },
    {
        "key": "neurologico", "name": "Enfermedades neurológicas",
        "age_profile": [0.1, 0.4, 0.3, 0.3, 0.5, 0.6, 1.0, 1.6, 1.8, 0.9], "male_logodds": 0.1,
        "severity_beta": (2.3, 3.6), "hosp_logit": 0.6, "los_median_h": 140, "los_sigma": 0.65,
        "icu_bias": 0.5, "imc_bias": 0.6, "mort_logit": 0.3, "det_logit": 0.3, "readmit_logit": 0.1,
        "programmed_weight": 0.1,
        "vital_fx": {"glasgow": -5, "pas": 22, "fc": 6},
        "lab_fx": {"glucosa": 0.15},
        "lab_panel": ["inr"],
        "symptoms": ["Déficit motor súbito", "Convulsión", "Cefalea intensa", "Alteración del lenguaje", "Confusión aguda", "Pérdida de conciencia"],
        "diagnoses": [
            _dx("I63.9", "Infarto cerebral (ACV isquémico)", 1.5, 0.18, {"pas": 15}, {}, los=1.3, adult_only=True),
            _dx("I61.9", "Hemorragia intraencefálica", 0.5, 0.38, {"pas": 30, "glasgow": -3}, {}, icu=0.9, los=1.5, adult_only=True),
            _dx("G40.9", "Epilepsia (crisis convulsiva)", 1.0, -0.10, {"glasgow": -1}, {}, los=0.6),
            _dx("G41.9", "Estado de mal epiléptico", 0.3, 0.30, {"glasgow": -4}, {"lactato": 0.6}, icu=0.8),
            _dx("G03.9", "Meningitis no especificada", 0.25, 0.30, {"temp": 1.6, "glasgow": -2}, {"leucocitos": 0.5, "pcr": 2.2},
                isolation=True, icu=0.4),
            _dx("G61.0", "Síndrome de Guillain-Barré", 0.15, 0.25, {"fr": 4}, {}, icu=0.5, los=2.0),
            _dx("R55", "Síncope y colapso", 0.8, -0.25, {"pas": -15, "glasgow": 0}, {}, los=0.4),
            _dx("G93.4", "Encefalopatía no especificada", 0.4, 0.15, {"glasgow": -3}, {}),
        ],
        "complications": [("Neumonía aspirativa", "J69.0", 0.06, 1.4), ("Transformación hemorrágica", "I61.9", 0.02, 1.5),
                          ("Hipertensión endocraneana", "G93.2", 0.02, 1.5)],
        "procedures": [("PRC-TRA-02", "Tomografía de cráneo", 0.90, 0.0), ("PRC-NEU-01", "Resonancia magnética cerebral", 0.35, 0.2),
                       ("PRC-NEU-02", "Electroencefalograma", 0.25, 0.0), ("PRC-NEU-03", "Trombólisis intravenosa", 0.05, 0.5),
                       ("PRC-NEU-04", "Punción lumbar", 0.08, 0.2)],
        "treatments": ["Neuroprotección", "Anticonvulsivantes", "Control de presión arterial", "Rehabilitación temprana", "Antiagregación"],
        "care_needs": ["Vigilancia neurológica", "Prevención de broncoaspiración", "Cambios de posición", "Fisioterapia y fonoaudiología"],
    },
    {
        "key": "obstetrico", "name": "Condiciones obstétricas",
        "age_profile": [0.0, 0.0, 0.0, 0.15, 1.6, 1.0, 0.0, 0.0, 0.0, 0.0], "male_logodds": 0.0,
        "female_only": True, "age_min": 14, "age_max": 48,
        "severity_beta": (1.6, 5.0), "hosp_logit": 1.2, "los_median_h": 50, "los_sigma": 0.5,
        "icu_bias": -0.6, "imc_bias": 0.0, "mort_logit": -2.5, "det_logit": -0.5, "readmit_logit": -1.0,
        "programmed_weight": 1.5,
        "vital_fx": {"pas": 12, "fc": 12, "dolor": 5},
        "lab_fx": {"hemoglobina": -0.8, "leucocitos": 0.2},
        "lab_panel": ["alt"],
        "symptoms": ["Actividad uterina", "Sangrado vaginal", "Salida de líquido amniótico", "Cefalea y fosfenos", "Vómito persistente en gestación"],
        "diagnoses": [
            _dx("O80", "Parto único espontáneo", 2.2, -0.20, {}, {}, los=0.7, programmed=False),
            _dx("O82", "Parto único por cesárea", 1.4, -0.10, {}, {"hemoglobina": -0.6}, programmed=True, los=1.1),
            _dx("O14.1", "Preeclampsia severa", 0.5, 0.25, {"pas": 45, "pad": 25}, {"plaquetas": -0.6, "alt": 1.0, "creatinina": 0.3},
                icu=0.4, los=1.4),
            _dx("O15.0", "Eclampsia en el embarazo", 0.12, 0.45, {"pas": 55, "pad": 30, "glasgow": -4}, {"plaquetas": -0.8, "alt": 1.2},
                icu=0.9, los=1.6),
            _dx("O72.1", "Hemorragia postparto", 0.3, 0.30, {"pas": -25, "fc": 25}, {"hemoglobina": -3.5}, icu=0.6),
            _dx("O42.0", "Ruptura prematura de membranas", 0.6, -0.05, {}, {"leucocitos": 0.2}),
            _dx("O23.1", "Infección de vías urinarias en el embarazo", 0.6, -0.15, {"temp": 0.7}, {}, los=0.7),
            _dx("O21.1", "Hiperémesis gravídica con trastornos metabólicos", 0.5, -0.15, {}, {"potasio": -0.6, "sodio": -3}, los=0.7),
            _dx("O47.0", "Falso trabajo de parto", 0.6, -0.30, {"dolor": -2}, {}, los=0.25),
        ],
        "complications": [("Endometritis puerperal", "O86.1", 0.03, 1.4), ("Síndrome HELLP", "O14.2", 0.015, 1.6),
                          ("Hemorragia postparto secundaria", "O72.2", 0.02, 1.3)],
        "procedures": [("PRC-OBS-01", "Atención de parto vaginal", 0.45, -0.3), ("PRC-OBS-02", "Cesárea segmentaria", 0.30, 0.3),
                       ("PRC-OBS-03", "Monitoreo fetal", 0.80, 0.0), ("PRC-GEN-03", "Ecografía obstétrica", 0.70, 0.0),
                       ("PRC-GEN-01", "Transfusión de glóbulos rojos", 0.04, 0.8)],
        "treatments": ["Sulfato de magnesio", "Oxitocina", "Antihipertensivos", "Maduración pulmonar fetal", "Analgesia obstétrica"],
        "care_needs": ["Cuidado obstétrico", "Monitoreo fetal", "Lactancia materna", "Control de sangrado"],
    },
    {
        "key": "oncologico", "name": "Enfermedades oncológicas",
        "age_profile": [0.05, 0.15, 0.15, 0.15, 0.3, 0.6, 1.2, 1.7, 1.2, 0.4], "male_logodds": 0.0,
        "severity_beta": (2.4, 3.6), "hosp_logit": 0.7, "los_median_h": 150, "los_sigma": 0.65,
        "icu_bias": 0.0, "imc_bias": 0.3, "mort_logit": 0.9, "det_logit": 0.35, "readmit_logit": 0.8,
        "programmed_weight": 1.6,
        "vital_fx": {"fc": 12, "temp": 0.6, "dolor": 4, "pas": -6},
        "lab_fx": {"hemoglobina": -2.0, "plaquetas": -0.4, "pcr": 1.2},
        "lab_panel": ["pcr", "bilirrubina", "alt"],
        "symptoms": ["Pérdida de peso", "Dolor oncológico", "Fiebre en paciente con quimioterapia", "Masa palpable", "Astenia marcada"],
        "diagnoses": [
            _dx("C34.9", "Tumor maligno de bronquio o pulmón", 0.9, 0.15, {"spo2": -4}, {}, adult_only=True),
            _dx("C50.9", "Tumor maligno de mama", 0.9, -0.05, {}, {}, programmed=True, adult_only=True),
            _dx("C18.9", "Tumor maligno de colon", 0.8, 0.05, {}, {"hemoglobina": -1.0}, programmed=True, adult_only=True),
            _dx("C16.9", "Tumor maligno de estómago", 0.6, 0.10, {}, {"hemoglobina": -1.2}, adult_only=True),
            _dx("C61", "Tumor maligno de próstata", 0.6, -0.05, {}, {}, programmed=True, adult_only=True),
            _dx("C53.9", "Tumor maligno de cuello uterino", 0.6, 0.05, {}, {"hemoglobina": -1.2}, adult_only=True),
            _dx("C91.0", "Leucemia linfoblástica aguda", 0.4, 0.20, {}, {"leucocitos": 1.0, "plaquetas": -1.6, "hemoglobina": -2.5}),
            _dx("C92.0", "Leucemia mieloide aguda", 0.35, 0.25, {}, {"leucocitos": 1.1, "plaquetas": -1.6, "hemoglobina": -2.5}),
            _dx("D70", "Neutropenia febril (agranulocitosis)", 0.8, 0.25, {"temp": 1.6, "fc": 15}, {"leucocitos": -2.6, "procalcitonina": 1.4},
                isolation=True, icu=0.3),
        ],
        "complications": [("Síndrome de lisis tumoral", "E88.3", 0.02, 1.4), ("Sepsis en paciente neutropénico", "A41.9", 0.06, 1.6),
                          ("Tromboembolismo venoso", "I82.9", 0.03, 1.3)],
        "procedures": [("PRC-ONC-01", "Quimioterapia intravenosa", 0.45, -0.1), ("PRC-GEN-01", "Transfusión de glóbulos rojos", 0.25, 0.4),
                       ("PRC-ONC-02", "Transfusión de plaquetas", 0.12, 0.5), ("PRC-ONC-03", "Biopsia guiada por imagen", 0.15, 0.0),
                       ("PRC-ONC-04", "Tomografía de estadificación", 0.35, 0.0)],
        "treatments": ["Quimioterapia", "Antibioticoterapia de amplio espectro", "Factores estimulantes de colonias", "Analgesia opioide",
                       "Cuidados paliativos"],
        "care_needs": ["Aislamiento protector", "Manejo del dolor", "Soporte nutricional", "Acompañamiento psicosocial"],
    },
    {
        "key": "pediatrico", "name": "Condiciones pediátricas",
        "age_profile": [4.0, 4.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "male_logodds": 0.1,
        "age_max": 17.99,
        "severity_beta": (1.9, 4.4), "hosp_logit": 0.3, "los_median_h": 72, "los_sigma": 0.55,
        "icu_bias": -0.4, "imc_bias": 0.0, "mort_logit": -1.8, "det_logit": 0.0, "readmit_logit": -0.2,
        "programmed_weight": 0.1,
        "vital_fx": {"fc": 25, "fr": 12, "spo2": -5, "temp": 1.2},
        "lab_fx": {"leucocitos": 0.4, "pcr": 1.4},
        "lab_panel": ["pcr", "bilirrubina"],
        "symptoms": ["Dificultad respiratoria", "Fiebre en el lactante", "Deposiciones líquidas", "Rechazo a la vía oral",
                     "Convulsión febril", "Ictericia neonatal"],
        "diagnoses": [
            _dx("J21.9", "Bronquiolitis aguda", 1.6, 0.0, {"fr": 8, "spo2": -3}, {}, ped_only=True),
            _dx("A09", "Enfermedad diarreica aguda (pediátrica)", 1.4, -0.10, {"fc": 10}, {"sodio": -3, "potasio": -0.6, "bun": 0.4},
                ped_only=True, los=0.7),
            _dx("J18.9", "Neumonía pediátrica", 1.2, 0.08, {"spo2": -3}, {"procalcitonina": 0.8}, ped_only=True),
            _dx("P59.9", "Ictericia neonatal", 0.6, -0.15, {}, {"bilirrubina": 2.6}, ped_only=True, los=0.6),
            _dx("P07.3", "Prematuridad", 0.4, 0.25, {"spo2": -4}, {"glucosa": -0.4}, ped_only=True, los=2.2),
            _dx("R56.0", "Convulsión febril", 0.6, -0.10, {"temp": 0.8}, {}, ped_only=True, los=0.5),
            _dx("J05.0", "Laringotraqueítis aguda (crup)", 0.6, -0.12, {"fr": 6}, {}, ped_only=True, los=0.5),
            _dx("E43", "Desnutrición proteicocalórica severa", 0.35, 0.20, {}, {"hemoglobina": -2.0, "glucosa": -0.3}, ped_only=True, los=2.0),
            _dx("D57.0", "Anemia falciforme con crisis", 0.25, 0.15, {"dolor": 5}, {"hemoglobina": -3.0}, ped_only=True),
        ],
        "complications": [("Deshidratación severa", "E86", 0.04, 1.3), ("Sobreinfección bacteriana", "J15.9", 0.04, 1.4),
                          ("Apnea", "P28.4", 0.02, 1.4)],
        "procedures": [("PRC-PED-01", "Nebulizaciones", 0.40, 0.2), ("PRC-RES-01", "Radiografía de tórax", 0.50, 0.0),
                       ("PRC-PED-02", "Fototerapia", 0.08, 0.0), ("PRC-PED-03", "Oxígeno por cánula de alto flujo", 0.12, 0.8),
                       ("PRC-PED-04", "Rehidratación intravenosa", 0.35, 0.2)],
        "treatments": ["Oxígeno suplementario", "Rehidratación oral/intravenosa", "Antipiréticos", "Antibioticoterapia pediátrica",
                       "Nutrición enteral"],
        "care_needs": ["Acompañante permanente", "Control de peso diario", "Lactancia materna", "Vigilancia de signos de alarma"],
    },
    {
        "key": "otro", "name": "Otras condiciones",
        "age_profile": [0.3, 0.5, 0.4, 0.6, 1.0, 1.0, 1.0, 1.0, 1.0, 0.6], "male_logodds": 0.1,
        "severity_beta": (1.7, 4.8), "hosp_logit": -0.4, "los_median_h": 60, "los_sigma": 0.6,
        "icu_bias": -0.2, "imc_bias": 0.0, "mort_logit": -0.5, "det_logit": -0.2, "readmit_logit": 0.0,
        "programmed_weight": 0.3,
        "vital_fx": {"fc": 12, "dolor": 3},
        "lab_fx": {},
        "lab_panel": [],
        "symptoms": ["Malestar general", "Reacción alérgica", "Intoxicación", "Debilidad", "Úlcera en piel"],
        "diagnoses": [
            _dx("R50.9", "Fiebre no especificada", 1.0, -0.10, {"temp": 1.4}, {}),
            _dx("R10.4", "Otros dolores abdominales y los no especificados", 1.0, -0.20, {"dolor": 2}, {}, los=0.4),
            _dx("T78.3", "Edema angioneurótico", 0.5, -0.05, {"spo2": -2}, {}, los=0.4),
            _dx("F10.0", "Intoxicación aguda por alcohol", 0.6, -0.05, {"glasgow": -3}, {}, los=0.4, adult_only=True),
            _dx("T42.4", "Envenenamiento por benzodiazepinas", 0.3, 0.15, {"glasgow": -4, "fr": -4}, {}, icu=0.4),
            _dx("L89.9", "Úlcera por presión", 0.4, 0.05, {}, {"pcr": 1.2}, los=1.6),
            _dx("D64.9", "Anemia no especificada", 0.6, 0.0, {"fc": 12}, {"hemoglobina": -4.0}),
        ],
        "complications": [("Reacción adversa a medicamento", "T88.7", 0.03, 1.2), ("Delirium", "F05.9", 0.03, 1.3)],
        "procedures": [("PRC-GEN-03", "Ecografía", 0.25, 0.0), ("PRC-GEN-01", "Transfusión de glóbulos rojos", 0.06, 0.4),
                       ("PRC-CAR-01", "Electrocardiograma", 0.35, 0.0)],
        "treatments": ["Tratamiento sintomático", "Antihistamínicos", "Antídotos específicos", "Curación avanzada de heridas"],
        "care_needs": ["Observación clínica", "Educación al egreso", "Valoración por trabajo social"],
    },
]

FAMILY_KEYS = [f["key"] for f in FAMILIES]
_FAMILY_INDEX = {f["key"]: f for f in FAMILIES}

# Contagious diagnoses keep `isolation=True`. Chronic families favour 30-day readmission.
CHRONIC_FAMILIES = {"renal", "oncologico", "cardiovascular", "respiratorio", "metabolico"}

# Procedures shared by everyone (coded with simulated codes, NOT real CUPS codes)
GENERIC_PROCEDURES = [("PRC-GEN-10", "Canalización de vena periférica", 0.95, 0.0),
                      ("PRC-GEN-11", "Hemograma y química sanguínea", 0.90, 0.0)]

DISPOSITIONS = ["Casa", "Casa con atención domiciliaria", "Remisión a otra institución", "Alta voluntaria", "Fallecido"]

EVOLUTION_STATUS = ["Mejorando", "Estable", "Sin cambios", "Deteriorando", "Crítico"]


def family_by_key(key: str) -> dict:
    return _FAMILY_INDEX[key]


def age_group(age_years: float) -> str:
    if age_years < 1:
        return "Lactante menor"
    if age_years < 5:
        return "Preescolar"
    if age_years < 12:
        return "Escolar"
    if age_years < 18:
        return "Adolescente"
    if age_years < 40:
        return "Adulto joven"
    if age_years < 60:
        return "Adulto"
    if age_years < 80:
        return "Adulto mayor"
    return "Anciano"


PEDIATRIC_AGE_GROUPS = {"Lactante menor", "Preescolar", "Escolar", "Adolescente"}
