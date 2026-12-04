"""Simulated residence geography with Bolívar (Colombia) as *reference only*.

Municipality names are used as a geographic reference. Weights, distances, urban share and
socioeconomic strata are SIMULATED parameters, not official statistics. ``dane_code_ref`` is a
reference code for display/joins and must not be treated as an authoritative source.
"""

# name, dane_code_ref, weight (simulated), approx_distance_km_to_hospital (simulated), urban_share (simulated)
MUNICIPALITIES = [
    ("Cartagena de Indias", "13001", 0.55, 8, 0.93),
    ("Turbaco", "13836", 0.06, 22, 0.80),
    ("Arjona", "13052", 0.05, 35, 0.72),
    ("Magangué", "13430", 0.05, 230, 0.65),
    ("El Carmen de Bolívar", "13244", 0.04, 115, 0.62),
    ("María La Baja", "13442", 0.03, 75, 0.48),
    ("Santa Rosa", "13683", 0.02, 38, 0.55),
    ("Turbaná", "13838", 0.02, 25, 0.60),
    ("Mahates", "13433", 0.02, 60, 0.45),
    ("San Juan Nepomuceno", "13657", 0.02, 95, 0.58),
    ("San Jacinto", "13654", 0.02, 105, 0.56),
    ("Mompós", "13468", 0.03, 250, 0.60),
    ("Clemencia", "13222", 0.015, 40, 0.58),
    ("Santa Catalina", "13673", 0.015, 50, 0.45),
    ("Villanueva", "13873", 0.015, 45, 0.55),
    ("Calamar", "13140", 0.01, 100, 0.52),
    ("Simití", "13744", 0.01, 420, 0.45),
    ("Otro departamento (remitido)", "99999", 0.015, 300, 0.60),
]

CARTAGENA_LOCALIDADES = [
    ("Localidad Histórica y del Caribe Norte", 0.36),
    ("Localidad de la Virgen y Turística", 0.33),
    ("Localidad Industrial y de la Bahía", 0.31),
]

# Colombian socioeconomic strata 1..6 (simulated distribution)
STRATA_PROBS = [0.34, 0.30, 0.20, 0.09, 0.05, 0.02]
