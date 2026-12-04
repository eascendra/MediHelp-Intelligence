"""Hospital units (care levels)."""

UNITS = [
    "Observación",
    "Hospitalización general",
    "Cuidados intermedios",
    "UCI adultos",
    "Aislamiento",
    "Pediatría",
    "Obstetricia",
]

UNIT_CODES = {
    "Observación": "OBS",
    "Hospitalización general": "HGN",
    "Cuidados intermedios": "CIN",
    "UCI adultos": "UCI",
    "Aislamiento": "AIS",
    "Pediatría": "PED",
    "Obstetricia": "OBT",
}

ADULT_UNITS = ["Hospitalización general", "Cuidados intermedios", "UCI adultos", "Aislamiento"]

# Relative intensity of care (used for ordering / escalation logic).
CARE_LEVEL = {
    "Observación": 1,
    "Hospitalización general": 2,
    "Pediatría": 2,
    "Obstetricia": 2,
    "Aislamiento": 2,
    "Cuidados intermedios": 3,
    "UCI adultos": 4,
}

BOARDING_LOCATION = "Urgencias (espera de cama)"
ED_STRETCHER_BED = "URG-CAMILLA"
