"""Medihelp Synthetic Data Engine.

Engines: TemporalEngine, ClinicalStateEngine, MissingnessEngine, BedManager, UnitAssignmentEngine,
OccupancyEngine, DischargeEngine, ResourceEngine, PatientPool, orchestrated by SyntheticDataEngine.
"""


def generate(cfg, output_dir=None, verbose=True):
    from .engine import generate as _generate
    return _generate(cfg, output_dir, verbose)
