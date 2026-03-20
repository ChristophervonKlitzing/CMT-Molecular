from annealed_bg.config.training import EnergyRegularizerConfig
from annealed_bg.config.system import SystemConfig
from annealed_bg.systems.base import System
from annealed_bg.systems.molecular.system import MolecularSystem
from annealed_bg.systems.molecular.utils import openmm_systems


def create_system(
    system_cfg: SystemConfig,
    energy_regularizer_cfg: EnergyRegularizerConfig | None,
    n_workers: int,
    system_temp: float,
    hydrogen_bond_length_constraints: bool,
) -> System:
    system_name = system_cfg.name

    if system_name in openmm_systems:
        system = MolecularSystem(
            system_name,
            energy_regularizer_cfg,
            n_workers,
            system_temp,
            hydrogen_bond_length_constraints=hydrogen_bond_length_constraints,
        )
    else:
        raise ValueError(f"Unknown system {system_name}")

    return system
