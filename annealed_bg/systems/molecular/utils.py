import bgflow as bg
import bgmol
import mdtraj as md
import numpy as np
import openmm.app as app
from bgmol.systems import OpenMMSystem
from bgmol.systems.ala2 import AlanineDipeptideImplicit
from bgmol.systems.ala4 import AlanineTetrapeptideImplicit
from bgmol.systems.minipeptides import MiniPeptide

openmm_systems = ["aldp", "tetra", "hexa", "ELIL"]


def get_openmm_system(
    name: str,
    n_workers: int,
    system_temp: float,
    hydrogen_bond_length_constraints: bool,
) -> OpenMMSystem:

    if name == "aldp":
        assert not hydrogen_bond_length_constraints
        system = AlanineDipeptideImplicit(constraints=None, hydrogenMass=None)
    elif name == "tetra":
        assert hydrogen_bond_length_constraints
        system = AlanineTetrapeptideImplicit(
            root="./input_files/tetra/", download=False
        )
    elif name == "hexa":
        assert hydrogen_bond_length_constraints
        system = MiniPeptide(
            aminoacids="AAAAA",
            download=False,
            root="./input_files/hexa/",
        )
    elif name == "ELIL":
        assert hydrogen_bond_length_constraints
        system = MiniPeptide(
            aminoacids="ELIL",
            download=False,
            root="./input_files/ELIL/",
        )
    else:
        raise ValueError(f"Unknown system {name}")

    system.reinitialize_energy_model(
        n_workers=n_workers,
        temperature=system_temp,
    )

    return system


def get_main_dihedral_indices(system_name: str) -> tuple[np.ndarray, np.ndarray]:

    system = get_openmm_system(system_name, n_workers=1, system_temp=300.0)

    trajectory = md.Trajectory(
        xyz=system.positions[None, :, :],
        topology=system.mdtraj_topology,
    )

    atom_indices_phi, _ = md.compute_phi(trajectory)
    atom_indices_psi, _ = md.compute_psi(trajectory)

    if system_name == "aldp" or system_name == "aldp_tsf":
        z_matrix = bgmol.systems.ala2.DEFAULT_GLOBAL_Z_MATRIX
    else:
        z_matrix = bgmol.ZMatrixFactory(system.mdtraj_topology).build_with_templates()[
            0
        ]

    coordinate_trafo_openmm = bg.GlobalInternalCoordinateTransformation(
        z_matrix=z_matrix,
        enforce_boundaries=True,
        normalize_angles=True,
    )

    all_atom_indices = coordinate_trafo_openmm.torsion_indices

    def get_torsion_indices(all_atom_indices, atom_indices):
        # all_atom_indices has shape (n_torsions, 4)
        # atom_indices has shape (n_dihedrals, 4)
        # => for each dihedral, find the corresponding torsion index

        matches = (all_atom_indices[:, None, :] == atom_indices[None, :, :]).all(axis=2)
        matching_indices = np.where(matches)[0]
        return matching_indices

    matching_indices_phi = get_torsion_indices(
        all_atom_indices, np.flip(atom_indices_phi, axis=1)
    )
    matching_indices_psi = get_torsion_indices(
        all_atom_indices, np.flip(atom_indices_psi, axis=1)
    )

    return matching_indices_phi, matching_indices_psi
