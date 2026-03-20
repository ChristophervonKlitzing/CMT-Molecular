import deeptime as dt
import mdtraj
import mdtraj as md
import numpy as np
import torch

##### Code adapted from the Timewarp codebase ("New implementation") #####

SELECTION = "symbol == C or symbol == N or symbol == S"


def distances(xyz):
    distance_matrix_ca = np.linalg.norm(
        xyz[:, None, :, :] - xyz[:, :, None, :], axis=-1
    )
    n_ca = distance_matrix_ca.shape[-1]
    m, n = np.triu_indices(n_ca, k=1)
    distances_ca = distance_matrix_ca[:, m, n]
    return distances_ca


def wrap(array):
    return (np.sin(array), np.cos(array))


def tica_features(
    trajectory, use_dihedrals=True, use_distances=True, selection=SELECTION
):
    trajectory = trajectory.atom_slice(trajectory.top.select(selection))
    # n_atoms = trajectory.xyz.shape[1]
    if use_dihedrals:
        _, phi = md.compute_phi(trajectory)
        _, psi = md.compute_phi(trajectory)
        _, omega = md.compute_omega(trajectory)
        dihedrals = np.concatenate([*wrap(phi), *wrap(psi), *wrap(omega)], axis=-1)
    if use_distances:
        ca_distances = distances(trajectory.xyz)
    if use_distances and use_dihedrals:
        return np.concatenate([ca_distances, dihedrals], axis=-1)
    elif use_distances:
        return ca_distances
    else:
        return []


def run_tica(trajectory, lagtime=500, dim=40):
    ca_features = tica_features(trajectory)
    tica = dt.decomposition.TICA(dim=dim, lagtime=lagtime)
    koopman_estimator = dt.covariance.KoopmanWeightingEstimator(lagtime=lagtime)
    reweighting_model = koopman_estimator.fit(ca_features).fetch_model()
    tica_model = tica.fit(ca_features, reweighting_model).fetch_model()
    return tica_model


def process_tica_in_batches_new(
    data: torch.Tensor, topology, tica_model
) -> torch.Tensor:
    data = data.numpy().reshape(data.shape[0], -1, 3)
    ticas_list = []
    for i in range(0, data.shape[0], 50000):
        tica_features_batch = tica_features(
            md.Trajectory(
                xyz=data[i : i + 50000],
                topology=topology,
            )
        )
        ticas_list.append(torch.from_numpy(tica_model.transform(tica_features_batch)))
    return torch.cat(ticas_list, dim=0)


##### Original implementation #####


def all_distances(xs: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    if isinstance(xs, np.ndarray):
        mask = np.triu(np.ones([xs.shape[-2], xs.shape[-2]]), k=1).astype(bool)
        xs2 = np.square(xs).sum(axis=-1)
        ds2 = (
            xs2[..., None]
            + xs2[..., None, :]
            - 2 * np.einsum("nid, njd -> nij", xs, xs)
        )
        ds2 = ds2[:, mask].reshape(xs.shape[0], -1)
        ds = np.sqrt(ds2)
    else:
        assert isinstance(xs, torch.Tensor)
        mask = torch.triu(torch.ones([xs.shape[-2], xs.shape[-2]]), diagonal=1).bool()
        xs2 = xs.pow(2).sum(dim=-1)
        ds2 = (
            xs2[..., None]
            + xs2[..., None, :]
            - 2 * torch.einsum("nid, njd -> nij", xs, xs)
        )
        ds2 = ds2[:, mask].view(xs.shape[0], -1)
        ds = ds2.sqrt()
    return ds


def to_tics_original(
    xs: torch.Tensor,
    mdtraj_topology: mdtraj.Topology,
    tica_file_path: str,
    selection: str = "name == CA",
    eigs_kept: int | None = None,
):
    npz = np.load(tica_file_path)
    tica_mean, tica_eig = npz["tica_mean"], npz["tica_eigenvectors"]

    tica_mean = torch.from_numpy(tica_mean).float()
    tica_eig = torch.from_numpy(tica_eig).float()

    c_alpha = mdtraj_topology.select(selection)
    xs = xs.reshape(xs.shape[0], -1, 3)
    xs = xs[:, c_alpha, :]
    if eigs_kept is None:
        eigs_kept = tica_eig.shape[-1]
    dists = all_distances(xs)
    return (dists - tica_mean) @ tica_eig[:, :eigs_kept]


def process_tica_in_batches_original(
    data: torch.Tensor,
    topology: mdtraj.Topology,
    tica_path: str,
    selection: str,
    eigs_kept: int = 2,
    batch_size: int = 50000,
) -> torch.Tensor:
    tica_results = []
    for i in range(0, len(data), batch_size):
        batch = data[i : i + batch_size]
        tica_batch = to_tics_original(
            batch, topology, tica_path, selection=selection, eigs_kept=eigs_kept
        )
        tica_results.append(tica_batch)
        del batch, tica_batch

    return torch.cat(tica_results, dim=0)
