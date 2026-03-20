import math
from typing import Optional

import mdtraj as md
import numpy as np
import torch
import ot as pot

from .optimal_transport import torus_wasserstein


def get_phi_psi_vectors(samples, topology):
    samples = samples.cpu()
    traj_samples = md.Trajectory(samples, topology=topology)
    phis = md.compute_phi(traj_samples)[1]
    psis = md.compute_psi(traj_samples)[1]
    return phis, psis


def compute_torus_wasserstein(
    ground_truth_cart: torch.Tensor,
    flow_samples_cart: torch.Tensor,
    topology: md.Topology,
) -> float:
    phis_true, psis_true = get_phi_psi_vectors(ground_truth_cart, topology)
    x_true = torch.cat(
        [torch.from_numpy(phis_true), torch.from_numpy(psis_true)], dim=1
    )

    phis_pred, psis_pred = get_phi_psi_vectors(flow_samples_cart, topology)
    x_pred = torch.cat(
        [torch.from_numpy(phis_pred), torch.from_numpy(psis_pred)], dim=1
    )

    t_wasserstein_2 = torus_wasserstein(x_true, x_pred)

    return t_wasserstein_2


def compute_energy_wasserstein(
    model_log_prob: torch.Tensor,
    target_log_prob: torch.Tensor,
    gt_target_log_prob: torch.Tensor,
    n_samples: int,
    prefix: str,
):
    """
    Compute Wasserstein-1 and 2 distances between predicted energies
    and ground-truth energies. Includes computation after self-normalized
    importance sampling.

    Args:
        model_log_prob (torch.Tensor): log-probs of model samples under the model (N,)
        target_log_prob (torch.Tensor): log-probs of model samples under the target (N,)
        gt_target_log_prob (torch.Tensor): log-probs of ground-truth samples (M,)
        n_samples (int): number of samples to consider (optional, can slice tensors)
        prefix (str): string prefix for returned dictionary keys

    Returns:
        dict: metrics including Wasserstein-1, Wasserstein-2, and mean differences
              for both normal and resampled model energies
    """

    model_log_prob = model_log_prob[:n_samples]
    target_log_prob = target_log_prob[:n_samples]
    gt_target_log_prob = gt_target_log_prob[:n_samples]

    # ---- convert to energies ----
    pred_energy: np.ndarray = -target_log_prob.cpu().numpy()
    gt_energy: np.ndarray = -gt_target_log_prob.cpu().numpy()

    # ---- self-normalized importance sampling ----
    log_w = (target_log_prob - model_log_prob).flatten()
    log_w_norm = log_w - torch.logsumexp(log_w, dim=0)
    weights: np.ndarray = torch.exp(log_w_norm).cpu().numpy()
    weights = weights / np.sum(weights)

    # Resampling seems to be more robust than reweighting on energy values (extreme outliers)
    indices = np.random.choice(
        weights.shape[0], weights.shape[0], replace=True, p=weights
    )
    resampled_energy = pred_energy[indices]

    def wasserstein_metrics(
        pred: np.ndarray,
        gt: np.ndarray,
        prefix_suffix: str,
    ):
        energy_w2 = np.sqrt(pot.emd2_1d(pred, gt))
        energy_w1 = pot.emd2_1d(pred, gt, metric="euclidean")
        mean_dist = np.abs(pred.mean() - gt.mean())

        return {
            f"{prefix}/Energy-Wasserstein-1{prefix_suffix}": energy_w1,
            f"{prefix}/Energy-Wasserstein-2{prefix_suffix}": energy_w2,
            f"{prefix}/Energy-MeanDist_{prefix_suffix}": mean_dist,
        }

    # ---- compute metrics ----
    metrics_normal = wasserstein_metrics(pred_energy, gt_energy, "")
    metrics_reweighted = wasserstein_metrics(
        resampled_energy,
        gt_energy,
        "_reweighted",
    )

    # ---- merge and return ----
    return {**metrics_normal, **metrics_reweighted}


def wasserstein_2d(H1: np.ndarray, H2: np.ndarray):
    """
    Compute Wasserstein-1 and Wasserstein-2 distances between two 2D normalized histograms.

    Args:
        H1, H2 (np.ndarray): 2D histograms of the same shape, must sum to 1.

    Returns:
        W1, W2: Wasserstein-1 and Wasserstein-2 distances
    """
    assert H1.shape == H2.shape, "Histograms must have the same shape"
    assert np.isclose(H1.sum(), 1.0), "H1 must be normalized"
    assert np.isclose(H2.sum(), 1.0), "H2 must be normalized"

    # flatten histograms
    a = H1.flatten()
    b = H2.flatten()

    # create grid of bin coordinates
    nx, ny = H1.shape
    x, y = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    coords = np.stack([x.flatten(), y.flatten()], axis=1)

    # cost matrix (squared Euclidean distance)
    M2 = pot.dist(coords, coords, metric="sqeuclidean")

    # W2: sqrt of EMD with squared distances
    W2 = np.sqrt(pot.emd2(a, b, M2, numItermax=int(1e9)))

    # W1: EMD with linear distances
    W1 = pot.emd2(a, b, np.sqrt(M2), numItermax=int(1e9))

    return W1, W2


def wasserstein_point_clouds(
    X1: torch.Tensor,
    X2: torch.Tensor,
    weights1: torch.Tensor | None = None,
):
    """
    Compute Wasserstein-1 and Wasserstein-2 directly between 2D point clouds.
    """

    # convert to numpy
    X1 = X1.detach().cpu().numpy()
    X2 = X2.detach().cpu().numpy()

    N, M = X1.shape[0], X2.shape[0]

    # probability weights
    if weights1 is None:
        a = np.ones(N) / N
    else:
        a = weights1.detach().cpu().flatten().numpy()
        a = a / np.sum(a)

    b = np.ones(M) / M

    # cost matrix: pairwise Euclidean distances
    Mmat = pot.dist(X1, X2, metric="euclidean")  # shape (N, M)

    # ---- Wasserstein-2 ----
    # cost = ||x - y||^2
    W2 = np.sqrt(pot.emd2(a, b, Mmat**2, numItermax=int(1e9)))

    # ---- Wasserstein-1 ----
    # cost = ||x - y||
    W1 = pot.emd2(a, b, Mmat, numItermax=int(1e9))

    return W1, W2


def test(n_samples: int = 2000):
    # ---- setup: two 2D Gaussians ----
    # torch.manual_seed(0)
    device = torch.device("cpu")

    # Model / proposal: centered at (0,0)
    mu_model = torch.tensor([0.0, 0.0], device=device)
    cov_model = torch.tensor([[0.5, 0.0], [0.0, 0.5]], device=device)
    model_dist = torch.distributions.MultivariateNormal(
        mu_model, covariance_matrix=cov_model
    )

    # Target: shifted to (2, 0.5)
    mu_target = torch.tensor([2.0, 0.5], device=device)
    cov_target = torch.tensor([[0.3, 0.0], [0.0, 0.3]], device=device)
    target_dist = torch.distributions.MultivariateNormal(
        mu_target, covariance_matrix=cov_target
    )

    # ---- draw samples ----
    N = n_samples  # proposal/model samples
    M = n_samples  # ground-truth/target samples
    x_model = model_dist.sample((N,))  # shape (N, 2)
    x_target = target_dist.sample((M,))  # shape (M, 2) -- ground truth

    # ---- compute log-probs ----
    # log p_model(x) and log p_target(x) for the model samples
    model_log_prob = model_dist.log_prob(x_model)  # (N,)
    target_log_prob = target_dist.log_prob(x_model)  # (N,)

    # also target log probs for ground-truth samples (if needed elsewhere)
    gt_target_log_prob = target_dist.log_prob(x_target)  # (M,)

    # ---- 1) SNIS: self-normalized importance sampling by multinomial resampling ----
    # importance log-weights (unnormalized): w_i \propto p_target(x_i) / p_model(x_i)
    log_w = target_log_prob - model_log_prob  # (N,)
    log_w_norm = log_w - torch.logsumexp(
        log_w, dim=0
    )  # normalized log-weights (sum exp = 1)
    weights = torch.exp(log_w_norm)  # normalized importance weights (sum = 1)

    # Resample indices according to normalized importance weights (multinomial)
    indices = torch.multinomial(weights, num_samples=N, replacement=True)  # (N,)
    x_resampled = x_model[indices]

    # ---- 2) Weighted direct: pass normalized importance-weights into wasserstein_point_clouds ----
    # Note: wasserstein_point_clouds expects weights for X1 to sum to 1 (makes normalization inside).
    # We already have `weights` normalized.
    # call weighted version (X1 = model samples, X2 = ground-truth samples)
    W1_weighted, W2_weighted = wasserstein_point_clouds(
        x_model, x_target, weights1=weights
    )

    # ---- 3) Compute Wasserstein for SNIS-resampled clouds (unweighted since resampled empirical) ----
    W1_resampled, W2_resampled = wasserstein_point_clouds(
        x_resampled, x_target, weights1=None
    )

    # ---- 4) Baseline: plain unweighted empirical (no importance weighting) ----
    W1_unweighted, W2_unweighted = wasserstein_point_clouds(
        x_model, x_target, weights1=None
    )

    # ---- print results ----
    print("Wasserstein comparisons (W1, W2):")
    print(
        f"Weighted (normalized importance-weights) : W1={W1_weighted:.6f}, W2={W2_weighted:.6f}"
    )
    print(
        f"SNIS resampled (multinomial)             : W1={W1_resampled:.6f}, W2={W2_resampled:.6f}"
    )
    print(
        f"Unweighted (raw model samples)           : W1={W1_unweighted:.6f}, W2={W2_unweighted:.6f}"
    )

    # ---- optional diagnostics ----
    # Effective sample size (ESS) for importance weights
    ess = 1.0 / torch.sum(weights**2)
    print(f"Effective sample size (ESS) = {ess:.2f} / {N}")

    # show a few weight statistics
    print(
        f"weights: mean={weights.mean():.4e}, std={weights.std():.4e}, max={weights.max():.4e}"
    )


if __name__ == "__main__":
    test()
