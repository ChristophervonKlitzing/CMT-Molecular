import pickle
from typing import Dict, Optional, Tuple
from matplotlib import pyplot as plt
import numpy as np
import torch
import wandb

from annealed_bg.evaluation.metrics import (
    calculate_elbo,
    calculate_reverse_ESS_unclipped,
    calculate_target_logZ,
)
from annealed_bg.evaluation.wasserstein import (
    compute_energy_wasserstein,
    compute_torus_wasserstein,
)
from annealed_bg.systems.base import System
from annealed_bg.systems.molecular.system import MolecularSystem
from annealed_bg.utils.wandb import log_figure


def evaluate_extra(
    system: System,
    model_samples: torch.Tensor,
    model_log_probs: torch.Tensor,
    target_log_probs: torch.Tensor,
    gt_samples: torch.Tensor,
    gt_target_log_prob: torch.Tensor,
    current_i: int,
    report_wandb: bool,
    output_dir: str | None = None,
    elbo_clipping_fraction: float = 0.0,
    prefix: str = "extra",
) -> Dict[str, float]:
    """
    Compute additional evaluation metrics for comparing model-generated samples
    against ground-truth samples from a target distribution.

    This function is intended for diagnostics and detailed analysis beyond
    standard loss/likelihood values. Metrics may include:
    - Energy histograms of samples under target and model distributions
    - Wasserstein distances between model and ground-truth sample sets
    - Comparisons of log-probabilities across distributions
    - Other experiment-specific diagnostics

    Args:
        system (System):
            A `System` object providing domain-specific methods
            (e.g., energy computation, distance metrics, or visualization).
        model_samples (torch.Tensor):
            Tensor of shape (N, D) containing samples generated from the model,
            where `N` is the number of samples and `D` the dimensionality.
        model_log_probs (torch.Tensor):
            Tensor of shape (N,) with log-probabilities of `model_samples`
            under the model distribution (proposal).
        target_log_probs (torch.Tensor):
            Tensor of shape (N,) with log-probabilities of `model_samples`
            under the target distribution.
        gt_samples (torch.Tensor):
            Tensor of shape (M, D) containing reference samples from the
            ground-truth target distribution.
        gt_target_log_prob (torch.Tensor):
            Tensor of shape (M,) with log-probabilities of `gt_samples`
            under the target distribution.
    """
    n_wasserstein_samples = 10000
    metrics: Dict[str, float] = {}

    # --------------- Plot energy histogram ---------------
    # Decrease bin-size to make histogram less noisy for small datasets
    bins = max(model_log_probs.shape[0] / 100, 20)
    bins = min(bins, 100)  # not more than 100 bins

    plot_range = None  # determined automatically by default

    if isinstance(system, MolecularSystem):
        bins = 100
        print("molecular system:", system.system_name)
        if system.system_name == "aldp":
            plot_range = (-70.0, 0.0)
        elif system.system_name == "tetra":
            plot_range = (-35.0, 50.0)
        elif system.system_name == "hexa":
            plot_range = (-35.0, 120)
        elif system.system_name == "ELIL":
            plot_range = (-380.0, -250.0)

    print(f"num-bins for energy histogram: {bins}")
    plot_energy_hist(
        key=f"energy_hist",
        model_log_probs=model_log_probs,
        target_log_probs=target_log_probs,
        gt_target_log_prob=gt_target_log_prob,
        current_i=current_i,
        report_wandb=report_wandb,
        output_dir=output_dir,
        prefix=prefix,
        plot_range=plot_range,
        bins=bins,
    )

    # ---- Compute Wasserstein distances on Ramachandrans and energy histogram ----:
    if isinstance(system, MolecularSystem):
        # This metric is only defined on molecular systems
        # It is the wasserstein distance between the empirical
        # distributions defined by the model/ground-truth samples
        # on the dihedral and torsion angles.
        # These are periodic, which means that a distance must be defined
        # that respects the periodic boundary conditions (distance on 2d torus).
        # TODO: Potentially add n_samples to config
        t_ws_2, t_ws_2_rw = estimate_torus_wasserstein_2_ramachandran(
            model_samples=model_samples,
            gt_samples=gt_samples,
            model_log_prob=model_log_probs,
            target_log_prob=target_log_probs,
            n_samples=n_wasserstein_samples,
            system=system,
        )
        metrics[f"{prefix}/Ram-T-Wasserstein-2"] = t_ws_2
        metrics[f"{prefix}/Ram-T-Wasserstein-2_reweighted"] = t_ws_2_rw

    energy_ws_metrics = compute_energy_wasserstein(
        model_log_prob=model_log_probs[:n_wasserstein_samples],
        target_log_prob=target_log_probs[:n_wasserstein_samples],
        gt_target_log_prob=gt_target_log_prob[:n_wasserstein_samples],
        n_samples=n_wasserstein_samples,
        prefix=prefix,
    )
    metrics.update(energy_ws_metrics)

    # --------------- Compute other metrics ---------------
    log_weights = target_log_probs - model_log_probs
    target_logZ = calculate_target_logZ(log_weights)
    metrics.update({f"{prefix}/target_logZ": target_logZ})

    ELBO, ELBO_clipped = calculate_elbo(
        log_weights=log_weights,
        clipping_fraction=elbo_clipping_fraction,
    )
    metrics.update({f"{prefix}/ELBO": ELBO, f"{prefix}/ELBO_clipped": ELBO_clipped})

    rev_ess_unclipped = calculate_reverse_ESS_unclipped(log_weights)
    metrics.update({f"{prefix}/rev_ess_unclipped": rev_ess_unclipped})

    if report_wandb:
        wandb.log(metrics, step=current_i)

    print(metrics)

    return metrics


def estimate_torus_wasserstein_2_ramachandran(
    model_samples: torch.Tensor,
    gt_samples: torch.Tensor,
    target_log_prob: torch.Tensor,
    model_log_prob: torch.Tensor,
    n_samples: int,
    system: MolecularSystem,
):
    model_samples = model_samples[:n_samples]
    gt_samples = gt_samples[:n_samples]
    target_log_prob = target_log_prob[:n_samples]
    model_log_prob = model_log_prob[:n_samples]

    # ---- self-normalized importance sampling ----
    log_w = target_log_prob - model_log_prob
    log_w_norm = log_w - torch.logsumexp(log_w, dim=0)
    weights = torch.exp(log_w_norm)
    indices = torch.multinomial(
        weights, num_samples=model_samples.shape[0], replacement=True
    )
    resampled_model_samples = model_samples[indices]
    resampled_model_samples_ws = resampled_model_samples.reshape((n_samples, -1, 3))

    model_samples_ws = model_samples.reshape((n_samples, -1, 3))
    gt_samples_ws = gt_samples.reshape((n_samples, -1, 3))

    t_wasserstein_2 = compute_torus_wasserstein(
        gt_samples_ws,
        model_samples_ws,
        system.openmm_system.mdtraj_topology,
    )
    t_wasserstein_2_rw = compute_torus_wasserstein(
        gt_samples_ws,
        resampled_model_samples_ws,
        system.openmm_system.mdtraj_topology,
    )
    return t_wasserstein_2, t_wasserstein_2_rw


def plot_energy_hist(
    key: str,
    model_log_probs: torch.Tensor,
    target_log_probs: torch.Tensor,
    gt_target_log_prob: torch.Tensor,
    current_i: int | None = None,
    report_wandb: bool = False,
    output_dir: str | None = None,
    plot_range: Optional[Tuple[float, float]] = None,
    prefix: str = "extra",
    bins: int = 100,
):
    """
    Logs a combined histogram comparing multiple log-prob distributions:

      - model_log_probs (proposal on model samples)
      - target_log_probs (target on model samples)
      - gt_log_prob (target on ground-truth samples, optional)
      - resampled model_log_probs (via self-normalized importance sampling)

    Args:
        key (str): Identifier for naming outputs.
        model_log_probs (torch.Tensor): (N,) log-probs of model samples under the model.
        target_log_probs (torch.Tensor): (N,) log-probs of model samples under the target.
        gt_log_prob (torch.Tensor | None): (M,) log-probs of ground-truth samples under target.
        current_i (int | None): Iteration index for logging.
        report_wandb (bool): Whether to log plots to Weights & Biases.
        output_dir (str | None): Directory to store plots/data if not using W&B.
        plot_range (Tuple[float, float] | None): Plotting range of histogram (everything else is cut off).
        bins (int): The number of bins for the histogram.
    """
    # ---- compute resampled model_log_probs ----
    log_w = target_log_probs - model_log_probs
    log_w_norm = log_w - torch.logsumexp(log_w, dim=0)
    weights: np.ndarray = torch.exp(log_w_norm).flatten().detach().cpu().numpy()

    print(
        f"Energy histogram weigh statistic: min={weights.min()} max={weights.max()} mean={weights.mean()} std={weights.std()} var={weights.var()} sum={weights.sum()}"
    )

    target_energies: np.ndarray = -target_log_probs.flatten().detach().cpu().numpy()
    gt_energies: np.ndarray = -gt_target_log_prob.flatten().detach().cpu().numpy()

    # ---- collect all distributions ----
    energy_values: Dict[str, Tuple[np.ndarray, Optional[np.ndarray]]] = {
        "target_energies": (target_energies, None),
        "gt_target_energies": (gt_energies, None),
        "resampled_target_energies": (target_energies, weights),
    }

    if plot_range is None:
        # ---- determine plotting bounds automatically ----
        alpha = 0.5  # 50% extra on each side
        quantile_lowers = []
        quantile_uppers = []

        for values, _ in energy_values.values():
            q_low, q_high = np.quantile(values, [0.01, 0.99])
            span = q_high - q_low
            quantile_lowers.append(q_low - alpha * span)
            quantile_uppers.append(q_high + alpha * span)

        lower = min(quantile_lowers)
        upper = max(quantile_uppers)
    else:
        lower, upper = plot_range

    # ---- plot all distributions together ----
    fig, ax = plt.subplots(figsize=(8, 6))

    hist_data: Dict[str, torch.Tensor] = {}
    for name, (values, weights) in energy_values.items():
        mask = (values >= lower) * (values <= upper)
        num_out_of_range = mask.shape[0] - mask.sum()
        print(
            f"Number of samples out of range in energy histogram: {num_out_of_range}/{mask.shape[0]}"
        )

        heights, bin_edges = np.histogram(
            values,
            bins=bins,
            range=(lower, upper),
            density=True,
            weights=weights,
        )

        hist_data[f"{name}_heights"] = heights
        hist_data[f"{name}_bin_edges"] = bin_edges

        ax.step(
            bin_edges[:-1], heights, where="mid", linewidth=2, alpha=0.7, label=name
        )

    # ---- save histograms raw data ----
    if report_wandb:
        hist_path = f"{wandb.run.dir}/{key}_{current_i}.pkl"
    elif output_dir is not None:
        hist_path = f"{output_dir}/{key}_{current_i}.pkl"
    else:
        hist_path = None

    if hist_path is not None:
        with open(hist_path, "wb") as f:
            pickle.dump(hist_data, f)

    if report_wandb:  # sync with wandb
        wandb.save(hist_path, base_path=wandb.run.dir)

    # ---- Finish plot for logging ----
    ax.legend()
    ax.set_title(f"Energy histogram", fontsize=16)
    ax.set_xlabel("Energy $k_B T$", fontsize=12)
    ax.set_ylabel("Density")

    # ---- save / log ----
    log_figure(
        tag=f"{prefix}/{key}",
        current_i=current_i,
        fig=fig,
        write_pickle=False,
        report_wandb=report_wandb,
        output_dir=output_dir,
        dpi=100,
    )

    plt.close(fig)
