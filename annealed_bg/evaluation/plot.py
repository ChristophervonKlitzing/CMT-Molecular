import pickle

import matplotlib.pyplot as plt
import numpy as np
import torch
import wandb

from annealed_bg.evaluation.metrics import calculate_2D_marginal_metrics
from annealed_bg.utils.plot_free_energy import plot_1D_marginal, plot_2D_free_energy
from annealed_bg.utils.wandb import log_figure


def log_energy_hist(
    key: str,
    target_log_probs: torch.Tensor,
    current_i: int | None = None,
    dpi=100,
    report_wandb: bool = False,
    output_dir: str | None = None,
    lower: float | None = None,
    upper: float | None = None,
    gt_log_prob: torch.Tensor | None = None,
):
    """
    Computes a histogram of target_log_prob and logs the plot to W&B.

    Args:
        target_log_prob (torch.Tensor): The tensor of log probabilities,
                                        expected to be 1D or have shape (N, 1).
    """
    # Ensure the tensor is 1D for plotting
    values_np: np.ndarray = -target_log_probs.flatten().detach().cpu().numpy()

    # Create a Matplotlib figure and axis
    fig, ax = plt.subplots(figsize=(8, 6))

    if lower is not None or upper is not None:
        std = values_np.std()
        mean = values_np.mean()

    if lower is None:
        lower = mean - 2 * (std + 1)

    if upper is None:
        upper = mean + 2 * (std + 1)

    # Filter values to be in a range
    plot_mask = (values_np >= lower) * (values_np <= upper)
    values_np = values_np[plot_mask]

    n_samples = plot_mask.shape[0]
    num_valid = plot_mask.sum().item()
    print(f"{num_valid}/{n_samples} are in the range of the histogram '{key}'")

    if gt_log_prob is not None:
        ground_truth_np = -gt_log_prob.flatten().detach().cpu().numpy()
        # Filter ground truth to be in a range
        gt_plot_mask: np.ndarray = (ground_truth_np >= lower) * (
            ground_truth_np <= upper
        )
        ground_truth_np = ground_truth_np[gt_plot_mask]

        gt_n_samples = gt_plot_mask.shape[0]
        gt_num_valid = gt_plot_mask.sum().item()

        print(
            f"{float(gt_num_valid / gt_n_samples):.0%} of the ground-truth values are in the range of the histogram '{key}'"
        )
    else:
        ground_truth_np = None

    heights, bin_edges = np.histogram(
        values_np, bins=100, range=(lower, upper), density=True
    )

    if ground_truth_np is not None:
        gt_heights, gt_bin_edges = np.histogram(
            ground_truth_np, bins=100, range=(lower, upper), density=True
        )
    else:
        gt_heights = None
        gt_bin_edges = None

    hist_data = {
        "bin_edges": bin_edges,
        "heights": heights,
        "gt_bin_edges": gt_bin_edges,
        "gt_heights": gt_heights,
    }

    hist_path = f"{wandb.run.dir}/{key}_{current_i}.pkl"
    with open(hist_path, "wb") as f:
        pickle.dump(hist_data, f)

    wandb.save(hist_path)

    # artifact = wandb.Artifact("hist_data", type="dataset")
    # artifact.add_file(hist_path)
    # wandb.log_artifact(artifact)

    # Plot the histogram using Matplotlib's hist function
    ax.stairs(
        heights,
        bin_edges,
        fill=True,
        color="green",
        edgecolor="black",
        alpha=0.6,
    )

    if ground_truth_np is not None:
        ax.stairs(
            gt_heights,
            gt_bin_edges,
            fill=True,
            color="skyblue",
            edgecolor="black",
            alpha=0.6,
        )

    # Add titles and labels for clarity
    ax.legend()
    ax.set_title(f"Histogram of {key}", fontsize=16)
    ax.set_xlabel("Value", fontsize=12)
    ax.set_ylabel("Frequency", fontsize=12)
    ax.grid(axis="y", alpha=0.75)

    log_figure(
        tag=key,
        current_i=current_i,
        fig=plt.gcf(),
        write_pickle=True,
        report_wandb=report_wandb,
        output_dir=output_dir,
        dpi=dpi,
    )

    # Close the figure to free up memory
    plt.close(fig)


def plot_tica(
    ticas_flow: torch.Tensor | None,
    ticas_ground_truth: torch.Tensor,
    flow_data_weights: torch.Tensor | None = None,
    tag: str | None = None,
    current_i: int | None = None,
    dpi=100,
    report_wandb: bool = False,
    output_dir: str | None = None,
    vmax: float | None = None,
):
    assert ticas_flow is None or (
        len(ticas_flow.shape) == 2 and ticas_flow.shape[1] == 2
    )
    assert len(ticas_ground_truth.shape) == 2 and ticas_ground_truth.shape[1] == 2

    counter = 0
    if ticas_flow is not None:
        fig, axs = plt.subplots(1, 2, figsize=(24, 10))

        plot_2D_free_energy(
            ticas_flow[..., 0],
            ticas_flow[..., 1],
            weights=flow_data_weights,
            ax=axs[0],
            cmap=None,  # Use default
            nbins=100,
            vmax=vmax,
            range=[
                [
                    torch.min(ticas_ground_truth[..., 0]).item(),
                    torch.max(ticas_ground_truth[..., 0]).item(),
                ],
                [
                    torch.min(ticas_ground_truth[..., 1]).item(),
                    torch.max(ticas_ground_truth[..., 1]).item(),
                ],
            ],
        )
        axs[0].set_title("Flow")
        axs[0].set_xlabel(f"tica 0")
        axs[0].set_ylabel(f"tica 1")
        axs[0].set_xlim(
            torch.min(ticas_ground_truth[..., 0]).item(),
            torch.max(ticas_ground_truth[..., 0]).item(),
        )
        axs[0].set_ylim(
            torch.min(ticas_ground_truth[..., 1]).item(),
            torch.max(ticas_ground_truth[..., 1]).item(),
        )

        counter += 1
    else:
        fig, axs = plt.subplots(1, 1, figsize=(12, 10))
        axs = [axs]

    plot_2D_free_energy(
        ticas_ground_truth[..., 0],
        ticas_ground_truth[..., 1],
        ax=axs[counter],
        cmap=None,  # Use default
        nbins=100,
        vmax=vmax,
        range=[
            [
                torch.min(ticas_ground_truth[..., 0]).item(),
                torch.max(ticas_ground_truth[..., 0]).item(),
            ],
            [
                torch.min(ticas_ground_truth[..., 1]).item(),
                torch.max(ticas_ground_truth[..., 1]).item(),
            ],
        ],
    )
    axs[counter].set_title("Ground truth")
    axs[counter].set_xlabel(f"tica 0")
    axs[counter].set_ylabel(f"tica 1")
    axs[counter].set_xlim(
        torch.min(ticas_ground_truth[..., 0]).item(),
        torch.max(ticas_ground_truth[..., 0]).item(),
    )
    axs[counter].set_ylim(
        torch.min(ticas_ground_truth[..., 1]).item(),
        torch.max(ticas_ground_truth[..., 1]).item(),
    )

    plt.tight_layout()

    log_figure(
        tag=f"{tag}_tica",
        current_i=current_i,
        fig=plt.gcf(),
        write_pickle=True,
        report_wandb=report_wandb,
        output_dir=output_dir,
        dpi=dpi,
    )


def plot_IC_marginals(
    flow_data: torch.Tensor | None,
    ground_truth_data: torch.Tensor,
    tag: str,
    current_i: int | None = None,
    flow_data_weights: torch.Tensor | None = None,
    data_range: list | None = None,
    plot_as_free_energy: bool = False,
    marginals_2D: list | None = None,
    marginals_2D_vmax: float = 6.5,
    dpi_marginals=50,
    dpi_2D_marginal=100,
    report_wandb: bool = False,
    output_dir: str | None = None,
    do_plot_1D_marginals: bool = True,
    do_calculate_2D_marginal_kld: bool = False,
):
    if do_calculate_2D_marginal_kld:
        assert flow_data is not None

    # Determine data_range using ground truth data if not specified
    if data_range is None:
        data_range = [None, None]

    if data_range[0] is None:
        data_range[0] = torch.min(ground_truth_data).item()
    if data_range[1] is None:
        data_range[1] = torch.max(ground_truth_data).item()

    index_phi_psi_label_mapping = {}
    if marginals_2D is not None:
        for i, marginal_2D in enumerate(marginals_2D):
            index_phi_psi_label_mapping[marginal_2D[0]] = r"$\phi_" + str(i + 1) + "$"
            index_phi_psi_label_mapping[marginal_2D[1]] = r"$\psi_" + str(i + 1) + "$"

    if do_plot_1D_marginals:
        n_bins = 100

        n_dims = ground_truth_data.shape[1]
        n_rows = (n_dims + 6) // 7

        fig, axs = plt.subplots(n_rows, 7, figsize=(5 * 7, 5 * n_rows))
        axs = axs.flatten()

        if False:
            # Only for debugging:
            if tag.endswith("TORSIONS_F"):
                save_dims = [1]
            else:
                save_dims = []
        else:
            save_dims = []

        for i in range(n_dims):
            gt_to_be_saved = plot_1D_marginal(
                ground_truth_data[:, i],
                plot_as_free_energy=plot_as_free_energy,
                ax=axs[i],
                n_bins=n_bins,
                label="Ground truth",
                linestyle="-",
                return_data=i in save_dims,
            )
            if flow_data is not None:
                flow_to_be_saved = plot_1D_marginal(
                    flow_data[:, i],
                    weights=None,
                    plot_as_free_energy=plot_as_free_energy,
                    ax=axs[i],
                    n_bins=n_bins,
                    label="Flow",
                    linestyle="--",
                    return_data=i in save_dims,
                )
                if flow_data_weights is not None:
                    flow_reweighted_to_be_saved = plot_1D_marginal(
                        flow_data[:, i],
                        weights=flow_data_weights,
                        plot_as_free_energy=plot_as_free_energy,
                        ax=axs[i],
                        n_bins=n_bins,
                        label="Flow (reweighted)",
                        linestyle="dotted",
                        return_data=i in save_dims,
                    )
                else:
                    flow_reweighted_to_be_saved = None

            if i in save_dims and plot_as_free_energy:
                with open("./debug_data.pickle", "wb") as f:
                    pickle.dump(
                        {
                            "ground_truth": gt_to_be_saved,
                            "flow": flow_to_be_saved,
                            "flow_reweighted": flow_reweighted_to_be_saved,
                        },
                        f,
                    )

            if i not in index_phi_psi_label_mapping:
                xlabel = f"dim {i}"
            else:
                xlabel = index_phi_psi_label_mapping[i] + f" (dim {i})"
            axs[i].set_xlabel(xlabel)

            if plot_as_free_energy:
                axs[i].set_ylabel(r"free energy / $k_\text{B} T$")
            else:
                axs[i].set_ylabel("p")
            axs[i].legend()
            axs[i].set_xlim(data_range)

        # Hide empty subplots
        for i in range(n_dims, n_rows * 7):
            axs[i].axis("off")

        plt.tight_layout()

        log_figure(
            tag=f"{tag}_marginals",
            current_i=current_i,
            fig=fig,
            write_pickle=True,
            report_wandb=report_wandb,
            output_dir=output_dir,
            dpi=dpi_marginals,
        )

        plt.close(fig)

    if marginals_2D is not None:
        klds_ram = []
        total_variations_ram = []

        for i, j in marginals_2D:
            counter = 0
            if flow_data is not None:
                fig, axs = plt.subplots(1, 2, figsize=(24, 10))

                plot_2D_free_energy(
                    flow_data[:, i],
                    flow_data[:, j],
                    weights=flow_data_weights,
                    ax=axs[0],
                    vmax=marginals_2D_vmax,
                    cmap=None,  # Use default
                    nbins=100,
                    range=[data_range, data_range],
                )
                axs[0].set_title("Flow")

                # axs[0].set_xlabel(f"dim {i}")
                # axs[0].set_ylabel(f"dim {j}")
                axs[0].set_xlabel(index_phi_psi_label_mapping[i] + f" (dim {i})")
                axs[0].set_ylabel(index_phi_psi_label_mapping[j] + f" (dim {j})")

                axs[0].set_xlim(data_range)
                axs[0].set_ylim(data_range)

                counter += 1

                if do_calculate_2D_marginal_kld:
                    kld_ram, total_var_ram = calculate_2D_marginal_metrics(
                        flow_data[:, [i, j]],
                        ground_truth_data[:, [i, j]],
                        (
                            flow_data_weights.view(-1)
                            if flow_data_weights is not None
                            else None
                        ),
                    )
                    klds_ram.append(kld_ram)
                    total_variations_ram.append(total_var_ram)

                    if report_wandb:
                        wandb.log(
                            {
                                f"KLD_{tag}_2Dmarginal_{i}_{j}": kld_ram,
                                f"TV_{tag}_2Dmarginal_{i}_{j}": total_var_ram,
                            },
                            step=current_i,
                        )
                    else:
                        print(f"KLD_{tag}_2Dmarginal_{i}_{j}: {kld_ram}")
                        print(f"TV_{tag}_2Dmarginal_{i}_{j}: {total_var_ram}")
            else:
                fig, axs = plt.subplots(1, 1, figsize=(12, 10))
                axs = [axs]

            plot_2D_free_energy(
                ground_truth_data[:, i],
                ground_truth_data[:, j],
                ax=axs[counter],
                vmax=marginals_2D_vmax,
                cmap=None,  # Use default
                nbins=100,
                range=[data_range, data_range],
            )
            axs[counter].set_title("Ground truth")

            axs[counter].set_xlabel(index_phi_psi_label_mapping[i] + f" (dim {i})")
            axs[counter].set_ylabel(index_phi_psi_label_mapping[j] + f" (dim {j})")

            axs[counter].set_xlim(data_range)
            axs[counter].set_ylim(data_range)

            plt.tight_layout()

            log_figure(
                tag=f"{tag}_2Dmarginal_{i}_{j}",
                current_i=current_i,
                fig=plt.gcf(),
                write_pickle=True,
                report_wandb=report_wandb,
                output_dir=output_dir,
                dpi=dpi_2D_marginal,
            )

        if do_calculate_2D_marginal_kld and len(klds_ram) > 0 and flow_data is not None:
            mean_kld_ram = np.mean(klds_ram)
            mean_tv_ram = np.mean(total_variations_ram)

            if report_wandb:
                wandb.log(
                    {
                        f"KLD_{tag}_2Dmarginal_mean": mean_kld_ram,
                        f"TV_{tag}_2Dmarginal_mean": mean_tv_ram,
                    },
                    step=current_i,
                )
            else:
                print(f"KLD_{tag}_2Dmarginal_mean: {mean_kld_ram}")
                print(f"TV_{tag}_2Dmarginal_mean: {mean_tv_ram}")
