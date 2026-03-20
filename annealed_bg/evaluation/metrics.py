import numpy as np
import torch
import torch.nn.functional as F


def calculate_2D_marginal_metrics(
    flow_data: torch.Tensor,
    ground_truth_data: torch.Tensor,
    flow_data_weights: torch.Tensor | None = None,
) -> float:
    """Calculate the forward KLD between the 2D marginal of the ground truth and the flow data."""

    assert len(flow_data.shape) == 2 and flow_data.shape[1] == 2
    assert len(ground_truth_data.shape) == 2 and ground_truth_data.shape[1] == 2
    if flow_data_weights is not None:
        assert (
            len(flow_data_weights.shape) == 1
            and flow_data_weights.shape[0] == flow_data.shape[0]
        )
        flow_data_weights = flow_data_weights / torch.sum(flow_data_weights)

    # We try to follow Midgley et al. (2023) as closely as possible:

    nbins_ram = 100
    eps_ram = 1e-10

    hist_ram_ground_truth: np.ndarray = np.histogram2d(
        ground_truth_data[:, 0].numpy() * 2 * np.pi,
        ground_truth_data[:, 1].numpy() * 2 * np.pi,
        nbins_ram,
        range=[[0, 2 * np.pi], [0, 2 * np.pi]],
        density=True,
    )[0]
    hist_ram_flow: np.ndarray = np.histogram2d(
        flow_data[:, 0].numpy() * 2 * np.pi,
        flow_data[:, 1].numpy() * 2 * np.pi,
        nbins_ram,
        range=[[0, 2 * np.pi], [0, 2 * np.pi]],
        density=True,
        weights=(flow_data_weights.numpy() if flow_data_weights is not None else None),
    )[0]

    kld_ram = (
        np.sum(
            hist_ram_ground_truth
            * np.log((hist_ram_ground_truth + eps_ram) / (hist_ram_flow + eps_ram))
        )
        * (2 * np.pi / nbins_ram) ** 2  # To get the properly normalized integral / KLD
    )

    total_variation_ram = (
        0.5
        * np.sum(np.abs(hist_ram_ground_truth - hist_ram_flow))
        * ((2 * np.pi / nbins_ram) ** 2)
    )

    return kld_ram, total_variation_ram


def calculate_2D_grid_metrics(
    flow_data: torch.Tensor,
    ground_truth_data: torch.Tensor,
    flow_data_weights: torch.Tensor | None = None,
) -> tuple[float, float]:
    """Calculate the forward KLD and TV between 2D distributions on a grid.

    The grid range is determined by the ground truth data. Flow samples outside
    this range still contribute to the normalization of the flow histogram.

    Args:
        flow_data: Flow samples of shape (N, 2).
        ground_truth_data: Ground truth samples of shape (M, 2).
        flow_data_weights: Optional weights for flow samples of shape (N,).

    Returns:
        Tuple of (forward_kld, total_variation).
    """
    assert len(flow_data.shape) == 2 and flow_data.shape[1] == 2
    assert len(ground_truth_data.shape) == 2 and ground_truth_data.shape[1] == 2

    if flow_data_weights is not None:
        assert (
            len(flow_data_weights.shape) == 1
            and flow_data_weights.shape[0] == flow_data.shape[0]
        )
        weights_np = flow_data_weights.numpy()
        weights_np = weights_np / np.sum(weights_np)
    else:
        weights_np = None

    nbins = 100
    eps = 1e-10

    # Determine range from ground truth data
    gt_np = ground_truth_data.numpy()
    x_min, x_max = gt_np[:, 0].min(), gt_np[:, 0].max()
    y_min, y_max = gt_np[:, 1].min(), gt_np[:, 1].max()

    # Add small padding to ensure all ground truth points fall within bins
    x_padding = (x_max - x_min) * 0.01
    y_padding = (y_max - y_min) * 0.01
    x_min -= x_padding
    x_max += x_padding
    y_min -= y_padding
    y_max += y_padding

    bin_area = ((x_max - x_min) / nbins) * ((y_max - y_min) / nbins)  # Area of each bin

    # Ground truth histogram (density=True normalizes to integrate to 1)
    hist_ground_truth: np.ndarray = np.histogram2d(
        gt_np[:, 0],
        gt_np[:, 1],
        nbins,
        range=[[x_min, x_max], [y_min, y_max]],
        density=True,
    )[0]

    # For the flow histogram, we need to handle samples outside the grid range carefully.
    # We compute a non-normalized histogram first, then normalize manually to ensure
    # all samples (including those outside the range) contribute to normalization.
    # From numpy docs: "If density is False, the values of the returned histogram are
    # equal to the sum of the weights belonging to the samples falling into each bin."

    flow_np = flow_data.numpy()
    hist_flow_counts: np.ndarray = np.histogram2d(
        flow_np[:, 0],
        flow_np[:, 1],
        nbins,
        range=[[x_min, x_max], [y_min, y_max]],
        weights=weights_np,
        density=False,
    )[0]

    # Normalize: divide by total weight (or count) and by bin area to get density
    if weights_np is not None:
        total_weight = np.sum(weights_np)
    else:
        total_weight = flow_np.shape[0]

    hist_flow = hist_flow_counts / (total_weight * bin_area)

    # Forward KLD: KL(ground_truth || flow)
    kld = (
        np.sum(
            hist_ground_truth * np.log((hist_ground_truth + eps) / (hist_flow + eps))
        )
        * bin_area  # Integrate over the grid
    )

    # Total variation distance
    total_variation = 0.5 * np.sum(np.abs(hist_ground_truth - hist_flow)) * bin_area

    return kld, total_variation


def calculate_reverse_ESS(
    log_weights: torch.Tensor,
    clipping_fraction: float | None = 1.0e-4,
    discard_instead_of_clipping: bool = False,
) -> float:
    log_weights_copy = log_weights.clone()
    assert len(log_weights_copy.shape) == 1

    if clipping_fraction is not None:
        k = int(log_weights_copy.shape[0] * clipping_fraction)
        if k > 1:
            clip_value = torch.min(torch.topk(log_weights_copy, k).values)

            if not discard_instead_of_clipping:
                log_weights_copy[log_weights_copy > clip_value] = clip_value
            else:
                log_weights_copy = log_weights_copy[log_weights_copy < clip_value]

    normalized_weights = F.softmax(log_weights_copy, dim=0)
    ESS = 1 / torch.sum(normalized_weights**2) / normalized_weights.shape[0]

    return ESS.item()


def calculate_reverse_ESS_unclipped(log_weights: torch.Tensor) -> float:
    num_eval_samples = log_weights.shape[0]

    # Subtract the maximum log weight for numerical stability
    max_log_weight = torch.max(log_weights)
    stable_log_weights = log_weights - max_log_weight

    # Compute the importance weights in a numerically stable way
    is_weights = torch.exp(stable_log_weights)

    # Compute the sums needed for ESS
    sum_is_weights = torch.sum(is_weights)
    sum_is_weights_squared = torch.sum(is_weights**2)

    # Calculate the effective sample size (ESS)
    ess = (sum_is_weights**2) / (num_eval_samples * sum_is_weights_squared)
    return ess.item()


# Source: https://github.com/lollcat/se3-augmented-coupling-flows
def calculate_forward_ESS(log_w: torch.Tensor) -> torch.Tensor:
    log_z_inv = torch.logsumexp(-log_w, dim=0) - np.log(log_w.shape[0])
    log_z_expectation_p_over_q = torch.logsumexp(log_w, dim=0) - np.log(log_w.shape[0])
    log_forward_ess = -log_z_inv - log_z_expectation_p_over_q
    forward_ess = torch.exp(log_forward_ess)
    return forward_ess


def calculate_elbo(
    log_weights: torch.Tensor, clipping_fraction: float | None = 1.0e-4
) -> float:
    log_weights_copy = log_weights.clone()
    assert len(log_weights_copy.shape) == 1

    if clipping_fraction is not None:
        k = int(log_weights_copy.shape[0] * clipping_fraction)
        if k > 1:
            clip_value = torch.max(
                torch.topk(log_weights_copy, k, largest=False).values
            )
            log_weights_copy[log_weights_copy < clip_value] = clip_value

            print("logw clip-value:", clip_value)

    elbo = log_weights.mean().item()
    elbo_clipped = log_weights_copy.mean().item()
    print(
        f"log_weights_clipped min={log_weights_copy.min()} max={log_weights_copy.max()} mean={elbo_clipped}, std={log_weights_copy.std()}"
    )
    return elbo, elbo_clipped


def calculate_target_logZ(log_weights: torch.Tensor):
    target_logZ = (
        torch.logsumexp(log_weights, dim=0) - torch.tensor(log_weights.shape[0]).log()
    )
    return target_logZ.detach().cpu().item()
