import warnings
from typing import Callable, List

import torch
from bgflow import BoltzmannGenerator

from annealed_bg.evaluation.metrics import calculate_forward_ESS


def evaluate_metric_batched(
    metric_fn: Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor],
    data: torch.Tensor,
    context_temp: float | None = None,
    filter_invalid: bool = False,
) -> float:
    batch_size_eval = int(2**13)
    n_samples = data.shape[0]
    metric_sum = 0.0

    if context_temp is None:
        context = None
    else:
        context = torch.ones(batch_size_eval, 1, device="cuda") * context_temp

    num_total_invalid = 0
    num_total_valid = 0

    for i in range(0, n_samples, batch_size_eval):
        n_samples_batch = min(batch_size_eval, n_samples - i)
        batch = data[i : i + n_samples_batch]
        batch = batch.cuda()

        with torch.no_grad():
            if context is not None:
                assert batch.shape[0] == context[:n_samples_batch, ...].shape[0]

            metric_values = metric_fn(
                batch,
                context=(
                    context[:n_samples_batch, ...] if context is not None else None
                ),
            )

            invalid_mask = torch.isnan(metric_values) | torch.isinf(metric_values)
            num_invalid = invalid_mask.sum()
            num_total_invalid += num_invalid

            if filter_invalid:
                metric_values = torch.nan_to_num(
                    metric_values, nan=0.0, posinf=0.0, neginf=0.0
                )

            num_valid = metric_values.shape[0] - num_invalid
            num_total_valid += num_valid

            metric_sum += metric_values.mean().cpu().item() * num_valid

    if num_total_invalid > 0:
        warnings.warn(
            f"{num_total_invalid}/{n_samples} were invalid (nan, -inf, +inf) and filtered out from metric computation"
        )
    metric_sum /= num_total_valid
    return metric_sum


def evaluate_forward_ESS_batched(
    generator: BoltzmannGenerator,
    temp: float,
    val_data_cart: torch.Tensor,
    clip_fractions: List[float | None] = [None, 1e-3, 1e-4],
) -> dict[float | None, float]:
    eval_batch_size = int(2**12)
    context = torch.ones(eval_batch_size, 1, device="cuda") * temp

    log_ws = torch.empty((val_data_cart.shape[0],))

    for i in range(0, val_data_cart.shape[0], eval_batch_size):
        n_samples_batch = min(eval_batch_size, val_data_cart.shape[0] - i)
        batch = val_data_cart[i : i + n_samples_batch]
        batch = batch.cuda()

        with torch.no_grad():
            log_q = -generator.energy(batch, context=context[:n_samples_batch, ...])
            log_p = -generator._target.energy(batch, temperature=temp)

            log_ws[i : i + n_samples_batch] = (log_p - log_q).cpu().squeeze()

    all_ESS = {}
    for clip_fraction in clip_fractions:

        current_log_ws = log_ws.clone()
        if clip_fraction is not None:
            k = int(clip_fraction * val_data_cart.shape[0])
            clip_value = torch.min(torch.topk(current_log_ws, k).values)
            current_log_ws[current_log_ws > clip_value] = clip_value

        forward_ESS = calculate_forward_ESS(current_log_ws).item()

        all_ESS[clip_fraction] = forward_ESS

    return all_ESS
