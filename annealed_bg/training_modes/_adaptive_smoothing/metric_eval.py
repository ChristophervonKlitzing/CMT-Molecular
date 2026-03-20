import time

import numpy as np
import torch

from .constants import WandbConstants


def _compute_reverse_ess(log_weights: torch.Tensor):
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
    return ess


def _compute_model_entropy(model_log_prob: torch.Tensor):
    # -E_q[log q(x)]
    return -model_log_prob.mean()


def _compute_q_star_logZ(log_importance_weights: torch.Tensor):
    log_num_samples = torch.tensor(log_importance_weights.shape[0]).log()
    return log_importance_weights.logsumexp(0) - log_num_samples


def _compute_target_logZ(target_log_prob: torch.Tensor, model_log_prob: torch.Tensor):
    # int p(x) dx = E_q[p(x)/q(x)]
    log_num_samples = torch.tensor(target_log_prob.shape[0]).log()
    return (target_log_prob - model_log_prob).logsumexp(0) - log_num_samples


def _compute_kl_difference(
    unnormalized_log_importance_weights: torch.Tensor, q_star_logZ: float
):
    # kl(q_star|q_bar) = E_q_bar[ q_star(x)/q_bar(x) log (q_star(x) / q_bar(x)) ]
    log_importance_weights = unnormalized_log_importance_weights - q_star_logZ
    kl = (log_importance_weights.exp() * log_importance_weights).mean()
    return kl


def _compute_interm_entropy(
    unnormalized_log_importance_weights: torch.Tensor,
    q_star_logZ: float,
    model_log_prob: torch.Tensor,
):
    # H(q_star) = -E_q_star[q_star(x)log q_star(x)] = -E_q_bar[ q_star(x) / q_bar(x) log q_star(x)]
    log_importance_weights = (
        unnormalized_log_importance_weights - q_star_logZ
    )  # log q_star(x)/q_bar(x)
    interm_log_prob = log_importance_weights + model_log_prob
    entropy = -(log_importance_weights.exp() * interm_log_prob).mean()
    return entropy


def _compute_alpha_div(
    target_log_prob: torch.Tensor,
    model_log_prob: torch.Tensor,
    alpha: float,
    unnormalized_log_importance_weights: torch.Tensor,
):
    logN: float = np.log(target_log_prob.shape[0])

    print(
        "Maximum unnormalized log importance weight:",
        unnormalized_log_importance_weights.max(),
    )

    # Remove maximum to make the following normalization more stable
    unnormalized_log_importance_weights = (
        unnormalized_log_importance_weights - unnormalized_log_importance_weights.max()
    )

    intermediate_log_prob = unnormalized_log_importance_weights + model_log_prob

    # normalize
    logZ_interm = torch.logsumexp(unnormalized_log_importance_weights, dim=0) - logN
    intermediate_log_prob = intermediate_log_prob - logZ_interm

    log_integral_values = (1.0 - alpha) * (intermediate_log_prob - model_log_prob)
    log_integral = torch.logsumexp(log_integral_values, dim=0) - logN

    alpha_div = (log_integral.exp() - 1) / (alpha * (alpha - 1))
    return alpha_div


class MetricEval:
    def __init__(self):
        self._cumulative_eta_ratio = 1.0
        self._prev_model_entropy = None

    def update(
        self,
        logging_dict: dict,
        eta_star: float,
        lambda_star: float,
        temperature: float,
        unnormalized_log_importance_weights: torch.Tensor,
        target_log_prob: torch.Tensor,
        model_log_prob: torch.Tensor,
    ):
        """
        Updates the given logging_dict in-place with several additional metrics
        """
        self._cumulative_eta_ratio = self._cumulative_eta_ratio * (
            eta_star / (1 + eta_star + lambda_star)
        )

        start_time = time.time()
        iw_ess = _compute_reverse_ess(unnormalized_log_importance_weights)
        model_entropy = _compute_model_entropy(model_log_prob)
        q_star_logZ = _compute_q_star_logZ(unnormalized_log_importance_weights)
        target_logZ = _compute_target_logZ(target_log_prob, model_log_prob)
        kl_difference = _compute_kl_difference(
            unnormalized_log_importance_weights, q_star_logZ
        )

        interm_entropy = _compute_interm_entropy(
            unnormalized_log_importance_weights, q_star_logZ, model_log_prob
        )
        interm_entropy_difference = model_entropy - interm_entropy

        metrics = {
            f"{WandbConstants.ALGORITHM_INTERNALS}/eta_star": eta_star,
            f"{WandbConstants.ALGORITHM_INTERNALS}/lambda_star": lambda_star,
            f"{WandbConstants.ALGORITHM_INTERNALS}/cumulative_eta_ratio": self._cumulative_eta_ratio,
            f"{WandbConstants.ALGORITHM_INTERNALS}/temperature": temperature,
            f"{WandbConstants.ALGORITHM_INTERNALS}/iw_ess": iw_ess,
            f"{WandbConstants.ALGORITHM_INTERNALS}/model_entropy": model_entropy,
            f"{WandbConstants.ALGORITHM_INTERNALS}/interm_entropy": interm_entropy,
            f"{WandbConstants.ALGORITHM_INTERNALS}/interm_entropy_difference": interm_entropy_difference,
            f"{WandbConstants.ALGORITHM_INTERNALS}/intermediate_logZ": q_star_logZ,
            f"{WandbConstants.ALGORITHM_INTERNALS}/target_logZ": target_logZ,
            f"{WandbConstants.ALGORITHM_INTERNALS}/kl_difference": kl_difference,
        }

        # Compute entropy difference between model approximations
        if self._prev_model_entropy is not None:
            entropy_difference = self._prev_model_entropy - model_entropy
            metrics[
                f"{WandbConstants.ALGORITHM_INTERNALS}/model_entropy_difference"
            ] = entropy_difference
        self._prev_model_entropy = model_entropy

        # Finished computing metrics
        end_time = time.time()
        metrics_compute_time = end_time - start_time
        logging_dict[f"{WandbConstants.DEBUG}/metrics_compute_time"] = (
            metrics_compute_time
        )

        logging_dict.update(metrics)
