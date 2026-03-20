from typing import Literal, Optional, Tuple

import numpy as np
import torch
from fab.sampling_methods.base import Point, create_point, get_intermediate_log_prob
from fab.sampling_methods.transition_operators.base import TransitionOperator
from fab.types_ import Distribution, LogProbFunc

from annealed_bg.training_modes._adaptive_smoothing.dual_optimizer import DualOptimizer

##### Parts of this code are adapted from https://github.com/lollcat/fab-torch #####


class AnnealedImportanceSampler:
    """Runs annealed importance sampling."""

    def __init__(
        self,
        base_distribution: Distribution,
        target_log_prob: LogProbFunc,
        transition_operator: TransitionOperator,
        p_target: bool,
        alpha: Optional[float] = None,
        n_intermediate_distributions: int = 1,
        distribution_spacing_type: Literal["linear", "TR"] = "linear",
        eps_tr: float | None = None,
    ):
        if not p_target:
            assert alpha is not None, "Must specify alpha if AIS target is not p."

        self.base_distribution = base_distribution
        self.target_log_prob = target_log_prob
        self.transition_operator = transition_operator
        self.p_target = p_target
        self.alpha = alpha
        self.n_intermediate_distributions = n_intermediate_distributions
        self.distribution_spacing_type = distribution_spacing_type

        if distribution_spacing_type == "TR":
            assert eps_tr is not None, "eps_tr must be specified for TR spacing."

            self._dual_optimizer = DualOptimizer(
                eps_tr=eps_tr,
                eps_ent=None,
                entropy_constraint="difference",
            )
        else:
            self._dual_optimizer = None

        self._cumulative_eta_ratio = None

    def get_beta(
        self,
        j: int,
        target_log_prob: torch.Tensor,
        current_log_prob: torch.Tensor,
    ) -> float:

        if self.distribution_spacing_type == "linear":
            return np.linspace(0.0, 1.0, self.n_intermediate_distributions + 2)[j]
        elif self.distribution_spacing_type == "TR":
            assert self._cumulative_eta_ratio is not None

            if j != self.n_intermediate_distributions + 1:
                eta_star, lambda_star, _ = self._dual_optimizer.find_best_multipliers(
                    target_log_prob=target_log_prob,
                    model_log_prob=current_log_prob,
                    temperature=1.0,
                )
                self._cumulative_eta_ratio = self._cumulative_eta_ratio * (
                    eta_star / (1 + eta_star + lambda_star)
                )

                return 1.0 - self._cumulative_eta_ratio
            else:
                return 1.0  # Final distribution is the target distribution.
        else:
            raise NotImplementedError("Only linear spacing is currently implemented.")

    def sample_and_log_weights(
        self,
        n_samples: int,
        batch_size: int | None = None,
    ) -> Tuple[Point, torch.Tensor]:

        if self.distribution_spacing_type == "TR":
            assert (
                self.p_target
            ), "TR spacing only works with p_target=True at the moment."

            self._cumulative_eta_ratio = 1.0

        if batch_size is None:
            batch_size = n_samples

        ##### Initial sampling from base distribution #####

        point = None

        for i in range(0, n_samples, batch_size):
            n_samples_batch = min(batch_size, n_samples - i)

            new_x, new_log_q = self.base_distribution.sample_and_log_prob(
                (n_samples_batch,)
            )

            if point is None:
                point = Point(
                    x=torch.empty(
                        (n_samples, *new_x.shape[1:]),
                        dtype=new_x.dtype,
                        device=new_x.device,
                    ),
                    log_q=torch.empty(
                        (n_samples,),
                        dtype=new_log_q.dtype,
                        device=new_log_q.device,
                    ),
                    log_p=torch.empty(
                        (n_samples,),
                        dtype=new_log_q.dtype,
                        device=new_log_q.device,
                    ),
                    grad_log_q=(
                        torch.empty(
                            (n_samples, *new_x.shape[1:]),
                            dtype=new_x.dtype,
                            device=new_x.device,
                        )
                        if self.transition_operator.uses_grad_info
                        else None
                    ),
                    grad_log_p=(
                        torch.empty(
                            (n_samples, *new_x.shape[1:]),
                            dtype=new_x.dtype,
                            device=new_x.device,
                        )
                        if self.transition_operator.uses_grad_info
                        else None
                    ),
                )

            new_point = create_point(
                new_x,
                self.base_distribution.log_prob,
                self.target_log_prob,
                with_grad=self.transition_operator.uses_grad_info,
                log_q_x=new_log_q,
            )
            point[i : i + n_samples_batch] = new_point

        current_log_prob = point.log_q.clone()

        ##### Transition through intermediate distributions #####

        for j in range(1, self.n_intermediate_distributions + 2):
            beta_j = self.get_beta(
                j, target_log_prob=point.log_p, current_log_prob=current_log_prob
            )
            # print("beta:", beta_j)

            for i in range(0, n_samples, batch_size):
                n_samples_batch = min(batch_size, n_samples - i)

                log_prob_p_j = get_intermediate_log_prob(
                    point[i : i + n_samples_batch],
                    beta=beta_j,
                    alpha=self.alpha,
                    p_target=self.p_target,
                )
                current_log_prob[i : i + n_samples_batch] -= log_prob_p_j

            if j == 1:  # Chain init
                point, current_log_prob = self._remove_nan_and_infs(
                    point, current_log_prob, descriptor="chain init"
                )

            if j != self.n_intermediate_distributions + 1:
                # Perform transition
                for i in range(0, n_samples, batch_size):
                    n_samples_batch = min(batch_size, n_samples - i)

                    point[i : i + n_samples_batch] = (
                        self.transition_operator.transition(
                            point[i : i + n_samples_batch], j, beta_j
                        )
                    )

                    current_log_prob[
                        i : i + n_samples_batch
                    ] += get_intermediate_log_prob(
                        point[i : i + n_samples_batch],
                        beta=beta_j,
                        alpha=self.alpha,
                        p_target=self.p_target,
                    )

        log_w = (-1) * current_log_prob

        point, log_w = self._remove_nan_and_infs(point, log_w, descriptor="chain end")

        return point, log_w.detach()

    def _remove_nan_and_infs(
        self,
        point: Point,
        log_w: torch.Tensor,
        descriptor: str = "chain init",
        raise_exception: bool = True,
    ) -> Tuple[Point, torch.Tensor]:
        """Remove any NaN points or log probs / log weights. During the chain initialisation the
        flow can generate Nan/Infs making this function necessary in the first step of AIS. Sometimes
        extreme points may be generated which have NaN probability under the target, which makes
        this function necessary in the final step of AIS."""
        # first remove samples that have inf/nan log w
        valid_indices = (
            ~torch.isinf(point.log_p)
            & ~torch.isnan(point.log_p)
            & ~torch.isinf(point.log_q)
            & ~torch.isnan(point.log_q)
        )
        if torch.sum(valid_indices) == 0:  # no valid indices
            if raise_exception:
                raise Exception(
                    f"No valid points generated in sampling the {descriptor}"
                )
            else:
                print(f"No valid points generated in sampling the {descriptor}")
                return point, log_w
        if valid_indices.all():
            pass
        else:
            print(
                f"{torch.sum(~valid_indices)} nan/inf samples/log-probs/log-weights encountered "
                f"at {descriptor}."
            )
        return point[valid_indices], log_w[valid_indices]
