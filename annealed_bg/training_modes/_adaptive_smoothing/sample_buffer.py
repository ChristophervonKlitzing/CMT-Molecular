import math
import time
from typing import Literal, Optional
import gc

import numpy as np
import torch
import wandb
from bgflow import BoltzmannGenerator

from annealed_bg.config.training_modes.adaptive_smoothing import AdaptiveSmoothingConfig

from .constants import WandbConstants


class SampleBuffer:
    def __init__(self, dim: int, config: AdaptiveSmoothingConfig):
        self._dim = dim
        self._config = config
        self._call_counter = 0

        max_n_samples = config.n_samples_per_step

        self._model_sample_buffer: torch.Tensor = torch.empty(
            (max_n_samples, dim), device="cuda"
        )
        self._target_log_prob_buffer: torch.Tensor = torch.empty(
            (max_n_samples, 1), device="cuda"
        )
        self._model_log_prob_buffer: torch.Tensor = torch.empty(
            (max_n_samples, 1), device="cuda"
        )
        self._n_total_samples: int = 0

        self._eta_star: Optional[float] = None
        self._lambda_star: Optional[float] = None
        self._temperature: Optional[float] = None
        self._logZ_intermediate: Optional[float] = None

        # Determines the current position for mini-batch sampling
        self._current_index = 0

    def _sample_buffer_batchwise(self, generator: BoltzmannGenerator):
        n_samples = self._config.n_samples_per_step
        max_samples = int(2**12)

        model_samples: torch.Tensor
        model_energy: torch.Tensor

        model_sample_buffer_view = self._model_sample_buffer
        target_log_prob_buffer_view = self._target_log_prob_buffer
        model_log_prob_buffer_view = self._model_log_prob_buffer

        total_nan = 0
        num_valid_samples = 0
        with torch.no_grad():
            for i in range(0, n_samples, max_samples):
                # batch_size takes max_samples except potentially in the
                # last iteration to not over-fill the buffer.
                batch_size = min(max_samples, n_samples - num_valid_samples)

                model_samples, model_energy = generator.sample(
                    batch_size, with_energy=True
                )
                model_log_prob = -model_energy

                target_energy: torch.Tensor = generator._target.energy(
                    model_samples, temperature=self._config.base_temp
                )
                target_log_prob = -target_energy

                # Move batch to buffer
                nan_mask = target_log_prob.isnan().squeeze(1)
                num_nan = int(nan_mask.sum().item())

                if num_nan == batch_size:
                    continue  # skip bad batch entirely

                valid_mask = ~nan_mask

                # Filter out nan
                model_samples = model_samples[valid_mask]
                model_log_prob = model_log_prob[valid_mask]
                target_log_prob = target_log_prob[valid_mask]

                # Adjust actual batch-size (filtered out NaNs)
                batch_size = batch_size - num_nan

                # Write to large buffer
                model_sample_buffer_view[
                    num_valid_samples : num_valid_samples + batch_size
                ] = model_samples
                model_log_prob_buffer_view[
                    num_valid_samples : num_valid_samples + batch_size
                ] = model_log_prob
                target_log_prob_buffer_view[
                    num_valid_samples : num_valid_samples + batch_size
                ] = target_log_prob

                total_nan += num_nan
                num_valid_samples += batch_size

        self._n_total_samples = num_valid_samples  # number of valid samples
        return total_nan

    def _estimate_logZ_intermediate(self):
        with torch.no_grad():
            _, model_log_prob, target_log_prob = self.get_data()
            log_iw = self.get_unnormalized_log_importance_weights(
                target_log_prob=target_log_prob,
                model_log_prob=model_log_prob,
            ).flatten()
            logN = torch.tensor(log_iw.shape[0]).log()
            return log_iw.logsumexp(dim=0) - logN

    def resample(self, generator: BoltzmannGenerator):
        """
        Sample/populate buffer with new samples and return only the new samples/log-probs
        """
        self._call_counter += 1

        # Creates new samples, which are put after the reused samples.
        # Also sets 'self._n_total_samples'
        total_nan = self._sample_buffer_batchwise(generator)

        if (self._call_counter % 10) == 0:
            gc.collect()
            torch.cuda.empty_cache()

        return total_nan

    def set_multipliers(self, eta_star: float, lambda_star: float, temperature: float):
        """
        Arguments:
            - eta_star: The KL/trust-region multiplier
            - lambda_star: The entropy multiplier
            - target_temperature: The temperature of the target (p^{1/T})
        """
        self._eta_star = eta_star
        self._lambda_star = lambda_star
        self._temperature = temperature

    def apply_importance_weight_strategy(self):
        self._logZ_intermediate = self._estimate_logZ_intermediate()
        print("logZ intermediate estimate", self._logZ_intermediate)

    def get_data(self):
        """
        Returns the model-samples, model-log-prob and target-log-prob.

        Allowed are three different modes:
            all: Returns all data (reused + newly sampled)
            new: Returns only the newly sampled data (only allowed before permuting!)
            reused: Returns only the reused data (only allowed before permuting!)
        """
        start = 0
        end = self.size()

        model_samples = self._model_sample_buffer[start:end]
        model_log_prob = self._model_log_prob_buffer[start:end]
        target_log_prob = self._target_log_prob_buffer[start:end]
        return model_samples, model_log_prob, target_log_prob

    def size(self):
        return self._n_total_samples

    def capacity(self):
        return self._model_sample_buffer.shape[0]

    def permute(self):
        permutation = torch.randperm(self.size())

        model_samples, model_log_prob, target_log_prob = self.get_data()

        new_model_samples = model_samples[permutation]
        new_target_log_prob = target_log_prob[permutation]
        new_model_log_prob = model_log_prob[permutation]

        size = model_samples.shape[0]
        self._model_sample_buffer[:size] = new_model_samples
        self._target_log_prob_buffer[:size] = new_target_log_prob
        self._model_log_prob_buffer[:size] = new_model_log_prob
        self._current_index = 0

    def get_unnormalized_log_importance_weights(
        self, target_log_prob: torch.Tensor, model_log_prob: torch.Tensor
    ):
        return (
            target_log_prob / self._temperature
            - model_log_prob * (1 + self._lambda_star)
        ) / (1 + self._eta_star + self._lambda_star)

    def get_unnormalized_intermediate_log_prob(
        self, target_log_prob: torch.Tensor, model_log_prob: torch.Tensor
    ) -> torch.Tensor:

        eta_star = self._eta_star
        lam_star = self._lambda_star

        model_scale = eta_star / (1 + eta_star + lam_star)
        target_scale = 1 / (self._temperature * (1 + eta_star + lam_star))
        intermediate_log_prob = (
            model_scale * model_log_prob + target_scale * target_log_prob
        )
        return intermediate_log_prob

    def sample(self, n_samples: int):

        if n_samples + self._current_index > self.size():
            start_time = time.time()
            self.permute()
            end_time = time.time()
            permute_time = end_time - start_time
            wandb.log({f"{WandbConstants.DEBUG}/permute_time": permute_time})

        all_model_samples, all_model_log_prob, all_target_log_prob = self.get_data()
        model_samples = all_model_samples[
            self._current_index : self._current_index + n_samples
        ]
        target_log_prob = all_target_log_prob[
            self._current_index : self._current_index + n_samples
        ]
        model_log_prob = all_model_log_prob[
            self._current_index : self._current_index + n_samples
        ]
        self._current_index += n_samples

        unnormalized_log_importance_weights = (
            self.get_unnormalized_log_importance_weights(
                target_log_prob, model_log_prob
            )
        )
        log_importance_weights = unnormalized_log_importance_weights - torch.logsumexp(
            unnormalized_log_importance_weights, 0
        )

        # detach just in case
        return (
            log_importance_weights.detach(),
            model_samples.detach(),
            target_log_prob.detach(),
            model_log_prob.detach(),
        )
