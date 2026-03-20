import copy
import os
import pickle
import time
from typing import List, Tuple

import torch
import torch.nn.functional as F
import wandb
from bgflow import BoltzmannGenerator

from annealed_bg.systems.base import System
from annealed_bg.systems.molecular.system import MolecularSystem
from annealed_bg.config.training_modes.adaptive_smoothing import AdaptiveSmoothingConfig
from annealed_bg.training_modes._adaptive_smoothing.metric_eval import MetricEval
from annealed_bg.training_modes.base import TrainingMode

from ._adaptive_smoothing.constants import WandbConstants
from ._adaptive_smoothing.dual_optimizer import DualOptimizer
from ._adaptive_smoothing.sample_buffer import SampleBuffer
from ._adaptive_smoothing.temperature_scheduler import setup_temperature_scheduler


class AdaptiveSmoothingTrainingMode(TrainingMode):
    def __init__(
        self,
        config: AdaptiveSmoothingConfig,
        system: System,
        generator: BoltzmannGenerator,
        batch_size: int,
        optimizer: torch.optim.Optimizer,
        main_temp: float,
        cart_dims: int,
    ):
        TrainingMode.__init__(self)

        self._energy_calls_counter = 0

        self.generator = generator
        self.optimizer = optimizer

        self._config = config

        self.batch_size = batch_size
        self.state_dim = cart_dims  # dimensionality of state x

        self._main_temp = main_temp

        self._sample_buffer: SampleBuffer = SampleBuffer(self.state_dim, self.config)
        self._temperature_schedule = setup_temperature_scheduler(
            config.temperature_schedule
        )
        self._dual_optimizer = DualOptimizer(
            eps_tr=self.config.eps_tr,
            eps_ent=self.config.eps_ent,
            entropy_constraint="difference",
        )

        self._metric_eval = MetricEval()

    @property
    def config(self) -> AdaptiveSmoothingConfig:
        """
        Configuration object for the training mode.
        """
        return self._config

    @property
    def main_temp(self) -> float:
        return self._main_temp

    @property
    def energy_calls_counter(self) -> int:
        """
        NO. target energy calls so far.
        """
        return self._energy_calls_counter

    @property
    def needs_samples(self):
        """
        Whether the training mode needs samples from the target distribution to calculate the loss.
        """
        return False

    @property
    def only_determine_permutation_once(self) -> bool:
        """
        If config.evaluation.apply_cart_permutation_to_ground_truth_datasets is True, this flag
        determines whether the permutation should be determined only once in the beginning of training.
        """
        # We usually use a pretrained checkpoint at "main_temp" when running in the reweighting training mode.
        # Therefore, the permutation will not change during training.
        return True

    @property
    def eval_sampling_T_pairs(self) -> List[Tuple[float | None, float | None]]:
        """
        Default temperature pairs to evaluate when sampling from the generator.
        List of (temperature to sample at (None means no temperature-conditioning), temperature to reweight to (None means no reweighting)).
        """
        return [
            (None, None),
            (self.config.base_temp, None),
            (None, self.config.base_temp),  # Reweighting to the lowest temperature
        ]

    @property
    def eval_NLL_Ts(self) -> List[float]:
        """
        Temperatures to evaluate the NLL at.
        """
        return list(set([self.main_temp, self.config.base_temp]))

    def save(self, dir_path: str):
        main_state = {
            "buffer": self._sample_buffer,
            "temperature_schedule": self._temperature_schedule,
            "dual_optimizer": self._dual_optimizer,
            "metric_eval": self._metric_eval,
            "energy_calls_counter": self._energy_calls_counter,
        }
        with open(os.path.join(dir_path, "main_state.pickle"), "wb") as f:
            pickle.dump(main_state, f)
        print(f"Saved state {set(main_state.keys())}")

    def load(self, dir_path: str):
        with open(os.path.join(dir_path, "main_state.pickle"), "rb") as f:
            main_state: dict = pickle.load(f)

        print(f"Loaded state {set(main_state.keys())}")

        self._sample_buffer = main_state["buffer"]
        self._temperature_schedule = main_state["temperature_schedule"]
        self._dual_optimizer = main_state["dual_optimizer"]
        self._metric_eval = main_state["metric_eval"]
        self._energy_calls_counter = main_state["energy_calls_counter"]
        print("Finished loading")

    def _prepare_for_next_intermediate(self, current_i: int):
        """
        Samples a new dataset and computes a new temperature (1 + eta_star)
        from the samples and the target using the dual obtained from the trust region objective.
        """

        logging_dict = {}

        start_time = time.time()
        total_nan = self._sample_buffer.resample(self.generator)
        end_time = time.time()
        sample_buffer_time = end_time - start_time
        logging_dict[f"{WandbConstants.DEBUG}/sample_buffer_time"] = sample_buffer_time
        logging_dict[f"{WandbConstants.ALGORITHM_INTERNALS}/total_NaN"] = total_nan

        _, new_model_log_prob, new_target_log_prob = self._sample_buffer.get_data()

        temperature = self._temperature_schedule.get_current_temperature(current_i)

        start_time = time.time()
        eta_star, lambda_star, dual_logs = self._dual_optimizer.find_best_multipliers(
            new_target_log_prob, new_model_log_prob, temperature
        )
        logging_dict.update(dual_logs)
        end_time = time.time()
        dual_opt_time = end_time - start_time
        logging_dict[f"{WandbConstants.DEBUG}/dual_opt_time"] = dual_opt_time

        self._sample_buffer.set_multipliers(
            eta_star=eta_star,
            lambda_star=lambda_star,
            temperature=temperature,
        )

        start_time = time.time()
        unnormalized_log_importance_weights = (
            self._sample_buffer.get_unnormalized_log_importance_weights(
                new_target_log_prob, new_model_log_prob
            )
        )

        self._metric_eval.update(
            logging_dict,
            eta_star,
            lambda_star,
            temperature,
            unnormalized_log_importance_weights,
            new_target_log_prob,
            new_model_log_prob,
        )
        end_time = time.time()
        metrics_compute_time = end_time - start_time
        logging_dict[f"{WandbConstants.DEBUG}/metrics_compute_time"] = (
            metrics_compute_time
        )

        self._energy_calls_counter += self.config.n_samples_per_step

        self._sample_buffer.apply_importance_weight_strategy()

        return logging_dict

    def calculate_loss(
        self, current_i: int | None = None, batch: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict]:
        """Calculate the loss for the current iteration.

        Args:
            current_i (int): Current training iteration.
            batch (torch.Tensor, optional): Batch of samples. Defaults to None.

        Returns:
            tuple[torch.Tensor, dict]: Loss value and additional metrics.
        """

        additional_metrics = {}

        if current_i % self.config.iterations_per_step == 0:
            # Sample a new dataset and compute temperature (from eta_star)
            start_time = time.time()
            logging_dict = self._prepare_for_next_intermediate(current_i)
            end_time = time.time()
            total_prepare_time = end_time - start_time
            logging_dict[f"{WandbConstants.DEBUG}/total_prepare_time"] = (
                total_prepare_time
            )
            wandb.log(logging_dict)

        log_importance_weights, samples, _, _ = self._sample_buffer.sample(
            self.batch_size
        )

        model_log_prob: torch.Tensor = -self.generator.energy(samples)
        loss = -(log_importance_weights.exp() * model_log_prob).sum()

        return loss, additional_metrics
