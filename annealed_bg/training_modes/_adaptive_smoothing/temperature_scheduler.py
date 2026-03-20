import math
from abc import ABC, abstractmethod
from typing import Union

from annealed_bg.config.training_modes.adaptive_smoothing import (
    GeometricTemperatureScheduleConfig,
)


def setup_temperature_scheduler(
    cfg: GeometricTemperatureScheduleConfig,
) -> "TemperatureScheduler":
    if isinstance(cfg, GeometricTemperatureScheduleConfig):
        return GeometricTemperatureScheduler(cfg)
    else:
        raise ValueError(
            f"Invalid temperature-schedule config type {type(cfg).__name__}."
        )


class TemperatureScheduler(ABC):
    @abstractmethod
    def get_current_temperature(self, current_i: int) -> float:
        raise NotImplementedError


class CosineTemperatureScheduler(TemperatureScheduler):
    def __init__(self, cfg):
        super().__init__()
        self.initial_temperature = cfg.initial_temperature  # lagrangian multiplier
        self.max_iter = cfg.max_iter
        self.one_after_ratio = cfg.one_after_ratio

    def get_current_temperature(self, current_i: int):
        end_iter = int(self.one_after_ratio * self.max_iter)

        if current_i < end_iter:
            t = (current_i / end_iter) * math.pi  # value between 0 and pi
            interpolation = (math.cos(t) + 1) / 2  # in [0, 1]
            temperature = (
                interpolation * (self.initial_temperature - 1) + 1
            )  # in [1, temperature]
            return temperature
        else:
            return 1.0


class GeometricTemperatureScheduler(TemperatureScheduler):
    """
    Produces a geometric sequence of values between initial_temperature (T_start) and 1.0 (T_end).
    The temperature remains constant at T_start for the first 20% of max_iter.
    Annealing occurs between 20% and 80% of max_iter.
    After 80% of max_iter, temperature remains constant at 1.0.
    """

    def __init__(self, cfg: GeometricTemperatureScheduleConfig):
        super().__init__()
        self.initial_temperature = cfg.initial_temperature
        self.max_iter = cfg.max_iter
        self.start_annealing_ratio = cfg.start_tempering
        self.finish_annealing_ratio = cfg.one_after_ratio

    def get_current_temperature(self, current_i):
        start_iter = int(self.start_annealing_ratio * self.max_iter)
        end_iter = int(self.finish_annealing_ratio * self.max_iter)

        if current_i < start_iter:
            return self.initial_temperature
        elif current_i < end_iter:
            annealing_steps = end_iter - start_iter
            progress = (current_i - start_iter) / annealing_steps
            temperature = (
                self.initial_temperature * (1.0 / self.initial_temperature) ** progress
            )
            return temperature
        else:
            return 1.0
