from typing import Annotated, Literal, Optional, Union

from pydantic import ConfigDict, Field, PositiveFloat, PositiveInt, StrictBool

from annealed_bg.config.training_modes.base import TrainingModeConfig


class GeometricTemperatureScheduleConfig(TrainingModeConfig):
    model_config = ConfigDict(extra="forbid")
    strategy: Literal["geometric"]

    initial_temperature: Annotated[float, Field(ge=1.0)]
    max_iter: PositiveInt
    start_tempering: Annotated[float, Field(ge=0.0, le=1.0)]
    one_after_ratio: Annotated[float, Field(ge=0.0, le=1.0)]


class AdaptiveSmoothingConfig(TrainingModeConfig):
    mode_name: Literal["adaptive_smoothing"]
    iterations_per_step: PositiveInt
    n_samples_per_step: PositiveInt
    base_temp: PositiveFloat

    eps_tr: Optional[PositiveFloat]
    eps_ent: Optional[float] = None

    temperature_schedule: Union[Union[GeometricTemperatureScheduleConfig]] = Field(
        discriminator="strategy"
    )
