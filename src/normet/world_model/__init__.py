"""World-Model atmospheric counterfactual modeling subpackage."""

from __future__ import annotations

from .benchmarks import benchmark_interaction_sweep, benchmark_world_models
from .latent_wm import (
    SeparableWorldModel,
    TrajectoryRolloutResult,
    WorldModelConfig,
    WorldModelNormaliseResult,
    fit_world_model,
)
from .multisite import (
    MultisiteDecompositionResult,
    MultisiteWorldModel,
    fit_multisite_world_model,
    regional_contribution_from_inversion,
)
from .plotting import plot_rollout, plot_separability_landscape
from .shock_ssm import ShockSSMConfig, ShockSSMResult, ShockSSMWorldModel

__all__ = [
    "WorldModelConfig",
    "WorldModelNormaliseResult",
    "TrajectoryRolloutResult",
    "SeparableWorldModel",
    "fit_world_model",
    "MultisiteDecompositionResult",
    "MultisiteWorldModel",
    "fit_multisite_world_model",
    "regional_contribution_from_inversion",
    "plot_separability_landscape",
    "plot_rollout",
    "benchmark_world_models",
    "benchmark_interaction_sweep",
    "ShockSSMConfig",
    "ShockSSMResult",
    "ShockSSMWorldModel",
]
