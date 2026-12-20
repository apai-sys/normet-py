"""World-Model atmospheric counterfactual modeling subpackage."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .benchmarks import benchmark_interaction_sweep, benchmark_world_models
from .jepa import (
    JEPAResult,
    LatentJEPA,
    detect_jepa_events,
    fit_latent_jepa,
    jepa_anomaly_scores,
)

if TYPE_CHECKING:
    from ..causal.latent_scm import JEPASCMResult, jepa_scm, jepa_select_donors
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
from .plotting import plot_jepa_anomalies, plot_rollout, plot_separability_landscape

__all__ = [
    "JEPAResult",
    "JEPASCMResult",
    "LatentJEPA",
    "fit_latent_jepa",
    "jepa_anomaly_scores",
    "detect_jepa_events",
    "jepa_select_donors",
    "jepa_scm",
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
    "plot_jepa_anomalies",
    "benchmark_world_models",
    "benchmark_interaction_sweep",
]

_CAUSAL_COMPAT = frozenset({"JEPASCMResult", "jepa_scm", "jepa_select_donors"})


def __getattr__(name: str) -> Any:
    if name in _CAUSAL_COMPAT:
        from ..causal import latent_scm

        val = getattr(latent_scm, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
