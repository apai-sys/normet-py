"""Publication-grade diagnostic visualisations for ``normet.world_model``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd

from ..core import _hooks
from .latent_wm import SeparableWorldModel, TrajectoryRolloutResult

__all__ = ["plot_separability_landscape", "plot_rollout"]


def plot_separability_landscape(
    wm: SeparableWorldModel,
    df: pd.DataFrame,
    *,
    species: str | None = None,
    gammas: Sequence[float] | None = None,
    ax: Any | None = None,
) -> tuple[Any, Any]:
    """Plot factual RC-score and interaction rho_lb across shifted-power coordinate gamma."""
    return _hooks.plot_separability_landscape(wm, df, species=species, gammas=gammas, ax=ax)


def plot_rollout(
    rollout: TrajectoryRolloutResult, *, species: str | None = None, ax: Any | None = None
) -> tuple[Any, Any]:
    """Plot actual vs trajectory-level What-If counterfactual rollout with optional uncertainty band."""
    return _hooks.plot_rollout(rollout, species=species, ax=ax)
