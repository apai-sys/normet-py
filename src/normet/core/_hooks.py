"""Callback contracts bound once by the package initializer."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

predict_fn: Callable[..., np.ndarray]
train_fn: Callable[..., object]
run_stats: Callable[..., pd.DataFrame]
scm_fit: Callable[[pd.DataFrame, pd.Timestamp], dict[str, float]]
build_cli: Callable[[], Any]
plot_effect_with_bands: Callable[..., Any]
plot_uncertainty_bands: Callable[..., Any]
plot_event_study: Callable[..., Any]
plot_embedding_diagnostics: Callable[..., Any]
plot_uncertainty: Callable[..., Any]
plot_rollout: Callable[..., tuple[Any, Any]]
plot_separability_landscape: Callable[..., tuple[Any, Any]]
plot_policy_placebo_audit: Callable[..., Any]
detect_events: Callable[..., pd.DataFrame]
screen_donor_transport: Callable[..., pd.DataFrame]
