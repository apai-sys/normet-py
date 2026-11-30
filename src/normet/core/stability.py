"""API stability classification for :mod:`normet` modules and entry points.

Distinguishes production-stable scientific workflows from research /
experimental prototypes so callers, documentation, and UI layers can surface
appropriate maturity expectations without breaking existing imports.
"""

from __future__ import annotations

from typing import Literal

StabilityTier = Literal["stable", "experimental"]

MODULE_STABILITY: dict[str, StabilityTier] = {
    "normet.analysis.normalise": "stable",
    "normet.analysis.decomposition": "stable",
    "normet.analysis.trend": "stable",
    "normet.analysis.transport": "stable",
    "normet.analysis.chemistry": "stable",
    "normet.analysis.diagnostics": "stable",
    "normet.analysis.uncertainty": "stable",
    "normet.analysis.verification": "stable",
    "normet.analysis.rolling": "stable",
    "normet.causal.inference": "stable",
    "normet.causal.deweathered": "stable",
    "normet.causal.bands": "stable",
    "normet.pipeline.do_all": "stable",
    "normet.world_model.latent_wm": "experimental",
    "normet.world_model.jepa": "experimental",
    "normet.foundation.in_context": "experimental",
    "normet.foundation.calibration": "experimental",
    "normet.counterfactual.harmonic": "experimental",
}

API_GROUPS: dict[str, tuple[str, ...]] = {
    "core_normalisation": ("normalise", "do_all", "decompose", "rolling"),
    "trend_and_transport": ("theil_sen", "gridded_receptor_model", "cluster_trajectories"),
    "causal_inference": ("run_scm", "conformal_inference", "deweathered_scm"),
    "experimental_engines": (
        "SeparableWorldModel",
        "normalise_in_context",
        "jepa_select_donors",
    ),
}

__all__ = [
    "API_GROUPS",
    "MODULE_STABILITY",
    "StabilityTier",
    "get_api_stability",
    "list_apis_by_stability",
]


def get_api_stability(module_name: str) -> StabilityTier | None:
    """Return ``'stable'`` or ``'experimental'`` for a registered module, else ``None``."""
    return MODULE_STABILITY.get(module_name)


def list_apis_by_stability(tier: StabilityTier) -> list[str]:
    """Return sorted module names belonging to ``tier``."""
    if tier not in ("stable", "experimental"):
        raise ValueError(f"Unknown stability tier {tier!r}; expected 'stable' or 'experimental'.")
    return sorted(mod for mod, t in MODULE_STABILITY.items() if t == tier)
