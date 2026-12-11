"""API stability classification for :mod:`normet` modules and entry points."""

from __future__ import annotations

from typing import Literal

StabilityTier = Literal["stable", "experimental"]

_STABLE_MODULES = (
    "normet.analysis.normalise",
    "normet.analysis.decomposition",
    "normet.analysis.trend",
    "normet.analysis.transport",
    "normet.analysis.chemistry",
    "normet.analysis.diagnostics",
    "normet.analysis.uncertainty",
    "normet.analysis.verification",
    "normet.analysis.rolling",
    "normet.causal.inference",
    "normet.causal.deweathered",
    "normet.causal.bands",
    "normet.pipeline.do_all",
)
_EXPERIMENTAL_MODULES = (
    "normet.world_model.latent_wm",
    "normet.world_model.jepa",
    "normet.foundation.in_context",
    "normet.foundation.calibration",
    "normet.counterfactual.harmonic",
)
MODULE_STABILITY: dict[str, StabilityTier] = {
    **dict.fromkeys(_STABLE_MODULES, "stable"),
    **dict.fromkeys(_EXPERIMENTAL_MODULES, "experimental"),
}
API_GROUPS: dict[str, tuple[str, ...]] = {
    "core_normalisation": ("normalise", "do_all", "decompose", "rolling"),
    "trend_and_transport": ("theil_sen", "gridded_receptor_model", "cluster_trajectories"),
    "causal_inference": ("run_scm", "conformal_inference", "deweathered_scm"),
    "experimental_engines": ("SeparableWorldModel", "normalise_in_context", "jepa_select_donors"),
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
