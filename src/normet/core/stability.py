"""API stability and tier classification for :mod:`normet` scientific modules and entry points."""

from __future__ import annotations

from typing import Literal

StabilityTier = Literal["stable", "experimental"]

_STABLE_MODULES = (
    "normet.analysis.normalise",
    "normet.analysis.decomposition",
    "normet.analysis.eiv",
    "normet.analysis.mediation",
    "normet.analysis.trend",
    "normet.analysis.transport",
    "normet.analysis.chemistry",
    "normet.analysis.diagnostics",
    "normet.analysis.uncertainty",
    "normet.analysis.verification",
    "normet.analysis.rolling",
    "normet.causal.ascm",
    "normet.causal.sdid",
    "normet.causal.compare",
    "normet.causal.inference",
    "normet.causal.deweathered",
    "normet.causal.bands",
    "normet.causal.harmonic",
    "normet.pipeline.do_all",
)
_EXPERIMENTAL_MODULES = (
    "normet.analysis._eiv_simex",
    "normet.analysis._eiv_latent_blh",
    "normet.causal.bayesian_scm",
    "normet.causal.latent_scm",
    "normet.world_model.latent_wm",
    "normet.world_model.jepa",
    "normet.foundation.in_context",
    "normet.foundation.calibration",
)
MODULE_STABILITY: dict[str, StabilityTier] = {
    **dict.fromkeys(_STABLE_MODULES, "stable"),
    **dict.fromkeys(_EXPERIMENTAL_MODULES, "experimental"),
}
API_GROUPS: dict[str, tuple[str, ...]] = {
    "core_normalisation": (
        "normalise",
        "dml_normalise",
        "do_all",
        "decompose",
        "decom_emi_shapley",
        "decom_met_treeshap",
        "rolling",
    ),
    "eiv_and_mediation": (
        "audit_diurnal_eiv",
        "calibrate_met_errors",
        "audit_thermal_mediation",
        "normalise_path_conditional",
        "normalise_tracer_ratio",
    ),
    "trend_and_transport": (
        "trend",
        "theil_sen",
        "detect_trend_breaks",
        "gridded_receptor_model",
        "invert_source_footprints",
        "cluster_trajectories",
    ),
    "causal_inference": (
        "run_scm",
        "compare_scm_estimators",
        "scm_ascm",
        "sdid",
        "scm_mcnnm",
        "did_baseline",
        "conformal_inference",
        "deweathered_scm",
        "transport_adjusted_scm",
        "select_donors",
    ),
    "experimental_engines": (
        "SeparableWorldModel",
        "normalise_in_context",
        "simex_deweather",
        "fuse_latent_blh",
        "jepa_select_donors",
        "bayesian_scm",
        "scm_robust",
    ),
}
#: Tier-1 deprecated APIs and parameter modes mapped to their first-principles replacements.
#: All are removed in 1.0.0; the warnings first ship in the release after 0.3.0.
DEPRECATED_APIS: dict[str, str] = {
    "scm": "scm_ascm (scm_backend='ascm')",
    "scm_abadie": "scm_ascm(..., ridge_lambda=np.inf, demean=False)",
    "mlscm": "deweathered_scm / scm_ascm / sdid / scm_mcnnm",
    "ml_predict_dask": "ml_predict / multisite_apply",
    "ChronosEstimator.deweather(intervene='past_future')": (
        "normalise_in_context / ChronosEstimator.deweather(intervene='future_only')"
    ),
    "ICNDesign(intervene='past_future')": "ICNDesign(intervene='future_only')",
    "dml_normalise(partialling='time')": "dml_normalise(partialling='robinson')",
    "normet.counterfactual": "normet.causal.harmonic (HarmonicCounterfactual)",
}
__all__ = [
    "API_GROUPS",
    "DEPRECATED_APIS",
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
