# src/normet/causal/__init__.py
"""Synthetic-control / counterfactual estimators, diagnostics, and inference."""

from typing import Any

from .ascm import scm_ascm
from .bands import (
    effect_bands_space,
    effect_bands_time,
    plot_effect_with_bands,
    plot_event_study,
    plot_uncertainty_bands,
    uncertainty_bands,
)
from .batch import run_scm_staggered, scm_all
from .compare import compare_scm_estimators
from .deweathered import (
    DeweatheredSCMResult,
    TransportSCMResult,
    deweathered_scm,
    transport_adjusted_scm,
)
from .diagnostics import loo_weight_stability, scm_diagnostics
from .harmonic import HarmonicCounterfactual, HarmonicCounterfactualResult
from .inference import conformal_effect_interval, conformal_inference, rmspe_ratio_test
from .latent_scm import JEPASCMResult, jepa_scm, jepa_select_donors, select_donors
from .panel import prepare_panel
from .placebo import placebo_in_space, placebo_in_time
from .prediagnostics import HonestDiDResult, PreTrend, honest_did_bounds, pre_trend_test
from .run_scm import run_scm
from .scm import scm
from .sdid import sdid
from .spatial import (
    bearing,
    donor_spatial_summary,
    donut_hole_sensitivity,
    haversine,
    screen_donors,
    spatial_summary,
)
from .variants import did_baseline, scm_abadie, scm_mcnnm, scm_robust

try:
    from .mlscm import mlscm

    _HAS_MLSCM = True
except Exception as _e:
    _HAS_MLSCM = False
    _MLSCM_IMPORT_ERR = _e

    def mlscm(*args: Any, **kwargs: Any) -> Any:  # type: ignore[misc]
        """Raise ``ImportError`` because mlscm's optional dependencies are unavailable."""
        raise ImportError(
            "mlscm is unavailable because its optional dependencies failed to import. "
            f"Original error: {_MLSCM_IMPORT_ERR}\n"
            "Install an AutoML backend (e.g., flaml) and ensure it's importable."
        )


try:
    from .bayesian_scm import bayesian_scm  # noqa: F401

    _HAS_BAYESIAN = True
except Exception as _bay_err:
    _HAS_BAYESIAN = False
    _BAYESIAN_ERR = _bay_err

    def bayesian_scm(*args: Any, **kwargs: Any) -> Any:  # type: ignore[misc]
        """Raise ``ImportError`` because ``pymc``/``arviz`` are not installed."""
        raise ImportError(
            f"bayesian_scm requires pymc + arviz. Original error: {_BAYESIAN_ERR}. "
            "Install via `pip install pymc arviz`."
        )


BACKENDS = {
    "scm": scm,
    "ascm": scm_ascm,
    "sdid": sdid,
    "mlscm": mlscm,
    "abadie": scm_abadie,
    "did": did_baseline,
    "mcnnm": scm_mcnnm,
    "robust": scm_robust,
}

__all__ = [
    "scm",
    "scm_ascm",
    "sdid",
    "mlscm",
    "run_scm",
    "placebo_in_space",
    "placebo_in_time",
    "effect_bands_space",
    "effect_bands_time",
    "uncertainty_bands",
    "plot_effect_with_bands",
    "plot_event_study",
    "plot_uncertainty_bands",
    "prepare_panel",
    "run_scm_staggered",
    "scm_all",
    "compare_scm_estimators",
    "scm_diagnostics",
    "loo_weight_stability",
    "PreTrend",
    "HonestDiDResult",
    "pre_trend_test",
    "honest_did_bounds",
    "bearing",
    "donor_spatial_summary",
    "donut_hole_sensitivity",
    "haversine",
    "screen_donors",
    "spatial_summary",
    "scm_abadie",
    "did_baseline",
    "scm_mcnnm",
    "scm_robust",
    "conformal_effect_interval",
    "conformal_inference",
    "rmspe_ratio_test",
    "bayesian_scm",
    "DeweatheredSCMResult",
    "TransportSCMResult",
    "deweathered_scm",
    "transport_adjusted_scm",
    "HarmonicCounterfactual",
    "HarmonicCounterfactualResult",
    "JEPASCMResult",
    "jepa_scm",
    "jepa_select_donors",
    "select_donors",
    "BACKENDS",
]
