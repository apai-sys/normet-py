"""Core analysis routines: normalisation, decomposition, rolling, PDP, events."""

from .chemistry import (
    ConservedOxResult,
    RegimeConditionedResult,
    normalise_ox_invariant,
    normalise_regime_conditioned,
    ox_conservation_error,
)
from .decomposition import (
    MET_PHYSICAL_GROUPS,
    DecomposeConfig,
    ShapleyInteractionResult,
    compare_attributions,
    cross_fit_decompose,
    decom_emi,
    decom_emi_shapley,
    decom_met,
    decom_met_treeshap,
    decompose,
    long_term_series,
    shapley_interactions,
    suggest_met_groups,
)
from .diagnostics import (
    NormalisationDiagnostics,
    counterfactual_separability_audit,
    diagnose_normalisation,
    support_audit,
)
from .eiv import (
    DiurnalEIVAudit,
    LatentBLHResult,
    MetCalibrationResult,
    SimexResult,
    audit_diurnal_eiv,
    calibrate_met_errors,
    fuse_latent_blh,
    simex_deweather,
)
from .events import (
    HindsightEpisodeResult,
    anomaly_scores,
    detect_events,
    hindsight_episode_counterfactual,
)
from .mediation import (
    PathConditionalResult,
    ThermalMediationAudit,
    TracerRatioResult,
    audit_thermal_mediation,
    normalise_path_conditional,
    normalise_tracer_ratio,
)
from .normalise import (
    CrossFitNormaliseResult,
    DMLNormaliseResult,
    NormaliseConfig,
    crossfit_normalise,
    dml_normalise,
    normalise,
    normalise_auto,
)
from .pdp import ale, pdp
from .rolling import RollingConfig, rolling, window_columns
from .transport import (
    FootprintInversionResult,
    MultisiteInversionResult,
    ReceptorGridResult,
    TrajectoryClusterResult,
    build_footprint_matrix,
    cluster_trajectories,
    gridded_receptor_model,
    invert_multisite_footprints,
    invert_source_footprints,
    screen_donor_transport,
    wcwt,
    wpscf,
)
from .trend import (
    TrendBreaks,
    TrendResult,
    TrendSlope,
    TrendTest,
    detect_trend_breaks,
    mann_kendall,
    theil_sen,
    trend,
)
from .uncertainty import UncDecomposition, decompose_uncertainty
from .verification import (
    calibration_curve,
    crps_from_quantiles,
    crps_from_samples,
    crps_observed,
    crps_skill_score,
    fair_crps_from_samples,
    interval_coverage,
    interval_score,
    pinball_loss,
    pit_diagnostics,
)

__all__ = [
    "TrendResult", "TrendSlope", "TrendTest", "TrendBreaks",
    "mann_kendall", "theil_sen", "trend", "detect_trend_breaks",
    "UncDecomposition", "decompose_uncertainty",
    "DecomposeConfig", "MET_PHYSICAL_GROUPS", "ShapleyInteractionResult",
    "NormaliseConfig", "CrossFitNormaliseResult", "DMLNormaliseResult",
    "ConservedOxResult", "RegimeConditionedResult", "RollingConfig",
    "normalise", "normalise_auto", "crossfit_normalise", "dml_normalise",
    "normalise_ox_invariant", "normalise_regime_conditioned", "ox_conservation_error",
    "NormalisationDiagnostics", "counterfactual_separability_audit", "diagnose_normalisation", "support_audit",
    "PathConditionalResult", "ThermalMediationAudit", "TracerRatioResult",
    "normalise_path_conditional", "audit_thermal_mediation", "normalise_tracer_ratio",
    "MetCalibrationResult", "SimexResult", "DiurnalEIVAudit", "LatentBLHResult",
    "calibrate_met_errors", "simex_deweather", "audit_diurnal_eiv", "fuse_latent_blh",
    "decom_emi", "decom_emi_shapley", "decom_met", "decom_met_treeshap",
    "decompose", "long_term_series", "shapley_interactions", "suggest_met_groups",
    "cross_fit_decompose", "compare_attributions",
    "pdp", "ale", "rolling", "window_columns",
    "detect_events", "anomaly_scores", "HindsightEpisodeResult", "hindsight_episode_counterfactual",
    "ReceptorGridResult", "FootprintInversionResult", "MultisiteInversionResult", "TrajectoryClusterResult",
    "gridded_receptor_model", "wpscf", "wcwt", "build_footprint_matrix",
    "invert_source_footprints", "invert_multisite_footprints", "cluster_trajectories", "screen_donor_transport",
    "crps_from_quantiles", "crps_from_samples", "crps_observed", "fair_crps_from_samples",
    "crps_skill_score", "interval_score", "interval_coverage", "pit_diagnostics", "calibration_curve", "pinball_loss",
]
