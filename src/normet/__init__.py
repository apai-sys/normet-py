"""normet: Meteorological Normalisation, Decomposition, and Counterfactual Modelling for Air Quality Time Series."""

from __future__ import annotations

from importlib import import_module as _import_module
from typing import Any as _Any

_MODULES: dict[str, tuple[str, ...]] = {
    ".analysis": (
        "ConservedOxResult", "CrossFitNormaliseResult", "DMLNormaliseResult", "DecomposeConfig",
        "DiurnalEIVAudit", "FootprintInversionResult", "HindsightEpisodeResult", "LatentBLHResult",
        "MET_PHYSICAL_GROUPS", "MetCalibrationResult", "MultisiteInversionResult", "NormalisationDiagnostics",
        "NormaliseConfig", "PathConditionalResult", "ReceptorGridResult", "RegimeConditionedResult",
        "RollingConfig", "ShapleyInteractionResult", "SimexResult", "ThermalMediationAudit",
        "TracerRatioResult", "TrajectoryClusterResult", "TrendBreaks", "TrendResult", "TrendSlope",
        "TrendTest", "UncDecomposition", "ale", "anomaly_scores", "audit_diurnal_eiv",
        "audit_thermal_mediation", "build_footprint_matrix", "calibrate_met_errors", "calibration_curve",
        "cluster_trajectories", "compare_attributions", "counterfactual_separability_audit",
        "cross_fit_decompose", "crossfit_normalise", "crps_from_quantiles", "crps_from_samples",
        "crps_observed", "crps_skill_score", "decom_emi", "decom_emi_shapley", "decom_met",
        "decom_met_treeshap", "decompose", "decompose_uncertainty", "detect_events", "detect_trend_breaks",
        "diagnose_normalisation", "dml_normalise", "fair_crps_from_samples", "fuse_latent_blh",
        "gridded_receptor_model", "hindsight_episode_counterfactual", "interval_coverage", "interval_score",
        "invert_multisite_footprints", "invert_source_footprints", "long_term_series", "mann_kendall",
        "normalise", "normalise_auto", "normalise_ox_invariant", "normalise_path_conditional",
        "normalise_regime_conditioned", "normalise_tracer_ratio", "ox_conservation_error", "pdp",
        "pinball_loss", "pit_diagnostics", "rolling", "screen_donor_transport", "shapley_interactions",
        "simex_deweather", "suggest_met_groups", "support_audit", "theil_sen", "trend", "wcwt",
        "window_columns", "wpscf",
    ),
    ".causal": (
        "DeweatheredSCMResult", "HonestDiDResult", "TransportSCMResult", "bayesian_scm", "bearing",
        "conformal_effect_interval", "conformal_inference", "deweathered_scm", "did_baseline",
        "donor_spatial_summary", "donut_hole_sensitivity", "effect_bands_space", "effect_bands_time",
        "haversine", "honest_did_bounds", "loo_weight_stability", "mlscm", "placebo_in_space",
        "placebo_in_time", "plot_effect_with_bands", "plot_event_study", "plot_uncertainty_bands",
        "pre_trend_test", "prepare_panel", "rmspe_ratio_test", "run_scm", "run_scm_staggered", "scm",
        "scm_abadie", "scm_all", "scm_ascm", "scm_diagnostics", "scm_mcnnm", "scm_robust",
        "screen_donors", "sdid", "spatial_summary", "transport_adjusted_scm", "uncertainty_bands",
    ),
    ".core.exceptions": (
        "CalibrationWarning", "ConfigError", "DataError", "ExperimentalWarning", "ModelError", "NormetError",
    ),
    ".counterfactual": ("HarmonicCounterfactual", "HarmonicCounterfactualResult"),
    ".eval.benchmarks": (
        "SyntheticBenchmark", "benchmark_interaction_diagnostics", "evaluate_benchmark",
        "make_synthetic_benchmark",
    ),
    ".foundation": (
        "AdaptiveConformalCalibrator", "CalibratedEstimator", "Chronos2Estimator", "ChronosEmbedder",
        "ChronosEstimator", "CounterfactualResult", "CovariateSensitivityCallback", "ICNDrawBank",
        "InsufficientContextError", "IrregularIndexError", "QuantileCalibration", "add_calendar_covariates",
        "build_icn_draw_bank", "calibrate_quantiles", "chronos_anomaly_scores",
        "chronos_attention_attribution", "chronos_backtest", "chronos_impute", "chronos_pdp", "chronos_scm",
        "debias_icn_residuals", "decompose_icn_uncertainty", "detect_chronos_events", "embedding_projection",
        "icn_decompose", "normalise_in_context", "normalise_in_context_multisite",
        "normalise_in_context_multivariate", "plot_embedding_diagnostics", "resolve_device",
        "select_donors_by_embedding", "silhouette_curve", "to_indexed_frame", "to_normet_frame",
        "to_regular_index",
    ),
    ".io": (
        "ALL_DIAGNOSTICS", "ARL_GDAS1_BASE_URL", "EEA_POLLUTANT_CODES", "ERA5_AQ_VARIABLES_DEFAULT",
        "TRAJ_QC_SUFFIXES", "UKAQ_SOURCES", "build_trajectory_features", "fetch_eea_data",
        "fetch_era5_timeseries", "fetch_gdas1", "fetch_openaq_measurements", "fetch_openmeteo_timeseries",
        "fetch_ukaq_measurements", "gdas1_filenames", "is_trajectory_qc_column", "join_trajectory_features",
        "list_ukaq_stations", "load_source_regions", "openaq_locations", "openaq_sensors",
        "read_trajectory_endpoints", "read_trajectory_tdump", "run_back_trajectories",
        "trajectory_endpoint_weights", "trajectory_features",
    ),
    ".model": ("build_model", "load_model", "load_model_metadata", "ml_predict", "ml_predict_dask", "save_model", "train_model"),
    ".pipeline": (
        "SingleConfig", "UncConfig", "decompose_multisite", "do_all", "do_all_multisite", "do_all_unc",
        "embed_multisite", "multisite_apply", "run_workflow",
    ),
    ".reporting.report": ("report_to_markdown",),
    ".utils": (
        "LagDiagnostics", "NormetRun", "add_date_variables", "add_lag_features", "add_met_physics_features",
        "add_rolling_features", "analyze_lag", "blocked_time_cv", "check_data", "compare_models",
        "compute_duan_smearing", "config_hash", "cv_score", "cyclical_encode", "dataframe_hash",
        "exceedance_stats", "impute_values", "load_run", "make_memory", "make_run", "modStats",
        "model_feature_names", "permutation_importance", "prepare_data", "process_date", "save_run",
        "screen_aq_data", "split_into_sets", "time_series_cv", "wind_to_uv",
    ),
    ".viz.plotting": (
        "cycle_profiles", "decomposition_stack", "normalise_plot", "pdp_grid",
        "plot_attention_attribution", "plot_bayesian_scm", "plot_footprint_inversion", "plot_honest_did",
        "plot_imputation", "plot_receptor_grid", "plot_shapley_interactions", "plot_trajectory_clusters",
        "polar_plot", "pollution_rose", "scm_dashboard", "time_series_plot", "wind_rose",
    ),
    ".world_model": (
        "JEPAResult", "JEPASCMResult", "LatentJEPA", "MultisiteDecompositionResult", "MultisiteWorldModel",
        "SeparableWorldModel", "TrajectoryRolloutResult", "WorldModelConfig", "WorldModelNormaliseResult",
        "benchmark_interaction_sweep", "benchmark_world_models", "detect_jepa_events", "fit_latent_jepa",
        "fit_multisite_world_model", "fit_world_model", "jepa_anomaly_scores", "jepa_scm",
        "jepa_select_donors", "plot_jepa_anomalies", "plot_rollout", "plot_separability_landscape",
    ),
}

_EXPORTS: dict[str, tuple[str, str | None]] = {
    "datasets": (".data.datasets", None),
    "generate_html_report": (".reporting.report", "generate_html"),
    **{sym: (mod, sym) for mod, syms in _MODULES.items() for sym in syms},
}
__all__ = ["__version__", *_EXPORTS]


def __getattr__(name: str) -> _Any:
    if name == "__version__":
        from importlib.metadata import version

        val = version("normet")
        globals()["__version__"] = val
        return val
    if name == "_HAS_IO":
        try:
            _import_module(".io", __name__)
            val = True
        except Exception:
            val = False
        globals()["_HAS_IO"] = val
        return val
    spec = _EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr = spec
    mod = _import_module(mod_name, __name__)
    val = mod if attr is None else getattr(mod, attr)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
