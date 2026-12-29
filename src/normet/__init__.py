"""normet: Meteorological Normalisation, Decomposition, and Counterfactual Modelling for Air Quality Time Series."""

from __future__ import annotations

from importlib import import_module as _import_module
from typing import TYPE_CHECKING as _TYPE_CHECKING
from typing import Any as _Any

from .core import _hooks
from .core.engine import CounterfactualEngine as _Engine
from .core.engine import register_engine as _register_engine
from .model import _default_predict, _default_train

if _TYPE_CHECKING:
    import pandas as _pd


# Curated first-class public API surfaced in ``__all__``, ``dir(normet)``, star-imports,
# and assistant ``api_help('')``. Secondary, experimental and low-level symbols are
# lazily accessible via ``_SECONDARY_MODULES`` below without cluttering the primary
# top-level namespace.
_PRIMARY_MODULES: dict[str, tuple[str, ...]] = {
    ".analysis": (
        "CrossFitNormaliseResult",
        "DMLNormaliseResult",
        "DecomposeConfig",
        "NormaliseConfig",
        "RollingConfig",
        "ale",
        "audit_diurnal_eiv",
        "audit_thermal_mediation",
        "calibrate_met_errors",
        "cluster_trajectories",
        "counterfactual_separability_audit",
        "cross_fit_decompose",
        "crossfit_normalise",
        "decom_emi_shapley",
        "decom_met",
        "decom_met_treeshap",
        "decompose",
        "decompose_uncertainty",
        "detect_events",
        "detect_trend_breaks",
        "diagnose_normalisation",
        "diebold_mariano_test",
        "dml_normalise",
        "gridded_receptor_model",
        "invert_multisite_footprints",
        "invert_source_footprints",
        "mann_kendall",
        "normalise",
        "normalise_ox_invariant",
        "normalise_path_conditional",
        "normalise_regime_conditioned",
        "normalise_tracer_ratio",
        "pdp",
        "rolling",
        "shapley_interactions",
        "theil_sen",
        "trend",
        "wcwt",
        "wpscf",
    ),
    ".causal": (
        "compare_scm_estimators",
        "conformal_inference",
        "deweathered_scm",
        "did_baseline",
        "placebo_in_space",
        "run_scm",
        "run_scm_staggered",
        "scm_ascm",
        "scm_mcnnm",
        "sdid",
        "select_donors",
        "transport_adjusted_scm",
        "uncertainty_bands",
    ),
    ".core.dataset": ("AtmosphericDataset",),
    ".core.exceptions": (
        "ConfigError",
        "DataError",
        "ModelError",
        "NormetError",
    ),
    ".foundation": (
        "ChronosEstimator",
        "normalise_in_context",
    ),
    ".model": (
        "build_model",
        "load_model",
        "ml_predict",
        "save_model",
        "train_model",
    ),
    ".pipeline": (
        "do_all",
        "do_all_multisite",
        "do_all_unc",
        "multisite_apply",
    ),
    ".utils": (
        "add_date_variables",
        "add_lag_features",
        "add_met_physics_features",
        "add_rolling_features",
        "blocked_time_cv",
        "compare_models",
        "modStats",
        "prepare_data",
        "screen_aq_data",
    ),
    ".viz.plotting": (
        "decomposition_stack",
        "normalise_plot",
        "scm_dashboard",
    ),
    ".world_model": (
        "SeparableWorldModel",
        "WorldModelConfig",
        "fit_world_model",
    ),
    # PR-07
    ".analysis.climate_extremes": (
        "ClimatePenaltyResult",
        "DistributionalTailResult",
        "decompose_climate_penalty",
        "normalise_distributional_tails",
    ),
    # PR-08
    ".world_model.shock_ssm": (
        "ShockSSMConfig",
        "ShockSSMResult",
        "ShockSSMWorldModel",
    ),
}

# Second-tier, subpackage-level and experimental symbols, resolved lazily as
# ``normet.<name>``. Prefer importing these from their canonical subpackages (``normet.causal``, ``normet.foundation``, ``normet.io``,
# ``normet.viz``, ``normet.world_model``, ``normet.utils``, ``normet.eval``).
_SECONDARY_MODULES: dict[str, tuple[str, ...]] = {
    ".analysis": (
        "ConservedOxResult",
        "DieboldMarianoResult",
        "DiurnalEIVAudit",
        "FootprintInversionResult",
        "HindsightEpisodeResult",
        "LatentBLHResult",
        "MET_PHYSICAL_GROUPS",
        "MetCalibrationResult",
        "MultisiteInversionResult",
        "NormalisationDiagnostics",
        "PathConditionalResult",
        "ReceptorGridResult",
        "RegimeConditionedResult",
        "ShapleyInteractionResult",
        "SimexResult",
        "ThermalMediationAudit",
        "TracerRatioResult",
        "TrajectoryClusterResult",
        "TrendBreaks",
        "TrendResult",
        "TrendSlope",
        "TrendTest",
        "UncDecomposition",
        "anomaly_scores",
        "build_footprint_matrix",
        "calibration_curve",
        "compare_attributions",
        "crps_from_quantiles",
        "crps_from_samples",
        "crps_observed",
        "crps_skill_score",
        "decom_emi",
        "fair_crps_from_samples",
        "fuse_latent_blh",
        "hindsight_episode_counterfactual",
        "infer_seasonal_period",
        "interval_coverage",
        "interval_score",
        "long_term_series",
        "normalise_auto",
        "ox_conservation_error",
        "pinball_loss",
        "pit_diagnostics",
        "screen_donor_transport",
        "simex_deweather",
        "suggest_met_groups",
        "summarize_attribution",
        "support_audit",
        "window_columns",
    ),
    ".causal": (
        "DeweatheredSCMResult",
        "HarmonicCounterfactual",
        "HarmonicCounterfactualResult",
        "HonestDiDResult",
        "TransportSCMResult",
        "bayesian_scm",
        "bearing",
        "conformal_effect_interval",
        "donor_spatial_summary",
        "donut_hole_sensitivity",
        "effect_bands_space",
        "effect_bands_time",
        "haversine",
        "honest_did_bounds",
        "loo_weight_stability",
        "placebo_in_time",
        "plot_effect_with_bands",
        "plot_event_study",
        "plot_uncertainty_bands",
        "pre_trend_test",
        "prepare_panel",
        "rmspe_ratio_test",
        "scm_all",
        "scm_diagnostics",
        "scm_robust",
        "screen_donors",
        "spatial_summary",
    ),
    ".core.exceptions": ("CalibrationWarning",),
    ".core.specs": (
        "CausalMetSchema",
        "ReferenceClimateSpec",
        "EngineSpec",
        "TreeEngineSpec",
        "DMLEngineSpec",
        "ICNEngineSpec",
        "WorldModelEngineSpec",
    ),
    ".eval.benchmarks": (
        "SyntheticBenchmark",
        "benchmark_interaction_diagnostics",
        "evaluate_benchmark",
        "make_synthetic_benchmark",
    ),
    ".foundation": (
        "AdaptiveConformalCalibrator",
        "CalibratedEstimator",
        "Chronos2Estimator",
        "ChronosEmbedder",
        "ChronosICLPipeline",
        "ChronosMultivariateICLPipeline",
        "CounterfactualResult",
        "CovariateSensitivityCallback",
        "ICNDesign",
        "ICNDrawBank",
        "InsufficientContextError",
        "IrregularIndexError",
        "PlaceboAuditResult",
        "PolicyEffectSummary",
        "QuantileCalibration",
        "ResolvedVintageWindow",
        "VintageForecastTable",
        "add_calendar_covariates",
        "brier_score",
        "build_icn_draw_bank",
        "build_vintage_table_from_frame",
        "calibrate_quantiles",
        "chronos_anomaly_scores",
        "chronos_attention_attribution",
        "chronos_backtest",
        "chronos_impute",
        "chronos_pdp",
        "chronos_scm",
        "debias_icn_residuals",
        "decompose_icn_uncertainty",
        "detect_chronos_events",
        "embedding_projection",
        "evaluate_aggregate_forecast",
        "exceedance_probability",
        "fit_aggregate_conformal_calibration",
        "frozen_policy_effect_interval",
        "icn_decompose",
        "normalise_in_context_multisite",
        "normalise_in_context_multivariate",
        "plot_embedding_diagnostics",
        "resolve_device",
        "run_pre_intervention_placebo_audit",
        "select_donors_by_embedding",
        "silhouette_curve",
        "stratified_forecast_metrics",
        "to_indexed_frame",
        "to_normet_frame",
        "to_regular_index",
    ),
    ".io": (
        "ALL_DIAGNOSTICS",
        "ARL_GDAS1_BASE_URL",
        "EEA_POLLUTANT_CODES",
        "ERA5_AQ_VARIABLES_DEFAULT",
        "OPENMETEO_VINTAGE_DEFAULT",
        "TRAJ_QC_SUFFIXES",
        "UKAQ_SOURCES",
        "build_trajectory_features",
        "fetch_eea_data",
        "fetch_era5_timeseries",
        "fetch_gdas1",
        "fetch_openaq_measurements",
        "fetch_openmeteo_timeseries",
        "fetch_openmeteo_vintage_forecasts",
        "fetch_ukaq_measurements",
        "gdas1_filenames",
        "is_trajectory_qc_column",
        "join_trajectory_features",
        "list_ukaq_stations",
        "load_source_regions",
        "openaq_locations",
        "openaq_sensors",
        "read_trajectory_endpoints",
        "read_trajectory_tdump",
        "run_back_trajectories",
        "trajectory_endpoint_weights",
        "trajectory_features",
    ),
    ".model": ("load_model_metadata",),
    ".pipeline": (
        "SingleConfig",
        "UncConfig",
        "decompose_multisite",
        "embed_multisite",
    ),
    ".reporting.report": ("report_to_markdown",),
    ".utils": (
        "LagDiagnostics",
        "NormetRun",
        "analyze_lag",
        "check_data",
        "compute_duan_smearing",
        "config_hash",
        "cv_score",
        "cyclical_encode",
        "dataframe_hash",
        "exceedance_stats",
        "impute_values",
        "load_run",
        "inspect_run",
        "make_memory",
        "make_run",
        "model_feature_names",
        "permutation_importance",
        "process_date",
        "save_run",
        "split_into_sets",
        "time_series_cv",
        "wind_to_uv",
    ),
    ".viz.plotting": (
        "cycle_profiles",
        "pdp_grid",
        "plot_attention_attribution",
        "plot_anomaly_scores",
        "plot_bayesian_scm",
        "plot_footprint_inversion",
        "plot_honest_did",
        "plot_imputation",
        "plot_policy_placebo_audit",
        "plot_receptor_grid",
        "plot_shapley_interactions",
        "plot_trajectory_clusters",
        "polar_plot",
        "pollution_rose",
        "time_series_plot",
        "wind_rose",
    ),
    ".world_model": (
        "MultisiteDecompositionResult",
        "MultisiteWorldModel",
        "TrajectoryRolloutResult",
        "WorldModelNormaliseResult",
        "benchmark_interaction_sweep",
        "benchmark_world_models",
        "fit_multisite_world_model",
        "plot_rollout",
        "plot_separability_landscape",
        "regional_contribution_from_inversion",
    ),
    # PR-06
    ".analysis.feedback": (
        "AerosolFeedbackAudit",
        "ExogenousIVResult",
        "PartialIdBoundsResult",
        "audit_aerosol_feedback",
        "normalise_exogenous_iv",
        "partial_identification_bounds",
    ),
    # PR-11-lite
    ".io.era5_synoptic": (
        "ERA5_SYNOPTIC_LEVELS_DEFAULT",
        "fetch_era5_synoptic",
        "parse_era5_synoptic_dataset",
        "build_exogenous_synoptic_schema",
    ),
    ".io.profilers": ("read_blh_profiler", "align_profiler_to_station"),
    # PR-10
    ".eval.osse": (
        "OSSEBundle",
        "OSSEMetrics",
        "evaluate_osse_counterfactual",
        "benchmark_engines_matrix",
    ),
}

_SUBPACKAGES: tuple[str, ...] = (
    "analysis",
    "causal",
    "core",
    "data",
    "eval",
    "foundation",
    "io",
    "model",
    "pipeline",
    "reporting",
    "utils",
    "viz",
    "world_model",
)

_PRIMARY_EXPORTS: dict[str, tuple[str, str | None]] = {
    "datasets": (".data.datasets", None),
    "generate_html_report": (".reporting.report", "generate_html"),
    **{sym: (mod, sym) for mod, syms in _PRIMARY_MODULES.items() for sym in syms},
}
_SECONDARY_EXPORTS: dict[str, tuple[str, str | None]] = {
    sym: (mod, sym)
    for mod, syms in _SECONDARY_MODULES.items()
    for sym in syms
    if sym not in _PRIMARY_EXPORTS
}
_EXPORTS: dict[str, tuple[str, str | None]] = {**_PRIMARY_EXPORTS, **_SECONDARY_EXPORTS}
_MODULES: dict[str, tuple[str, ...]] = {
    mod: tuple(dict.fromkeys((*_PRIMARY_MODULES.get(mod, ()), *_SECONDARY_MODULES.get(mod, ()))))
    for mod in dict.fromkeys((*_PRIMARY_MODULES, *_SECONDARY_MODULES))
}

__all__ = ["__version__", *_PRIMARY_EXPORTS]


def __getattr__(name: str) -> _Any:
    val: _Any
    if name == "__version__":
        from importlib.metadata import PackageNotFoundError, version

        try:
            val = version("normet")
        except PackageNotFoundError:  # running from a source tree
            val = "0.0.0+unknown"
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
    if name in _SUBPACKAGES:
        val = _import_module(f".{name}", __name__)
        globals()[name] = val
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
    return sorted(set(globals()) | set(__all__) | set(_SUBPACKAGES))


# Bind lazy providers here, where all layers meet. Direct submodule imports also
# execute this initializer. No provider resolves its implementation during import.
def _run_stats(*args: _Any, **kwargs: _Any) -> _pd.DataFrame:
    from .utils.metrics import modStats

    return modStats(*args, **kwargs)


def _scm_fit(frame: _pd.DataFrame, cutoff: _pd.Timestamp) -> dict[str, float]:
    from .causal.compare import _metrics
    from .causal.diagnostics import _pre_period_fit

    return {**_metrics(frame, cutoff), **_pre_period_fit(frame, cutoff)}


def _build_cli() -> _Any:
    return _import_module(".app.cli", __name__)._build_cli()


def _plot_effect_with_bands(*args: _Any, **kwargs: _Any) -> _Any:
    from .viz.causal_plots import plot_effect_with_bands

    return plot_effect_with_bands(*args, **kwargs)


def _plot_uncertainty_bands(*args: _Any, **kwargs: _Any) -> _Any:
    from .viz.causal_plots import plot_uncertainty_bands

    return plot_uncertainty_bands(*args, **kwargs)


def _plot_event_study(*args: _Any, **kwargs: _Any) -> _Any:
    from .viz.causal_plots import plot_event_study

    return plot_event_study(*args, **kwargs)


def _plot_embedding_diagnostics(*args: _Any, **kwargs: _Any) -> _Any:
    from .viz.diagnostic_plots import plot_embedding_diagnostics

    return plot_embedding_diagnostics(*args, **kwargs)


def _plot_uncertainty(*args: _Any, **kwargs: _Any) -> _Any:
    from .viz.diagnostic_plots import plot_uncertainty

    return plot_uncertainty(*args, **kwargs)


def _plot_rollout(*args: _Any, **kwargs: _Any) -> tuple[_Any, _Any]:
    from .viz.world_model_plots import plot_rollout

    return plot_rollout(*args, **kwargs)


def _plot_separability_landscape(*args: _Any, **kwargs: _Any) -> tuple[_Any, _Any]:
    from .viz.world_model_plots import plot_separability_landscape

    return plot_separability_landscape(*args, **kwargs)


def _plot_policy_placebo_audit(*args: _Any, **kwargs: _Any) -> _Any:
    from .viz.plotting import plot_policy_placebo_audit

    return plot_policy_placebo_audit(*args, **kwargs)


_hooks.predict_fn = _default_predict
_hooks.train_fn = _default_train
_hooks.run_stats = _run_stats
_hooks.scm_fit = _scm_fit
_hooks.build_cli = _build_cli
_hooks.plot_effect_with_bands = _plot_effect_with_bands
_hooks.plot_uncertainty_bands = _plot_uncertainty_bands
_hooks.plot_event_study = _plot_event_study
_hooks.plot_embedding_diagnostics = _plot_embedding_diagnostics
_hooks.plot_uncertainty = _plot_uncertainty
_hooks.plot_rollout = _plot_rollout
_hooks.plot_separability_landscape = _plot_separability_landscape
_hooks.plot_policy_placebo_audit = _plot_policy_placebo_audit


def _tree_engine(backend: str = "flaml") -> _Engine:
    from .analysis._engine_adapter import TreeEngine

    return TreeEngine(backend)


def _dml_engine(crossfit: bool = False) -> _Engine:
    from .analysis._engine_adapter import DMLEngine

    return DMLEngine(crossfit)


def _icn_engine() -> _Engine:
    from .foundation._engine_adapter import ChronosICNEngine

    return ChronosICNEngine()


def _world_engine() -> _Engine:
    from .world_model._engine_adapter import WorldModelEngine

    return WorldModelEngine()


_register_engine(
    "tree",
    _tree_engine,
    {"standard": _tree_engine, "flaml": _tree_engine, "lightgbm": lambda: _tree_engine("lightgbm")},
)
_register_engine("dml", _dml_engine, {"crossfit": lambda: _dml_engine(True)})
_register_engine("icn", _icn_engine, ("chronos", "chronos-2", "chronos-3"))
_register_engine("world_model", _world_engine)


def _detect_events(*args: _Any, **kwargs: _Any) -> _pd.DataFrame:
    from .analysis.events import detect_events

    return detect_events(*args, **kwargs)


_hooks.detect_events = _detect_events


def _screen_donor_transport(*args: _Any, **kwargs: _Any) -> _pd.DataFrame:
    from .analysis.transport import screen_donor_transport

    return screen_donor_transport(*args, **kwargs)


_hooks.screen_donor_transport = _screen_donor_transport


# PR-06
def _exogenous_iv_engine() -> _Engine:
    from .analysis.feedback import _ExogenousIVEngine

    return _ExogenousIVEngine()


_register_engine("exogenous_iv", _exogenous_iv_engine)


# PR-08
def _shock_ssm_engine() -> _Engine:
    from .world_model._engine_adapter import ShockSSMEngine

    return ShockSSMEngine()


_register_engine("shock_ssm", _shock_ssm_engine)
