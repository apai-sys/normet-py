"""Evaluation on synthetic benchmarks, paired CTM OSSE bundles, and vintage forecast replay."""

from __future__ import annotations

from ..core.conformal import fit_aggregate_conformal_calibration
from .benchmarks import (
    SyntheticBenchmark,
    benchmark_interaction_diagnostics,
    evaluate_benchmark,
    make_synthetic_benchmark,
)
from .forecast_replay import (
    AGGREGATE_BASELINES,
    DEFAULT_HISTORY_DAYS,
    evaluate_aggregate_forecast,
)
from .osse import (
    OSSEBundle,
    OSSEMetrics,
    benchmark_engines_matrix,
    evaluate_osse_counterfactual,
)
from .vintage import (
    AGGREGATE_TARGETS,
    POSTHOC_WEATHER_SOURCES,
    WEATHER_SOURCES,
    ResolvedVintageWindow,
    VintageForecastTable,
    brier_score,
    build_vintage_table_from_frame,
    climatology_quantiles,
    exceedance_probabilities,
    exceedance_probability,
    format_threshold_tag,
    is_posthoc_weather,
    measure_resources,
    normalize_weather_source,
    pollution_level_strata,
    score_quantile_predictions,
    season_from_timestamps,
    stratified_forecast_metrics,
    validate_aggregate_target,
    window_aggregates,
)

__all__ = [
    "SyntheticBenchmark",
    "make_synthetic_benchmark",
    "benchmark_interaction_diagnostics",
    "evaluate_benchmark",
    "OSSEBundle",
    "OSSEMetrics",
    "evaluate_osse_counterfactual",
    "benchmark_engines_matrix",
    "AGGREGATE_BASELINES",
    "AGGREGATE_TARGETS",
    "DEFAULT_HISTORY_DAYS",
    "POSTHOC_WEATHER_SOURCES",
    "WEATHER_SOURCES",
    "ResolvedVintageWindow",
    "VintageForecastTable",
    "brier_score",
    "build_vintage_table_from_frame",
    "climatology_quantiles",
    "evaluate_aggregate_forecast",
    "exceedance_probabilities",
    "exceedance_probability",
    "fit_aggregate_conformal_calibration",
    "format_threshold_tag",
    "is_posthoc_weather",
    "measure_resources",
    "normalize_weather_source",
    "pollution_level_strata",
    "score_quantile_predictions",
    "season_from_timestamps",
    "stratified_forecast_metrics",
    "validate_aggregate_target",
    "window_aggregates",
]
