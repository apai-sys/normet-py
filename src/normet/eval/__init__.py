"""Evaluation on synthetic ground-truth benchmarks and paired CTM OSSE bundles."""

from __future__ import annotations

from .benchmarks import (
    SyntheticBenchmark,
    benchmark_interaction_diagnostics,
    evaluate_benchmark,
    make_synthetic_benchmark,
)
from .osse import (
    OSSEBundle,
    OSSEMetrics,
    benchmark_engines_matrix,
    evaluate_osse_counterfactual,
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
]
