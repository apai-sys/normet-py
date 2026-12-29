"""In-Context Normalisation (ICN) and meteorological attribution for Chronos."""

from __future__ import annotations

# The facade also preserves direct imports of helpers outside __all__.
# ruff: noqa: F401
import base64
import gzip
import hashlib
import json
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, NamedTuple, Protocol, TypeVar, runtime_checkable

import numpy as np
import pandas as pd

from ._icn_aggregate import (
    _aggregate,
    _anchor_spread,
    _assemble_icn_result,
    _draw_weights,
    _empty_dir_result,
    _enforce_monotone_quantiles,
    _merge_counts,
    _merge_dir_results,
    _merge_list_map,
    _mirror_dir_result,
    _mirror_map,
    _quantile_frames,
    _summarize_support,
)
from ._icn_anchors import (
    _DEFAULT_DIST_QUANTILES,
    _FAN_QUANTILES,
    _batch_limit_for,
    _compute_anchor_paired,
    _factual_error_seg,
    _iter_anchor_windows,
    _native_quantiles,
    _PendingAnchor,
    _prepare_gap_covariates,
    _PreparedSiteAnchor,
    _QuantilePlan,
    _rank_transport_anchor,
    _record_anchor_draws,
    _resolve_fan_levels,
    _resolve_freeze_idx,
    _resolve_quantile_plan,
    _run_directions,
    _run_univariate_batch,
    _transform_target_values,
    _trapezoidal_quantile_mean,
    _unpack_anchor_preds,
)
from ._icn_debias import (
    _DEBIAS_PENALTIES,
    _named_series,
    _weather_score,
    debias_icn_residuals,
)
from ._icn_decompose import (
    _eval_icn_coalitions_dir,
    _term_summary_row,
    decompose_icn_uncertainty,
    icn_decompose,
)
from ._icn_engine import (
    ChronosICLPipeline,
    ChronosMultivariateICLPipeline,
    _one_direction,
    _one_direction_multisite,
    _one_direction_multivariate,
    _uniform_horizon,
    build_icn_draw_bank,
    normalise_in_context,
    normalise_in_context_multisite,
    normalise_in_context_multivariate,
)
from ._icn_pool import (
    _CALENDAR_COLS,
    MetPool,
    _draw_pool_futures,
    _resolve_ext_pool,
    _resolve_met_cols,
    _reverse_frame,
    _sample_cf_futures,
)
from ._icn_records import (
    _T,
    _DirResult,
)
from ._icn_serde import (
    _dec_fans,
    _dec_fans_v2,
    _dec_pairs,
    _dec_vals,
    _design_from_json,
    _design_hash,
    _dir_from_json,
    _dir_to_json,
    _enc_fans,
    _enc_pairs,
    _enc_vals,
    _restore_float,
    _sanitise_float,
)
from ._icn_types import (
    BatchICLPipeline,
    ICLPipeline,
    ICNDesign,
    ICNDrawBank,
    ICNResult,
    MultivariateICLPipeline,
)
from ._quantile_math import (
    eval_quantile_function,
    mixture_quantiles,
    quantile_grid_mean,
    quantile_grid_std,
)
from .estimator import _qname

__all__ = [
    "ICLPipeline",
    "BatchICLPipeline",
    "MultivariateICLPipeline",
    "ICNDesign",
    "MetPool",
    "ICNResult",
    "ICNDrawBank",
    "ChronosICLPipeline",
    "ChronosMultivariateICLPipeline",
    "build_icn_draw_bank",
    "debias_icn_residuals",
    "decompose_icn_uncertainty",
    "icn_decompose",
    "normalise_in_context",
    "normalise_in_context_multivariate",
    "normalise_in_context_multisite",
]

# Autosummary uses the defining module, as does pickle when storing a draw
# bank (including its private directional results). Keep the historical path.
for _name in (*__all__, "_DirResult", "_PendingAnchor", "_PreparedSiteAnchor", "_QuantilePlan"):
    globals()[_name].__module__ = __name__
del _name
