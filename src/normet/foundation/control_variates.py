"""Unified paired event-recovery and mean-only control-variates research framework (PR 3).

Provides:

* Strict **mean-only** control-variate variance reduction over an explicit finite
  reference weather pool ``(w_pool, pool_weights)`` using exact tree integration
  (Rust ``exact_tree_normalise`` when available, with exact NumPy fallback).
  Explicitly forbids applying linear mean shift formulas directly to quantiles.
* Exhaustive-expectation unbiasedness verification covering zero correlation,
  anti-correlation, mismatched reference pools, and unequal weather weights.
* Pre-intervention frozen policy-invariance verification (mutating post-freeze
  target observations leaves the no-policy baseline bit-identical).
* Two-stage selection -> lock -> holdout protocol (:func:`select_experiment_config`
  producing immutable :class:`LockedExperimentConfig`, then
  :func:`run_unified_icn_experiment`) comparing ``icn_level``, ``icn_paired``,
  ``icn_control_variate``, ``icn_residual_corrected``, ``tree_exact_integration``,
  and ``dml`` under identical reference distributions, available history, and
  evaluation origins.
* Separated 5-axis scoring (weather sampling error, ground-truth level error,
  event recovery & null-control false positives, residual weather predictability,
  and total compute cost) plus explicit failure cases and applicability scope.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import time
import tracemalloc
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from ..core.exceptions import DataError
from ..core.rust_accel import (
    extract_tree_ensemble,
    rust_exact_normalise,
    rust_exact_normalise_stratified,
)
from ..eval.benchmarks import SyntheticBenchmark, _linear_r2, _r2_score
from ..utils.featureeng import add_met_physics_features
from ._quantile_math import quantile_grid_mean
from .estimator import add_calendar_covariates
from .forecast_replay import _make_tree_regressor, measure_resources
from .in_context import ICNDesign, debias_icn_residuals, normalise_in_context

__all__ = [
    "CONTROL_VARIATE_QUANTITY",
    "UNIFIED_PR3_METHODS",
    "ControlVariateEstimate",
    "LockedExperimentConfig",
    "allocate_cv_draw_budget",
    "apply_control_variate_mean",
    "estimate_control_variate_beta",
    "exact_surrogate_expectation",
    "exact_trajectory_surrogate_expectation",
    "normalize_pool_weights",
    "run_control_variate_acceptance_cases",
    "run_unified_icn_experiment",
    "select_experiment_config",
    "split_benchmark_pre_holdout",
    "summarize_applicability_and_failures",
    "verify_control_variate_unbiasedness",
    "verify_pre_intervention_freeze_invariance",
]

CONTROL_VARIATE_QUANTITY = "mean"
UNIFIED_PR3_METHODS: tuple[str, ...] = (
    "icn_level",
    "icn_paired",
    "icn_control_variate",
    "icn_residual_corrected",
    "tree_exact_integration",
    "dml",
)
_CALENDAR_COLS: tuple[str, ...] = (
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
)


def _assert_mean_only_quantity(quantity: str, quantiles: Any = None) -> None:
    if quantiles is not None:
        raise ValueError(
            "Linear control-variate correction is valid only for conditional means "
            "(quantity='mean') and must NOT be applied directly to quantile curves; "
            "remove `quantiles`."
        )
    q = str(quantity).strip().lower()
    if q != CONTROL_VARIATE_QUANTITY:
        raise ValueError(
            f"Control-variate linear shift (C - beta * (T - mu_T)) is restricted to "
            f"quantity='mean' in PR 3; got quantity={quantity!r}. Do not apply the mean "
            "control-variate formula directly to quantiles or medians."
        )


def normalize_pool_weights(
    n: int, pool_weights: Sequence[float] | np.ndarray | None = None
) -> np.ndarray:
    """Validate and normalize finite non-negative probability weights of length ``n``."""
    size = int(n)
    if size < 1:
        raise ValueError(f"pool size must be >= 1, got {size}")
    if pool_weights is None:
        return np.full(size, 1.0 / float(size), dtype=np.float64)
    w = np.asarray(pool_weights, dtype=np.float64).ravel()
    if w.size != size:
        raise ValueError(f"pool_weights length ({w.size}) does not match pool size ({size})")
    if not bool(np.all(np.isfinite(w))) or bool(np.any(w < 0.0)):
        raise ValueError("pool_weights must be finite and non-negative")
    total = float(w.sum())
    if total <= 0.0:
        raise ValueError("pool_weights must have strictly positive sum")
    return w / total


@dataclass(frozen=True)
class ControlVariateEstimate:
    """Mean-only control-variate estimate and Monte Carlo variance diagnostics."""

    cv_mean: np.ndarray
    mc_mean: np.ndarray
    surrogate_mc_mean: np.ndarray
    surrogate_exact_mean: np.ndarray
    beta: float
    mc_se: np.ndarray
    cv_se: np.ndarray
    variance_reduction_pct: float
    rho: float
    n_draws: int
    quantity: str = CONTROL_VARIATE_QUANTITY


def _validate_shrinkage(shrinkage: str | float) -> str | float:
    if isinstance(shrinkage, str):
        s = shrinkage.strip().lower()
        if s != "eb":
            raise ValueError(f"shrinkage string must be 'eb', got {shrinkage!r}")
        return "eb"
    val = float(shrinkage)
    if not np.isfinite(val) or not (0.0 <= val <= 1.0):
        raise ValueError(f"shrinkage must be 'eb' or a float in [0, 1], got {shrinkage!r}")
    return val


def estimate_control_variate_beta(
    c_pilot: np.ndarray | Sequence[float],
    t_pilot: np.ndarray | Sequence[float],
    *,
    weights: Sequence[float] | np.ndarray | None = None,
    min_rho: float = 0.0,
    shrinkage: str | float = 0.0,
    beta_bounds: tuple[float, float] | None = None,
) -> float:
    """Estimate variance-minimizing ``beta = Cov_w(C, T) / Var_w(T)`` strictly on pilot draws.

    Accepts 1-D ``(K,)``, 2-D ``(K, H)``, or 3-D ``(n_origins, K, H)`` arrays.
    Means are removed strictly within each ``(origin, hour)`` cell before pooling
    so between-origin emission shifts or diurnal changes never confound within-origin
    weather covariance.

    Optional conservative regularization:

    * ``min_rho``: if pooled within-origin correlation ``|rho| < min_rho``, gate
      ``beta`` to ``0.0`` (safe unbiased fallback to plain Monte Carlo).
    * ``shrinkage``: either ``'eb'`` (empirical-Bayes reliability shrinkage using
      independent origin-draw degrees of freedom) or a float in ``[0, 1]``
      shrinking ``beta`` linearly toward ``0.0`` via ``(1 - shrinkage) * beta``.
    """
    mr = float(min_rho)
    if not np.isfinite(mr) or not (0.0 <= mr <= 1.0):
        raise ValueError(f"min_rho must lie in [0, 1], got {min_rho!r}")
    sh = _validate_shrinkage(shrinkage)

    c = np.asarray(c_pilot, dtype=np.float64)
    t = np.asarray(t_pilot, dtype=np.float64)
    if c.shape != t.shape or c.ndim not in (1, 2, 3):
        raise ValueError(
            f"c_pilot and t_pilot must share 1-D, 2-D, or 3-D shape, got {c.shape} and {t.shape}"
        )
    draw_axis = 1 if c.ndim == 3 else 0
    if c.shape[draw_axis] < 2:
        raise ValueError(
            f"c_pilot and t_pilot require >= 2 draws along axis {draw_axis}, got shape {c.shape}"
        )
    w = normalize_pool_weights(c.shape[draw_axis], weights)
    if c.ndim == 1:
        c3 = c[None, :, None]
        t3 = t[None, :, None]
    elif c.ndim == 2:
        c3 = c[None, :, :]
        t3 = t[None, :, :]
    else:
        c3 = c
        t3 = t

    num = 0.0
    denom = 0.0
    var_c = 0.0
    n_eff_sum = 0.0
    h_dim = max(1, c3.shape[2])
    for a in range(c3.shape[0]):
        for h in range(c3.shape[2]):
            ch, th = c3[a, :, h], t3[a, :, h]
            fin = np.isfinite(ch) & np.isfinite(th) & (w > 0.0)
            if int(fin.sum()) < 2:
                continue
            wf = normalize_pool_weights(int(fin.sum()), w[fin])
            dc = ch[fin] - float(np.sum(wf * ch[fin]))
            dt = th[fin] - float(np.sum(wf * th[fin]))
            num += float(np.sum(wf * dc * dt))
            denom += float(np.sum(wf * dt * dt))
            var_c += float(np.sum(wf * dc * dc))
            w2 = float(np.sum(wf * wf))
            if w2 < 1.0:
                n_eff_sum += max(0.0, (1.0 / w2) - 1.0)
    if not np.isfinite(denom) or denom <= 1e-12:
        return 0.0
    rho = (
        float(num / np.sqrt(var_c * denom))
        if (np.isfinite(var_c) and var_c > 1e-12 and denom > 1e-12)
        else 0.0
    )
    if abs(rho) < mr:
        return 0.0

    beta = float(num / denom)
    if sh == "eb":
        # Average effective draws across correlated horizon steps so H does not inflate DoF
        n_eff_draws = max(n_eff_sum / float(h_dim), 1.0)
        r2 = float(np.clip(rho * rho, 0.0, 1.0))
        eb_denom = r2 + (1.0 - r2) / n_eff_draws
        reliability = (r2 / eb_denom) if eb_denom > 1e-12 else 0.0
        beta *= reliability
    elif isinstance(sh, float) and sh > 0.0:
        beta *= 1.0 - sh

    if beta_bounds is not None:
        lo, hi = float(beta_bounds[0]), float(beta_bounds[1])
        if lo > hi:
            raise ValueError(f"beta_bounds must satisfy lo <= hi, got {beta_bounds!r}")
        beta = float(np.clip(beta, lo, hi))
    return float(beta)


def allocate_cv_draw_budget(
    c_pilot: np.ndarray | Sequence[float],
    t_pilot: np.ndarray | Sequence[float],
    *,
    target_se: float,
    beta: float | None = None,
    weights: Sequence[float] | np.ndarray | None = None,
    min_draws: int = 4,
    max_draws: int = 64,
    min_rho: float = 0.0,
    shrinkage: str | float = 0.0,
    beta_bounds: tuple[float, float] | None = (-2.0, 2.0),
    safety_factor: float = 1.25,
) -> dict[str, Any]:
    """Allocate a deterministic, unbiased CV draw count ``K_cv`` strictly from pilot draws.

    Uses cross-origin leave-one-origin-out (LOO) CV residual variance when
    ``c_pilot`` has ``>= 2`` origins (or DoF-inflated single-origin variance
    otherwise) multiplied by ``safety_factor`` so holdout SE is not optimistically
    under-allocated. Locking ``K_cv`` strictly on pilot data avoids optional-stopping
    bias on held-out origins.
    """
    tse = float(target_se)
    if not np.isfinite(tse) or tse <= 0.0:
        raise ValueError(f"target_se must be finite and > 0, got {target_se!r}")
    lo_k, hi_k = int(min_draws), int(max_draws)
    if lo_k < 1 or hi_k < lo_k:
        raise ValueError(f"Require 1 <= min_draws <= max_draws, got ({min_draws}, {max_draws})")
    sf = float(safety_factor)
    if not np.isfinite(sf) or sf < 1.0:
        raise ValueError(f"safety_factor must be finite and >= 1.0, got {safety_factor!r}")

    c = np.asarray(c_pilot, dtype=np.float64)
    t = np.asarray(t_pilot, dtype=np.float64)
    if c.shape != t.shape or c.ndim not in (1, 2, 3):
        raise ValueError(
            f"c_pilot and t_pilot must share 1-D, 2-D, or 3-D shape, got {c.shape} and {t.shape}"
        )
    draw_axis = 1 if c.ndim == 3 else 0
    if c.shape[draw_axis] < 2:
        raise ValueError(
            f"c_pilot and t_pilot require >= 2 draws along axis {draw_axis}, got shape {c.shape}"
        )
    w = normalize_pool_weights(c.shape[draw_axis], weights)
    w2 = float(np.sum(w * w))
    if 1.0 - w2 <= 1e-12:
        raise ValueError(
            "weights are concentrated on a single draw; cannot estimate pilot variance"
        )
    if c.ndim == 1:
        c3, t3 = c[None, :, None], t[None, :, None]
    elif c.ndim == 2:
        c3, t3 = c[None, :, :], t[None, :, :]
    else:
        c3, t3 = c, t

    def _cell_var(arr_2d: np.ndarray) -> float:
        # arr_2d: (K, H)
        vals: list[float] = []
        for h in range(arr_2d.shape[1]):
            col = arr_2d[:, h]
            fin = np.isfinite(col) & (w > 0.0)
            if int(fin.sum()) < 2:
                continue
            wf = normalize_pool_weights(int(fin.sum()), w[fin])
            wf2 = float(np.sum(wf * wf))
            if 1.0 - wf2 <= 1e-12:
                continue
            mu = float(np.sum(wf * col[fin]))
            vals.append(float(np.sum(wf * (col[fin] - mu) ** 2) / (1.0 - wf2)))
        return float(np.mean(vals)) if vals else 0.0

    n_origins = c3.shape[0]
    mc_vars = [_cell_var(c3[a]) for a in range(n_origins)]
    pilot_mc_var = float(np.mean(mc_vars))

    used_loo = False
    if beta is not None:
        beta_used = float(beta)
        if not np.isfinite(beta_used):
            raise ValueError(f"beta must be finite, got {beta!r}")
        cv_vars = [_cell_var(c3[a] - beta_used * t3[a]) for a in range(n_origins)]
        pilot_cv_var_oof = float(np.mean(cv_vars))
    else:
        beta_used = estimate_control_variate_beta(
            c3,
            t3,
            weights=w,
            min_rho=min_rho,
            shrinkage=shrinkage,
            beta_bounds=beta_bounds,
        )
        if n_origins >= 2:
            used_loo = True
            loo_vars: list[float] = []
            idx_all = np.arange(n_origins)
            for a in range(n_origins):
                other = idx_all != a
                b_oof = estimate_control_variate_beta(
                    c3[other],
                    t3[other],
                    weights=w,
                    min_rho=min_rho,
                    shrinkage=shrinkage,
                    beta_bounds=beta_bounds,
                )
                loo_vars.append(_cell_var(c3[a] - b_oof * t3[a]))
            pilot_cv_var_oof = float(np.mean(loo_vars))
        else:
            # Single-origin pilot: apply DoF correction for estimating beta on the same K draws
            k_eff = 1.0 / w2
            dof_scale = (k_eff - 1.0) / max(k_eff - 2.0, 1.0)
            pilot_cv_var_oof = float(_cell_var(c3[0] - beta_used * t3[0]) * dof_scale)

    tse2 = tse * tse
    k_mc_raw = max(1, int(math.ceil(sf * pilot_mc_var / tse2)))
    k_cv_raw = max(1, int(math.ceil(sf * pilot_cv_var_oof / tse2)))
    k_mc = int(min(max(k_mc_raw, lo_k), hi_k))
    k_cv = int(min(max(k_cv_raw, lo_k), hi_k))
    oof_vr = float(100.0 * (1.0 - pilot_cv_var_oof / pilot_mc_var)) if pilot_mc_var > 1e-12 else 0.0
    return {
        "k_cv": k_cv,
        "k_mc": k_mc,
        "k_cv_unclamped": k_cv_raw,
        "k_mc_unclamped": k_mc_raw,
        "speedup_ratio": float(k_mc / max(k_cv, 1)),
        "beta_used": float(beta_used),
        "pilot_mc_var": float(pilot_mc_var),
        "pilot_cv_var_oof": float(pilot_cv_var_oof),
        "oof_variance_reduction_pct": oof_vr,
        "target_se": tse,
        "safety_factor": sf,
        "used_loo_origins": used_loo,
    }


def exact_surrogate_expectation(
    surrogate: Any,
    x_fixed: pd.DataFrame,
    w_pool: pd.DataFrame,
    met_cols: Sequence[str],
    *,
    feature_cols: Sequence[str] | None = None,
    pool_weights: Sequence[float] | np.ndarray | None = None,
    row_strata: Sequence[int] | np.ndarray | None = None,
    pool_strata: Sequence[int] | np.ndarray | None = None,
    n_strata: int | None = None,
) -> np.ndarray:
    """Compute exact expectation ``E_W[T(x_fixed, W)]`` over finite weather pool ``(w_pool, pool_weights)``.

    Uses Rust ``exact_tree_normalise`` / ``exact_tree_normalise_stratified`` when
    ``surrogate`` is a supported tree ensemble and the kernel is available;
    otherwise computes the exact weighted average over ``w_pool`` in NumPy.
    """
    if x_fixed.empty or w_pool.empty:
        raise ValueError("x_fixed and w_pool must be non-empty DataFrames")
    met_list = list(dict.fromkeys(str(c) for c in met_cols))

    # Detect trained model feature order when available so column permutations cannot scramble predictions
    ens = (
        None
        if callable(surrogate) and not hasattr(surrogate, "predict")
        else extract_tree_ensemble(surrogate)
    )
    model_feats: list[str] | None = None
    if ens is not None:
        model_feats = list(ens.feature_names)
    else:
        raw_fn = getattr(surrogate, "feature_names_in_", None)
        if raw_fn is None:
            raw_fn = getattr(surrogate, "feature_name_", None)
        if raw_fn is not None:
            model_feats = [str(c) for c in raw_fn]

    if feature_cols is not None:
        cols = list(feature_cols)
        if model_feats is not None and set(cols) == set(model_feats):
            cols = list(model_feats)
    elif model_feats is not None and set(model_feats).issubset(x_fixed.columns):
        cols = list(model_feats)
    else:
        cols = list(x_fixed.columns)

    missing_x = [c for c in cols if c not in x_fixed.columns]
    if missing_x:
        raise KeyError(f"x_fixed missing feature column(s): {missing_x}")
    missing_w = [c for c in met_list if c not in w_pool.columns]
    if missing_w:
        raise KeyError(f"w_pool missing meteorological column(s): {missing_w}")

    w_norm = normalize_pool_weights(len(w_pool), pool_weights)
    use_strata = row_strata is not None or pool_strata is not None
    if use_strata and (row_strata is None or pool_strata is None):
        raise ValueError("Provide both `row_strata` and `pool_strata` for stratified integration")

    # Fast exact Rust tree-ensemble integration path when available
    if ens is not None and list(ens.feature_names) == cols:
        mask = np.array([c in set(met_list) for c in ens.feature_names], dtype=np.uint8)
        x_base = x_fixed[cols].copy()
        w_base = pd.DataFrame(
            {
                c: w_pool[c].to_numpy() if c in w_pool.columns else np.zeros(len(w_pool))
                for c in cols
            }
        )
        x_mat_r = ens.prepare_matrix(x_base)
        w_mat_r = ens.prepare_matrix(w_base)
        if x_mat_r is not None and w_mat_r is not None:
            if not use_strata:
                exact = rust_exact_normalise(
                    ens,
                    x_mat_r,
                    w_mat_r,
                    mask,
                    pool_weights=w_norm if pool_weights is not None else None,
                )
                if exact is not None:
                    return np.asarray(exact, dtype=np.float64)
            elif pool_weights is None:
                r_st = np.asarray(row_strata, dtype=np.int32).ravel()
                p_st = np.asarray(pool_strata, dtype=np.int32).ravel()
                ns = (
                    int(n_strata)
                    if n_strata is not None
                    else int(max(np.max(r_st), np.max(p_st)) + 1)
                )
                exact = rust_exact_normalise_stratified(
                    ens,
                    x_mat_r,
                    w_mat_r,
                    mask,
                    r_st,
                    p_st,
                    ns,
                )
                if exact is not None:
                    return np.asarray(exact, dtype=np.float64)

    # Exact pure-NumPy enumeration over the explicit finite weather pool
    predict_fn: Callable[[pd.DataFrame], np.ndarray] = (
        (lambda frame: np.asarray(surrogate.predict(frame[cols]), dtype=np.float64).ravel())
        if hasattr(surrogate, "predict")
        else (lambda frame: np.asarray(surrogate(frame[cols]), dtype=np.float64).ravel())
    )
    n_rows = len(x_fixed)
    out = np.empty(n_rows, dtype=np.float64)

    if not use_strata:
        # Evaluate all (row, pool_entry) combinations in vectorized chunks
        n_pool = len(w_pool)
        x_mat = x_fixed[cols].reset_index(drop=True)
        w_met = w_pool[met_list].reset_index(drop=True)
        for i in range(n_rows):
            grid = pd.DataFrame(
                np.repeat(x_mat.iloc[i : i + 1].to_numpy(), n_pool, axis=0), columns=cols
            )
            for col in cols:
                grid[col] = grid[col].astype(x_mat[col].dtype, copy=False)
            for mcol in met_list:
                grid[mcol] = w_met[mcol].to_numpy()
            preds = predict_fn(grid)
            out[i] = float(np.sum(w_norm * preds))
        return out

    r_st = np.asarray(row_strata, dtype=np.int32).ravel()
    p_st = np.asarray(pool_strata, dtype=np.int32).ravel()
    if r_st.size != n_rows or p_st.size != len(w_pool):
        raise ValueError("row_strata/pool_strata lengths must match x_fixed and w_pool")
    x_mat = x_fixed[cols].reset_index(drop=True)
    w_met = w_pool[met_list].reset_index(drop=True)
    for i in range(n_rows):
        sel = np.flatnonzero(p_st == r_st[i])
        if sel.size == 0:
            raise ValueError(f"Stratum {int(r_st[i])} has zero entries in w_pool")
        ws = normalize_pool_weights(sel.size, w_norm[sel])
        grid = pd.DataFrame(
            np.repeat(x_mat.iloc[i : i + 1].to_numpy(), sel.size, axis=0), columns=cols
        )
        for col in cols:
            grid[col] = grid[col].astype(x_mat[col].dtype, copy=False)
        for mcol in met_list:
            grid[mcol] = w_met[mcol].iloc[sel].to_numpy()
        out[i] = float(np.sum(ws * predict_fn(grid)))
    return out


def exact_trajectory_surrogate_expectation(
    surrogate: Any,
    x_fixed: pd.DataFrame,
    w_pool: pd.DataFrame,
    met_cols: Sequence[str],
    *,
    feature_cols: Sequence[str] | None = None,
    traj_weights: Sequence[float] | np.ndarray | None = None,
) -> np.ndarray:
    """Compute exact expectation over all contiguous ``len(x_fixed)``-step trajectories in ``w_pool``.

    For horizon length ``H = len(x_fixed)`` and pool length ``N = len(w_pool) >= H``,
    there are ``M = N - H + 1`` contiguous trajectories ``j = 0 .. M - 1`` weighted
    by ``traj_weights``. At each step ``h in 0 .. H - 1``, trajectory ``j`` places
    row ``j + h`` of ``w_pool`` at step ``h``, so the exact trajectory expectation
    equals the weighted pointwise expectation over ``w_pool.iloc[h : h + M]``.
    """
    bh = len(x_fixed)
    n_pool = len(w_pool)
    if bh < 1:
        raise ValueError("x_fixed must be non-empty")
    if n_pool < bh:
        raise ValueError(
            f"w_pool length ({n_pool}) must be >= trajectory horizon ({bh}) for record_trajectory"
        )
    m = n_pool - bh + 1
    tw = normalize_pool_weights(m, traj_weights)
    out = np.empty(bh, dtype=np.float64)
    for h in range(bh):
        out[h] = float(
            exact_surrogate_expectation(
                surrogate,
                x_fixed.iloc[h : h + 1],
                w_pool.iloc[h : h + m],
                met_cols,
                feature_cols=feature_cols,
                pool_weights=tw,
            )[0]
        )
    return out


def apply_control_variate_mean(
    c_draws: np.ndarray | Sequence[float],
    t_draws: np.ndarray | Sequence[float],
    mu_t_exact: np.ndarray | Sequence[float] | float,
    *,
    beta: float = 1.0,
    draw_weights: Sequence[float] | np.ndarray | None = None,
    quantity: str = CONTROL_VARIATE_QUANTITY,
    quantiles: Any = None,
) -> ControlVariateEstimate:
    """Apply mean-only control-variate adjustment ``C - beta * (T - mu_T)`` across ``K`` draws.

    Strictly restricted to ``quantity='mean'``; passing ``quantiles`` or any
    non-mean quantity raises ``ValueError``.
    """
    _assert_mean_only_quantity(quantity, quantiles=quantiles)

    c = np.asarray(c_draws, dtype=np.float64)
    t = np.asarray(t_draws, dtype=np.float64)
    if c.shape != t.shape or c.ndim not in (1, 2) or c.shape[0] < 1:
        raise ValueError(
            f"c_draws and t_draws must have matching 1-D or 2-D shapes with K >= 1, got {c.shape} and {t.shape}"
        )
    squeezed = c.ndim == 1
    c2 = c[:, None] if squeezed else c
    t2 = t[:, None] if squeezed else t
    k, h = c2.shape
    mu_t = np.broadcast_to(np.asarray(mu_t_exact, dtype=np.float64), (h,)).copy()
    if not bool(np.all(np.isfinite(mu_t))):
        raise ValueError("mu_t_exact must contain only finite values")
    w = normalize_pool_weights(k, draw_weights)
    b = float(beta)
    if not np.isfinite(b):
        raise ValueError(f"beta must be finite, got {beta!r}")

    adj = c2 - b * (t2 - mu_t[None, :])
    mc_mean = np.sum(w[:, None] * c2, axis=0)
    t_mc_mean = np.sum(w[:, None] * t2, axis=0)
    cv_mean = np.sum(w[:, None] * adj, axis=0)

    w2_sum = float(np.sum(w * w))
    if k >= 2 and (1.0 - w2_sum) > 1e-12:
        # Weighted effective sample size n_eff = 1 / sum(w^2) and Bessel-corrected SE
        denom = 1.0 - w2_sum
        var_mc_vec = np.sum(w[:, None] * (c2 - mc_mean[None, :]) ** 2, axis=0) / denom
        var_cv_vec = np.sum(w[:, None] * (adj - cv_mean[None, :]) ** 2, axis=0) / denom
        mc_se = np.sqrt(np.maximum(var_mc_vec * w2_sum, 0.0))
        cv_se = np.sqrt(np.maximum(var_cv_vec * w2_sum, 0.0))
        mean_vmc = float(np.mean(var_mc_vec))
        mean_vcv = float(np.mean(var_cv_vec))
        var_red = float(100.0 * (1.0 - mean_vcv / mean_vmc)) if mean_vmc > 1e-12 else 0.0
        dc = c2 - mc_mean[None, :]
        dt = t2 - t_mc_mean[None, :]
        cov_ct = float(np.mean(np.sum(w[:, None] * dc * dt, axis=0)))
        sd_c = float(np.sqrt(max(float(np.mean(np.sum(w[:, None] * dc * dc, axis=0))), 0.0)))
        sd_t = float(np.sqrt(max(float(np.mean(np.sum(w[:, None] * dt * dt, axis=0))), 0.0)))
        rho = float(cov_ct / (sd_c * sd_t)) if (sd_c > 1e-12 and sd_t > 1e-12) else 0.0
    else:
        mc_se = np.full(h, np.nan, dtype=np.float64)
        cv_se = np.full(h, np.nan, dtype=np.float64)
        var_red = 0.0
        rho = float("nan")

    if squeezed:
        return ControlVariateEstimate(
            cv_mean=cv_mean[0:1],
            mc_mean=mc_mean[0:1],
            surrogate_mc_mean=t_mc_mean[0:1],
            surrogate_exact_mean=mu_t[0:1],
            beta=b,
            mc_se=mc_se[0:1],
            cv_se=cv_se[0:1],
            variance_reduction_pct=var_red,
            rho=rho,
            n_draws=k,
        )
    return ControlVariateEstimate(
        cv_mean=cv_mean,
        mc_mean=mc_mean,
        surrogate_mc_mean=t_mc_mean,
        surrogate_exact_mean=mu_t,
        beta=b,
        mc_se=mc_se,
        cv_se=cv_se,
        variance_reduction_pct=var_red,
        rho=rho,
        n_draws=k,
    )


def verify_control_variate_unbiasedness(
    c_pop: np.ndarray | Sequence[float],
    t_pop: np.ndarray | Sequence[float],
    *,
    pool_weights: Sequence[float] | np.ndarray | None = None,
    beta: float = 1.0,
    surrogate_mu: np.ndarray | Sequence[float] | float | None = None,
    draw_count: int = 8,
    n_mc_trials: int = 0,
    seed: int = 42,
    quantity: str = CONTROL_VARIATE_QUANTITY,
    atol: float = 1e-10,
) -> dict[str, Any]:
    """Verify exact expectation consistency ``E[Y_cv] == E[Y_exhaustive]`` on a finite pool.

    Supports arbitrary non-uniform ``pool_weights`` and an optional mismatched
    ``surrogate_mu`` (to quantify exact bias induced by a wrong reference pool).
    """
    _assert_mean_only_quantity(quantity)
    c = np.asarray(c_pop, dtype=np.float64)
    t = np.asarray(t_pop, dtype=np.float64)
    if c.shape != t.shape or c.ndim not in (1, 2) or c.shape[0] < 2:
        raise ValueError(
            f"c_pop and t_pop must share 1-D or 2-D shape with >= 2 states, got {c.shape} and {t.shape}"
        )
    c2 = c[:, None] if c.ndim == 1 else c
    t2 = t[:, None] if t.ndim == 1 else t
    m, h = c2.shape
    p = normalize_pool_weights(m, pool_weights)
    b = float(beta)
    k = max(1, int(draw_count))

    mu_c_exact = np.sum(p[:, None] * c2, axis=0)
    mu_t_true = np.sum(p[:, None] * t2, axis=0)
    mu_t_used = (
        mu_t_true.copy()
        if surrogate_mu is None
        else np.broadcast_to(np.asarray(surrogate_mu, dtype=np.float64), (h,)).copy()
    )

    cv_pop = c2 - b * (t2 - mu_t_used[None, :])
    expected_cv = np.sum(p[:, None] * cv_pop, axis=0)
    bias_vec = expected_cv - mu_c_exact
    max_abs_bias = float(np.max(np.abs(bias_vec)))

    dc = c2 - mu_c_exact[None, :]
    dt = t2 - mu_t_true[None, :]
    dcv = cv_pop - expected_cv[None, :]
    var_mc = float(np.mean(np.sum(p[:, None] * dc * dc, axis=0)))
    var_t = float(np.mean(np.sum(p[:, None] * dt * dt, axis=0)))
    cov_ct = float(np.mean(np.sum(p[:, None] * dc * dt, axis=0)))
    var_cv = float(np.mean(np.sum(p[:, None] * dcv * dcv, axis=0)))
    mse_cv = var_cv / float(k) + float(np.mean(bias_vec * bias_vec))
    mse_mc = var_mc / float(k)

    rho = float(cov_ct / np.sqrt(var_mc * var_t)) if (var_mc > 1e-12 and var_t > 1e-12) else 0.0
    beta_opt = float(cov_ct / var_t) if var_t > 1e-12 else 0.0
    var_red_pct = float(100.0 * (1.0 - var_cv / var_mc)) if var_mc > 1e-12 else 0.0

    out: dict[str, Any] = {
        "n_pool": m,
        "horizon": h,
        "draw_count": k,
        "beta": b,
        "beta_optimal": beta_opt,
        "rho": rho,
        "mu_c_exact": float(np.mean(mu_c_exact)),
        "mu_t_true": float(np.mean(mu_t_true)),
        "mu_t_used": float(np.mean(mu_t_used)),
        "expected_cv_mean": float(np.mean(expected_cv)),
        "expectation_bias": float(np.mean(bias_vec)),
        "max_abs_expectation_bias": max_abs_bias,
        "is_unbiased": bool(max_abs_bias <= float(atol)),
        "var_mc_per_draw": var_mc,
        "var_cv_per_draw": var_cv,
        "mc_rmse": float(np.sqrt(max(mse_mc, 0.0))),
        "cv_rmse": float(np.sqrt(max(mse_cv, 0.0))),
        "variance_reduction_pct": var_red_pct,
    }

    if int(n_mc_trials) > 0:
        rng = np.random.default_rng(int(seed))
        idx = rng.choice(m, size=(int(n_mc_trials), k), replace=True, p=p)
        mc_est = c2[idx].mean(axis=1)  # (R, H)
        cv_est = cv_pop[idx].mean(axis=1)  # (R, H)
        out["empirical_mc_bias"] = float(np.mean(mc_est.mean(axis=0) - mu_c_exact))
        out["empirical_cv_bias"] = float(np.mean(cv_est.mean(axis=0) - mu_c_exact))
        emp_mc_mse = float(np.mean((mc_est - mu_c_exact[None, :]) ** 2))
        emp_cv_mse = float(np.mean((cv_est - mu_c_exact[None, :]) ** 2))
        out["empirical_mc_rmse"] = float(np.sqrt(max(emp_mc_mse, 0.0)))
        out["empirical_cv_rmse"] = float(np.sqrt(max(emp_cv_mse, 0.0)))
        out["empirical_mse_reduction_pct"] = (
            float(100.0 * (1.0 - emp_cv_mse / emp_mc_mse)) if emp_mc_mse > 1e-12 else 0.0
        )
    return out


def run_control_variate_acceptance_cases(
    *, seed: int = 42, draw_count: int = 8, n_mc_trials: int = 1500
) -> pd.DataFrame:
    """Run all four PR 3 exhaustive-expectation CV acceptance checks.

    Covers:
    1. Positive correlation (baseline sanity)
    2. Zero correlation (unbiased; fixed ``beta=1`` inflates variance, learned ``beta~0`` avoids loss)
    3. Anti-correlation (unbiased; fixed ``beta=1`` inflates variance, learned ``beta<0`` reduces variance)
    4. Mismatched reference pool (explicit non-zero bias detected)
    5. Unequal weather weights (exact unbiasedness when weights match; bias when unweighted ``mu_T`` is used)
    """
    rng = np.random.default_rng(int(seed))
    m = 64
    z1 = rng.normal(0.0, 10.0, size=(m, 6))
    z2 = rng.normal(0.0, 10.0, size=(m, 6))
    # Orthogonalize z2 against z1 per column for exact zero correlation
    for h in range(z1.shape[1]):
        z1[:, h] -= z1[:, h].mean()
        z2[:, h] -= z2[:, h].mean()
        proj = float(np.dot(z2[:, h], z1[:, h]) / np.dot(z1[:, h], z1[:, h]))
        z2[:, h] -= proj * z1[:, h]

    c_base = 40.0 + z1
    t_pos = 38.0 + 0.85 * z1 + 0.35 * z2
    t_zero = 38.0 + z2
    t_anti = 38.0 - 0.85 * z1 + 0.35 * z2

    raw_w = np.exp(np.linspace(-1.2, 1.2, m))
    w_unequal = raw_w / raw_w.sum()

    # Pilot split (first half) for out-of-fold beta check on anti/zero cases
    beta_zero_opt = estimate_control_variate_beta(c_base, t_zero)
    beta_anti_opt = estimate_control_variate_beta(c_base, t_anti)
    beta_unequal_opt = estimate_control_variate_beta(c_base, t_pos, weights=w_unequal)

    cases: list[tuple[str, dict[str, Any]]] = [
        (
            "positive_corr_unit_beta",
            verify_control_variate_unbiasedness(
                c_base, t_pos, beta=1.0, draw_count=draw_count, n_mc_trials=n_mc_trials, seed=seed
            ),
        ),
        (
            "zero_corr_fixed_beta1",
            verify_control_variate_unbiasedness(
                c_base, t_zero, beta=1.0, draw_count=draw_count, n_mc_trials=n_mc_trials, seed=seed
            ),
        ),
        (
            "zero_corr_opt_beta",
            verify_control_variate_unbiasedness(
                c_base,
                t_zero,
                beta=beta_zero_opt,
                draw_count=draw_count,
                n_mc_trials=n_mc_trials,
                seed=seed,
            ),
        ),
        (
            "anti_corr_fixed_beta1",
            verify_control_variate_unbiasedness(
                c_base, t_anti, beta=1.0, draw_count=draw_count, n_mc_trials=n_mc_trials, seed=seed
            ),
        ),
        (
            "anti_corr_opt_beta",
            verify_control_variate_unbiasedness(
                c_base,
                t_anti,
                beta=beta_anti_opt,
                draw_count=draw_count,
                n_mc_trials=n_mc_trials,
                seed=seed,
            ),
        ),
        (
            "mismatched_pool_wrong_mu",
            verify_control_variate_unbiasedness(
                c_base,
                t_pos,
                beta=1.0,
                surrogate_mu=t_pos.mean(axis=0) + 6.5,
                draw_count=draw_count,
                n_mc_trials=n_mc_trials,
                seed=seed,
            ),
        ),
        (
            "unequal_weights_matched",
            verify_control_variate_unbiasedness(
                c_base,
                t_pos,
                pool_weights=w_unequal,
                beta=beta_unequal_opt,
                draw_count=draw_count,
                n_mc_trials=n_mc_trials,
                seed=seed,
            ),
        ),
        (
            "unequal_weights_unweighted_mu_mismatch",
            verify_control_variate_unbiasedness(
                c_base,
                t_pos,
                pool_weights=w_unequal,
                beta=1.0,
                surrogate_mu=t_pos.mean(axis=0),
                draw_count=draw_count,
                n_mc_trials=n_mc_trials,
                seed=seed,
            ),
        ),
    ]
    return pd.DataFrame([{"case": name, **res} for name, res in cases])


# ---------------------------------------------------------------------------
# Pre-intervention freeze policy invariance verification
# ---------------------------------------------------------------------------


def verify_pre_intervention_freeze_invariance(
    estimator: Any,
    df: pd.DataFrame,
    target: str,
    *,
    freeze_at: pd.Timestamp | str,
    met_features: Sequence[str] | None = None,
    context_length: int = 168,
    block_h: int = 24,
    stride: int = 24,
    n_resamples: int = 8,
    pool: pd.DataFrame | None = None,
    perturbation: float = 500.0,
    seed: int = 42,
    atol: float = 1e-10,
) -> dict[str, Any]:
    """Verify that mutating post-intervention target values leaves the frozen no-policy baseline invariant."""
    if target not in df.columns:
        raise KeyError(f"target {target!r} absent from frame")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("df must have a DatetimeIndex")

    work = df.copy()
    if not all(c in work.columns for c in _CALENDAR_COLS):
        work = add_calendar_covariates(work)
    freeze_ts = pd.Timestamp(freeze_at)
    post_mask = work.index >= freeze_ts
    if not bool(post_mask.any()):
        raise ValueError(f"freeze_at={freeze_ts} leaves no post-intervention timestamps")

    met = (
        list(met_features)
        if met_features is not None
        else [
            c
            for c in work.columns
            if c != target and c not in _CALENDAR_COLS and pd.api.types.is_numeric_dtype(work[c])
        ]
    )
    design = ICNDesign(
        block_h=int(block_h),
        stride=int(stride),
        context_length=int(context_length),
        n_resamples=int(n_resamples),
        direction="forward",
        task_mode="pre_intervention_frozen",
        freeze_at=str(freeze_ts),
        pool="record_pointwise",
        aggregate="mean",
        point_estimate="quantile_mean",
        seed=int(seed),
    )

    mut = work.copy()
    mut.loc[post_mask, target] = mut.loc[post_mask, target].to_numpy(dtype=float) + float(
        perturbation
    )

    res_orig = normalise_in_context(
        estimator, work, target, design=design, met_features=met, pool=pool
    )
    res_mut = normalise_in_context(
        estimator, mut, target, design=design, met_features=met, pool=pool
    )

    post_idx = work.index[post_mask]
    lvl_a = res_orig.level.reindex(post_idx).to_numpy(dtype=float)
    lvl_b = res_mut.level.reindex(post_idx).to_numpy(dtype=float)
    fin_l = np.isfinite(lvl_a) & np.isfinite(lvl_b)
    if not bool(fin_l.any()):
        raise DataError(
            f"No finite post-intervention baseline estimates after freeze_at={freeze_ts}"
        )
    max_diff_level = float(np.max(np.abs(lvl_a[fin_l] - lvl_b[fin_l])))

    lvl_all_a = res_orig.level.reindex(work.index).to_numpy(dtype=float)
    lvl_all_b = res_mut.level.reindex(work.index).to_numpy(dtype=float)
    fin_all = np.isfinite(lvl_all_a) & np.isfinite(lvl_all_b)
    max_diff_level_all = (
        float(np.max(np.abs(lvl_all_a[fin_all] - lvl_all_b[fin_all])))
        if bool(fin_all.any())
        else max_diff_level
    )

    max_diff_factual = float("nan")
    if res_orig.factual is not None and res_mut.factual is not None:
        fa = res_orig.factual.reindex(post_idx).to_numpy(dtype=float)
        fb = res_mut.factual.reindex(post_idx).to_numpy(dtype=float)
        fin_f = np.isfinite(fa) & np.isfinite(fb)
        if bool(fin_f.any()):
            max_diff_factual = float(np.max(np.abs(fa[fin_f] - fb[fin_f])))

    obs_a = work.loc[post_idx, target].to_numpy(dtype=float)
    obs_b = mut.loc[post_idx, target].to_numpy(dtype=float)
    fin_o = np.isfinite(obs_a) & np.isfinite(obs_b)
    obs_changed = bool(fin_o.any() and np.max(np.abs(obs_b[fin_o] - obs_a[fin_o])) > 0.0)
    passed = bool(
        obs_changed
        and max_diff_level <= float(atol)
        and max_diff_level_all <= float(atol)
        and (np.isnan(max_diff_factual) or max_diff_factual <= float(atol))
    )
    return {
        "passed": passed,
        "freeze_at": str(freeze_ts),
        "n_post_hours": int(fin_l.sum()),
        "perturbation": float(perturbation),
        "post_obs_changed": obs_changed,
        "max_abs_diff_level": max_diff_level,
        "max_abs_diff_level_all": max_diff_level_all,
        "max_abs_diff_factual": max_diff_factual,
        "atol": float(atol),
    }


# ---------------------------------------------------------------------------
# Two-stage selection -> lock -> holdout unified experiment framework
# ---------------------------------------------------------------------------


def _freeze_mapping_value(val: Any) -> Any:
    if isinstance(val, Mapping):
        return MappingProxyType({str(k): _freeze_mapping_value(v) for k, v in val.items()})
    if isinstance(val, list):
        return tuple(_freeze_mapping_value(v) for v in val)
    return val


def _thaw_mapping_value(val: Any) -> Any:
    if isinstance(val, Mapping):
        return {str(k): _thaw_mapping_value(v) for k, v in val.items()}
    if isinstance(val, tuple):
        return [_thaw_mapping_value(v) for v in val]
    return val


@dataclass(frozen=True)
class LockedExperimentConfig:
    """Immutable configuration locked after pre-period/out-of-fold selection before holdout testing."""

    paired_mode: str = "additive"
    block_h: int = 24
    stride: int = 24
    cv_beta: float = 1.0
    cv_quantity: str = CONTROL_VARIATE_QUANTITY
    debias_method: str = "ridge"
    context_length: int = 168
    n_resamples: int = 8
    pool_mode: str = "record_pointwise"
    selection_objective: str = "combined"
    selection_provenance: Mapping[str, Any] = field(default_factory=dict)
    cv_min_rho: float = 0.0
    cv_shrinkage: str | float = 0.0
    cv_use_met_memory: bool = False
    cv_memory_tau_hours: float = 24.0
    cv_beta_mode: str = "locked"

    def __post_init__(self) -> None:
        if self.paired_mode not in ("additive", "log_ratio"):
            raise ValueError(
                f"paired_mode must be 'additive' or 'log_ratio', got {self.paired_mode!r}"
            )
        if int(self.block_h) < 1 or int(self.stride) < 1:
            raise ValueError(f"block_h ({self.block_h}) and stride ({self.stride}) must be >= 1")
        if not np.isfinite(float(self.cv_beta)):
            raise ValueError(f"cv_beta must be finite, got {self.cv_beta!r}")
        _assert_mean_only_quantity(self.cv_quantity)
        if self.debias_method not in ("ridge", "extratrees"):
            raise ValueError(
                f"debias_method must be 'ridge' or 'extratrees', got {self.debias_method!r}"
            )
        if int(self.context_length) < 1 or int(self.n_resamples) < 1:
            raise ValueError("context_length and n_resamples must be >= 1")
        if self.pool_mode not in ("record_pointwise", "record_trajectory"):
            raise ValueError(
                f"pool_mode must be 'record_pointwise' or 'record_trajectory', got {self.pool_mode!r}"
            )
        if not np.isfinite(float(self.cv_min_rho)) or not (0.0 <= float(self.cv_min_rho) <= 1.0):
            raise ValueError(f"cv_min_rho must lie in [0, 1], got {self.cv_min_rho!r}")
        _validate_shrinkage(self.cv_shrinkage)
        if (
            not np.isfinite(float(self.cv_memory_tau_hours))
            or float(self.cv_memory_tau_hours) <= 0.0
        ):
            raise ValueError(
                f"cv_memory_tau_hours must be finite and > 0, got {self.cv_memory_tau_hours!r}"
            )
        if self.cv_beta_mode not in ("locked", "causal_online"):
            raise ValueError(
                f"cv_beta_mode must be 'locked' or 'causal_online', got {self.cv_beta_mode!r}"
            )
        # Recursively freeze provenance so locked configs cannot be mutated in place
        object.__setattr__(
            self,
            "selection_provenance",
            _freeze_mapping_value(dict(self.selection_provenance)),
        )

    def _canonical_fields(self) -> dict[str, Any]:
        fields: dict[str, Any] = {
            "paired_mode": str(self.paired_mode),
            "block_h": int(self.block_h),
            "stride": int(self.stride),
            "cv_beta": float(self.cv_beta),
            "cv_quantity": str(self.cv_quantity),
            "debias_method": str(self.debias_method),
            "context_length": int(self.context_length),
            "n_resamples": int(self.n_resamples),
            "pool_mode": str(self.pool_mode),
            "selection_objective": str(self.selection_objective),
        }
        # Preserve v1 config_hash bit-for-bit when PR 4 optional controls are at default values
        if float(self.cv_min_rho) != 0.0:
            fields["cv_min_rho"] = float(self.cv_min_rho)
        if self.cv_shrinkage != 0.0:
            fields["cv_shrinkage"] = (
                str(self.cv_shrinkage)
                if isinstance(self.cv_shrinkage, str)
                else float(self.cv_shrinkage)
            )
        if bool(self.cv_use_met_memory):
            fields["cv_use_met_memory"] = True
            fields["cv_memory_tau_hours"] = float(self.cv_memory_tau_hours)
        if self.cv_beta_mode != "locked":
            fields["cv_beta_mode"] = str(self.cv_beta_mode)
        return fields

    def config_hash(self) -> str:
        """Return a 12-character SHA-256 fingerprint of the locked experiment parameters."""
        raw = json.dumps(self._canonical_fields(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the locked configuration and provenance into a JSON-ready mapping."""
        return {
            "schema_version": 1,
            **self._canonical_fields(),
            "selection_provenance": _thaw_mapping_value(self.selection_provenance),
            "config_hash": self.config_hash(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> LockedExperimentConfig:
        """Reconstruct a locked configuration and verify ``config_hash`` integrity when present."""
        raw_sh = payload.get("cv_shrinkage", 0.0)
        sh_val: str | float = str(raw_sh) if isinstance(raw_sh, str) else float(raw_sh)
        cfg = cls(
            paired_mode=str(payload["paired_mode"]),
            block_h=int(payload["block_h"]),
            stride=int(payload["stride"]),
            cv_beta=float(payload["cv_beta"]),
            cv_quantity=str(payload.get("cv_quantity", CONTROL_VARIATE_QUANTITY)),
            debias_method=str(payload.get("debias_method", "ridge")),
            context_length=int(payload.get("context_length", 168)),
            n_resamples=int(payload.get("n_resamples", 8)),
            pool_mode=str(payload.get("pool_mode", "record_pointwise")),
            selection_objective=str(payload.get("selection_objective", "combined")),
            selection_provenance=dict(payload.get("selection_provenance") or {}),
            cv_min_rho=float(payload.get("cv_min_rho", 0.0)),
            cv_shrinkage=sh_val,
            cv_use_met_memory=bool(payload.get("cv_use_met_memory", False)),
            cv_memory_tau_hours=float(payload.get("cv_memory_tau_hours", 24.0)),
            cv_beta_mode=str(payload.get("cv_beta_mode", "locked")),
        )
        expected_hash = payload.get("config_hash")
        if expected_hash is not None and str(expected_hash) != cfg.config_hash():
            raise ValueError(
                f"LockedExperimentConfig integrity check failed: expected hash {expected_hash!r}, "
                f"computed {cfg.config_hash()!r}"
            )
        return cfg

    def save(self, path: str | Path) -> Path:
        """Atomically persist this locked configuration to JSON with its integrity hash."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        body = json.dumps(self.to_dict(), indent=2, sort_keys=True, default=str) + "\n"
        fd, tmp_name = tempfile.mkstemp(dir=str(out_path.parent), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(body)
            os.replace(tmp_name, out_path)
        except BaseException:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> LockedExperimentConfig:
        """Load and verify a previously saved :class:`LockedExperimentConfig` JSON file."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError(f"Expected JSON object in {path}, got {type(payload).__name__}")
        return cls.from_dict(payload)


def split_benchmark_pre_holdout(
    benchmark: SyntheticBenchmark,
    *,
    split_date: pd.Timestamp | str | None = None,
    pre_frac: float = 0.5,
    min_rows: int = 48,
) -> tuple[SyntheticBenchmark, SyntheticBenchmark]:
    """Causally split a :class:`SyntheticBenchmark` into non-overlapping pre-period and holdout halves.

    Use the returned ``pre_benchmark`` inside :func:`select_experiment_config` to
    select and lock ``(paired_mode, block_h, stride, cv_beta)``, then evaluate
    the locked configuration strictly on ``holdout_benchmark``.
    """
    dates = pd.DatetimeIndex(benchmark.df["date"])
    n = len(dates)
    min_r = max(1, int(min_rows))
    if n < 2 * min_r:
        raise ValueError(
            f"Benchmark length {n} is too short to split with min_rows={min_r} per half"
        )
    if split_date is not None:
        cut_ts = pd.Timestamp(split_date)
        if dates.tz is not None and cut_ts.tz is None:
            cut_ts = cut_ts.tz_localize(dates.tz)
        elif dates.tz is None and cut_ts.tz is not None:
            cut_ts = cut_ts.tz_convert("UTC").tz_localize(None)
        pre_mask = dates < cut_ts
    else:
        frac = float(pre_frac)
        if not np.isfinite(frac) or not (0.1 <= frac <= 0.9):
            raise ValueError(f"pre_frac must lie in [0.1, 0.9], got {pre_frac!r}")
        cut_idx = int(round(n * frac))
        cut_ts = dates[min(max(cut_idx, min_r), n - min_r)]
        pre_mask = dates < cut_ts

    n_pre = int(pre_mask.sum())
    n_hold = int((~pre_mask).sum())
    if n_pre < min_r or n_hold < min_r:
        raise ValueError(
            f"split_date={cut_ts} produces pre={n_pre}, holdout={n_hold} rows; "
            f"both halves require >= {min_r} rows"
        )

    def _slice_half(mask: np.ndarray, role: str) -> SyntheticBenchmark:
        df_sub = benchmark.df.loc[mask].reset_index(drop=True)
        idx_sub = pd.DatetimeIndex(df_sub["date"])
        truth_sub = benchmark.truth.reindex(idx_sub).copy()
        ev_sub = truth_sub["event_mask"].fillna(False).to_numpy(dtype=bool)
        if bool(ev_sub.any()):
            ev_dates = idx_sub[ev_sub]
            ev_s = pd.Timestamp(ev_dates[0])
            step = (idx_sub[1] - idx_sub[0]) if len(idx_sub) > 1 else pd.Timedelta(hours=1)
            ev_e = pd.Timestamp(ev_dates[-1] + step)
            ev_dur_h = int(round((ev_e - ev_s).total_seconds() / 3600.0))
        else:
            ev_s = pd.Timestamp(idx_sub[0])
            ev_e = pd.Timestamp(idx_sub[0])
            ev_dur_h = 0
        meta = {
            **dict(benchmark.metadata),
            "split_role": role,
            "split_date": str(cut_ts),
            "event_duration_hours": ev_dur_h,
        }
        return SyntheticBenchmark(
            family=benchmark.family,
            df=df_sub,
            truth=truth_sub,
            covariates=list(benchmark.covariates),
            met_covariates=list(benchmark.met_covariates),
            target=benchmark.target,
            event_start=ev_s,
            event_end=ev_e,
            metadata=meta,
        )

    return _slice_half(pre_mask, "pre_period"), _slice_half(~pre_mask, "holdout")


def _benchmark_indexed_frame(benchmark: SyntheticBenchmark) -> tuple[pd.DataFrame, list[str]]:
    met = list(benchmark.met_covariates)
    raw = benchmark.df.set_index("date")[[benchmark.target, *met]].sort_index()
    indexed = add_calendar_covariates(raw)
    return indexed, met


def _sample_pool_block(
    pool_df: pd.DataFrame,
    met_cols: Sequence[str],
    block_h: int,
    n_resamples: int,
    *,
    pool_weights: np.ndarray,
    rng: np.random.Generator,
) -> list[pd.DataFrame]:
    """Sample ``n_resamples`` pointwise weather blocks from ``(pool_df, pool_weights)``."""
    m = len(pool_df)
    met_arr = pool_df[list(met_cols)].to_numpy(dtype=np.float64)
    draws: list[pd.DataFrame] = []
    for _ in range(int(n_resamples)):
        idx = rng.choice(m, size=int(block_h), replace=True, p=pool_weights)
        draws.append(pd.DataFrame(met_arr[idx], columns=list(met_cols)))
    return draws


def _prepare_weighted_pool(
    raw_pool: pd.DataFrame,
    met_cols: Sequence[str],
    pool_weights: Sequence[float] | np.ndarray | None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Filter finite meteorological pool rows while preserving DatetimeIndex and aligned ``pool_weights``."""
    met_list = list(met_cols)
    missing = [c for c in met_list if c not in raw_pool.columns]
    if missing:
        raise KeyError(f"reference_pool missing meteorological column(s): {missing}")
    valid = raw_pool[met_list].notna().all(axis=1).to_numpy(dtype=bool)
    if not bool(valid.any()):
        raise DataError("Reference weather pool has zero complete meteorological rows.")
    if isinstance(raw_pool.index, pd.DatetimeIndex):
        filtered = raw_pool.loc[valid, met_list].copy()
    else:
        filtered = raw_pool.loc[valid, met_list].reset_index(drop=True)
    if pool_weights is None:
        return filtered, normalize_pool_weights(len(filtered), None)
    pw_arr = np.asarray(pool_weights, dtype=np.float64).ravel()
    if pw_arr.size != len(raw_pool):
        raise ValueError(
            f"pool_weights length ({pw_arr.size}) does not match reference pool length ({len(raw_pool)})"
        )
    return filtered, normalize_pool_weights(len(filtered), pw_arr[valid])


def _systematic_weighted_pool(
    pool_df: pd.DataFrame,
    pool_weights: np.ndarray,
    *,
    start_date: pd.Timestamp,
) -> pd.DataFrame:
    """Materialize a deterministic weighted empirical pool via low-discrepancy systematic resampling."""
    m = len(pool_df)
    is_uniform = bool(np.allclose(pool_weights, 1.0 / float(m), rtol=1e-6, atol=1e-9))
    if is_uniform:
        out = pool_df.copy().reset_index(drop=True)
    else:
        n_rep = max(m, 2048)
        cdf = np.cumsum(pool_weights)
        cdf[-1] = 1.0
        u = (np.arange(n_rep, dtype=np.float64) + 0.5) / float(n_rep)
        idx = np.searchsorted(cdf, u, side="left")
        idx = np.clip(idx, 0, m - 1)
        out = pool_df.iloc[idx].reset_index(drop=True)
    out["date"] = pd.date_range(start_date, periods=len(out), freq="h")
    return out


def _compute_paired_from_means(
    obs: np.ndarray,
    level: np.ndarray,
    factual: np.ndarray,
    paired_mode: str,
) -> np.ndarray:
    if paired_mode == "additive":
        return obs - factual + level
    if paired_mode == "log_ratio":
        # log_ratio (non-negative multiplicative residual transfer)
        return np.maximum(
            (np.maximum(obs, 0.0) + 1.0)
            * (np.maximum(level, 0.0) + 1.0)
            / (np.maximum(factual, 0.0) + 1.0)
            - 1.0,
            0.0,
        )
    raise ValueError(f"paired_mode must be 'additive' or 'log_ratio', got {paired_mode!r}")


def _augment_with_met_memory(
    frame: pd.DataFrame,
    met_cols: Sequence[str],
    *,
    tau_hours: float = 24.0,
) -> tuple[pd.DataFrame, list[str]]:
    """Append purely causal meteorological physics & residence-memory columns derived only from ``met_cols``."""
    met_set = set(met_cols)
    met_only = frame[list(met_cols)].copy()
    aug_met = add_met_physics_features(
        met_only,
        ws_col="ws" if "ws" in met_set else None,
        wd_col="wd" if "wd" in met_set else None,
        blh_col="blh" if "blh" in met_set else None,
        temp_col="t2m" if "t2m" in met_set else None,
        rh_col="rh" if "rh" in met_set else None,
        dewpoint_col="d2m" if "d2m" in met_set else None,
        ssrd_col="ssrd" if "ssrd" in met_set else None,
        precip_col="tp" if "tp" in met_set else None,
        include_memory=True,
        residence_tau_hours=float(tau_hours),
    )
    derived = [
        c
        for c in aug_met.columns
        if c not in met_set and c not in frame.columns and pd.api.types.is_numeric_dtype(aug_met[c])
    ]
    out = frame.copy()
    usable: list[str] = []
    for c in derived:
        vals = pd.to_numeric(aug_met[c], errors="coerce").to_numpy(dtype=np.float64)
        if bool(np.all(np.isfinite(vals))):
            out[c] = vals
            usable.append(c)
    return out, usable


def _trajectory_block_weights(
    pool_weights: np.ndarray,
    block_h: int,
    *,
    pool_index: pd.Index | None = None,
) -> np.ndarray:
    """Derive normalized contiguous-block weights of length ``N - block_h + 1`` from row weights.

    When ``pool_index`` is a ``DatetimeIndex`` containing gaps (for example after dropping
    incomplete meteorological rows), any candidate block spanning a timestamp gap receives
    weight ``0.0`` so sampled trajectories remain strictly contiguous.
    """
    n_pool = len(pool_weights)
    bh = int(block_h)
    if n_pool < bh:
        raise DataError(
            f"Reference pool length ({n_pool}) is shorter than block_h ({bh}) for record_trajectory."
        )
    m = n_pool - bh + 1
    if bool(np.allclose(pool_weights, 1.0 / float(n_pool), rtol=1e-6, atol=1e-9)):
        raw: np.ndarray = np.full(m, 1.0 / float(m), dtype=np.float64)
    else:
        cs = np.concatenate([[0.0], np.cumsum(pool_weights, dtype=np.float64)])
        raw = np.maximum((cs[bh:] - cs[:-bh]) / float(bh), 0.0)

    if isinstance(pool_index, pd.DatetimeIndex) and bh > 1 and len(pool_index) == n_pool:
        diffs = np.diff(pool_index.astype("int64").to_numpy())
        pos_diffs = diffs[diffs > 0]
        if pos_diffs.size > 0:
            base_step = int(np.min(pos_diffs))
            is_gap = diffs != base_step
            if bool(np.any(is_gap)):
                gap_cs = np.concatenate([[0], np.cumsum(is_gap.astype(np.int64))])
                # Block [j, j + bh) spans diffs [j, j + bh - 1)
                block_gaps = gap_cs[bh - 1 :] - gap_cs[:m]
                contiguous = block_gaps == 0
                if not bool(np.any(contiguous)):
                    raise DataError(
                        f"Reference pool has no contiguous {bh}-step trajectory without timestamp gaps."
                    )
                raw = np.where(contiguous, raw, 0.0)
    return normalize_pool_weights(m, raw)


def _trajectory_marginal_row_weights(
    traj_weights: np.ndarray, n_pool: int, block_h: int
) -> np.ndarray:
    """Compute exact marginal row probability of each pool row across all ``block_h`` steps."""
    bh = int(block_h)
    m = len(traj_weights)
    marg = np.zeros(int(n_pool), dtype=np.float64)
    for h in range(bh):
        marg[h : h + m] += traj_weights
    return normalize_pool_weights(int(n_pool), marg / float(bh))


def _sample_trajectory_blocks(
    pool_df: pd.DataFrame,
    sample_cols: Sequence[str],
    block_h: int,
    n_resamples: int,
    *,
    traj_weights: np.ndarray,
    rng: np.random.Generator,
) -> list[pd.DataFrame]:
    """Sample ``n_resamples`` contiguous ``block_h``-hour trajectories from ``(pool_df, traj_weights)``."""
    bh = int(block_h)
    m = len(traj_weights)
    col_list = list(sample_cols)
    arr = pool_df[col_list].to_numpy(dtype=np.float64)
    starts = rng.choice(m, size=int(n_resamples), replace=True, p=traj_weights)
    return [pd.DataFrame(arr[int(s) : int(s) + bh], columns=col_list) for s in starts]


def _run_anchor_coupled_methods(
    estimator: Any,
    df: pd.DataFrame,
    target: str,
    met_cols: Sequence[str],
    *,
    pool_df: pd.DataFrame,
    pool_weights: np.ndarray,
    context_length: int,
    block_h: int,
    stride: int,
    n_resamples: int,
    paired_mode: str,
    cv_beta: float,
    need_chronos: bool,
    need_tree: bool,
    seed: int,
    pool_mode: str = "record_pointwise",
    cv_min_rho: float = 0.0,
    cv_shrinkage: str | float = 0.0,
    cv_use_met_memory: bool = False,
    cv_memory_tau_hours: float = 24.0,
    cv_beta_mode: str = "locked",
    batch_anchors: bool = True,
) -> dict[str, Any]:
    """Run anchor-coupled Chronos ICN + local tree surrogate on IDENTICAL origins, history, and pool."""
    if pool_mode not in ("record_pointwise", "record_trajectory"):
        raise ValueError(
            f"pool_mode must be 'record_pointwise' or 'record_trajectory', got {pool_mode!r}"
        )
    if cv_beta_mode not in ("locked", "causal_online"):
        raise ValueError(f"cv_beta_mode must be 'locked' or 'causal_online', got {cv_beta_mode!r}")

    met_list = list(met_cols)
    cal_cols = [c for c in _CALENDAR_COLS if c in df.columns]
    chronos_cols = [*met_list, *cal_cols]

    # Optionally enrich ONLY the surrogate tree & pool with pool-intrinsic causal memory features
    # (preserving exact E[T_draw] == mu_T for both record_pointwise and record_trajectory).
    work_df = df
    work_pool = pool_df
    tree_met_cols = list(met_list)
    if need_tree and cv_use_met_memory:
        df_aug, mem_df_cols = _augment_with_met_memory(
            df, met_list, tau_hours=float(cv_memory_tau_hours)
        )
        pool_aug, mem_pool_cols = _augment_with_met_memory(
            pool_df, met_list, tau_hours=float(cv_memory_tau_hours)
        )
        shared_mem = [c for c in mem_df_cols if c in set(mem_pool_cols)]
        if shared_mem:
            work_df = df_aug
            work_pool = pool_aug
            tree_met_cols = [*met_list, *shared_mem]
    tree_cols = [*tree_met_cols, *cal_cols]

    n = len(work_df)
    ctx = int(context_length)
    bh = int(block_h)
    st = int(stride)
    k = int(n_resamples)
    anchors = list(range(ctx, n - bh + 1, st))
    if not anchors:
        raise DataError(
            f"Series length {n} leaves no complete anchor blocks for context_length={ctx}, block_h={bh}."
        )
    traj_w = (
        _trajectory_block_weights(pool_weights, bh, pool_index=work_pool.index)
        if pool_mode == "record_trajectory"
        else None
    )

    obs_all = work_df[target].to_numpy(dtype=np.float64)
    rng = np.random.default_rng(int(seed))

    # Accumulators per timestamp for overlapping anchors
    sums: dict[str, np.ndarray] = {
        name: np.zeros(n, dtype=np.float64)
        for name in ("icn_level", "icn_factual", "icn_cv", "tree_exact", "tree_factual")
    }
    mc_var_sum = np.zeros(n, dtype=np.float64)
    cv_var_sum = np.zeros(n, dtype=np.float64)
    counts = np.zeros(n, dtype=np.int64)

    chronos_calls = 0
    tree_fits = 0
    n_anchors_used = 0
    pilot_c_list: list[np.ndarray] = []
    pilot_t_list: list[np.ndarray] = []
    cv_vr_list: list[float] = []
    cv_rho_list: list[float] = []
    anchor_betas: list[float] = []

    # Separate per-phase compute accounting (wall-clock latency & tracemalloc peak MB)
    sampling_s = 0.0
    chronos_s = 0.0
    tree_exact_s = 0.0
    cv_overhead_s = 0.0
    chronos_peak_mb = 0.0
    tree_peak_mb = 0.0
    cv_peak_mb = 0.0
    tracing = tracemalloc.is_tracing()

    def _reset_tm() -> None:
        if tracing:
            tracemalloc.reset_peak()

    def _peak_mb() -> float:
        if not tracing:
            return 0.0
        _, peak = tracemalloc.get_traced_memory()
        return float(peak) / (1024.0 * 1024.0)

    # Pre-warm foundation checkpoint and tree regressor imports outside per-anchor compute timers
    # (loading Chronos/PyTorch before LightGBM also avoids macOS multi-OpenMP contention).
    if need_chronos and estimator is not None and hasattr(estimator, "_load_pipeline"):
        estimator._load_pipeline()
    if need_tree:
        _ = _make_tree_regressor(seed=seed)

    orig_ctx = int(getattr(estimator, "context_length", ctx)) if estimator is not None else ctx
    if estimator is not None:
        estimator.context_length = ctx

    prepared_jobs: list[dict[str, Any]] = []
    try:
        # Phase A: Chronological weather sampling + local tree fit & exact integration
        for a in anchors:
            past = work_df.iloc[a - ctx : a]
            future_fact = work_df.iloc[a : a + bh]
            hist = past[target].to_numpy(dtype=np.float32)
            fin_frac = float(np.isfinite(hist).mean()) if len(hist) else 0.0
            min_cov = (
                float(getattr(estimator, "min_context_coverage", 0.25))
                if estimator is not None
                else 0.25
            )
            if fin_frac < min_cov:
                continue

            # Sample K weather draws from the EXACT reference pool (pointwise or contiguous blocks)
            t0 = time.perf_counter()
            if pool_mode == "record_trajectory":
                assert traj_w is not None
                w_draws = _sample_trajectory_blocks(
                    work_pool, tree_met_cols, bh, k, traj_weights=traj_w, rng=rng
                )
            else:
                w_draws = _sample_pool_block(
                    work_pool, tree_met_cols, bh, k, pool_weights=pool_weights, rng=rng
                )
            cf_tree_frames: list[pd.DataFrame] = []
            cf_chronos_frames: list[pd.DataFrame] = []
            for wd in w_draws:
                cf_t = future_fact[tree_cols].copy()
                for mcol in tree_met_cols:
                    cf_t[mcol] = wd[mcol].to_numpy()
                cf_tree_frames.append(cf_t)
                cf_chronos_frames.append(cf_t[chronos_cols])
            sampling_s += time.perf_counter() - t0

            # Fit local tree surrogate strictly on the exact same pre-origin history [a-ctx, a)
            tree_model: Any | None = None
            t_draws: np.ndarray = np.zeros((k, bh), dtype=np.float64)
            mu_t = np.zeros(bh, dtype=np.float64)
            t_fact: np.ndarray = np.zeros(bh, dtype=np.float64)
            if need_tree:
                _reset_tm()
                t0 = time.perf_counter()
                y_tr = past[target].dropna()
                if len(y_tr) >= 8:
                    tree_model = _make_tree_regressor(seed=seed)
                    tree_model.fit(past.loc[y_tr.index, tree_cols], y_tr)
                    tree_fits += 1
                    if pool_mode == "record_trajectory":
                        assert traj_w is not None
                        mu_t = exact_trajectory_surrogate_expectation(
                            tree_model,
                            future_fact[tree_cols],
                            work_pool,
                            tree_met_cols,
                            feature_cols=tree_cols,
                            traj_weights=traj_w,
                        )
                    else:
                        mu_t = exact_surrogate_expectation(
                            tree_model,
                            future_fact[tree_cols],
                            work_pool,
                            tree_met_cols,
                            feature_cols=tree_cols,
                            pool_weights=pool_weights,
                        )
                    t_fact = np.asarray(
                        tree_model.predict(future_fact[tree_cols]), dtype=np.float64
                    )
                    tree_exact_s += time.perf_counter() - t0
                    tree_peak_mb = max(tree_peak_mb, _peak_mb())

                    if need_chronos:
                        _reset_tm()
                        t1 = time.perf_counter()
                        t_draws = np.stack(
                            [
                                np.asarray(tree_model.predict(cf[tree_cols]), dtype=np.float64)
                                for cf in cf_tree_frames
                            ],
                            axis=0,
                        )
                        cv_overhead_s += time.perf_counter() - t1
                        cv_peak_mb = max(cv_peak_mb, _peak_mb())
                else:
                    med_fb = float(np.nanmedian(hist)) if np.isfinite(hist).any() else 0.0
                    t_draws.fill(med_fb)
                    mu_t.fill(med_fb)
                    t_fact.fill(med_fb)
                    tree_exact_s += time.perf_counter() - t0
                    tree_peak_mb = max(tree_peak_mb, _peak_mb())

            prepared_jobs.append(
                {
                    "a": a,
                    "hist": hist,
                    "past_chronos": past[chronos_cols],
                    "future_chronos": future_fact[chronos_cols],
                    "cf_chronos": cf_chronos_frames,
                    "t_draws": t_draws,
                    "mu_t": mu_t,
                    "t_fact": t_fact,
                }
            )

        # Phase B: Same-horizon cross-anchor batched Chronos forward passes (cross_learning=False strictly)
        c_fact_list: list[np.ndarray] = []
        c_draws_list: list[np.ndarray] = []
        if need_chronos and prepared_jobs:
            assert estimator is not None
            items_per_anchor = 1 + k
            est_bs = max(items_per_anchor, int(getattr(estimator, "batch_size", 32)))
            anchors_per_chunk = max(1, est_bs // items_per_anchor) if batch_anchors else 1
            q_levels = np.asarray(estimator.quantile_levels, dtype=np.float64)

            for chunk_start in range(0, len(prepared_jobs), anchors_per_chunk):
                chunk = prepared_jobs[chunk_start : chunk_start + anchors_per_chunk]
                flat_items = [
                    item
                    for job in chunk
                    for item in (
                        (job["hist"], job["past_chronos"], job["future_chronos"]),
                        *((job["hist"], job["past_chronos"], cf) for cf in job["cf_chronos"]),
                    )
                ]
                _reset_tm()
                t0 = time.perf_counter()
                q_blocks = estimator._forecast_blocks(
                    flat_items, chronos_cols, bh, cross_learning=False
                )
                chronos_calls += len(flat_items)
                means = quantile_grid_mean(np.asarray(q_blocks, dtype=np.float64), q_levels)
                chronos_s += time.perf_counter() - t0
                chronos_peak_mb = max(chronos_peak_mb, _peak_mb())

                for j_idx in range(len(chunk)):
                    base_pos = j_idx * items_per_anchor
                    c_fact_list.append(means[base_pos])
                    c_draws_list.append(means[base_pos + 1 : base_pos + items_per_anchor])

        # Phase C: Strict chronological accumulation (causal_online beta uses strictly prior anchors)
        for idx_j, job in enumerate(prepared_jobs):
            a = int(job["a"])
            t_draws = job["t_draws"]
            mu_t = job["mu_t"]
            t_fact = job["t_fact"]

            if need_chronos:
                c_fact = c_fact_list[idx_j]
                c_draws = c_draws_list[idx_j]
                mc_mean = c_draws.mean(axis=0)
                sums["icn_level"][a : a + bh] += mc_mean
                sums["icn_factual"][a : a + bh] += c_fact
                if k >= 2:
                    mc_var_sum[a : a + bh] += np.var(c_draws, axis=0, ddof=1) / float(k)

                if need_tree:
                    t1 = time.perf_counter()
                    if cv_beta_mode == "causal_online":
                        if len(pilot_c_list) < 2:
                            beta_eff = 0.0
                        else:
                            beta_eff = estimate_control_variate_beta(
                                np.stack(pilot_c_list, axis=0),
                                np.stack(pilot_t_list, axis=0),
                                min_rho=cv_min_rho,
                                shrinkage=cv_shrinkage,
                                beta_bounds=(-2.0, 2.0),
                            )
                    else:
                        beta_eff = float(cv_beta)
                    anchor_betas.append(beta_eff)
                    cv_est = apply_control_variate_mean(
                        c_draws, t_draws, mu_t, beta=beta_eff, quantity=CONTROL_VARIATE_QUANTITY
                    )
                    cv_overhead_s += time.perf_counter() - t1
                    sums["icn_cv"][a : a + bh] += cv_est.cv_mean
                    if k >= 2:
                        cv_var_sum[a : a + bh] += cv_est.cv_se**2
                    cv_vr_list.append(cv_est.variance_reduction_pct)
                    if np.isfinite(cv_est.rho):
                        cv_rho_list.append(cv_est.rho)
                    # Record AFTER scoring anchor a so causal_online never peeks at anchor a
                    pilot_c_list.append(c_draws)
                    pilot_t_list.append(t_draws)

            if need_tree:
                sums["tree_exact"][a : a + bh] += mu_t
                sums["tree_factual"][a : a + bh] += t_fact

            counts[a : a + bh] += 1
            n_anchors_used += 1
    finally:
        if estimator is not None:
            estimator.context_length = orig_ctx

    valid = counts > 0
    if not bool(valid.any()):
        raise DataError(
            "No valid anchor blocks produced predictions in _run_anchor_coupled_methods."
        )

    def _avg(arr: np.ndarray) -> pd.Series:
        out = np.full(n, np.nan, dtype=np.float64)
        out[valid] = arr[valid] / counts[valid]
        return pd.Series(out, index=work_df.index)

    icn_level = _avg(sums["icn_level"])
    icn_factual = _avg(sums["icn_factual"])
    icn_cv = _avg(sums["icn_cv"])
    tree_exact = _avg(sums["tree_exact"])
    tree_factual = _avg(sums["tree_factual"])

    icn_paired_arr = np.full(n, np.nan, dtype=np.float64)
    if need_chronos:
        icn_paired_arr[valid] = _compute_paired_from_means(
            obs_all[valid],
            icn_level.to_numpy()[valid],
            icn_factual.to_numpy()[valid],
            paired_mode,
        )
    icn_paired = pd.Series(icn_paired_arr, index=work_df.index)

    mc_se_series = np.full(n, np.nan, dtype=np.float64)
    cv_se_series = np.full(n, np.nan, dtype=np.float64)
    if k >= 2:
        mc_se_series[valid] = np.sqrt(np.maximum(mc_var_sum[valid] / (counts[valid] ** 2), 0.0))
        cv_se_series[valid] = np.sqrt(np.maximum(cv_var_sum[valid] / (counts[valid] ** 2), 0.0))

    return {
        "icn_level": icn_level,
        "icn_factual": icn_factual,
        "icn_paired": icn_paired,
        "icn_control_variate": icn_cv,
        "tree_exact_integration": tree_exact,
        "tree_factual": tree_factual,
        "hour_contrib": pd.Series(counts, index=work_df.index, dtype=int),
        "mc_se": pd.Series(mc_se_series, index=work_df.index),
        "cv_se": pd.Series(cv_se_series, index=work_df.index),
        "cv_variance_reduction_pct": float(np.mean(cv_vr_list)) if cv_vr_list else float("nan"),
        "cv_rho": float(np.mean(cv_rho_list)) if cv_rho_list else float("nan"),
        "cv_anchor_betas": anchor_betas,
        "pilot_c": np.stack(pilot_c_list, axis=0) if pilot_c_list else np.empty((0, k, bh)),
        "pilot_t": np.stack(pilot_t_list, axis=0) if pilot_t_list else np.empty((0, k, bh)),
        "n_anchors_used": int(n_anchors_used),
        "chronos_calls": chronos_calls,
        "tree_fits": tree_fits,
        "phase_resources": {
            "chronos_latency_s": sampling_s + chronos_s,
            "tree_latency_s": tree_exact_s,
            "cv_latency_s": sampling_s + chronos_s + tree_exact_s + cv_overhead_s,
            "chronos_peak_mb": chronos_peak_mb,
            "tree_peak_mb": tree_peak_mb,
            "cv_peak_mb": max(chronos_peak_mb, tree_peak_mb, cv_peak_mb),
        },
    }


def _score_series_five_axes(
    benchmark: SyntheticBenchmark,
    est_series: pd.Series,
    eval_index: pd.DatetimeIndex,
    *,
    weather_sampling_se: pd.Series | None = None,
    cv_variance_reduction_pct: float = float("nan"),
    null_twin_series: pd.Series | None = None,
    null_twin_benchmark: SyntheticBenchmark | None = None,
    latency_s: float = float("nan"),
    peak_tracemalloc_mb: float = float("nan"),
    peak_rss_mb: float = float("nan"),
    n_model_calls: int = 0,
) -> dict[str, Any]:
    """Score one method on all 5 PR 3 axes on the exact common ``eval_index``."""
    est = pd.to_numeric(est_series.reindex(eval_index), errors="coerce").to_numpy(dtype=float)
    truth = pd.to_numeric(
        benchmark.truth["emission_true"].reindex(eval_index), errors="coerce"
    ).to_numpy(dtype=float)
    obs_col = "observed_complete" if "observed_complete" in benchmark.truth.columns else "observed"
    obs = pd.to_numeric(benchmark.truth[obs_col].reindex(eval_index), errors="coerce").to_numpy(
        dtype=float
    )
    ev_m = benchmark.truth["event_mask"].reindex(eval_index).fillna(False).to_numpy(dtype=bool)

    fin = np.isfinite(est) & np.isfinite(truth) & np.isfinite(obs)
    if int(fin.sum()) < 5:
        raise DataError(f"Fewer than 5 overlapping finite points to score on {benchmark.family}.")

    est_f, truth_f, obs_f, ev_f = est[fin], truth[fin], obs[fin], ev_m[fin]
    err = est_f - truth_f
    mean_truth = max(float(np.mean(truth_f)), 1e-12)
    truth_mae = float(np.mean(np.abs(err)))
    truth_rmse = float(np.sqrt(np.mean(err * err)))
    truth_nrmse_pct = 100.0 * truth_rmse / mean_truth
    truth_bias_pct = 100.0 * float(np.mean(err)) / mean_truth
    truth_r2 = float(_r2_score(truth_f, est_f))

    # Axis 1: Weather sampling error
    if weather_sampling_se is not None:
        se_arr = pd.to_numeric(weather_sampling_se.reindex(eval_index), errors="coerce").to_numpy(
            dtype=float
        )[fin]
        fin_se = se_arr[np.isfinite(se_arr)]
        ws_mc_se = float(np.sqrt(np.mean(fin_se * fin_se))) if fin_se.size > 0 else float("nan")
    else:
        ws_mc_se = 0.0

    # Axis 3: Event recovery & null-control false positives
    is_null = bool(benchmark.metadata.get("null_control", False)) or (
        abs(float(benchmark.metadata.get("event_reduction_pct", 0.0))) < 1e-9
    )
    event_delta_true = event_delta_est = event_recovery_pct = event_absorption_pct = float("nan")
    event_mae = null_false_jump = null_false_jump_pct = float("nan")

    if bool(ev_f.any()) and bool((~ev_f).any()):
        if null_twin_series is not None and null_twin_benchmark is not None and not is_null:
            # Matched-twin exact shock transmission (same weather & noise, mirrors Codex twins.py)
            twin_est = pd.to_numeric(
                null_twin_series.reindex(eval_index), errors="coerce"
            ).to_numpy(dtype=float)[fin]
            twin_truth = pd.to_numeric(
                null_twin_benchmark.truth["emission_true"].reindex(eval_index), errors="coerce"
            ).to_numpy(dtype=float)[fin]
            ok_tw = ev_f & np.isfinite(twin_est) & np.isfinite(twin_truth)
            if bool(ok_tw.any()):
                d_true = truth_f[ok_tw] - twin_truth[ok_tw]
                d_est = est_f[ok_tw] - twin_est[ok_tw]
                event_delta_true = float(np.mean(d_true))
                event_delta_est = float(np.mean(d_est))
                event_mae = float(np.mean(np.abs(d_est - d_true)))
                if abs(event_delta_true) > 1e-6:
                    event_recovery_pct = 100.0 * (event_delta_est / event_delta_true)
                    event_absorption_pct = 100.0 - event_recovery_pct
        elif is_null:
            jump_est = float(np.mean(est_f[ev_f]) - np.mean(est_f[~ev_f]))
            jump_true = float(np.mean(truth_f[ev_f]) - np.mean(truth_f[~ev_f]))
            null_false_jump = float(jump_est - jump_true)
            null_false_jump_pct = 100.0 * abs(null_false_jump) / mean_truth
        else:
            event_delta_true = float(np.mean(truth_f[ev_f]) - np.mean(truth_f[~ev_f]))
            event_delta_est = float(np.mean(est_f[ev_f]) - np.mean(est_f[~ev_f]))
            event_mae = float(np.mean(np.abs(est_f[ev_f] - truth_f[ev_f])))
            if abs(event_delta_true) > 1e-6:
                event_recovery_pct = 100.0 * (event_delta_est / event_delta_true)
                event_absorption_pct = 100.0 - event_recovery_pct

    # Axis 4: Residual weather predictability
    met_df = benchmark.df.set_index("date").reindex(eval_index).iloc[fin][benchmark.met_covariates]
    X_w = met_df.apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    if "weather_true" in benchmark.truth.columns:
        w_true = pd.to_numeric(
            benchmark.truth["weather_true"].reindex(eval_index), errors="coerce"
        ).to_numpy(dtype=float)[fin]
        X_w = np.column_stack([X_w, np.nan_to_num(w_true, nan=0.0)])
    err_obs = obs_f - truth_f
    resid_weather_r2 = float(_linear_r2(X_w, err))
    norm_weather_r2 = float(_linear_r2(X_w, est_f))
    v_obs = _linear_r2(X_w, err_obs) * float(np.var(err_obs))
    v_est = resid_weather_r2 * float(np.var(err))
    mrf_linear = float(max(0.0, 1.0 - v_est / v_obs)) if v_obs > 1e-9 else float("nan")

    return {
        "n_obs": int(fin.sum()),
        # Axis 1: Weather sampling error
        "weather_sampling_mc_se": ws_mc_se,
        "cv_variance_reduction_pct": float(cv_variance_reduction_pct),
        # Axis 2: Ground-truth level error
        "truth_mae": truth_mae,
        "truth_rmse": truth_rmse,
        "truth_nrmse_pct": truth_nrmse_pct,
        "truth_bias_pct": truth_bias_pct,
        "truth_r2": truth_r2,
        # Axis 3: Event recovery & null control
        "event_delta_true": event_delta_true,
        "event_delta_est": event_delta_est,
        "event_recovery_pct": event_recovery_pct,
        "event_absorption_pct": event_absorption_pct,
        "event_mae": event_mae,
        "null_false_jump": null_false_jump,
        "null_false_jump_pct": null_false_jump_pct,
        # Axis 4: Residual weather predictability
        "residual_weather_r2": resid_weather_r2,
        "normalised_weather_r2": norm_weather_r2,
        "mrf_linear": mrf_linear,
        # Axis 5: Compute cost
        "latency_s": float(latency_s),
        "peak_tracemalloc_mb": float(peak_tracemalloc_mb),
        "peak_rss_mb": float(peak_rss_mb),
        "n_model_calls": int(n_model_calls),
    }


def select_experiment_config(
    pilot_benchmarks: SyntheticBenchmark | Mapping[str, SyntheticBenchmark],
    *,
    estimator: Any,
    paired_modes: Sequence[str] = ("additive", "log_ratio"),
    window_candidates: Sequence[tuple[int, int]] = ((24, 24), (48, 24)),
    context_length: int = 168,
    n_resamples: int = 8,
    debias_method: str = "ridge",
    pool_mode: str = "record_pointwise",
    cv_min_rho: float = 0.0,
    cv_shrinkage: str | float = 0.0,
    cv_use_met_memory: bool = False,
    cv_memory_tau_hours: float = 24.0,
    cv_beta_mode: str = "locked",
    beta_bounds: tuple[float, float] = (-2.0, 2.0),
    reference_pool: pd.DataFrame | None = None,
    pool_weights: Sequence[float] | np.ndarray | None = None,
    seed: int = 42,
) -> tuple[LockedExperimentConfig, pd.DataFrame]:
    """Select ``paired_mode``, window ``(block_h, stride)``, and CV ``beta`` on pilot/pre-period data.

    Returns an immutable :class:`LockedExperimentConfig` that MUST be passed
    unchanged into :func:`run_unified_icn_experiment` on held-out cases.
    """
    pilots: dict[str, SyntheticBenchmark] = (
        {"pilot": pilot_benchmarks}
        if isinstance(pilot_benchmarks, SyntheticBenchmark)
        else {str(k): v for k, v in pilot_benchmarks.items()}
    )
    if not pilots:
        raise ValueError("pilot_benchmarks must be non-empty")
    mode_list = list(dict.fromkeys(str(m) for m in paired_modes))
    if not mode_list:
        raise ValueError("paired_modes must be non-empty")
    bad_modes = [m for m in mode_list if m not in ("additive", "log_ratio")]
    if bad_modes:
        raise ValueError(
            f"paired_modes entries must be 'additive' or 'log_ratio', got invalid {bad_modes!r}"
        )
    win_list = [(int(bh), int(st)) for bh, st in window_candidates]
    if not win_list:
        raise ValueError("window_candidates must be non-empty")
    for bh, st in win_list:
        if bh < 1 or st < 1:
            raise ValueError(
                f"window_candidates require positive (block_h, stride), got {(bh, st)!r}"
            )
    if pool_mode not in ("record_pointwise", "record_trajectory"):
        raise ValueError(
            f"pool_mode must be 'record_pointwise' or 'record_trajectory', got {pool_mode!r}"
        )
    if cv_beta_mode not in ("locked", "causal_online"):
        raise ValueError(f"cv_beta_mode must be 'locked' or 'causal_online', got {cv_beta_mode!r}")
    if not np.isfinite(float(cv_min_rho)) or not (0.0 <= float(cv_min_rho) <= 1.0):
        raise ValueError(f"cv_min_rho must lie in [0, 1], got {cv_min_rho!r}")
    _validate_shrinkage(cv_shrinkage)
    if not np.isfinite(float(cv_memory_tau_hours)) or float(cv_memory_tau_hours) <= 0.0:
        raise ValueError(f"cv_memory_tau_hours must be finite and > 0, got {cv_memory_tau_hours!r}")

    cand_rows: list[dict[str, Any]] = []
    for bh, st in win_list:
        # Run Chronos + tree once per window candidate across all pilots to collect pilot draws
        pilot_c_all: list[np.ndarray] = []
        pilot_t_all: list[np.ndarray] = []
        mode_scores: dict[str, list[dict[str, Any]]] = {m: [] for m in mode_list}

        for pname, bm in pilots.items():
            df_idx, met = _benchmark_indexed_frame(bm)
            raw_pool = reference_pool if reference_pool is not None else df_idx
            pool_df, p_w = _prepare_weighted_pool(raw_pool, met, pool_weights)
            coupled = _run_anchor_coupled_methods(
                estimator,
                df_idx,
                bm.target,
                met,
                pool_df=pool_df,
                pool_weights=p_w,
                context_length=context_length,
                block_h=int(bh),
                stride=int(st),
                n_resamples=int(n_resamples),
                paired_mode="additive",
                cv_beta=1.0,
                need_chronos=True,
                need_tree=True,
                seed=int(seed),
                pool_mode=pool_mode,
                cv_min_rho=cv_min_rho,
                cv_shrinkage=cv_shrinkage,
                cv_use_met_memory=cv_use_met_memory,
                cv_memory_tau_hours=cv_memory_tau_hours,
                cv_beta_mode="locked",
            )
            if coupled["pilot_c"].size > 0:
                pilot_c_all.append(coupled["pilot_c"])
                pilot_t_all.append(coupled["pilot_t"])

            obs_arr = df_idx[bm.target].to_numpy(dtype=float)
            lvl_arr = coupled["icn_level"].to_numpy(dtype=float)
            fac_arr = coupled["icn_factual"].to_numpy(dtype=float)
            fin_idx = df_idx.index[
                np.isfinite(lvl_arr) & np.isfinite(fac_arr) & np.isfinite(obs_arr)
            ]

            for pm in mode_list:
                paired_vals = _compute_paired_from_means(obs_arr, lvl_arr, fac_arr, pm)
                paired_s = pd.Series(paired_vals, index=df_idx.index)
                sc = _score_series_five_axes(bm, paired_s, fin_idx)
                abs_pen = (
                    abs(float(sc["event_absorption_pct"]))
                    if np.isfinite(sc["event_absorption_pct"])
                    else 0.0
                )
                null_pen = (
                    float(sc["null_false_jump_pct"])
                    if np.isfinite(sc["null_false_jump_pct"])
                    else 0.0
                )
                mode_scores[pm].append(
                    {
                        "pilot": pname,
                        "truth_nrmse_pct": float(sc["truth_nrmse_pct"]),
                        "residual_weather_r2": float(sc["residual_weather_r2"]),
                        "abs_event_absorption_pct": abs_pen,
                        "null_false_jump_pct": null_pen,
                    }
                )

        if pilot_c_all:
            c_cat = np.concatenate(pilot_c_all, axis=0)
            t_cat = np.concatenate(pilot_t_all, axis=0)
            beta_hat = estimate_control_variate_beta(
                c_cat,
                t_cat,
                min_rho=cv_min_rho,
                shrinkage=cv_shrinkage,
                beta_bounds=beta_bounds,
            )
        else:
            beta_hat = 0.0

        for pm in mode_list:
            sc_list = mode_scores[pm]
            mean_nrmse = float(np.mean([r["truth_nrmse_pct"] for r in sc_list]))
            mean_wr2 = float(np.mean([r["residual_weather_r2"] for r in sc_list]))
            mean_abs = float(np.mean([r["abs_event_absorption_pct"] for r in sc_list]))
            mean_null = float(np.mean([r["null_false_jump_pct"] for r in sc_list]))
            # Composite pilot loss: NRMSE (%) + 25 * residual weather R^2 + 0.25 * |event absorption (%)| + null FP (%)
            loss = mean_nrmse + 25.0 * mean_wr2 + 0.25 * mean_abs + mean_null
            cand_rows.append(
                {
                    "paired_mode": str(pm),
                    "block_h": int(bh),
                    "stride": int(st),
                    "cv_beta": float(beta_hat),
                    "pilot_truth_nrmse_pct": mean_nrmse,
                    "pilot_residual_weather_r2": mean_wr2,
                    "pilot_abs_event_absorption_pct": mean_abs,
                    "pilot_null_false_jump_pct": mean_null,
                    "selection_loss": float(loss),
                }
            )

    table = (
        pd.DataFrame(cand_rows)
        .sort_values("selection_loss", kind="mergesort")
        .reset_index(drop=True)
    )
    best = table.iloc[0]
    locked = LockedExperimentConfig(
        paired_mode=str(best["paired_mode"]),
        block_h=int(best["block_h"]),
        stride=int(best["stride"]),
        cv_beta=float(best["cv_beta"]),
        cv_quantity=CONTROL_VARIATE_QUANTITY,
        debias_method=str(debias_method),
        context_length=int(context_length),
        n_resamples=int(n_resamples),
        pool_mode=str(pool_mode),
        selection_objective="nrmse_plus_weather_r2_plus_event_absorption",
        selection_provenance={
            "pilot_names": sorted(pilots.keys()),
            "n_candidates": int(len(table)),
            "best_selection_loss": float(best["selection_loss"]),
        },
        cv_min_rho=float(cv_min_rho),
        cv_shrinkage=cv_shrinkage,
        cv_use_met_memory=bool(cv_use_met_memory),
        cv_memory_tau_hours=float(cv_memory_tau_hours),
        cv_beta_mode=str(cv_beta_mode),
    )
    return locked, table


def summarize_applicability_and_failures(
    results_df: pd.DataFrame,
    *,
    cv_acceptance_df: pd.DataFrame | None = None,
    freeze_audit: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build explicit public failure-case registry and method applicability scope."""
    failures: list[dict[str, Any]] = []

    if not results_df.empty:
        for _, row in results_df.iterrows():
            scen = str(row["scenario"])
            meth = str(row["method"])
            if (
                np.isfinite(row.get("residual_weather_r2", np.nan))
                and float(row["residual_weather_r2"]) > 0.15
            ):
                failures.append(
                    {
                        "source": "benchmark",
                        "scenario": scen,
                        "method": meth,
                        "failure_type": "residual_weather_leakage",
                        "metric": "residual_weather_r2",
                        "value": float(row["residual_weather_r2"]),
                        "detail": (
                            f"Residual error retains R^2={float(row['residual_weather_r2']):.3f} "
                            "predictability from observed meteorology."
                        ),
                    }
                )
            if (
                np.isfinite(row.get("event_absorption_pct", np.nan))
                and abs(float(row["event_absorption_pct"])) > 40.0
            ):
                failures.append(
                    {
                        "source": "benchmark",
                        "scenario": scen,
                        "method": meth,
                        "failure_type": "event_attenuation_or_overshoot",
                        "metric": "event_absorption_pct",
                        "value": float(row["event_absorption_pct"]),
                        "detail": (
                            f"Event recovery={float(row['event_recovery_pct']):.1f}% "
                            f"(absorption={float(row['event_absorption_pct']):.1f}%)."
                        ),
                    }
                )
            if (
                np.isfinite(row.get("null_false_jump_pct", np.nan))
                and float(row["null_false_jump_pct"]) > 5.0
            ):
                failures.append(
                    {
                        "source": "benchmark",
                        "scenario": scen,
                        "method": meth,
                        "failure_type": "null_control_false_positive",
                        "metric": "null_false_jump_pct",
                        "value": float(row["null_false_jump_pct"]),
                        "detail": (
                            f"Spurious shift of {float(row['null_false_jump_pct']):.2f}% of "
                            "baseline mean on zero-intervention control."
                        ),
                    }
                )
            if (
                meth == "icn_control_variate"
                and np.isfinite(row.get("cv_variance_reduction_pct", np.nan))
                and float(row["cv_variance_reduction_pct"]) < 0.0
            ):
                failures.append(
                    {
                        "source": "benchmark",
                        "scenario": scen,
                        "method": meth,
                        "failure_type": "cv_variance_inflation",
                        "metric": "cv_variance_reduction_pct",
                        "value": float(row["cv_variance_reduction_pct"]),
                        "detail": (
                            f"Control variate increased MC variance ({float(row['cv_variance_reduction_pct']):.1f}%) "
                            "due to low/mismatched surrogate correlation or uncalibrated beta."
                        ),
                    }
                )

    if cv_acceptance_df is not None and not cv_acceptance_df.empty:
        for _, row in cv_acceptance_df.iterrows():
            cname = str(row["case"])
            if not bool(row["is_unbiased"]):
                failures.append(
                    {
                        "source": "cv_acceptance",
                        "scenario": cname,
                        "method": "icn_control_variate",
                        "failure_type": "pool_or_weight_mismatch_bias",
                        "metric": "max_abs_expectation_bias",
                        "value": float(row["max_abs_expectation_bias"]),
                        "detail": (
                            f"Mismatched surrogate expectation introduces exact bias "
                            f"{float(row['expectation_bias']):+.4f}; CV requires identical reference "
                            "pool and probability weights."
                        ),
                    }
                )
            elif float(row["variance_reduction_pct"]) < 0.0:
                failures.append(
                    {
                        "source": "cv_acceptance",
                        "scenario": cname,
                        "method": "icn_control_variate",
                        "failure_type": "uncalibrated_beta_variance_inflation",
                        "metric": "variance_reduction_pct",
                        "value": float(row["variance_reduction_pct"]),
                        "detail": (
                            f"Unbiased (bias={float(row['expectation_bias']):.2e}) but fixed "
                            f"beta={float(row['beta']):g} with rho={float(row['rho']):.2f} inflated "
                            f"variance by {-float(row['variance_reduction_pct']):.1f}%; always fit "
                            "beta out-of-fold on pre-period draws."
                        ),
                    }
                )

    if freeze_audit is not None and not bool(freeze_audit.get("passed", False)):
        failures.append(
            {
                "source": "policy_freeze_audit",
                "scenario": str(freeze_audit.get("freeze_at", "unknown")),
                "method": "icn_level",
                "failure_type": "post_intervention_leakage",
                "metric": "max_abs_diff_level",
                "value": float(freeze_audit.get("max_abs_diff_level", float("nan"))),
                "detail": "Mutating post-intervention target altered the frozen no-policy baseline.",
            }
        )

    applicability_scope = pd.DataFrame(
        [
            {
                "method": "icn_level",
                "target_quantity": "mean (or mixture quantiles)",
                "strengths": "Zero-shot counterfactual level; supports pre_intervention_frozen no-policy baseline.",
                "known_limits": "Attenuates sharp emission spikes unless paired; carries Monte Carlo weather-sampling noise.",
            },
            {
                "method": "icn_paired",
                "target_quantity": "mean / residual-transferred event jump",
                "strengths": "Preserves short emission pulses (6h-72h) by transferring (obs - factual) onto reference weather.",
                "known_limits": "Requires paired_mode selection (additive vs log_ratio) on pilot data; inherits high-frequency noise.",
            },
            {
                "method": "icn_control_variate",
                "target_quantity": "mean ONLY (quantiles explicitly forbidden)",
                "strengths": "Unbiased variance reduction of ICN weather-sampling error using exact tree surrogate expectation.",
                "known_limits": "Biased if surrogate pool or weights mismatch ICN pool; inflates variance if beta is not fitted out-of-fold; never apply linear shift to quantiles.",
            },
            {
                "method": "icn_residual_corrected",
                "target_quantity": "mean / residual-debiased paired series",
                "strengths": "Removes remaining linear/tree-predictable weather signal from zero-shot ICN paired residuals out-of-fold under the same weighted reference pool.",
                "known_limits": "Invalid under pre_intervention_frozen (uses post-period observed residuals); depends on sufficient non-missing residual pairs.",
            },
            {
                "method": "tree_exact_integration",
                "target_quantity": "mean",
                "strengths": "Zero Monte Carlo weather-sampling error; fast exact expectation over weighted reference pools.",
                "known_limits": "Local tree underfits with very short history or 72h atmospheric memory without lagged met covariates.",
            },
            {
                "method": "dml",
                "target_quantity": "mean / smooth emission trajectory",
                "strengths": "Robinson orthogonalization separates slow trends from confounding seasonal meteorology.",
                "known_limits": "Low-pass time basis smooths sub-day (6h) spikes; needs sufficient non-missing span for blocked CV.",
            },
        ]
    )

    return {
        "failure_cases": pd.DataFrame(failures)
        if failures
        else pd.DataFrame(
            columns=["source", "scenario", "method", "failure_type", "metric", "value", "detail"]
        ),
        "applicability_scope": applicability_scope,
    }


def run_unified_icn_experiment(
    benchmarks: SyntheticBenchmark | Mapping[str, SyntheticBenchmark],
    *,
    estimator: Any | None = None,
    locked_config: LockedExperimentConfig | None = None,
    methods: Sequence[str] = UNIFIED_PR3_METHODS,
    reference_pool: pd.DataFrame | None = None,
    pool_weights: Sequence[float] | np.ndarray | None = None,
    null_twins: Mapping[str, str] | None = None,
    common_timestamps: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Run unified PR 3 comparison across methods under identical pool, history, and origins.

    Compares ``icn_level``, ``icn_paired``, ``icn_control_variate``,
    ``icn_residual_corrected``, ``tree_exact_integration``, and ``dml`` using a
    locked :class:`LockedExperimentConfig` (never re-tuning on held-out cases).
    """
    cfg = locked_config if locked_config is not None else LockedExperimentConfig()
    _assert_mean_only_quantity(cfg.cv_quantity)

    scen_map: dict[str, SyntheticBenchmark] = (
        {"benchmark": benchmarks}
        if isinstance(benchmarks, SyntheticBenchmark)
        else {str(k): v for k, v in benchmarks.items()}
    )
    if not scen_map:
        raise ValueError("benchmarks must be non-empty")

    method_list = list(dict.fromkeys(str(m).strip().lower() for m in methods))
    bad = [m for m in method_list if m not in UNIFIED_PR3_METHODS]
    if bad:
        raise ValueError(f"Unknown PR 3 method(s) {bad!r}; choose from {list(UNIFIED_PR3_METHODS)}")
    needs_est = any(
        m in ("icn_level", "icn_paired", "icn_control_variate", "icn_residual_corrected")
        for m in method_list
    )
    if needs_est and estimator is None:
        raise ValueError("estimator is required for Chronos ICN methods")

    # Stage 1: Produce normalized series + resource profiles per (scenario, method)
    series_by_scen: dict[str, dict[str, pd.Series]] = {}
    meta_by_scen: dict[str, dict[str, dict[str, Any]]] = {}
    eval_index_by_scen: dict[str, pd.DatetimeIndex] = {}

    need_chronos = needs_est
    need_tree = any(m in ("icn_control_variate", "tree_exact_integration") for m in method_list)

    for scen_name, bm in scen_map.items():
        df_idx, met = _benchmark_indexed_frame(bm)
        raw_pool = reference_pool if reference_pool is not None else df_idx
        pool_df, p_w = _prepare_weighted_pool(raw_pool, met, pool_weights)
        p_w_marginal = (
            _trajectory_marginal_row_weights(
                _trajectory_block_weights(p_w, cfg.block_h, pool_index=pool_df.index),
                len(pool_df),
                cfg.block_h,
            )
            if cfg.pool_mode == "record_trajectory"
            else p_w
        )
        series_map: dict[str, pd.Series] = {}
        method_meta: dict[str, dict[str, Any]] = {}

        coupled: dict[str, Any] | None = None
        coupled_res: dict[str, float] = {}
        phase_res: dict[str, float] = {}
        if need_chronos or need_tree:
            with measure_resources() as coupled_res:
                coupled = _run_anchor_coupled_methods(
                    estimator,
                    df_idx,
                    bm.target,
                    met,
                    pool_df=pool_df,
                    pool_weights=p_w,
                    context_length=cfg.context_length,
                    block_h=cfg.block_h,
                    stride=cfg.stride,
                    n_resamples=cfg.n_resamples,
                    paired_mode=cfg.paired_mode,
                    cv_beta=cfg.cv_beta,
                    need_chronos=need_chronos,
                    need_tree=need_tree,
                    seed=int(seed),
                    pool_mode=cfg.pool_mode,
                    cv_min_rho=cfg.cv_min_rho,
                    cv_shrinkage=cfg.cv_shrinkage,
                    cv_use_met_memory=cfg.cv_use_met_memory,
                    cv_memory_tau_hours=cfg.cv_memory_tau_hours,
                    cv_beta_mode=cfg.cv_beta_mode,
                )
            phase_res = dict(coupled["phase_resources"])

            if "icn_level" in method_list:
                series_map["icn_level"] = coupled["icn_level"]
                method_meta["icn_level"] = {
                    "weather_sampling_se": coupled["mc_se"],
                    "cv_variance_reduction_pct": 0.0,
                    "n_model_calls": coupled["chronos_calls"],
                    "latency_s": phase_res["chronos_latency_s"],
                    "peak_tracemalloc_mb": phase_res["chronos_peak_mb"],
                    "peak_rss_mb": coupled_res.get("peak_rss_mb", float("nan")),
                }
            if "icn_paired" in method_list:
                series_map["icn_paired"] = coupled["icn_paired"]
                method_meta["icn_paired"] = {
                    "weather_sampling_se": coupled["mc_se"],
                    "cv_variance_reduction_pct": 0.0,
                    "n_model_calls": coupled["chronos_calls"],
                    "latency_s": phase_res["chronos_latency_s"],
                    "peak_tracemalloc_mb": phase_res["chronos_peak_mb"],
                    "peak_rss_mb": coupled_res.get("peak_rss_mb", float("nan")),
                }
            if "icn_control_variate" in method_list:
                series_map["icn_control_variate"] = coupled["icn_control_variate"]
                method_meta["icn_control_variate"] = {
                    "weather_sampling_se": coupled["cv_se"],
                    "cv_variance_reduction_pct": coupled["cv_variance_reduction_pct"],
                    "n_model_calls": coupled["chronos_calls"] + coupled["tree_fits"],
                    "latency_s": phase_res["cv_latency_s"],
                    "peak_tracemalloc_mb": phase_res["cv_peak_mb"],
                    "peak_rss_mb": coupled_res.get("peak_rss_mb", float("nan")),
                }
            if "tree_exact_integration" in method_list:
                series_map["tree_exact_integration"] = coupled["tree_exact_integration"]
                method_meta["tree_exact_integration"] = {
                    "weather_sampling_se": None,  # Exact integration -> 0 MC sampling error
                    "cv_variance_reduction_pct": 100.0,
                    "n_model_calls": coupled["tree_fits"],
                    "latency_s": phase_res["tree_latency_s"],
                    "peak_tracemalloc_mb": phase_res["tree_peak_mb"],
                    "peak_rss_mb": coupled_res.get("peak_rss_mb", float("nan")),
                }

        if "icn_residual_corrected" in method_list:
            assert estimator is not None and coupled is not None
            from .in_context import ICNResult

            deb_splits = 3
            with measure_resources() as deb_res:
                base_icn = ICNResult(
                    level=coupled["icn_level"],
                    paired=coupled["icn_paired"],
                    weather_effect=df_idx[bm.target] - coupled["icn_level"],
                    spread_by_source=pd.DataFrame(
                        {
                            "anchor": pd.Series(0.0, index=df_idx.index),
                            "mc": coupled["mc_se"],
                        },
                        index=df_idx.index,
                    ),
                    hour_contrib=coupled["hour_contrib"],
                    diagnostics={"paired_mode": cfg.paired_mode},
                    observed=df_idx[bm.target],
                    factual=coupled["icn_factual"],
                )
                debiased = debias_icn_residuals(
                    base_icn,
                    df_idx[met],
                    met_cols=met,
                    pool=pool_df,
                    pool_weights=p_w_marginal,
                    method=cfg.debias_method,
                    n_splits=deb_splits,
                    min_rc_score=0.05,
                    seed=int(seed),
                )
            series_map["icn_residual_corrected"] = debiased.paired
            method_meta["icn_residual_corrected"] = {
                "weather_sampling_se": coupled["mc_se"],
                "cv_variance_reduction_pct": 0.0,
                "n_model_calls": coupled["chronos_calls"] + deb_splits,
                "latency_s": phase_res.get("chronos_latency_s", 0.0) + deb_res["latency_s"],
                "peak_tracemalloc_mb": max(
                    phase_res.get("chronos_peak_mb", 0.0), deb_res["peak_tracemalloc_mb"]
                ),
                "peak_rss_mb": max(coupled_res.get("peak_rss_mb", 0.0), deb_res["peak_rss_mb"]),
            }

        if "dml" in method_list:
            from ..analysis.normalise import dml_normalise

            with measure_resources() as dml_res:
                # Build DML input on the exact same covariates & weighted reference pool
                dml_df = bm.df.copy()
                pool_dml = _systematic_weighted_pool(
                    pool_df, p_w_marginal, start_date=pd.Timestamp(bm.df["date"].iloc[0])
                )
                # Fast deterministic lightgbm/sklearn backend for DML
                dml_backend = "lightgbm"
                try:
                    import lightgbm  # noqa: F401
                except ImportError:
                    dml_backend = "extra_trees"
                dml_out = dml_normalise(
                    dml_df,
                    target=bm.target,
                    covariates=bm.covariates,
                    variables_resample=met,
                    backend=dml_backend,
                    model_config={"n_estimators": 60, "num_leaves": 12, "learning_rate": 0.06}
                    if dml_backend == "lightgbm"
                    else {"n_estimators": 40},
                    cutoff_days=min(14.0, max(3.0, len(bm.df) / (24.0 * 4.0))),
                    n_splits=3,
                    embargo=24,
                    paired=cfg.paired_mode,
                    resample_df=pool_dml,
                    n_samples=max(32, cfg.n_resamples * 4),
                    n_cores=1,
                    seed=int(seed),
                    compute_oof_metrics=False,
                    verbose=False,
                )
            norm_df = dml_out.normalised
            dml_series = norm_df["paired"] if "paired" in norm_df.columns else norm_df["normalised"]
            series_map["dml"] = dml_series
            method_meta["dml"] = {
                "weather_sampling_se": None,
                "cv_variance_reduction_pct": float("nan"),
                "n_model_calls": len(dml_out.fold_models),
                **dml_res,
            }

        # Common evaluation timestamps across all methods on this scenario
        if common_timestamps:
            valid_mask = np.ones(len(df_idx), dtype=bool)
            for m_s in series_map.values():
                vals = pd.to_numeric(m_s.reindex(df_idx.index), errors="coerce").to_numpy(
                    dtype=float
                )
                valid_mask &= np.isfinite(vals)
            eval_idx = pd.DatetimeIndex(df_idx.index[valid_mask])
            if len(eval_idx) < 5:
                raise DataError(
                    f"Scenario {scen_name!r} has fewer than 5 common finite timestamps across {method_list}"
                )
        else:
            eval_idx = pd.DatetimeIndex(df_idx.index)

        series_by_scen[scen_name] = series_map
        meta_by_scen[scen_name] = method_meta
        eval_index_by_scen[scen_name] = eval_idx

    # Stage 2: Score every (scenario, method) on the exact common timestamps
    rows: list[dict[str, Any]] = []
    twin_links = dict(null_twins or {})
    for scen_name, bm in scen_map.items():
        eval_idx = eval_index_by_scen[scen_name]
        twin_name = twin_links.get(scen_name)
        twin_bm = scen_map.get(twin_name) if twin_name is not None else None
        for meth in method_list:
            mm = meta_by_scen[scen_name][meth]
            twin_s = (
                series_by_scen[twin_name][meth]
                if (twin_name is not None and twin_name in series_by_scen)
                else None
            )
            metrics = _score_series_five_axes(
                bm,
                series_by_scen[scen_name][meth],
                eval_idx,
                weather_sampling_se=mm.get("weather_sampling_se"),
                cv_variance_reduction_pct=float(mm.get("cv_variance_reduction_pct", float("nan"))),
                null_twin_series=twin_s,
                null_twin_benchmark=twin_bm,
                latency_s=float(mm.get("latency_s", float("nan"))),
                peak_tracemalloc_mb=float(mm.get("peak_tracemalloc_mb", float("nan"))),
                peak_rss_mb=float(mm.get("peak_rss_mb", float("nan"))),
                n_model_calls=int(mm.get("n_model_calls", 0)),
            )
            rows.append(
                {
                    "scenario": scen_name,
                    "family": bm.family,
                    "method": meth,
                    "met_memory_hours": float(bm.metadata.get("met_memory_hours", 0.0)),
                    "event_duration_hours": int(bm.metadata.get("event_duration_hours", 0)),
                    "null_control": bool(bm.metadata.get("null_control", False)),
                    "missing_frac": float(bm.metadata.get("missing_realized_frac", 0.0)),
                    "nonstationary_weather_drift": float(
                        bm.metadata.get("nonstationary_weather_drift", 0.0)
                    ),
                    **metrics,
                }
            )

    results_df = pd.DataFrame(rows)
    cv_acceptance_df = run_control_variate_acceptance_cases(
        seed=int(seed), draw_count=cfg.n_resamples
    )
    audit = summarize_applicability_and_failures(results_df, cv_acceptance_df=cv_acceptance_df)

    return {
        "results": results_df,
        "series": series_by_scen,
        "eval_indices": eval_index_by_scen,
        "locked_config": cfg,
        "locked_config_hash": cfg.config_hash(),
        "cv_acceptance": cv_acceptance_df,
        "failure_cases": audit["failure_cases"],
        "applicability_scope": audit["applicability_scope"],
    }
