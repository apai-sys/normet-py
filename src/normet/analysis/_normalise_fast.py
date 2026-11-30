"""Pure-NumPy stratified-quadrature primitives for fast-track normalisation.

Extracted from :mod:`normet.analysis.normalise` to keep the numerical
discretisation kernel decoupled from orchestration and pandas framing.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

__all__ = [
    "_leave_one_stratum_out_se",
    "_stratified_band",
    "_tail_refined_edges",
    "_weighted_quantiles_interp",
]


def _tail_refined_edges(k: int) -> np.ndarray:
    """Return *k*+1 strictly increasing quantile edges in ``[0, 1]`` with denser tails.

    The edges are the exact quantile function of a **fixed** piecewise-constant
    density: ``3x`` inside the outer 10 % on each side, ``1x`` in the middle.
    Because the density does not depend on ``k``, edge ``i`` sits at the same
    place for every ``k`` it exists in, and raising ``k`` only inserts edges
    between existing ones instead of redrawing the whole grid.
    """
    if k < 2:
        return np.linspace(0.0, 1.0, k + 1)

    base = 0.10
    tail_weight = 3.0
    mass = tail_weight * 2.0 * base + (1.0 - 2.0 * base)
    core_mass = tail_weight * base / mass

    p = np.linspace(0.0, 1.0, k + 1)
    out = np.empty_like(p)

    left = p < core_mass
    out[left] = p[left] * mass / tail_weight

    mid = (p >= core_mass) & (p <= 1.0 - core_mass)
    out[mid] = base + (p[mid] - core_mass) * mass

    right = p > 1.0 - core_mass
    out[right] = 1.0 - base + (p[right] - (1.0 - core_mass)) * mass / tail_weight

    out = np.clip(out, 0.0, 1.0)
    out[0], out[-1] = 0.0, 1.0
    return np.maximum.accumulate(out)


def _weighted_quantiles_interp(
    values: np.ndarray,
    weights: np.ndarray,
    qs: Sequence[float],
) -> np.ndarray:
    """Compute linearly interpolated weighted quantiles along axis 0 for shape ``(K, N)``.

    Uses midpoint cumulative weights ``cdf_mid = cumsum(w) - 0.5 * w`` so tail
    strata interpolate smoothly and remain strictly monotone across ``qs``.
    Returns shape ``(len(qs), N)``.
    """
    vals = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    k, n = vals.shape
    n_q = len(qs)
    if k == 0 or n == 0:
        return np.full((n_q, n), np.nan, dtype=np.float64)
    if k == 1:
        return np.repeat(vals, n_q, axis=0)

    if not np.isfinite(vals).all():
        out_nan = np.full((n_q, n), np.nan, dtype=np.float64)
        for j in range(n):
            col = vals[:, j]
            fin = np.isfinite(col)
            if not fin.any():
                continue
            w_f = w[fin]
            w_sum = float(w_f.sum())
            if w_sum <= 0.0:
                continue
            out_nan[:, j] = _weighted_quantiles_interp(col[fin, None], w_f / w_sum, qs)[:, 0]
        return out_nan

    order = np.argsort(vals, axis=0, kind="mergesort")
    sorted_vals = np.take_along_axis(vals, order, axis=0)
    sorted_w = w[order]  # (K, N)
    cdf_hi = np.cumsum(sorted_w, axis=0)
    cdf_mid = cdf_hi - 0.5 * sorted_w

    out = np.empty((n_q, n), dtype=np.float64)
    col_idx = np.arange(n)
    for qi, q_raw in enumerate(qs):
        q = float(q_raw)
        hi = np.argmax(cdf_mid >= q, axis=0)
        above = q > cdf_mid[-1]
        hi = np.where(above, k - 1, hi)
        lo = np.maximum(hi - 1, 0)

        c_lo = cdf_mid[lo, col_idx]
        c_hi = cdf_mid[hi, col_idx]
        v_lo = sorted_vals[lo, col_idx]
        v_hi = sorted_vals[hi, col_idx]

        denom = c_hi - c_lo
        safe_denom = np.where(denom > 0.0, denom, 1.0)
        t = np.where(denom > 0.0, np.clip((q - c_lo) / safe_denom, 0.0, 1.0), 0.0)
        out[qi] = v_lo + t * (v_hi - v_lo)
    return out


def _stratified_band(stratum_means: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Standard error of a stratified mean from its per-stratum means."""
    k = stratum_means.shape[0]
    if k < 2:
        return np.zeros(stratum_means.shape[1], dtype=np.float64)
    w_col = weights.reshape(k, 1)
    mean = np.sum(w_col * stratum_means, axis=0)
    w_sum = float(np.sum(weights))
    w_sq_sum = float(np.sum(weights**2))
    denom = w_sum - w_sq_sum / w_sum if w_sum > 0.0 else 0.0
    if denom <= 0.0:
        return np.zeros(stratum_means.shape[1], dtype=np.float64)
    var = np.sum(w_col * (stratum_means - mean[None, :]) ** 2, axis=0) / denom
    return np.sqrt(np.clip(var, 0.0, None) * w_sq_sum / w_sum**2)


def _leave_one_stratum_out_se(weighted_contrib: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Same band, but from per-stratum weighted contributions ``w_i * y_i``."""
    with np.errstate(divide="ignore", invalid="ignore"):
        means = np.where(
            weights.reshape(-1, 1) > 0.0, weighted_contrib / weights.reshape(-1, 1), 0.0
        )
    return _stratified_band(means, weights)
