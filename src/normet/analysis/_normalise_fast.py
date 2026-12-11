"""Pure-NumPy stratified-quadrature primitives for fast-track normalisation."""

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
    """Return *k*+1 quantile edges in ``[0, 1]`` with 3x density in the outer 10% tails."""
    if k < 2:
        return np.linspace(0.0, 1.0, k + 1)
    base, tw = 0.10, 3.0
    mass = tw * 2.0 * base + (1.0 - 2.0 * base)
    cm = tw * base / mass
    p = np.linspace(0.0, 1.0, k + 1)
    out = np.where(
        p < cm,
        p * mass / tw,
        np.where(p <= 1.0 - cm, base + (p - cm) * mass, 1.0 - base + (p - (1.0 - cm)) * mass / tw),
    )
    out = np.clip(out, 0.0, 1.0)
    out[0], out[-1] = 0.0, 1.0
    return np.maximum.accumulate(out)


def _weighted_quantiles_interp(
    values: np.ndarray, weights: np.ndarray, qs: Sequence[float]
) -> np.ndarray:
    """Linearly interpolated weighted quantiles along axis 0 for shape ``(K, N)``."""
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
            fin = np.isfinite(vals[:, j])
            w_f = w[fin]
            if fin.any() and (w_sum := float(w_f.sum())) > 0.0:
                out_nan[:, j] = _weighted_quantiles_interp(vals[fin, j : j + 1], w_f / w_sum, qs)[
                    :, 0
                ]
        return out_nan

    order = np.argsort(vals, axis=0, kind="mergesort")
    s_vals = np.take_along_axis(vals, order, axis=0)
    s_w = w[order]
    cdf_mid = np.cumsum(s_w, axis=0) - 0.5 * s_w
    out = np.empty((n_q, n), dtype=np.float64)
    cols = np.arange(n)
    for qi, q_raw in enumerate(qs):
        q = float(q_raw)
        hi = np.where(q > cdf_mid[-1], k - 1, np.argmax(cdf_mid >= q, axis=0))
        lo = np.maximum(hi - 1, 0)
        c_lo, c_hi = cdf_mid[lo, cols], cdf_mid[hi, cols]
        v_lo, v_hi = s_vals[lo, cols], s_vals[hi, cols]
        denom = c_hi - c_lo
        t = np.where(
            denom > 0.0, np.clip((q - c_lo) / np.where(denom > 0.0, denom, 1.0), 0.0, 1.0), 0.0
        )
        out[qi] = v_lo + t * (v_hi - v_lo)
    return out


def _stratified_band(stratum_means: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Standard error of a stratified mean from its per-stratum means."""
    k = stratum_means.shape[0]
    if k < 2:
        return np.zeros(stratum_means.shape[1], dtype=np.float64)
    w_col = weights.reshape(k, 1)
    mean = np.sum(w_col * stratum_means, axis=0)
    w_sum, w_sq = float(np.sum(weights)), float(np.sum(weights**2))
    denom = w_sum - w_sq / w_sum if w_sum > 0.0 else 0.0
    if denom <= 0.0:
        return np.zeros(stratum_means.shape[1], dtype=np.float64)
    var = np.sum(w_col * (stratum_means - mean[None, :]) ** 2, axis=0) / denom
    return np.sqrt(np.clip(var, 0.0, None) * w_sq / w_sum**2)


def _leave_one_stratum_out_se(weighted_contrib: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Same band computed from per-stratum weighted contributions ``w_i * y_i``."""
    w_col = weights.reshape(-1, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        means = np.where(w_col > 0.0, weighted_contrib / w_col, 0.0)
    return _stratified_band(means, weights)
