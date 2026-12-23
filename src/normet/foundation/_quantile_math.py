"""Expectations and mixtures from a forecaster's quantile grid.

Chronos returns each predictive distribution as quantiles at fixed levels
``q_0 < ... < q_K``. These helpers turn those knots into the quantities the
de-weathering estimand needs.

* :func:`quantile_grid_mean` gives ``E[Y]``.
* :func:`mixture_quantiles` gives the quantiles of an equal-weight mixture of
  draws, ``(1/K) sum_k F_k``. This is the predictive law of ``Y`` once the
  resampled weather is integrated out.

Between knots the quantile function is taken as linear. Beyond the outer knots
it is extended by an exponential tail, matched to the slope of the outermost
pair of knots. In the upper tail that is

    Q(u) = Q_K - theta_K * log((1 - u) / (1 - q_K)),
    theta_K = (1 - q_K) * (Q_K - Q_{K-1}) / (q_K - q_{K-1}),

and the lower tail mirrors it. The secant scale is a close approximation for
exponential tails (ratio ``log(r) / (r - 1)`` for tail-probability ratio ``r``)
and within about 3% of the Gaussian tail mass at ``q_K = 0.95``. A truncated
integral over ``[q_0, q_K]`` instead drops the tails, and that biases a
right-skewed pollutant low.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "quantile_grid_mean",
    "eval_quantile_function",
    "mixture_quantiles",
    "quantile_grid_std",
]


def _tail_scales(arr: np.ndarray, ql: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exponential-tail scales ``(theta_lo, theta_hi)`` matched to the outer knot slopes."""
    lo_slope = (arr[..., 1, :] - arr[..., 0, :]) / float(ql[1] - ql[0])
    hi_slope = (arr[..., -1, :] - arr[..., -2, :]) / float(ql[-1] - ql[-2])
    theta_lo = float(ql[0]) * np.maximum(lo_slope, 0.0)
    theta_hi = float(1.0 - ql[-1]) * np.maximum(hi_slope, 0.0)
    return theta_lo, theta_hi


def quantile_grid_mean(
    q_vals: np.ndarray, q_levels: np.ndarray, *, tails: bool = True
) -> np.ndarray:
    """``E[Y]`` from quantiles on axis -2 of ``q_vals``: trapezoid inside, exponential tails outside.

    ``tails=False`` gives the truncated mean ``E[Y | q_0 <= F(Y) <= q_K]``.
    """
    arr, ql = np.asarray(q_vals, dtype=float), np.asarray(q_levels, dtype=float)
    if arr.shape[-2] != len(ql):
        raise ValueError(f"Quantile axis size {arr.shape[-2]} does not match q_levels ({len(ql)}).")
    if len(ql) == 1:
        return arr[..., 0, :]
    if (span := float(ql[-1] - ql[0])) <= 0.0:
        return np.mean(arr, axis=-2)
    dq, mids = np.diff(ql), 0.5 * (arr[..., :-1, :] + arr[..., 1:, :])
    bshape = [1] * mids.ndim
    bshape[-2] = len(dq)
    body = np.sum(mids * dq.reshape(bshape), axis=-2)
    if not tails:
        return body / span
    theta_lo, theta_hi = _tail_scales(arr, ql)
    # int_0^{q0} [Q0 + th*log(u/q0)] du = q0*(Q0 - th);  the upper tail mirrors it.
    lower = float(ql[0]) * (arr[..., 0, :] - theta_lo)
    upper = float(1.0 - ql[-1]) * (arr[..., -1, :] + theta_hi)
    return body + lower + upper


def eval_quantile_function(q_vals: np.ndarray, q_levels: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Evaluate the knot-interpolated quantile function at levels ``u`` (axis -2 in, axis -2 out)."""
    arr, ql = np.asarray(q_vals, dtype=float), np.asarray(q_levels, dtype=float)
    uu = np.clip(np.asarray(u, dtype=float), 1e-12, 1.0 - 1e-12)
    if len(ql) == 1:
        return np.repeat(arr[..., :1, :], len(uu), axis=-2)
    j = np.clip(np.searchsorted(ql, uu, side="right") - 1, 0, len(ql) - 2)
    w = np.clip((uu - ql[j]) / (ql[j + 1] - ql[j]), 0.0, 1.0)
    shape = [1] * arr.ndim
    shape[-2] = len(uu)
    w_b = w.reshape(shape)
    out = arr[..., j, :] * (1.0 - w_b) + arr[..., j + 1, :] * w_b
    theta_lo, theta_hi = _tail_scales(arr, ql)
    below, above = uu < ql[0], uu > ql[-1]
    if below.any():
        out[..., below, :] = arr[..., :1, :] + theta_lo[..., None, :] * np.log(
            uu[below] / ql[0]
        ).reshape([1] * (arr.ndim - 2) + [int(below.sum()), 1])
    if above.any():
        out[..., above, :] = arr[..., -1:, :] - theta_hi[..., None, :] * np.log(
            (1.0 - uu[above]) / (1.0 - ql[-1])
        ).reshape([1] * (arr.ndim - 2) + [int(above.sum()), 1])
    return out


def quantile_grid_std(q_vals: np.ndarray, q_levels: np.ndarray, *, n_grid: int = 200) -> np.ndarray:
    """Conditional standard deviation ``sqrt(Var[Y])`` from quantiles on axis -2."""
    arr, ql = np.asarray(q_vals, dtype=float), np.asarray(q_levels, dtype=float)
    if arr.shape[-2] != len(ql):
        raise ValueError(f"Quantile axis size {arr.shape[-2]} does not match q_levels ({len(ql)}).")
    if len(ql) == 1:
        return np.zeros(arr.shape[:-2] + (arr.shape[-1],), dtype=float)
    u = (np.arange(n_grid) + 0.5) / n_grid
    samples = eval_quantile_function(arr, ql, u)
    return np.asarray(np.std(samples, axis=-2), dtype=float)


def _weighted_quantiles_1d(
    values: np.ndarray, weights: np.ndarray, targets: np.ndarray
) -> np.ndarray:
    """Compute weighted quantiles using midpoint CDF positions (Hazen-equivalent for equal weights)."""
    order = np.argsort(values, kind="mergesort")
    v = values[order]
    w = weights[order]
    w_sum = float(w.sum())
    if not np.isfinite(w_sum) or w_sum <= 0.0:
        return np.full(len(targets), np.nan, dtype=float)
    w = w / w_sum
    cdf = np.cumsum(w) - 0.5 * w
    return np.asarray(np.interp(targets, cdf, v), dtype=float)


def mixture_quantiles(
    q_vals: np.ndarray,
    q_levels: np.ndarray,
    targets: np.ndarray,
    *,
    n_grid: int = 400,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Quantiles at ``targets`` of the (optionally weighted) mixture of ``q_vals``'s draws.

    ``q_vals`` is ``(K, n_levels, horizon)``. The result is ``(len(targets), horizon)``.
    Each draw is discretised at the midpoints ``(i + 1/2) / n_grid``, and the
    pooled sample is read off at the Hazen plotting positions (or their exact
    weighted midpoint-CDF generalisation when ``weights`` is supplied). For
    ``K = 1`` that returns the draw's own interpolated quantiles.
    """
    arr = np.asarray(q_vals, dtype=float)
    if arr.ndim != 3:
        raise ValueError(f"q_vals must be (draws, levels, horizon), got shape {arr.shape}")
    tq = np.asarray(targets, dtype=float)
    k_draws, _, horizon = arr.shape
    if k_draws == 0:
        return np.full((len(tq), horizon), np.nan, dtype=float)
    w: np.ndarray | None = None
    if weights is not None:
        given: np.ndarray = np.asarray(weights, dtype=float).ravel()
        if len(given) != k_draws:
            raise ValueError(f"weights length {len(given)} does not match draws {k_draws}")
        if np.any(~np.isfinite(given)) or np.any(given < 0.0) or float(given.sum()) <= 0.0:
            raise ValueError("weights must be finite, non-negative, and have positive sum")
        pos = given > 0.0
        if not bool(pos.all()):
            arr = arr[pos]
            given = given[pos]
            k_draws = arr.shape[0]
        w = given / float(given.sum())

    if k_draws == 1:
        return eval_quantile_function(arr[0], q_levels, tq)

    u = (np.arange(n_grid) + 0.5) / n_grid
    pooled = eval_quantile_function(arr, q_levels, u)  # (K, n_grid, h)
    pooled = np.moveaxis(pooled, -1, 0).reshape(horizon, -1)  # (h, K * n_grid)
    if w is None or np.allclose(w, 1.0 / k_draws, rtol=1e-12, atol=1e-12):
        return np.quantile(pooled, tq, axis=1, method="hazen")

    sample_w = np.repeat(w / float(n_grid), n_grid)
    out = np.empty((len(tq), horizon), dtype=float)
    for j in range(horizon):
        out[:, j] = _weighted_quantiles_1d(pooled[j], sample_w, tq)
    return out
