"""Pure-NumPy stratified-quadrature primitives for fast-track normalisation."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

__all__ = [
    "_anchor_projection",
    "_choose_anchors",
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
    """Local-difference heuristic for ordered 1D response-stratified means.

    Strata are ordered monotonically along the reference score's quantile axis with
    masses ``p_s = w_s / sum(w)`` and midpoint quantile coordinates ``x_s``. Estimating
    each stratum's internal variation ``Delta_s = p_s * (dm / dx)_s`` via local finite
    differences across adjacent ordered strata gives within-stratum variance
    ``Delta_s^2 / 12`` and quadrature standard error ``sqrt(sum_s p_s^2 Delta_s^2 / 12)``
    of order ``O(K^{-3/2})`` for independent random points and bounded slopes.
    With deterministic representatives this is neither a calibrated standard
    error nor an upper bound, and it may miss off-grid interactions.
    """
    means = np.asarray(stratum_means, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    k = means.shape[0]
    if k < 2:
        return np.zeros(means.shape[1], dtype=np.float64)
    w_sum = float(np.sum(w))
    if not np.isfinite(w_sum) or w_sum <= 0.0:
        return np.zeros(means.shape[1], dtype=np.float64)
    p = w / w_sum
    x_mid = np.cumsum(p) - 0.5 * p
    delta = np.zeros_like(means)
    dx0 = max(float(x_mid[1] - x_mid[0]), 1e-15)
    delta[0] = p[0] * (means[1] - means[0]) / dx0
    dx_end = max(float(x_mid[-1] - x_mid[-2]), 1e-15)
    delta[-1] = p[-1] * (means[-1] - means[-2]) / dx_end
    if k >= 3:
        dx_mid = np.maximum(x_mid[2:] - x_mid[:-2], 1e-15)[:, None]
        delta[1:-1] = p[1:-1, None] * (means[2:] - means[:-2]) / dx_mid
    var_quad = np.sum((p[:, None] ** 2) * (delta**2), axis=0) / 12.0
    return np.sqrt(np.clip(var_quad, 0.0, None))


def _leave_one_stratum_out_se(weighted_contrib: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Same band computed from per-stratum weighted contributions ``w_i * y_i``."""
    w_col = weights.reshape(-1, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        means = np.where(w_col > 0.0, weighted_contrib / w_col, 0.0)
    return _stratified_band(means, weights)


#: Dimensions of the random sketch rows are clustered on (see _anchor_projection).
_ANCHOR_SKETCH_DIM = 8


def _anchor_projection(weights: np.ndarray, seed: int = 0) -> np.ndarray:
    """A ``(k, d)`` sketch of each row's response across the *k* strata.

    ``batch_y.T @ sketch`` places a row by the shape of its predictions at the
    representatives: each stratum counts by ``sqrt(w)``, and the columns sum to zero,
    so a row whose predictions differ from another's by a constant lands on it.
    """
    rng = np.random.default_rng(seed)
    sketch = np.sqrt(np.asarray(weights, dtype=np.float64))[:, None] * rng.standard_normal(
        (len(weights), _ANCHOR_SKETCH_DIM)
    )
    return np.asarray(sketch - sketch.mean(axis=0), dtype=np.float64)


def _choose_anchors(
    sketch: np.ndarray, n_anchors: int, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Cluster rows on their sketch; return each row's cluster and the cluster medoids.

    Returns ``(labels, anchor_rows)``: ``anchor_rows[labels[r]]`` is the row whose exact
    pool mean anchors row *r*. Fewer clusters than asked when the rows are not that
    distinct (one, when no covariate is held fixed).
    """
    n = sketch.shape[0]
    n_distinct = int(np.unique(np.round(sketch, 12), axis=0).shape[0])
    n_c = max(1, min(int(n_anchors), n, n_distinct))
    if n_c == 1:
        centre = sketch.mean(axis=0)
        return np.zeros(n, dtype=np.intp), np.array(
            [int(np.argmin(((sketch - centre) ** 2).sum(axis=1)))], dtype=np.intp
        )
    centres = _kmeans_lloyd(sketch, n_c, seed=seed)
    labels = np.argmin(_sq_dist(sketch, centres), axis=1)
    used, labels = np.unique(labels, return_inverse=True)
    anchors = np.empty(len(used), dtype=np.intp)
    for c, centre in enumerate(centres[used]):
        members = np.flatnonzero(labels == c)
        anchors[c] = members[int(np.argmin(((sketch[members] - centre) ** 2).sum(axis=1)))]
    return labels.astype(np.intp), anchors


def _sq_dist(x: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """Squared distances, ``(n, k)``."""
    return np.asarray(
        (x * x).sum(axis=1)[:, None]
        - 2.0 * x @ centres.T
        + (centres * centres).sum(axis=1)[None, :],
        dtype=np.float64,
    )


def _kmeans_lloyd(x: np.ndarray, k: int, *, seed: int = 0, n_iter: int = 25) -> np.ndarray:
    """Deterministic k-means: k-means++ start, then Lloyd's iterations (no sklearn import)."""
    rng = np.random.default_rng(seed)
    n = x.shape[0]
    centres = np.empty((k, x.shape[1]), dtype=np.float64)
    centres[0] = x[int(rng.integers(n))]
    d2 = ((x - centres[0]) ** 2).sum(axis=1)
    for j in range(1, k):
        total = float(d2.sum())
        idx = int(rng.choice(n, p=d2 / total)) if total > 0.0 else int(rng.integers(n))
        centres[j] = x[idx]
        d2 = np.minimum(d2, ((x - centres[j]) ** 2).sum(axis=1))
    for _ in range(n_iter):
        labels = np.argmin(_sq_dist(x, centres), axis=1)
        counts = np.bincount(labels, minlength=k)
        sums = np.zeros_like(centres)
        np.add.at(sums, labels, x)
        moved = np.where(counts[:, None] > 0, sums / np.maximum(counts, 1)[:, None], centres)
        if np.allclose(moved, centres):
            break
        centres = moved
    return centres
