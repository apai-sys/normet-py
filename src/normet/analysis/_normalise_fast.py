"""Pure-NumPy stratified-quadrature primitives and fast-track normalisation engine."""

from __future__ import annotations

import gc
from collections.abc import Sequence
from dataclasses import replace as dataclass_replace
from typing import Any

import numpy as np
import pandas as pd

from ..utils import progress
from ..utils.logging import get_logger
from ._normalise_shared import (
    NormaliseConfig,
    _attach_paired_columns,
    _back_transform_values,
    _geom_back,
    _geom_derivative,
    _quantile_column_names,
    _reduce_date_means,
    _tag_integration,
)

__all__ = [
    "_ANCHOR_BUDGET",
    "_anchor_fast_track",
    "_anchor_projection",
    "_choose_anchors",
    "_leave_one_stratum_out_se",
    "_normalise_quantized_fast",
    "_stratified_band",
    "_tail_refined_edges",
    "_weighted_quantiles_interp",
]

log = get_logger(__name__)

#: Exact anchor means may cost at most this share of the quadrature's own predictions.
_ANCHOR_BUDGET = 0.25

#: Dimensions of the random sketch rows are clustered on (see _anchor_projection).
_ANCHOR_SKETCH_DIM = 8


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
    """Local-difference heuristic for ordered 1D response-stratified means."""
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


def _anchor_projection(weights: np.ndarray, seed: int = 0) -> np.ndarray:
    """A ``(k, d)`` sketch of each row's response across the *k* strata."""
    rng = np.random.default_rng(seed)
    sketch = np.sqrt(np.asarray(weights, dtype=np.float64))[:, None] * rng.standard_normal(
        (len(weights), _ANCHOR_SKETCH_DIM)
    )
    return np.asarray(sketch - sketch.mean(axis=0), dtype=np.float64)


def _choose_anchors(
    sketch: np.ndarray, n_anchors: int, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Cluster rows on their sketch; return each row's cluster and the cluster medoids."""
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


def _anchor_fast_track(
    norm_raw_mean: np.ndarray,
    se_w: np.ndarray | None,
    row_sketch: np.ndarray,
    df: pd.DataFrame,
    resample_df: pd.DataFrame,
    model: object,
    cov_list: list[str],
    res_set: set[str],
    *,
    n_anchors: int,
    k_eff: int,
    phi: float,
    is_log_arith: bool,
    n_cores_eff: int,
    verbose: bool,
    predict_fn: Any,
) -> tuple[np.ndarray, np.ndarray | None, int]:
    """Anchor the stratified quadrature at rows whose pool mean is computed exactly."""
    n_rows, n_pool = len(df), len(resample_df)
    n_req = min(int(n_anchors), int(_ANCHOR_BUDGET * k_eff * n_rows // max(n_pool, 1)))
    if n_req < 1:
        log.debug(
            "Fast-track anchors skipped: the pool (%d rows) is too large for the budget.", n_pool
        )
        return norm_raw_mean, se_w, 0
    finite_rows = np.flatnonzero(np.isfinite(row_sketch).all(axis=1) & np.isfinite(norm_raw_mean))
    if finite_rows.size == 0:
        return norm_raw_mean, se_w, 0
    labels, anchor_rows = _choose_anchors(row_sketch[finite_rows], n_req)
    anchor_rows = finite_rows[anchor_rows]
    res_cols = [c for c in cov_list if c in res_set]
    fixed_cols = [c for c in cov_list if c not in res_set]
    exact = np.empty(len(anchor_rows), dtype=np.float64)
    per = max(1, 2_000_000 // max(n_pool, 1))
    for s0 in range(0, len(anchor_rows), per):
        a = anchor_rows[s0 : s0 + per]
        frame = pd.concat(
            [
                resample_df[res_cols]
                .iloc[np.tile(np.arange(n_pool), len(a))]
                .reset_index(drop=True),
                df[fixed_cols].iloc[np.repeat(a, n_pool)].reset_index(drop=True),
            ],
            axis=1,
        )[cov_list]
        z = np.asarray(predict_fn(model, frame, num_threads=n_cores_eff), dtype=np.float64)
        y = z.reshape(len(a), n_pool)
        if is_log_arith:
            y = _back_transform_values(y, smearing_factor=phi)
        exact[s0 : s0 + len(a)] = y.mean(axis=1)
    ok = np.isfinite(exact)[labels]
    rows, anchor_of_row = finite_rows[ok], anchor_rows[labels[ok]]
    out = norm_raw_mean.copy()
    out[rows] = exact[labels[ok]] + (norm_raw_mean[rows] - norm_raw_mean[anchor_of_row])
    if se_w is not None:
        se_w = se_w.copy()
        se_w[:, rows] -= se_w[:, anchor_of_row]
    (log.info if verbose else log.debug)(
        "Fast-track anchors: %d rows averaged exactly over the pool of %d.",
        len(anchor_rows),
        n_pool,
    )
    return out, se_w, int(np.unique(anchor_of_row).size)


def _normalise_quantized_fast(
    df: pd.DataFrame,
    resample_df: pd.DataFrame,
    model: object,
    _cfg: NormaliseConfig,
    variables_resample: list[str],
    *,
    phi: float,
    paired_mode: str | None,
    is_log_arith: bool,
    is_log_geom: bool,
    n_cores_eff: int,
    predict_fn: Any,
) -> pd.DataFrame:
    """Fast deterministic normalisation via response-guided tail-refined weather quantization."""
    assert _cfg.covariates is not None
    cov_list, res_set = list(_cfg.covariates), set(variables_resample)
    n_rows, n_pool, k_req = len(df), len(resample_df), int(_cfg.n_strata)

    def full_pool() -> pd.DataFrame:
        codes, _ = pd.factorize(df["date"], sort=True)
        tile = max(1, 1_000_000 // n_pool)
        exact_cfg = dataclass_replace(_cfg, n_strata=n_pool)
        parts = [
            _normalise_quantized_fast(
                group,
                resample_df,
                model,
                exact_cfg,
                variables_resample,
                phi=phi,
                paired_mode=paired_mode,
                is_log_arith=is_log_arith,
                is_log_geom=is_log_geom,
                n_cores_eff=n_cores_eff,
                predict_fn=predict_fn,
            )
            for _, group in df.groupby(codes // tile, sort=True)
        ]
        return _tag_integration(pd.concat(parts).sort_index(), "exact")

    if n_pool > k_req and any(q in (0.0, 1.0) for q in (_cfg.return_quantiles or ())):
        return full_pool()
    score_mean_arr: np.ndarray | None = None
    z_score_mean_arr: np.ndarray | None = None
    w_score_z: np.ndarray | None = None
    w_score: np.ndarray = np.empty(0, dtype=np.float64)
    rep_idx_arr: np.ndarray
    weights_arr: np.ndarray
    if n_pool <= k_req:
        rep_idx_arr, weights_arr = (
            np.arange(n_pool, dtype=np.intp),
            np.full(n_pool, 1.0 / float(n_pool), dtype=np.float64),
        )
    else:
        ref_cols: dict[str, Any] = {}
        for c in cov_list:
            if c in res_set:
                ref_cols[c] = resample_df[c].reset_index(drop=True)
            else:
                s_col = df[c]
                if pd.api.types.is_numeric_dtype(s_col) and not pd.api.types.is_bool_dtype(s_col):
                    fin_c = (arr_c := s_col.to_numpy(dtype=float))[np.isfinite(arr_c)]
                    ref_val: Any = float(np.median(fin_c)) if fin_c.size else 0.0
                    dt: Any = (
                        s_col.dtype
                        if isinstance(s_col.dtype, np.dtype)
                        and np.issubdtype(s_col.dtype, np.floating)
                        else np.float64
                    )
                    ref_cols[c] = np.full(n_pool, ref_val, dtype=dt)
                else:
                    mode_s = s_col.mode(dropna=True)
                    ref_val = mode_s.iloc[0] if not mode_s.empty else s_col.iloc[0]
                    ref_cols[c] = (
                        pd.Categorical(
                            [ref_val] * n_pool,
                            categories=s_col.cat.categories,
                            ordered=s_col.cat.ordered,
                        )
                        if isinstance(s_col.dtype, pd.CategoricalDtype)
                        else pd.Series([ref_val] * n_pool, dtype=s_col.dtype)
                    )
        w_score_z = np.asarray(
            predict_fn(model, pd.DataFrame(ref_cols), num_threads=n_cores_eff), dtype=np.float64
        )
        w_score = (
            _back_transform_values(w_score_z, smearing_factor=phi) if is_log_arith else w_score_z
        )
        order_pool = np.argsort(w_score, kind="mergesort")
        edges = _tail_refined_edges(k_req)
        idx_edges = np.round(edges * n_pool).astype(np.intp)
        idx_edges[0], idx_edges[-1] = 0, n_pool
        rep_rows = np.clip(
            np.round(0.5 * (edges[:-1] + edges[1:]) * n_pool).astype(np.intp), 0, n_pool - 1
        )
        rep_indices, weights, stratum_score_mean, stratum_z_mean = [], [], [], []
        for i in range(len(idx_edges) - 1):
            lo, hi = int(idx_edges[i]), int(idx_edges[i + 1])
            if hi <= lo:
                continue
            rep_indices.append(int(order_pool[max(lo, min(int(rep_rows[i]), hi - 1))]))
            weights.append((hi - lo) / float(n_pool))
            stratum_score_mean.append(float(np.mean(w_score[order_pool[lo:hi]])))
            stratum_z_mean.append(float(np.mean(w_score_z[order_pool[lo:hi]])))
        rep_idx_arr = np.asarray(rep_indices, dtype=np.intp)
        weights_arr = np.asarray(weights, dtype=np.float64)
        weights_arr /= float(weights_arr.sum())
        score_mean_arr = np.asarray(stratum_score_mean, dtype=np.float64)
        z_score_mean_arr = np.asarray(stratum_z_mean, dtype=np.float64)

    k_eff = len(rep_idx_arr)
    (log.info if _cfg.verbose else log.debug)(
        "Fast-track normalisation: %d weather strata from pool of %d rows (n_cores=%d).",
        k_eff,
        n_pool,
        n_cores_eff,
    )
    k_batch = max(
        1, min((256 * 1024**2) // max(int(df[cov_list].memory_usage(deep=True).sum()), 1), k_eff)
    )
    fixed_cols_data: dict[str, tuple[Any, ...]] = {}
    pool_rep_data: dict[str, tuple[Any, ...]] = {}
    for c in cov_list:
        s_src = resample_df[c].iloc[rep_idx_arr] if c in res_set else df[c]
        (pool_rep_data if c in res_set else fixed_cols_data)[c] = (
            ("cat", s_src.cat.codes.to_numpy(), s_src.dtype)
            if isinstance(s_src.dtype, pd.CategoricalDtype)
            else ("arr", s_src.to_numpy())
        )

    norm_raw_mean, const_value, const_ok = np.zeros(n_rows, dtype=np.float64), None, True
    n_anchors_used = 0
    sketch = (
        _anchor_projection(weights_arr) if (n_pool > k_req and int(_cfg.n_anchors) > 0) else None
    )
    row_sketch = np.zeros((n_rows, sketch.shape[1])) if sketch is not None else None
    z_buf = np.empty((k_eff, n_rows), dtype=np.float64) if _cfg.return_quantiles else None
    band_requested = bool(_cfg.return_discretisation_band)
    se_w = (
        np.empty((k_eff, n_rows), dtype=np.float64) if (band_requested and n_pool > k_req) else None
    )

    n_batches = (k_eff + k_batch - 1) // k_batch
    for b_idx, start in enumerate(range(0, k_eff, k_batch)):
        progress.report(b_idx, n_batches)
        stop = min(start + k_batch, k_eff)
        b_k = stop - start
        batch_dict: dict[str, Any] = {}
        for c in cov_list:
            kind = pool_rep_data[c] if c in res_set else fixed_cols_data[c]
            vals: Any = (
                np.repeat(kind[1][start:stop], n_rows) if c in res_set else np.tile(kind[1], b_k)
            )
            batch_dict[c] = (
                pd.Categorical.from_codes(vals, dtype=kind[2]) if kind[0] == "cat" else vals
            )
        batch_z = np.asarray(
            predict_fn(model, pd.DataFrame(batch_dict), num_threads=n_cores_eff), dtype=np.float64
        ).reshape(b_k, n_rows)
        if z_buf is not None:
            if z_score_mean_arr is not None and w_score_z is not None:
                z_buf[start:stop] = (
                    batch_z
                    + (z_score_mean_arr[start:stop] - w_score_z[rep_idx_arr[start:stop]])[:, None]
                )
            else:
                z_buf[start:stop] = batch_z
        batch_y = _back_transform_values(batch_z, smearing_factor=phi) if is_log_arith else batch_z
        if score_mean_arr is not None:
            batch_y = (
                batch_y + (score_mean_arr[start:stop] - w_score[rep_idx_arr[start:stop]])[:, None]
            )
        norm_raw_mean += weights_arr[start:stop] @ batch_y
        if row_sketch is not None and sketch is not None:
            row_sketch += batch_y.T @ sketch[start:stop]
        if const_ok:
            if not bool((batch_y == batch_y.flat[0]).all()):
                const_ok = False
            elif const_value is None:
                const_value = float(batch_y.flat[0])
            elif float(batch_y.flat[0]) != const_value:
                const_ok = False
        if se_w is not None:
            se_w[start:stop] = weights_arr[start:stop, None] * batch_y
        del batch_dict, batch_z, batch_y
        if n_batches > 1:
            gc.collect()
    progress.report(n_batches, n_batches)
    if const_ok and const_value is not None:
        if n_pool > k_req and res_set != set(cov_list):
            return full_pool()
        norm_raw_mean = np.full(n_rows, const_value, dtype=np.float64)
    elif row_sketch is not None:
        unanchored_mean = norm_raw_mean.copy()
        norm_raw_mean, se_w, n_anchors_used = _anchor_fast_track(
            norm_raw_mean,
            se_w,
            row_sketch,
            df,
            resample_df,
            model,
            cov_list,
            res_set,
            n_anchors=int(_cfg.n_anchors),
            k_eff=k_eff,
            phi=phi,
            is_log_arith=is_log_arith,
            n_cores_eff=n_cores_eff,
            verbose=bool(_cfg.verbose),
            predict_fn=predict_fn,
        )
        if z_buf is not None and n_anchors_used > 0:
            if is_log_arith:
                anchor_shift_z = np.log1p(np.maximum(norm_raw_mean, 0.0)) - np.log1p(
                    np.maximum(unanchored_mean, 0.0)
                )
            else:
                anchor_shift_z = norm_raw_mean - unanchored_mean
            anchor_shift_z = np.where(np.isfinite(anchor_shift_z), anchor_shift_z, 0.0)
            z_buf = z_buf + anchor_shift_z[None, :]

    obs_raw, dates_arr = df["value"].to_numpy(dtype=float), df["date"].to_numpy()
    df_out, dates_unique, order, mean_z = _reduce_date_means(
        obs_raw,
        norm_raw_mean,
        dates_arr,
        log_transform=bool(_cfg.log_transform),
        is_log_geom=is_log_geom,
    )
    if dates_unique:
        assert order is not None
        if z_buf is not None:
            q_arr = sorted({float(q) for q in (_cfg.return_quantiles or ())})
            q_mat = _weighted_quantiles_interp(z_buf[:, order], weights_arr, q_arr)
            if _cfg.log_transform:
                q_mat = _geom_back(q_mat)
            for qi, q_col in enumerate(_quantile_column_names(q_arr)):
                df_out[q_col] = q_mat[qi]
        if band_requested:
            band = (
                _leave_one_stratum_out_se(se_w[:, order], weights_arr)
                if se_w is not None
                else np.zeros(len(df_out), dtype=np.float64)
            )
            df_out["discretisation_band"] = (
                _geom_derivative(mean_z) * band if mean_z is not None else band
            )
    else:
        date_groups = (
            list(pd.Series(np.arange(n_rows, dtype=np.intp)).groupby(dates_arr, sort=True))
            if (z_buf is not None or (band_requested and se_w is not None))
            else []
        )
        if z_buf is not None:
            q_arr = sorted({float(q) for q in (_cfg.return_quantiles or ())})
            q_out: np.ndarray = np.empty((len(q_arr), len(df_out)), dtype=np.float64)
            for di, (_dt, pos_s) in enumerate(date_groups):
                pos = pos_s.to_numpy()
                q_out[:, di] = _weighted_quantiles_interp(
                    z_buf[:, pos].reshape(-1, 1),
                    np.repeat(weights_arr / float(len(pos)), len(pos)),
                    q_arr,
                )[:, 0]
            if _cfg.log_transform:
                q_out = _geom_back(q_out)
            for qi, q_col in enumerate(_quantile_column_names(q_arr)):
                df_out[q_col] = q_out[qi]
        if band_requested:
            band = np.zeros(len(df_out), dtype=np.float64)
            if se_w is not None:
                for di, (_dt, pos_s) in enumerate(date_groups):
                    band[di] = _leave_one_stratum_out_se(
                        se_w[:, pos_s.to_numpy()], weights_arr
                    ).mean()
            df_out["discretisation_band"] = (
                _geom_derivative(mean_z) * band if mean_z is not None else band
            )

    df_out = _attach_paired_columns(
        df_out,
        df,
        model,
        _cfg,
        phi=phi,
        paired_mode=paired_mode,
        is_log_arith=is_log_arith,
        is_log_geom=is_log_geom,
        n_cores_eff=n_cores_eff,
        predict_fn=predict_fn,
    )
    (log.info if _cfg.verbose else log.debug)("Finished fast-track normalisation.")
    if n_pool <= k_req:
        return _tag_integration(df_out, "exact")
    if band_requested:
        df_out.attrs["discretisation_band_kind"] = "local_difference_heuristic"
    return _tag_integration(df_out, "quadrature", n_strata=k_eff, n_anchors=n_anchors_used)
