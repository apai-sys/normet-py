# src/normet/causal/_common.py
"""Shared panel reshaping, simplex-weight solving, and dispatch helpers for SCM."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..core.hac import (
    _andrews_bartlett_lags as _andrews_bartlett_lags,
)
from ..core.hac import (
    _default_hac_lags as _default_hac_lags,
)
from ..core.hac import (
    newey_west_se_mean,
    newey_west_se_slope,
)
from ..utils._config import dispatch_batch_size, resolve_workers


def _att_noise_variance(post: np.ndarray, pre: np.ndarray) -> tuple[float, float, float, int, int]:
    """Noise variance of a post-period mean effect whose level is set on the pre period.

    Returns ``(v_post, v_pre, lrv_pre, nu_post, nu_pre)``. ``v_post`` is the
    equal-weighted cosine long-run variance of the post-period path over its
    length, and ``v_pre`` the same for the pre period: the level calibration
    error carried into every post-period effect. Either variance is NaN where
    its stretch is too short. A too-short post period borrows the pre-period
    long-run variance, which describes the same error process under the null.
    """
    from ..core.hac import ewc_lrv

    post = np.asarray(post, dtype=float)
    post = post[np.isfinite(post)]
    pre = np.asarray(pre, dtype=float)
    pre = pre[np.isfinite(pre)]
    lrv1, nu1 = ewc_lrv(post)
    lrv0, nu0 = ewc_lrv(pre)
    if not np.isfinite(lrv1) and np.isfinite(lrv0):
        lrv1, nu1 = lrv0, nu0
    v1 = lrv1 / post.size if post.size and np.isfinite(lrv1) else float("nan")
    v0 = lrv0 / pre.size if pre.size and np.isfinite(lrv0) else float("nan")
    return float(v1), float(v0), float(lrv0), int(nu1), int(nu0)


def _welch_dof(parts: Sequence[tuple[float, float]]) -> float:
    """Welch-Satterthwaite degrees of freedom of a sum of variances ``(v, dof)``."""
    parts = [(v, d) for v, d in parts if np.isfinite(v) and v > 0.0 and d > 0]
    if not parts:
        return float("inf")
    total = sum(v for v, _ in parts)
    return float(total * total / sum(v * v / d for v, d in parts))


def _holdout_blocks(rows: np.ndarray, block_len: int) -> list[np.ndarray]:
    """Split pre-period ``rows`` into contiguous held-out blocks about ``block_len`` long.

    The count is ``rows.size / block_len`` rounded, at least two, so no block is a
    short tail that costs a refit for a few rows; the blocks are near-equal.
    """
    rows = np.asarray(rows)
    if rows.size < 2:
        return [rows] if rows.size else []
    n_blocks = max(2, int(round(rows.size / max(int(block_len), 1))))
    return [b for b in np.array_split(rows, min(n_blocks, rows.size)) if b.size]


__all__ = [
    "_att_noise_variance",
    "_holdout_blocks",
    "_welch_dof",
    "newey_west_se_mean",
    "newey_west_se_slope",
    "pivot_panel",
    "project_simplex",
    "solve_simplex_weights",
    "solve_simplex_weights_fast",
]


def _pivot_mean_fast(
    df: pd.DataFrame, date_col: str, unit_col: str, outcome_col: str
) -> pd.DataFrame | None:
    """``pivot_table(index=date, columns=unit, values=outcome, aggfunc="mean").sort_index()``.

    Same frame, bit for bit, without the groupby/unstack round trip, when every
    (date, unit) cell holds at most one non-NaN value. Keys come from
    ``pd.factorize(sort=True)``, the factorisation groupby itself uses; NaN
    values and NaN keys drop out, so all-NaN dates and units vanish as with
    ``dropna=True``; ``+ 0.0`` maps ``-0.0`` to ``0.0`` as the group mean's
    zero-initialised sum does. Returns ``None`` (use ``pivot_table``) for
    repeated cells, whose mean pandas sums with Kahan compensation, and for
    categorical keys or non-numpy numeric values.
    """
    dates, units, vals = df[date_col], df[unit_col], df[outcome_col]
    if isinstance(dates.dtype, pd.CategoricalDtype) or isinstance(units.dtype, pd.CategoricalDtype):
        return None
    if not isinstance(vals.dtype, np.dtype) or vals.dtype.kind not in "fiu":
        return None
    v = vals.to_numpy(dtype=float)
    # Factorise whole columns (NaN keys -> -1) rather than masked copies: object
    # string keys (pandas 2) cost one hashing pass instead of isna + copy + hash.
    d_all, d_uniq_all = pd.factorize(dates, sort=True)
    u_all, u_uniq_all = pd.factorize(units, sort=True)
    keep = ~np.isnan(v) & (d_all >= 0) & (u_all >= 0)
    if not keep.any():
        return None
    # Keep only keys with a non-NaN value; sorted order survives the subset.
    used_d = np.zeros(len(d_uniq_all), dtype=bool)
    used_d[d_all[keep]] = True
    used_u = np.zeros(len(u_uniq_all), dtype=bool)
    used_u[u_all[keep]] = True
    d_codes = (np.cumsum(used_d) - 1)[d_all[keep]]
    u_codes = (np.cumsum(used_u) - 1)[u_all[keep]]
    d_uniq, u_uniq = d_uniq_all[used_d], u_uniq_all[used_u]
    n_d, n_u = len(d_uniq), len(u_uniq)
    flat = d_codes.astype(np.int64) * n_u + u_codes
    if np.any(np.bincount(flat, minlength=n_d * n_u) > 1):
        return None
    grid = np.full(n_d * n_u, np.nan)
    grid[flat] = v[keep] + 0.0

    def _level(uniq: pd.Index, name: str) -> pd.Index:
        # pivot_table's unstacked levels infer object keys (ints -> int64, ...).
        idx = pd.Index(uniq, name=name)
        return idx.infer_objects() if idx.dtype == object else idx

    return pd.DataFrame(
        grid.reshape(n_d, n_u),
        index=_level(d_uniq, date_col),
        columns=_level(u_uniq, unit_col),
    )


def pivot_panel(
    df: pd.DataFrame,
    *,
    date_col: str,
    unit_col: str,
    outcome_col: str,
    treated_unit: str,
    donors: list[str] | None = None,
    parse_dates: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Reshape a long panel to wide (rows=date, cols=unit) and resolve valid donors."""
    if parse_dates:
        if date_col not in df.columns:
            raise ValueError(f"`date_col` '{date_col}' not found in df.")
        df = df.copy()
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        if df[date_col].isna().any():
            raise ValueError(
                f"{int(df[date_col].isna().sum())} rows have invalid {date_col} values."
            )

    panel = _pivot_mean_fast(df, date_col, unit_col, outcome_col)
    if panel is None:
        panel = df.pivot_table(
            index=date_col, columns=unit_col, values=outcome_col, aggfunc="mean"
        ).sort_index()
    if treated_unit not in panel.columns:
        raise ValueError(f"Treated unit '{treated_unit}' not in panel.")
    if donors is None:
        donors = [u for u in panel.columns if u != treated_unit]
    else:
        donors = [u for u in donors if u in panel.columns and u != treated_unit]
    if not donors:
        raise ValueError("No valid donors after filtering.")
    return panel, donors


def _parse_and_pivot(
    df: pd.DataFrame,
    date_col: str,
    unit_col: str,
    outcome_col: str,
    treated_unit: str | None,
    cutoff_date: str | None,
    donors: list[str] | None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], pd.Timestamp]:
    """Validate ``treated_unit``/``cutoff_date``, parse ``date_col``, and pivot wide."""
    if treated_unit is None or cutoff_date is None:
        raise ValueError("Both `treated_unit` and `cutoff_date` must be provided.")
    d = df.copy()
    if date_col not in d.columns:
        raise ValueError(f"`date_col` '{date_col}' not found in df.")
    if not pd.api.types.is_datetime64_any_dtype(d[date_col]):
        d[date_col] = pd.to_datetime(d[date_col], errors="coerce")
    if d[date_col].isna().any():
        raise ValueError(f"{int(d[date_col].isna().sum())} rows have invalid {date_col} values.")
    panel, resolved = pivot_panel(
        d,
        date_col=date_col,
        unit_col=unit_col,
        outcome_col=outcome_col,
        treated_unit=treated_unit,
        donors=donors,
        parse_dates=False,
    )
    return d, panel, resolved, pd.to_datetime(cutoff_date)


def _filter_pre_covariates(
    d: pd.DataFrame,
    panel: pd.DataFrame,
    dates_pre: pd.Index,
    *,
    date_col: str,
    unit_col: str,
    treated_unit: str,
    donors: list[str],
    cutoff_ts: pd.Timestamp,
    pre_covariates: Sequence[str],
    min_rows: int = 3,
    log: Any = None,
) -> tuple[pd.DataFrame, list[str], pd.DataFrame]:
    """Compute pre-period covariate means per unit, dropping units with NaN means."""
    cov_cols = list(pre_covariates)
    cov_df = (
        d.loc[d[date_col] < cutoff_ts, [unit_col, *cov_cols]]
        .groupby(unit_col, dropna=False)[cov_cols]
        .mean()
        .reindex(donors + [treated_unit])
    )
    if cov_df.isna().any().any():
        if log is not None:
            log.warning("Missing covariate means for some units; rows with NaN will be dropped.")
        cov_df = cov_df.dropna(how="any")
        valid_units = cov_df.index.tolist()
        donors = [u for u in donors if u in valid_units]
        if treated_unit not in valid_units or not donors:
            raise ValueError("Covariates removal left no valid donor/treated units.")
    Y_pre = panel.loc[dates_pre, donors + [treated_unit]].dropna(how="any")
    if Y_pre.shape[0] < min_rows:
        raise ValueError("Not enough complete pre-treatment rows after covariate filtering.")
    return Y_pre, donors, cov_df


def _build_synthetic_df(index: pd.Index, observed: Any, synthetic: Any) -> pd.DataFrame:
    """Build standard ``[observed, synthetic, effect]`` SCM output DataFrame."""
    out = pd.DataFrame({"observed": observed, "synthetic": synthetic}, index=index)
    out["effect"] = out["observed"] - out["synthetic"]
    return out


def _extract_synthetic_df(
    scm_result: Any, *, require_cols: Sequence[str] = ("effect",)
) -> tuple[pd.DataFrame, pd.Series | None]:
    """Extract ``(synthetic_df, weights)`` from a DataFrame or SCM result mapping."""
    if isinstance(scm_result, pd.DataFrame):
        synth: Any = scm_result
        weights = None
    elif isinstance(scm_result, Mapping) and "synthetic" in scm_result:
        synth = scm_result["synthetic"]
        weights = scm_result.get("weights")
    else:
        raise ValueError("Expected a DataFrame or dict with a 'synthetic' key.")
    if not isinstance(synth, pd.DataFrame):
        raise ValueError("The 'synthetic' entry must be a DataFrame.")
    for col in require_cols:
        if col not in synth.columns:
            raise ValueError(f"Column '{col}' missing from the synthetic-control result.")
    return synth, weights


def _resolve_std_backend(name: str) -> Callable[..., dict[str, Any]] | None:
    """Lazy-resolve standard dict-returning SCM backends by lowercase name."""
    if name == "scm":
        from .scm import scm

        return scm
    if name == "ascm":
        from .ascm import scm_ascm

        return scm_ascm
    if name == "sdid":
        from .sdid import sdid

        return sdid
    if name in {"abadie", "did", "mcnnm", "robust"}:
        from .variants import did_baseline, scm_abadie, scm_mcnnm, scm_robust

        return {
            "abadie": scm_abadie,
            "did": did_baseline,
            "mcnnm": scm_mcnnm,
            "robust": scm_robust,
        }[name]
    return None


def _parallel_map(
    fn: Callable[..., Any], items: Sequence[Any], n_cores: int | None, *, serial: bool = False
) -> list[Any]:
    """Run ``fn`` over ``items`` serially or via lazy-imported joblib ``Parallel``."""
    if serial:
        return [fn(x) for x in items]
    from joblib import Parallel, delayed

    n_jobs = resolve_workers(n_cores)
    return list(
        Parallel(n_jobs=n_jobs, batch_size=dispatch_batch_size(len(items), n_jobs))(
            delayed(fn)(x) for x in items
        )
    )


def _permutation_pvalue(obs_stat: float, ref_stats: Sequence[float] | np.ndarray) -> float:
    """Two-sided finite-sample permutation p-value ``(#{|ref| >= |obs|} + 1) / (n + 1)``."""
    arr = np.asarray(ref_stats, dtype=float)
    fin = arr[np.isfinite(arr)]
    if not np.isfinite(obs_stat) or fin.size == 0:
        return float("nan")
    return float((np.sum(np.abs(fin) >= abs(obs_stat)) + 1) / (fin.size + 1))


def _coerce_post_agg(post_agg: str | None, log: Any = None) -> str:
    """Normalise ``post_agg`` to ``'mean'`` or ``'sum'``."""
    agg = (post_agg or "mean").lower()
    if agg not in {"mean", "sum"}:
        if log is not None:
            log.warning("Invalid post_agg=%s; falling back to 'mean'.", agg)
        return "mean"
    return agg


def _format_cutoff_timestamp(cutoff_ts: pd.Timestamp) -> str:
    """Serialize ``cutoff_ts`` keeping intraday precision when non-midnight."""
    ts = pd.Timestamp(cutoff_ts)
    return ts.strftime("%Y-%m-%d") if ts == ts.normalize() else ts.isoformat()


def project_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection onto the probability simplex ``{w >= 0, sum(w) == 1}`` (Duchi et al. 2008)."""
    arr = np.asarray(v, dtype=float).ravel()
    n = arr.size
    if n == 0:
        raise ValueError("Cannot project an empty vector onto the simplex.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Input vector contains non-finite values.")
    if n == 1:
        return np.array([1.0], dtype=float)
    u = np.sort(arr)[::-1]
    cssv = np.cumsum(u) - 1.0
    nz = np.nonzero((u - cssv / np.arange(1, n + 1, dtype=float)) > 0.0)[0]
    rho = int(nz[-1]) if nz.size else 0
    w = np.maximum(arr - cssv[rho] / float(rho + 1), 0.0)
    s = float(w.sum())
    return w / s if s > 0.0 else np.full(n, 1.0 / n, dtype=float)


def solve_simplex_weights_fast(
    X: np.ndarray,
    y: np.ndarray,
    *,
    l2_penalty: float = 0.0,
    max_iter: int = 2000,
    tol: float = 1e-9,
) -> np.ndarray:
    """Fast FISTA solver with adaptive restart minimising ``||y - X w||² + l2_penalty ||w||²`` on the simplex."""
    lam2 = float(l2_penalty)
    if lam2 < 0.0:
        raise ValueError(f"l2_penalty must be non-negative, got {l2_penalty}")
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float).ravel()
    if X_arr.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {X_arr.shape}.")
    n, J = X_arr.shape
    if J == 0:
        raise ValueError("Design matrix X has zero columns.")
    if J == 1:
        return np.array([1.0], dtype=float)

    from ..core.rust_accel import rust_simplex_weights

    if (fast := rust_simplex_weights(X_arr, y_arr, lam2, max_iter, tol)) is not None:
        return fast

    # Row-mean tangent-space projection: on the simplex (sum_j w_j = 1),
    # X w - y == (X - xbar 1^T) w - (y - xbar), eliminating common-mode Lipschitz inflation.
    x_row_mean = X_arr.mean(axis=1, keepdims=True)
    X_c = X_arr - x_row_mean
    y_c = y_arr - x_row_mean.ravel()

    s_vals = np.linalg.svd(X_c, compute_uv=False)
    lip = 2.0 * ((float(s_vals[0] ** 2) if s_vals.size else 0.0) + lam2)
    if lip <= 1e-12:
        return np.full(J, 1.0 / J, dtype=float)

    step, use_gram = 1.0 / lip, n >= J
    if use_gram:
        gram, xty, yty = X_c.T @ X_c, X_c.T @ y_c, float(np.dot(y_c, y_c))

    w = np.full(J, 1.0 / J, dtype=float)
    z, t, f_prev = w.copy(), 1.0, float("inf")
    pg_tol = min(float(np.sqrt(max(tol, 0.0))), 1e-7)
    for it in range(int(max_iter)):
        grad_z = 2.0 * ((gram @ z - xty if use_gram else X_c.T @ (X_c @ z - y_c)) + lam2 * z)
        w_next = project_simplex(z - step * grad_z)
        diff = float(np.linalg.norm(w_next - w, ord=np.inf))
        pg_diff = float(np.linalg.norm(w_next - z, ord=np.inf))
        if diff <= tol * 0.1 or (diff <= tol and it % 5 == 0):
            if use_gram:
                f_cur = float(
                    yty
                    - 2.0 * np.dot(w_next, xty)
                    + np.dot(w_next, gram @ w_next)
                    + lam2 * np.dot(w_next, w_next)
                )
            else:
                r_next = X_c @ w_next - y_c
                f_cur = float(np.dot(r_next, r_next) + lam2 * np.dot(w_next, w_next))
            if (
                abs(f_prev - f_cur) <= tol * max(1.0, abs(f_cur))
                and diff <= 1e-7
                and pg_diff <= pg_tol
            ):
                w = w_next
                break
            f_prev = f_cur
        if float(np.dot(z - w_next, w_next - w)) > 0.0:
            z, t = w_next.copy(), 1.0
        else:
            t_next = 0.5 * (1.0 + float(np.sqrt(1.0 + 4.0 * t * t)))
            z, t = w_next + ((t - 1.0) / t_next) * (w_next - w), t_next
        w = w_next

    w = np.maximum(w, 0.0)
    s = float(w.sum())
    return w / s if s > 0.0 else np.full(J, 1.0 / J, dtype=float)


def solve_simplex_weights(
    X: np.ndarray,
    y: np.ndarray,
    *,
    allow_negative: bool = False,
    l2_penalty: float = 0.0,
    l1_penalty: float = 0.0,
    sum_to_one: bool = True,
) -> np.ndarray:
    """Solve regularised least squares with optional simplex / sum-to-one constraints."""
    import warnings

    lam2, lam1 = float(l2_penalty), float(l1_penalty)
    if lam2 < 0.0 or lam1 < 0.0:
        raise ValueError("l2_penalty and l1_penalty must be non-negative.")

    X_arr, y_arr = np.asarray(X, dtype=float), np.asarray(y, dtype=float).ravel()
    J = X_arr.shape[1]
    if J == 0:
        raise ValueError("Design matrix X has zero columns.")
    if J == 1 and sum_to_one:
        return np.array([1.0], dtype=float)

    # Standard simplex case: route directly to tangent-centered adaptive-restart FISTA.
    if not allow_negative and sum_to_one and lam1 == 0.0:
        return solve_simplex_weights_fast(X_arr, y_arr, l2_penalty=lam2)

    if allow_negative and not sum_to_one and lam1 == 0.0:
        if lam2 > 0.0:
            gram, rhs = X_arr.T @ X_arr + lam2 * np.eye(J, dtype=float), X_arr.T @ y_arr
            try:
                return np.linalg.solve(gram, rhs).astype(float)
            except np.linalg.LinAlgError:
                return np.linalg.lstsq(gram, rhs, rcond=None)[0].astype(float)
        return np.linalg.lstsq(X_arr, y_arr, rcond=None)[0].astype(float)

    w0 = np.full(J, 1.0 / J, dtype=float)

    # Exact closed-form affine hyperplane {1^T w = 1} least squares / ridge (lam1 == 0).
    # Parameterising w = w0 + d with 1^T d = 0 and X_c = X - xbar 1^T gives X_c 1 = 0,
    # so every active right singular vector v_k of X_c automatically satisfies 1^T v_k = 0
    # and ||w0 + d||^2 = 1/J + ||d||^2.
    if allow_negative and sum_to_one and lam1 == 0.0:
        x_row_mean = X_arr.mean(axis=1, keepdims=True)
        X_c = X_arr - x_row_mean
        y_c = y_arr - x_row_mean.ravel()
        U, s_vals, Vt = np.linalg.svd(X_c, full_matrices=False)
        if s_vals.size == 0 or float(s_vals[0]) == 0.0:
            return w0
        tol_s = max(X_c.shape) * np.finfo(float).eps * float(s_vals[0])
        if lam2 > 0.0:
            filt = s_vals / (s_vals**2 + lam2)
        else:
            filt = np.where(s_vals > tol_s, 1.0 / np.maximum(s_vals, tol_s), 0.0)
        d = Vt.T @ (filt * (U.T @ y_c))
        w_aff = w0 + d
        return (w_aff - (float(w_aff.sum()) - 1.0) / float(J)).astype(float)

    from scipy.optimize import Bounds, LinearConstraint, minimize

    if allow_negative and lam1 > 0.0:
        init_w = (
            w0
            if sum_to_one
            else solve_simplex_weights(
                X_arr, y_arr, allow_negative=True, l2_penalty=lam2, l1_penalty=0.0, sum_to_one=False
            )
        )
        u0 = np.r_[np.maximum(init_w, 0.0), np.maximum(-init_w, 0.0)]

        def obj_en(u: np.ndarray) -> float:
            w = u[:J] - u[J:]
            r = y_arr - X_arr @ w
            return float(np.dot(r, r) + lam2 * np.dot(w, w) + lam1 * np.sum(u))

        def grad_en(u: np.ndarray) -> np.ndarray:
            w = u[:J] - u[J:]
            gw = 2.0 * (X_arr.T @ (X_arr @ w - y_arr) + lam2 * w)
            return np.r_[gw + lam1, -gw + lam1].astype(float)

        aeq = np.r_[np.ones(J, dtype=float), -np.ones(J, dtype=float)]
        kw_en: dict[str, Any] = {
            "jac": grad_en,
            "bounds": [(0.0, None)] * (2 * J),
            "options": {"ftol": 1e-10, "maxiter": 1000},
            "method": "SLSQP" if sum_to_one else "L-BFGS-B",
        }
        if sum_to_one:
            kw_en["constraints"] = [
                {
                    "type": "eq",
                    "fun": lambda u: float(np.sum(u[:J] - u[J:]) - 1.0),
                    "jac": lambda _u: aeq,
                }
            ]
        res = minimize(obj_en, u0, **kw_en)
        w_cand = (res.x[:J] - res.x[J:]).astype(float)
        if sum_to_one and np.all(np.isfinite(w_cand)):
            w_cand = w_cand - (float(w_cand.sum()) - 1.0) / float(J)
        u_cand = np.r_[np.maximum(w_cand, 0.0), np.maximum(-w_cand, 0.0)]
        if np.all(np.isfinite(w_cand)) and obj_en(u_cand) <= obj_en(u0):
            if not res.success:
                warnings.warn(
                    f"solve_simplex_weights ({kw_en['method']}) did not report full convergence "
                    f"({res.message}); retaining improved feasible iterate.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            return w_cand
        if not res.success:
            warnings.warn(
                f"solve_simplex_weights ({kw_en['method']}) failed to improve initial weights "
                f"({res.message}); returning initial feasible weights.",
                RuntimeWarning,
                stacklevel=2,
            )
        return init_w.astype(float)

    add_l1 = lam1 > 0.0 and not allow_negative and not sum_to_one

    def obj(w: np.ndarray) -> float:
        r = y_arr - X_arr @ w
        val = float(np.dot(r, r)) + (lam2 * float(np.dot(w, w)) if lam2 > 0.0 else 0.0)
        return val + (lam1 * float(np.sum(w)) if add_l1 else 0.0)

    def grad(w: np.ndarray) -> np.ndarray:
        g = 2.0 * X_arr.T @ (X_arr @ w - y_arr) + (2.0 * lam2 * w if lam2 > 0.0 else 0.0)
        return (g + lam1 if add_l1 else g).astype(float)

    if sum_to_one:
        lo = [-np.inf] * J if allow_negative else [0.0] * J
        hi = [np.inf] * J if allow_negative else [1.0] * J
        cons: list[Any] = [
            LinearConstraint(np.ones((1, J), dtype=float), np.array([1.0]), np.array([1.0]))
        ]
        res = minimize(
            obj, w0, jac=grad, method="trust-constr", bounds=Bounds(lo, hi), constraints=cons
        )
    else:
        res = minimize(
            obj,
            w0,
            jac=grad,
            method="L-BFGS-B",
            bounds=[(0.0, None)] * J,
            options={"ftol": 1e-12, "maxiter": 1000},
        )

    def _project_feasible(v: np.ndarray) -> np.ndarray:
        out = np.asarray(v, dtype=float).copy()
        if not allow_negative:
            out = np.maximum(out, 0.0)
            if sum_to_one:
                s = float(out.sum())
                out = out / s if s > 0.0 else w0
        elif sum_to_one and abs(float(out.sum()) - 1.0) > 1e-6:
            out = out - (float(out.sum()) - 1.0) / float(J)
        return out

    w_cand = _project_feasible(res.x) if np.all(np.isfinite(res.x)) else w0
    if np.all(np.isfinite(w_cand)) and obj(w_cand) <= obj(w0):
        if not res.success:
            warnings.warn(
                f"solve_simplex_weights ({'trust-constr' if sum_to_one else 'L-BFGS-B'}) did not "
                f"report full convergence ({res.message}); retaining improved feasible iterate.",
                RuntimeWarning,
                stacklevel=2,
            )
        return w_cand.astype(float)
    return w0.astype(float)
