# src/normet/causal/variants.py
"""Alternative synthetic-control estimators: Abadie SCM, DiD, MC-NNM, and Robust SCM."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..utils._config import DEFAULT_SEED
from ..utils.logging import get_logger
from ._common import (
    _build_synthetic_df,
    _holdout_blocks,
    _parse_and_pivot,
    pivot_panel,
    solve_simplex_weights,
)

log = get_logger(__name__)

__all__ = ["scm_abadie", "did_baseline", "scm_mcnnm", "scm_robust"]


def _pivot_panel(
    df: pd.DataFrame,
    date_col: str,
    unit_col: str,
    outcome_col: str,
    treated_unit: str,
    donors: list[str] | None,
) -> tuple[pd.DataFrame, list[str]]:
    """Thin positional adapter over :func:`._common.pivot_panel`."""
    return pivot_panel(
        df,
        date_col=date_col,
        unit_col=unit_col,
        outcome_col=outcome_col,
        treated_unit=treated_unit,
        donors=donors,
    )


def scm_abadie(
    df: pd.DataFrame,
    date_col: str = "date",
    unit_col: str = "code",
    outcome_col: str = "poll",
    treated_unit: str | None = None,
    cutoff_date: str | None = None,
    donors: list[str] | None = None,
    allow_negative_weights: bool = False,
    *,
    demean: bool = False,
    l2_penalty: float = 0.0,
    l1_penalty: float = 0.0,
    sum_to_one: bool = True,
) -> dict[str, Any]:
    """Classic / Demeaned / Elastic-Net Abadie SCM returning ``synthetic``, ``weights``, and ``intercept``.

    .. deprecated:: 0.4
        Classical simplex SCM is the ``ridge_lambda=np.inf, demean=False`` boundary case
        of :func:`normet.causal.scm_ascm` (``scm_backend="ascm"``).
    """
    warnings.warn(
        "scm_abadie() (scm_backend='abadie') is deprecated and will be removed in 1.0.0; "
        "classical simplex SCM is the "
        "exact ridge_lambda=np.inf, demean=False limit of scm_ascm() (scm_backend='ascm').",
        DeprecationWarning,
        stacklevel=2,
    )
    _, panel, donors, cutoff_ts = _parse_and_pivot(
        df, date_col, unit_col, outcome_col, treated_unit, cutoff_date, donors
    )
    assert treated_unit is not None

    pre = panel[panel.index < cutoff_ts][donors + [treated_unit]].dropna(how="any")
    if pre.shape[0] < 2:
        raise ValueError("Not enough complete pre-treatment rows.")

    X_pre, y_pre = pre[donors].to_numpy(dtype=float), pre[treated_unit].to_numpy(dtype=float)
    if demean:
        y_mu, X_mu = float(np.mean(y_pre)), np.mean(X_pre, axis=0)
        X_fit, y_fit = X_pre - X_mu[None, :], y_pre - y_mu
    else:
        y_mu, X_mu, X_fit, y_fit = 0.0, np.zeros(len(donors), dtype=float), X_pre, y_pre

    w = solve_simplex_weights(
        X_fit,
        y_fit,
        allow_negative=allow_negative_weights,
        l2_penalty=l2_penalty,
        l1_penalty=l1_penalty,
        sum_to_one=sum_to_one,
    )
    intercept = float(y_mu - np.dot(X_mu, w)) if demean else 0.0
    out = _build_synthetic_df(
        panel.index,
        panel[treated_unit].to_numpy(dtype=float),
        intercept + panel[donors].to_numpy(dtype=float) @ w,
    )
    return {
        "synthetic": out,
        "weights": pd.Series(w, index=donors, name="weight"),
        "intercept": intercept,
    }


def did_baseline(
    df: pd.DataFrame,
    date_col: str = "date",
    unit_col: str = "code",
    outcome_col: str = "poll",
    treated_unit: str | None = None,
    cutoff_date: str | None = None,
    donors: list[str] | None = None,
) -> dict[str, Any]:
    """Parallel-trends Difference-in-Differences baseline with uniform donor weights.

    The donors' common path is their time effect net of each donor's own level, so a donor
    missing on some days does not move it by the difference between site levels. With every
    donor observed it is their mean, and the estimate is the usual one.
    """
    _, panel, donors, cutoff_ts = _parse_and_pivot(
        df, date_col, unit_col, outcome_col, treated_unit, cutoff_date, donors
    )
    assert treated_unit is not None
    D = panel[donors].to_numpy(dtype=float)
    M = np.isfinite(D)
    _, common, _ = _solve_masked_2fe(D, M, with_unit_fe=True, with_time_fe=True, max_sweeps=1000)
    common = np.where(M.any(axis=1), common, np.nan)
    y = panel[treated_unit].to_numpy(dtype=float)
    pre_mask = np.asarray(panel.index < cutoff_ts)
    syn = common + float(np.nanmean((y - common)[pre_mask]))
    return {
        "synthetic": _build_synthetic_df(panel.index, panel[treated_unit], syn),
        "weights": pd.Series(1.0 / len(donors), index=donors, name="weight"),
    }


def _gavish_donoho_rank(s: np.ndarray, shape: tuple[int, int]) -> int:
    """Rank kept by the optimal hard threshold for unknown noise (Gavish & Donoho 2014)."""
    if s.size == 0:
        return 0
    beta = min(shape) / max(shape)
    omega = 0.56 * beta**3 - 0.95 * beta**2 + 1.82 * beta + 1.43
    return int(np.sum(s > omega * float(np.median(s))))


def _lowrank_fe_fit(
    Y: np.ndarray,
    M_obs: np.ndarray,
    *,
    rank: int | None = None,
    max_iter: int = 200,
    tol: float = 1e-7,
) -> tuple[np.ndarray, int]:
    """Two-way fixed effects plus an unshrunk rank-``rank`` term, fitted to the observed cells.

    This is MC-NNM's model of the panel estimated without the nuclear-norm shrinkage.
    With every cell observed it is one pass: the best rank-``rank`` approximation of
    the doubly centred panel, which is the least-squares fit of the model. Missing
    cells are filled from the current fit and the fit repeated (hard impute at a fixed
    rank). ``rank=None`` chooses the rank at the noise floor of the singular values
    (:func:`_gavish_donoho_rank`): on the panel itself when every cell is observed,
    else on the panel the first fill converges to, since a fill by column means adds
    structure of its own. Returns ``(fitted, rank)``.
    """
    Y = np.asarray(Y, dtype=float)
    M = np.asarray(M_obs, dtype=bool) & np.isfinite(Y)
    if not M.any():
        raise ValueError("Observation mask is empty; nothing to fit.")
    col = np.array(
        [float(np.mean(Y[M[:, j], j])) if M[:, j].any() else np.nan for j in range(Y.shape[1])]
    )
    col = np.where(np.isfinite(col), col, float(np.mean(Y[M])))

    def _centred(Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu = float(Z.mean())
        fe = (Z.mean(axis=0, keepdims=True) - mu) + (Z.mean(axis=1, keepdims=True) - mu) + mu
        return Z - fe, fe

    def _fit(k: int, Z: np.ndarray) -> np.ndarray:
        fitted = Z
        for _ in range(max(1, int(max_iter))):
            R, fe = _centred(Z)
            U, s, Vt = np.linalg.svd(R, full_matrices=False)
            kk = int(min(max(int(k), 0), s.size))
            new = fe + (U[:, :kk] * s[:kk]) @ Vt[:kk]
            diff = float(np.linalg.norm(new - fitted) / max(1.0, float(np.linalg.norm(fitted))))
            fitted = new
            if M.all() or diff < tol:
                break
            Z = np.where(M, Y, fitted)
        return fitted

    def _floor_rank(Z: np.ndarray) -> int:
        s = np.linalg.svd(_centred(Z)[0], compute_uv=False)
        return max(1, _gavish_donoho_rank(s, Z.shape))

    Z0 = np.where(M, Y, col[None, :])
    if rank is not None:
        return _fit(int(rank), Z0), int(rank)
    k = _floor_rank(Z0)
    fitted = _fit(k, Z0)
    if not M.all():
        k_conv = _floor_rank(np.where(M, Y, fitted))
        if k_conv != k:
            k, fitted = k_conv, _fit(k_conv, Z0)
    return fitted, int(k)


def _donor_factor_basis(D: np.ndarray, M_obs: np.ndarray) -> tuple[np.ndarray, int]:
    """Regressors for a unit's path under MC-NNM's model, estimated from the donors alone.

    The columns are an intercept, the donors' time effect, and the leading ``k`` time
    factors of the doubly centred donor panel, with ``k`` at the noise floor
    (:func:`_lowrank_fe_fit`, which also fills missing donor cells). The treated unit
    enters none of them, so a regression of its path on them cannot absorb a shift
    in that path. Returns ``(X, k)``.
    """
    D = np.asarray(D, dtype=float)
    M = np.asarray(M_obs, dtype=bool) & np.isfinite(D)
    fitted, k = _lowrank_fe_fit(D, M)
    Z = np.where(M, D, fitted)
    mu = float(Z.mean())
    time_fe = Z.mean(axis=1) - mu
    R = Z - Z.mean(axis=0, keepdims=True) - time_fe[:, None]
    U = np.linalg.svd(R, full_matrices=False)[0]
    return np.column_stack([np.ones(Z.shape[0]), time_fe, U[:, :k]]), int(k)


def _soft_threshold_svd(
    M: np.ndarray, lam: float, max_rank: int | None = None, random_state: int | None = None
) -> np.ndarray:
    """Singular-value soft-thresholding of ``M`` by ``lam`` (dense or truncated randomized SVD)."""
    if max_rank is not None and 0 < int(max_rank) < min(M.shape):
        from sklearn.utils.extmath import randomized_svd

        U, s, Vt = randomized_svd(M, n_components=int(max_rank), random_state=random_state)
        if s.size and float(s.min()) > lam:
            log.debug(
                "soft-threshold: all %d randomized singular values exceed lam=%.3g.", s.size, lam
            )
    else:
        U, s, Vt = np.linalg.svd(M, full_matrices=False)
    return (U * np.maximum(s - lam, 0.0)) @ Vt


def _solve_masked_2fe(
    R_in: np.ndarray,
    M_obs: np.ndarray,
    *,
    with_unit_fe: bool,
    with_time_fe: bool,
    unit_init: np.ndarray | None = None,
    time_init: np.ndarray | None = None,
    max_sweeps: int = 64,
    tol: float = 1e-11,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Converge masked two-way fixed effects on ``R_in`` over unbalanced ``M_obs``."""
    T, N = R_in.shape
    unit_fe = np.zeros(N, dtype=float) if unit_init is None else unit_init.copy()
    time_fe = np.zeros(T, dtype=float) if time_init is None else time_init.copy()
    if not with_unit_fe and not with_time_fe:
        return unit_fe, time_fe, np.zeros((T, N), dtype=float)

    col_cnt = M_obs.sum(axis=0)
    row_cnt = M_obs.sum(axis=1)
    R_safe = np.where(M_obs, R_in, 0.0)
    scale = max(1.0, float(np.max(np.abs(R_safe)))) if M_obs.any() else 1.0
    fe_tol = tol * scale
    sweeps = max_sweeps if (with_unit_fe and with_time_fe) else 1

    for _ in range(sweeps):
        delta = 0.0
        if with_unit_fe:
            res_u = np.where(M_obs, R_safe - (time_fe[:, None] if with_time_fe else 0.0), 0.0)
            next_u = np.where(col_cnt > 0, res_u.sum(axis=0) / np.maximum(col_cnt, 1), 0.0)
            delta = max(delta, float(np.max(np.abs(next_u - unit_fe))))
            unit_fe = next_u
        if with_time_fe:
            res_t = np.where(M_obs, R_safe - (unit_fe[None, :] if with_unit_fe else 0.0), 0.0)
            next_t = np.where(row_cnt > 0, res_t.sum(axis=1) / np.maximum(row_cnt, 1), 0.0)
            delta = max(delta, float(np.max(np.abs(next_t - time_fe))))
            time_fe = next_t
        if delta <= fe_tol:
            break

    fe = np.zeros((T, N), dtype=float)
    if with_unit_fe:
        fe = fe + unit_fe[None, :]
    if with_time_fe:
        fe = fe + time_fe[:, None]
    return unit_fe, time_fe, fe


def _mcnnm_core(
    Y_full: np.ndarray,
    M_obs: np.ndarray,
    lam: float,
    *,
    max_iter: int,
    tol: float,
    with_unit_fe: bool,
    with_time_fe: bool,
    max_rank: int | None = None,
    random_state: int | None = None,
) -> np.ndarray:
    """Soft-Impute MC-NNM with optional two-way fixed effects returning completed ``L + FE``."""
    T, N = Y_full.shape
    if max_rank is None or not 0 < int(max_rank) < min(T, N):
        from ..core.rust_accel import rust_mcnnm_core

        fast = rust_mcnnm_core(
            Y_full,
            M_obs,
            lam,
            max_iter=max_iter,
            tol=tol,
            with_unit_fe=with_unit_fe,
            with_time_fe=with_time_fe,
        )
        if fast is not None:
            fitted, last_iter, converged, last_diff = fast
            if converged:
                log.debug("MC-NNM converged at iter %d (diff=%.2e)", last_iter, last_diff)
            else:
                log.warning(
                    "MC-NNM did not converge in %d iterations (last diff=%.2e).",
                    max_iter,
                    last_diff,
                )
            return fitted

    unit_fe, time_fe, L = np.zeros(N), np.zeros(T), np.zeros((T, N))
    fitted_prev = np.zeros((T, N), dtype=float)
    fe_mat = np.zeros((T, N), dtype=float)
    r0_norm = 0.0

    prev_diff = np.inf
    for it in range(int(max_iter)):
        unit_fe, time_fe, fe_mat = _solve_masked_2fe(
            Y_full - L,
            M_obs,
            with_unit_fe=with_unit_fe,
            with_time_fe=with_time_fe,
            unit_init=unit_fe,
            time_init=time_fe,
        )
        target = np.where(M_obs, Y_full - fe_mat, L)
        if it == 0:
            r0_norm = float(np.linalg.norm(np.where(M_obs, target, 0.0)))
        L_new = _soft_threshold_svd(target, lam, max_rank=max_rank, random_state=random_state)
        fitted_cur = L_new + fe_mat
        scale_den = max(float(np.linalg.norm(L)), r0_norm, 1e-12)
        diff = float(np.linalg.norm(fitted_cur - fitted_prev) / scale_den)
        L = L_new
        fitted_prev = fitted_cur
        if it >= 1 and diff < tol:
            log.debug("MC-NNM converged at iter %d (diff=%.2e)", it, diff)
            break
        prev_diff = diff
    else:
        log.warning(
            "MC-NNM did not converge in %d iterations (last diff=%.2e).", max_iter, prev_diff
        )

    return L + fe_mat


def _mcnnm_cv_lambda(
    Y_full: np.ndarray,
    M_obs: np.ndarray,
    lam_grid: Sequence[float],
    *,
    cv: int,
    max_iter: int,
    tol: float,
    with_unit_fe: bool,
    with_time_fe: bool,
    max_rank: int | None,
    random_state: int | None,
    cv_strategy: str = "block",
    block_len: int | None = None,
    pre_len: int | None = None,
) -> tuple[float, np.ndarray]:
    """Select ``lam`` minimising held-out MSE over ``cv`` block or random splits."""
    rng = np.random.default_rng(random_state)
    T, N = M_obs.shape
    strategy = (cv_strategy or "block").lower()
    if strategy not in {"block", "random"}:
        raise ValueError(f"cv_strategy must be 'block' or 'random', got {cv_strategy!r}")

    fold_masks: list[np.ndarray] = []
    if strategy == "block":
        if block_len is not None:
            B = int(block_len)
        elif pre_len is not None and (T - int(pre_len)) > 0:
            B = min(T - int(pre_len), max(1, int(pre_len) // max(int(cv), 2)))
        else:
            B = T // max(int(cv) * 2, 4)
        B = max(1, min(B, max(1, T // 2)))

        cells = [
            (obs_r, col_j)
            for s in range(0, T, B)
            for rows_b in [np.arange(s, min(s + B, T))]
            for col_j in range(N)
            for obs_r in [rows_b[M_obs[rows_b, col_j]]]
            if obs_r.size > 0
        ]
        if len(cells) >= cv:
            for grp in np.array_split(rng.permutation(len(cells)), int(cv)):
                M_train = M_obs.copy()
                for idx_c in grp:
                    obs_r, col_j = cells[int(idx_c)]
                    M_train[obs_r, col_j] = False
                for r in range(T):
                    if M_obs[r].any() and not M_train[r].any():
                        M_train[r, int(np.flatnonzero(M_obs[r])[0])] = True
                for c in range(N):
                    if M_obs[:, c].any() and not M_train[:, c].any():
                        M_train[int(np.flatnonzero(M_obs[:, c])[0]), c] = True
                if (M_obs & (~M_train)).any() and M_train.any():
                    fold_masks.append(M_train)

    if not fold_masks:
        obs_idx = np.argwhere(M_obs)
        n_obs = len(obs_idx)
        for _ in range(int(cv)):
            val = obs_idx[rng.permutation(n_obs)[: max(1, n_obs // int(cv))]]
            M_train = M_obs.copy()
            M_train[val[:, 0], val[:, 1]] = False
            if (M_obs & (~M_train)).any() and M_train.any():
                fold_masks.append(M_train)

    errs, n_used = np.zeros(len(lam_grid), dtype=float), 0
    for M_train in fold_masks:
        val = np.argwhere(M_obs & (~M_train))
        if val.size == 0:
            continue
        y_val = Y_full[val[:, 0], val[:, 1]]
        for li, lam in enumerate(lam_grid):
            Y_hat = _mcnnm_core(
                Y_full,
                M_train,
                float(lam),
                max_iter=max_iter,
                tol=tol,
                with_unit_fe=with_unit_fe,
                with_time_fe=with_time_fe,
                max_rank=max_rank,
                random_state=random_state,
            )
            errs[li] += float(np.mean((y_val - Y_hat[val[:, 0], val[:, 1]]) ** 2))
        n_used += 1
    errs /= max(n_used, 1)
    return float(lam_grid[int(np.argmin(errs))]), errs


def _mcnnm_pre_holdout(
    Y_full: np.ndarray,
    M_obs: np.ndarray,
    treated_idx: int,
    pre_mask: np.ndarray,
    lam: float,
    *,
    block_len: int,
    **core_kw: Any,
) -> np.ndarray:
    """The treated unit's pre-period effects, each predicted with its block held out.

    MC-NNM fits the treated unit's observed pre-period cells through its low-rank
    term, so their in-sample residuals understate its error where the path is
    missing. Each contiguous block of ``block_len`` pre-period rows is hidden in
    turn and predicted at the fitted ``lam``, as the post period is. Returns the
    held-out effects on the pre rows, ``NaN`` elsewhere.
    """
    T = Y_full.shape[0]
    out = np.full(T, np.nan)
    pre_rows = np.flatnonzero(pre_mask & M_obs[:, treated_idx])
    if pre_rows.size < 4:
        return out
    for rows in _holdout_blocks(pre_rows, block_len):
        M_train = M_obs.copy()
        M_train[rows, treated_idx] = False
        Y_hat = _mcnnm_core(Y_full, M_train, float(lam), **core_kw)
        out[rows] = Y_full[rows, treated_idx] - Y_hat[rows, treated_idx]
    return out


def scm_mcnnm(
    df: pd.DataFrame,
    date_col: str = "date",
    unit_col: str = "code",
    outcome_col: str = "poll",
    treated_unit: str | None = None,
    cutoff_date: str | None = None,
    donors: list[str] | None = None,
    *,
    lam: float | None = None,
    cv: int = 3,
    lam_grid: Sequence[float] | None = None,
    cv_strategy: str = "block",
    block_len: int | None = None,
    max_iter: int = 300,
    tol: float = 1e-5,
    with_unit_fe: bool = True,
    with_time_fe: bool = True,
    max_rank: int | None = None,
    random_state: int | None = None,
    pre_holdout: bool = False,
) -> dict[str, Any]:
    """Matrix Completion with Nuclear-Norm Minimisation (Athey et al. 2021).

    ``pre_holdout=True`` adds an ``effect_holdout`` column to ``synthetic``. It
    holds the treated unit's pre-period effects, each predicted with its block
    (as long as the post period) hidden, at the fitted ``lam``. The low-rank term
    fits the treated unit's observed pre-period cells: on null panels their
    in-sample RMSE was 0.71 against 1.12 after the cutoff. The held-out effects
    measure the error the post period has, and :func:`uncertainty_bands` uses
    them.
    """
    _, panel, donors, cutoff_ts = _parse_and_pivot(
        df, date_col, unit_col, outcome_col, treated_unit, cutoff_date, donors
    )
    assert treated_unit is not None

    Y_full = panel[donors + [treated_unit]].to_numpy(dtype=float)
    treated_idx = Y_full.shape[1] - 1
    pre_mask = np.asarray(panel.index < cutoff_ts)
    M_obs = ~np.isnan(Y_full)
    M_obs[~pre_mask, treated_idx] = False
    if not M_obs.any():
        raise ValueError("Observation mask is empty; nothing to fit.")

    if lam is None:
        _, _, fe_init = _solve_masked_2fe(
            Y_full,
            M_obs,
            with_unit_fe=with_unit_fe,
            with_time_fe=with_time_fe,
        )
        R_init = np.where(M_obs, Y_full - fe_init, 0.0)
        y_scale = max(1.0, float(np.max(np.abs(np.where(M_obs, Y_full, 0.0)))))
        try:
            sigma_max = float(np.linalg.svd(R_init, compute_uv=False)[0])
        except Exception:
            sigma_max = 1.0
        if sigma_max <= 1e-12 * y_scale:
            # Pure fixed-effect panel (zero residual spectrum): any positive penalty yields L = 0.
            lam = 1.0
        elif cv and cv > 1:
            grid = (
                np.geomspace(1e-3 * sigma_max, sigma_max, 8)
                if lam_grid is None
                else np.asarray(lam_grid, dtype=float)
            )
            lam, _ = _mcnnm_cv_lambda(
                Y_full,
                M_obs,
                list(grid),
                cv=int(cv),
                max_iter=max_iter,
                tol=tol,
                with_unit_fe=with_unit_fe,
                with_time_fe=with_time_fe,
                max_rank=max_rank,
                random_state=DEFAULT_SEED if random_state is None else random_state,
                cv_strategy=cv_strategy,
                block_len=block_len,
                pre_len=int(pre_mask.sum()),
            )
            log.info("MC-NNM selected lam=%.4g via %d-fold (%s) CV.", lam, int(cv), cv_strategy)
        else:
            lam = 0.5 * sigma_max

    Y_hat = _mcnnm_core(
        Y_full,
        M_obs,
        float(lam),
        max_iter=max_iter,
        tol=tol,
        with_unit_fe=with_unit_fe,
        with_time_fe=with_time_fe,
        max_rank=max_rank,
        random_state=random_state,
    )
    synthetic = _build_synthetic_df(
        panel.index, panel[treated_unit].to_numpy(), Y_hat[:, treated_idx]
    )
    if pre_holdout:
        n_post = int((~pre_mask).sum())
        synthetic["effect_holdout"] = _mcnnm_pre_holdout(
            Y_full,
            M_obs,
            treated_idx,
            pre_mask,
            float(lam),
            block_len=n_post if n_post > 0 else max(1, int(pre_mask.sum()) // 4),
            max_iter=max_iter,
            tol=tol,
            with_unit_fe=with_unit_fe,
            with_time_fe=with_time_fe,
            max_rank=max_rank,
            random_state=random_state,
        )
    return {
        "synthetic": synthetic,
        "weights": pd.Series(np.nan, index=donors, name="weight"),
        "rank_lambda": float(lam),
    }


def _hsvt(
    M: np.ndarray, rank: int | None = None, energy: float = 0.95
) -> tuple[np.ndarray, int, np.ndarray]:
    """Hard singular-value thresholding returning ``(denoised, rank, singular_values)``."""
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    if s.size == 0:
        return M.copy(), 0, s
    k = (
        int(np.clip(rank, 1, s.size))
        if rank is not None
        else int(np.clip(np.searchsorted(np.cumsum(s**2) / np.sum(s**2), energy) + 1, 1, s.size))
    )
    s_keep = s.copy()
    s_keep[k:] = 0.0
    return (U * s_keep) @ Vt, k, s


def scm_robust(
    df: pd.DataFrame,
    date_col: str = "date",
    unit_col: str = "code",
    outcome_col: str = "poll",
    treated_unit: str | None = None,
    cutoff_date: str | None = None,
    donors: list[str] | None = None,
    *,
    rank: int | None = None,
    energy: float = 0.95,
    alpha: float = 0.0,
    rescale_missing: bool = True,
) -> dict[str, Any]:
    """Robust Synthetic Control (Amjad, Shah & Shen 2018): HSVT de-noising + regression."""
    _, panel, donors, cutoff_ts = _parse_and_pivot(
        df, date_col, unit_col, outcome_col, treated_unit, cutoff_date, donors
    )
    assert treated_unit is not None

    X, y = panel[donors].to_numpy(dtype=float), panel[treated_unit].to_numpy(dtype=float)
    obs = np.isfinite(X)
    col_mean = np.where(obs.any(axis=0), np.nanmean(np.where(obs, X, np.nan), axis=0), 0.0)
    p = (float(obs.mean()) if rescale_missing else 1.0) or 1.0
    Xc_hat, k, _ = _hsvt(np.where(obs, X - col_mean, 0.0), rank=rank, energy=energy)
    X_hat = Xc_hat / p + col_mean

    fit_rows = np.asarray(panel.index < cutoff_ts) & np.isfinite(y)
    if fit_rows.sum() < 2:
        raise ValueError("Not enough observed pre-treatment rows to fit robust SCM.")
    A, b, J = (
        np.hstack([np.ones((int(fit_rows.sum()), 1)), X_hat[fit_rows]]),
        y[fit_rows],
        len(donors),
    )
    if alpha and alpha > 0:
        pen = np.eye(J + 1) * float(alpha)
        pen[0, 0] = 0.0
        coef = np.linalg.solve(A.T @ A + pen, A.T @ b)
    else:
        coef, *_ = np.linalg.lstsq(A, b, rcond=None)

    intercept, w = float(coef[0]), coef[1:]
    out = _build_synthetic_df(panel.index, panel[treated_unit].to_numpy(), intercept + X_hat @ w)
    log.info("Robust SCM | retained rank=%d | donors=%d | p_obs=%.3f", k, J, p)
    return {
        "synthetic": out,
        "weights": pd.Series(w, index=donors, name="weight"),
        "rank": int(k),
        "intercept": intercept,
    }
