# src/normet/causal/ascm.py
"""Ben-Michael, Feller & Rothstein (2021, JASA) Ridge Augmented Synthetic Control."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..utils.logging import get_logger
from ._common import (
    _build_synthetic_df,
    _filter_pre_covariates,
    _parse_and_pivot,
    solve_simplex_weights_fast,
)

log = get_logger(__name__)

__all__ = ["scm_ascm"]


def _ridge_deltas(Xc: np.ndarray, b: np.ndarray, lams: np.ndarray) -> np.ndarray | None:
    """``(Xc Xc^T + lam I)^{-1} Xc b`` for every ``lam`` from one Gram eigendecomposition.

    Equals the SVD form ``U diag(s / (s^2 + lam)) V^T b`` for ``lam > 0``. Uses
    the Rust ``gram_eigh`` kernel and returns ``None`` (caller keeps the SVD)
    without it, or when some ``lam`` is below ``1e-8 * s_max^2``, where the
    Gram route's ``eps * s_max^2 / lam`` relative error would show.
    """
    from ..core.rust_accel import rust_gram_eigh

    lams = np.asarray(lams, dtype=float)
    if lams.size == 0 or not np.all(np.isfinite(lams)) or (spec := rust_gram_eigh(Xc)) is None:
        return None
    evals, evecs, rows_side = spec
    if evals.size == 0 or float(lams.min()) <= 1e-8 * max(float(evals[-1]), 0.0):
        return None
    inv = 1.0 / (np.maximum(evals, 0.0)[None, :] + lams[:, None])
    if rows_side:
        return (inv * (evecs.T @ (Xc @ b))[None, :]) @ evecs.T
    return (inv * (evecs.T @ b)[None, :]) @ (Xc @ evecs).T


def _aug_weights_from_svd(
    X0: np.ndarray, x1: np.ndarray, w_scm: np.ndarray, lam: float
) -> np.ndarray:
    """Closed-form Ridge ASCM weights ``w_scm + delta(lam)`` via single SVD of centered ``X0``."""
    if np.isinf(lam):
        return w_scm.copy()
    x_mean = X0.mean(axis=0)
    Xc = X0 - x_mean
    fast = _ridge_deltas(Xc, (x1 - x_mean) - Xc.T @ w_scm, np.array([float(lam)]))
    if fast is not None:
        return (w_scm + fast[0]).astype(float)
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    if s.size == 0:
        return w_scm.copy()
    shrink = np.where((s**2 + float(lam)) > 0.0, s / (s**2 + float(lam)), 0.0)
    return (w_scm + U @ (shrink * (Vt @ ((x1 - x_mean) - Xc.T @ w_scm)))).astype(float)


def scm_ascm(
    df: pd.DataFrame,
    date_col: str = "date",
    unit_col: str = "code",
    outcome_col: str = "poll",
    treated_unit: str | None = None,
    cutoff_date: str | None = None,
    donors: list[str] | None = None,
    *,
    pre_covariates: list[str] | None = None,
    demean: bool = True,
    ridge_lambda: float | None = None,
    lambda_grid: Sequence[float] | None = None,
    cv_folds: int = 5,
    one_se: bool = True,
    scm_l2_penalty: float = 0.0,
) -> dict[str, Any]:
    """Ben-Michael, Feller & Rothstein (2021) Ridge Augmented SCM with time-blocked CV.

    Parameters
    ----------
    demean : bool
        Fit the weights and the ridge correction to each unit's pre-period path
        about its own mean, and carry the treated unit's level as an intercept
        (default; Ben-Michael et al.'s de-meaned ASCM). Simplex weights alone cannot
        reach a treated unit whose level lies outside the donors'; with the
        intercept the estimate does not change when a constant is added to the
        treated unit. ``False`` fits the raw paths.

    Notes
    -----
    ``demean=True`` became the default after a placebo backtest on the bundled
    monthly NO2 panel. Each non-London site was treated in turn with a 2019-04
    cutoff (true effect zero; 78-102 sites per design). The ATT RMSE went
    1.84 -> 1.67 on deweathered NO2, 1.82 -> 1.85 on observed NO2 and
    1.77 -> 1.54 with 39 pre-period months, none beyond noise.

    Placebo units moved outside the donors' range:

    - With 20 ug/m3 added it went 2.79 -> 1.67, 2.99 -> 1.85 and 2.60 -> 1.54.
    - Scaled by 1.5 or 2 (as MY1 is to a typical traffic site) it fell on 5 of 6
      designs, with 39 pre-period months beyond noise (3.05 -> 2.53, 4.04 -> 3.49).

    It was never worse beyond noise. On 60 null factor panels the
    ``conformal_inference`` test rejected the truth at 0.050, and its interval
    covered 0.950 at the width of the raw fit (3.30). With the treated unit's
    level above every donor's, the raw fit's interval was 2.6 times as wide.
    """
    if float(scm_l2_penalty) < 0.0:
        raise ValueError(f"scm_l2_penalty must be non-negative, got {scm_l2_penalty}")
    if ridge_lambda is not None and float(ridge_lambda) < 0.0:
        raise ValueError(f"ridge_lambda must be non-negative, got {ridge_lambda}")

    d, panel, donors, cutoff_ts = _parse_and_pivot(
        df, date_col, unit_col, outcome_col, treated_unit, cutoff_date, donors
    )
    assert treated_unit is not None

    dates_pre = panel[panel.index < cutoff_ts].index
    Y_pre = panel.loc[dates_pre, donors + [treated_unit]].dropna(how="any")
    if Y_pre.shape[0] < 3:
        raise ValueError(
            f"Need at least 3 complete pre-treatment rows for scm_ascm, got {int(Y_pre.shape[0])}."
        )

    cov_donors: np.ndarray | None = None
    cov_treated: np.ndarray | None = None
    if pre_covariates:
        Y_pre, donors, cov_df = _filter_pre_covariates(
            d,
            panel,
            dates_pre,
            date_col=date_col,
            unit_col=unit_col,
            treated_unit=treated_unit,
            donors=donors,
            cutoff_ts=cutoff_ts,
            pre_covariates=pre_covariates,
            min_rows=3,
            log=log,
        )
        cov_raw = cov_df.loc[donors + [treated_unit]].to_numpy(dtype=float)
        y_scale = max(float(np.std(Y_pre.to_numpy(dtype=float))), 1e-8)
        cov_scaled = (
            (cov_raw - cov_raw.mean(axis=0, keepdims=True))
            / np.maximum(cov_raw.std(axis=0, keepdims=True), 1e-8)
        ) * y_scale
        cov_donors, cov_treated = cov_scaled[:-1], cov_scaled[-1]

    T_pre = int(Y_pre.shape[0])
    Y0_pre, y1_pre = Y_pre[donors].to_numpy(dtype=float), Y_pre[treated_unit].to_numpy(dtype=float)

    def _build_design(
        Y0_blk: np.ndarray, y1_blk: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
        if demean:
            y1_mu, Y0_mu = float(np.mean(y1_blk)), np.mean(Y0_blk, axis=0)
            Y0_c, y1_c = Y0_blk - Y0_mu[None, :], y1_blk - y1_mu
        else:
            y1_mu, Y0_mu, Y0_c, y1_c = 0.0, np.zeros(Y0_blk.shape[1], dtype=float), Y0_blk, y1_blk
        if cov_donors is not None and cov_treated is not None:
            return (
                np.vstack([Y0_c, cov_donors.T]),
                np.concatenate([y1_c, cov_treated]),
                np.hstack([Y0_c.T, cov_donors]),
                np.concatenate([y1_c, cov_treated]),
                y1_mu,
                Y0_mu,
            )
        return Y0_c, y1_c, Y0_c.T, y1_c, y1_mu, Y0_mu

    scm_X_full, scm_y_full, X0_full, x1_full, y1_mu_full, Y0_mu_full = _build_design(Y0_pre, y1_pre)
    w_scm = solve_simplex_weights_fast(scm_X_full, scm_y_full, l2_penalty=float(scm_l2_penalty))

    if ridge_lambda is not None:
        lam_sel, cv_series = float(ridge_lambda), pd.Series(dtype=float, name="cv_mse")
    else:
        if lambda_grid is None:
            from ..core.rust_accel import rust_gram_eigh

            Xc_full = X0_full - X0_full.mean(axis=0)
            if (spec_full := rust_gram_eigh(Xc_full)) is not None:
                s2_max = max(float(spec_full[0][-1]), 0.0) if spec_full[0].size else 0.0
            else:
                s_vals = np.linalg.svd(Xc_full, compute_uv=False)
                s2_max = float(s_vals[0] ** 2) if s_vals.size else 0.0
            grid = (
                np.r_[np.geomspace(1e-3 * s2_max, 1e3 * s2_max, 24), np.inf]
                if s2_max > 0.0
                else np.array([np.inf])
            )
        else:
            grid = np.asarray(list(lambda_grid), dtype=float)
            if grid.size == 0:
                raise ValueError("lambda_grid must not be empty.")
            if np.any(grid < 0.0):
                raise ValueError("All entries in lambda_grid must be >= 0.")

        blocks = [
            b
            for b in np.array_split(np.arange(T_pre), min(max(int(cv_folds), 2), T_pre))
            if T_pre - len(b) >= 2
        ]
        if len(blocks) < 2:
            lam_sel, cv_series = (
                float(grid[-1]),
                pd.Series(np.full(len(grid), np.nan), index=grid, name="cv_mse"),
            )
        else:
            fold_mses = np.empty((len(blocks), len(grid)), dtype=float)
            all_idx = np.arange(T_pre)
            for fi, val_idx in enumerate(blocks):
                tr_mask = np.ones(T_pre, dtype=bool)
                tr_mask[val_idx] = False
                sX_k, sy_k, X0_k, x1_k, y1_mu_k, Y0_mu_k = _build_design(
                    Y0_pre[all_idx[tr_mask]], y1_pre[all_idx[tr_mask]]
                )
                w_base_k = solve_simplex_weights_fast(sX_k, sy_k, l2_penalty=float(scm_l2_penalty))
                X0_k_mean = X0_k.mean(axis=0)
                Xc_k = X0_k - X0_k_mean
                imb_k = (x1_k - X0_k_mean) - Xc_k.T @ w_base_k
                finite_lams = np.isfinite(grid)
                deltas_k = _ridge_deltas(Xc_k, imb_k, grid[finite_lams])
                if deltas_k is None:
                    U_k, s_k, Vt_k = np.linalg.svd(Xc_k, full_matrices=False)
                    Vt_imb_k = Vt_k @ imb_k if s_k.size else np.empty(0, dtype=float)
                else:
                    delta_rows = np.cumsum(finite_lams) - 1
                Y0_val, y1_val = Y0_pre[val_idx], y1_pre[val_idx]
                for li, lam_cand in enumerate(grid):
                    if np.isinf(lam_cand):
                        w_cand = w_base_k
                    elif deltas_k is not None:
                        w_cand = w_base_k + deltas_k[delta_rows[li]]
                    elif s_k.size == 0:
                        w_cand = w_base_k
                    else:
                        w_cand = w_base_k + U_k @ (
                            np.where((s_k**2 + lam_cand) > 0.0, s_k / (s_k**2 + lam_cand), 0.0)
                            * Vt_imb_k
                        )
                    pred_val = (
                        float(y1_mu_k - np.dot(Y0_mu_k, w_cand)) if demean else 0.0
                    ) + Y0_val @ w_cand
                    fold_mses[fi, li] = float(np.mean((y1_val - pred_val) ** 2))

            cv_mean = fold_mses.mean(axis=0)
            cv_se = fold_mses.std(axis=0, ddof=1) / np.sqrt(len(blocks))
            best_idx = int(np.argmin(cv_mean))
            if one_se:
                eligible = np.flatnonzero(cv_mean <= float(cv_mean[best_idx] + cv_se[best_idx]))
                chosen_idx = int(eligible[np.argmax(grid[eligible])]) if eligible.size else best_idx
            else:
                chosen_idx = best_idx
            lam_sel, cv_series = (
                float(grid[chosen_idx]),
                pd.Series(cv_mean, index=grid, name="cv_mse"),
            )

    w_aug = _aug_weights_from_svd(X0_full, x1_full, w_scm, lam_sel)
    intercept = float(y1_mu_full - np.dot(Y0_mu_full, w_aug)) if demean else 0.0
    imb_base = float(np.linalg.norm(x1_full - X0_full.T @ w_scm))
    imb_aug = float(np.linalg.norm(x1_full - X0_full.T @ w_aug))
    out = _build_synthetic_df(
        panel.index,
        panel[treated_unit].to_numpy(dtype=float),
        intercept + panel[donors].to_numpy(dtype=float) @ w_aug,
    )
    log.info(
        "ASCM finished | pre T=%d | donors=%d | lambda=%.4g | imb %.3f->%.3f",
        T_pre,
        len(donors),
        lam_sel,
        imb_base,
        imb_aug,
    )
    return {
        "synthetic": out,
        "weights": pd.Series(w_aug, index=donors, name="weight"),
        "base_weights": pd.Series(w_scm, index=donors, name="weight"),
        "ridge_lambda": lam_sel,
        "intercept": intercept,
        "l2_imbalance_base": imb_base,
        "l2_imbalance_aug": imb_aug,
        "cv_mse": cv_series,
    }
