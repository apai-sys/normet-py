# src/normet/causal/scm.py
"""Synthetic Control Method via ridge-augmented donor weights (the ``scm`` backend)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from ..utils.logging import get_logger
from ._common import (
    _build_synthetic_df,
    _filter_pre_covariates,
    _parse_and_pivot,
    solve_simplex_weights,
)

log = get_logger(__name__)

__all__ = ["scm"]


def _ridge_augment(
    Xd: np.ndarray, Xt: np.ndarray, Y: np.ndarray, alphas: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Batched augmented-ridge predictions across all timestamps from a single SVD with exact LOO alpha selection."""
    Xmean = Xd.mean(axis=0)
    U, s, Vt = np.linalg.svd(Xd - Xmean, full_matrices=False)
    g = (Xt.ravel() - Xmean) @ Vt.T

    from ..core.rust_accel import rust_ridge_loo_augment

    if (fast := rust_ridge_loo_augment(Y, U, s, g, alphas)) is not None:
        return fast

    B = Y.T  # (J, T)
    ymean = B.mean(axis=0)
    Bc = B - ymean
    n, s2, UtB, U2 = U.shape[0], s**2, U.T @ Bc, U**2
    eps = np.finfo(float).eps

    loo = np.empty((len(alphas), Y.shape[0]))
    for ai, a in enumerate(alphas):
        d = s2 / (s2 + a)
        resid = Bc - U @ (d[:, None] * UtB)
        denom = np.maximum(1.0 - 1.0 / n - (U2 @ d), eps)[:, None]
        loo[ai] = np.mean((resid / denom) ** 2, axis=0)
    alpha_sel = np.asarray(alphas, dtype=float)[np.argmin(loo, axis=0)]

    D = s2[:, None] / (s2[:, None] + alpha_sel[None, :])
    m_donors = (U @ (D * UtB) + ymean).T
    SR = s[:, None] / (s2[:, None] + alpha_sel[None, :])
    m_treated = ymean + np.einsum("k,kt,kt->t", g, SR, UtB)
    return alpha_sel, m_treated, m_donors


def scm(
    df: pd.DataFrame,
    date_col: str = "date",
    unit_col: str = "code",
    outcome_col: str = "poll",
    treated_unit: str | None = None,
    cutoff_date: str | None = None,
    donors: list[str] | None = None,
    pre_covariates: list[str] | None = None,
    alphas: list[float] | None = None,
    allow_negative_weights: bool = False,
) -> dict[str, Any]:
    """Ridge-augmented Synthetic Control Method (SCM) returning ``synthetic``, ``weights``, and ``alpha``."""
    t0 = time.time()
    d, panel, donors, cutoff_ts = _parse_and_pivot(
        df, date_col, unit_col, outcome_col, treated_unit, cutoff_date, donors
    )
    assert treated_unit is not None

    dates_pre = panel[panel.index < cutoff_ts].index
    if dates_pre.size < 3:
        log.warning(
            "Very short pre-period (%d timestamps); results may be unstable.", dates_pre.size
        )

    Y_pre = panel.loc[dates_pre, donors + [treated_unit]].dropna(how="any")
    if Y_pre.empty or Y_pre.shape[0] < 3:
        raise ValueError("Not enough complete pre-treatment rows after dropping NaNs.")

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
            min_rows=1,
            log=log,
        )
        X_donors = np.hstack([Y_pre[donors].T.to_numpy(), cov_df.loc[donors].values])
        X_treated = np.hstack(
            [Y_pre[treated_unit].to_numpy().reshape(1, -1), cov_df.loc[[treated_unit]].values]
        )
    else:
        X_donors = Y_pre[donors].T.to_numpy()
        X_treated = Y_pre[treated_unit].to_numpy().reshape(1, -1)

    from sklearn.linear_model import RidgeCV

    alphas = [i / 10 for i in range(1, 101)] if alphas is None else alphas
    n_donors = len(donors)

    def fit_ridge(y_donors: np.ndarray) -> tuple[float, float, np.ndarray]:
        mask = np.isfinite(y_donors)
        n_fin = int(mask.sum())
        if n_fin == 0:
            return np.nan, np.nan, np.full(n_donors, np.nan, dtype=float)
        if n_fin == 1:
            y_hat = float(y_donors[mask][0])
            pred_d = np.full(n_donors, np.nan, dtype=float)
            pred_d[mask] = y_hat
            return np.nan, y_hat, pred_d
        mdl = RidgeCV(alphas=alphas, fit_intercept=True).fit(X_donors[mask], y_donors[mask])
        return mdl.alpha_, float(mdl.predict(X_treated)[0]), mdl.predict(X_donors)

    log.info("Fitting ridge augmentation across %d timestamps …", len(panel.index))
    Y = panel[donors].to_numpy()
    if np.isfinite(Y).all() and n_donors >= 3:
        alphas_arr, m_treated_arr, m_donors_arr = _ridge_augment(
            X_donors, X_treated, Y, np.asarray(alphas, dtype=float)
        )
    else:
        fitted = [fit_ridge(Y[i]) for i in range(len(panel.index))]
        alphas_arr = np.array([f[0] for f in fitted], dtype=float)
        m_treated_arr = np.array([f[1] for f in fitted], dtype=float)
        m_donors_arr = np.vstack([f[2] for f in fitted])

    m_treated = pd.Series(m_treated_arr, index=panel.index, dtype=float)
    m_donors = pd.DataFrame(m_donors_arr, index=panel.index, columns=donors, dtype=float)
    R_don, r_treat = panel[donors] - m_donors, panel[treated_unit] - m_treated

    # the weights fit the pre-period rows where every donor and the treated unit are
    # observed; a gap in the treated unit's record leaves its synthetic defined there
    pre_don = R_don.loc[dates_pre]
    pre_common = pre_don[pre_don.notna().all(axis=1) & r_treat.loc[dates_pre].notna()]
    R_pre = pre_common.to_numpy()
    if R_pre.shape[0] < 3:
        raise ValueError("Insufficient aligned pre-period residual rows to estimate weights.")

    w = solve_simplex_weights(
        R_pre, r_treat.loc[pre_common.index].to_numpy(), allow_negative=allow_negative_weights
    )
    weights = pd.Series(w, index=donors, name="weight")
    out = _build_synthetic_df(panel.index, panel[treated_unit], m_treated + (R_don @ weights))
    log.info(
        "SCM finished in %.2fs | pre T=%d | donors=%d",
        time.time() - t0,
        len(dates_pre),
        len(donors),
    )
    return {
        "synthetic": out,
        "weights": weights,
        "alpha": dict(zip(panel.index, alphas_arr, strict=False)),
    }
