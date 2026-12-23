# src/normet/causal/scm.py
"""Synthetic Control Method via ridge-augmented donor weights (the ``scm`` backend)."""

from __future__ import annotations

import time
import warnings
from typing import Any

import numpy as np
import pandas as pd

from ..utils.logging import get_logger
from ._common import (
    _build_synthetic_df,
    _filter_pre_covariates,
    _holdout_blocks,
    _parse_and_pivot,
    solve_simplex_weights,
)

log = get_logger(__name__)

__all__ = ["scm"]


def _alpha_grid(X: np.ndarray) -> np.ndarray:
    """Ridge penalties scaled to the features: ``s_max**2 * geomspace(1e-3, 1e2, 26)``.

    ``s_max`` is the largest singular value of the centred donor features. The grid
    runs up to a ridge that predicts the donors' mean, where the simplex weights
    alone carry the fit. Its floor is ``ascm``'s: the penalty is chosen by the
    donors' leave-one-out error, an interpolation, and the treated unit is often
    predicted by extrapolation. Near least squares that extrapolation is noisy.
    """
    s = np.linalg.svd(X - X.mean(axis=0), compute_uv=False)
    s2 = float(s[0] ** 2) if s.size and s[0] > 0.0 else 1.0
    return s2 * np.geomspace(1e-3, 1e2, 26)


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
    pre_fit: str = "held_out",
) -> dict[str, Any]:
    """Ridge-augmented synthetic control: an outcome model plus simplex weights on its residuals.

    At every period a ridge regression across the donors predicts their outcome
    from their pre-period path (and ``pre_covariates``); applied to the treated
    unit's path, it gives the outcome model's prediction. Simplex weights are
    then fitted to the treated unit's pre-period residual from the donors'
    residuals, and the synthetic is the treated unit's prediction plus the
    weighted donor residuals.

    Parameters
    ----------
    alphas : list of float, optional
        Ridge penalties the leave-one-donor-out error chooses from at each period.
        By default the grid scales with the data: ``s_max**2 * geomspace(1e-3,
        1e2, 26)``, with ``s_max`` the largest singular value of the centred donor
        features. A fixed grid in outcome units spans a different range of
        shrinkage for every pollutant and unit.
    pre_fit : {"held_out", "in_sample"}
        How the pre period is predicted. ``"held_out"`` (default) splits the
        complete pre-period rows into contiguous blocks about a quarter of the
        post period long and predicts each block from the other blocks' columns,
        as the post period is predicted from columns it is not among.
        ``"in_sample"`` predicts every period from all pre-period columns.

    Returns
    -------
    dict
        ``synthetic`` (``observed``, ``synthetic``, ``effect``), ``weights`` and
        the chosen ``alpha`` per period.

    Notes
    -----
    Under ``pre_fit="in_sample"`` a pre-period period's target is one of the
    regression's own features. With more donors than pre-period rows and a penalty
    near least squares the ridge copies that column: on the bundled monthly NO2 panel (about 100 donors, 27
    pre-period months) the pre-period RMSE was 0.002-0.006 ug/m3 against 1.9-3.0
    after the cutoff, and the penalty sat at the bottom of the old fixed grid (0.1
    to 10) before the cutoff and mostly at its top after it. The residuals the weights
    were fitted to were noise, and every check that reads the pre-period fit
    (``pre_trend_test``, RMSPE ratios, the in-sample term of
    ``uncertainty_bands``) passed whatever the fit.

    Held-out blocks and the scaled grid were checked on that panel, each
    non-London site in turn a placebo unit with a 2019-04 cutoff (true effect
    zero; 78 to 102 sites per design). The ATT RMSE went 1.94 -> 1.75 on
    deweathered NO2 (27 pre-period months), 2.31 -> 1.66 on observed NO2 and
    1.61 -> 1.58 with 39 pre-period months; the pre-period RMSE went from 0.002-0.006
    to 0.6-1.5. Most of the ATT's change comes from the grid; the blocks make the
    pre-period fit a check. In sample on the new grid the pre-period RMSE was still
    0.4-0.7, against 0.6-1.5 held out.

    The grid's floor, ``1e-3 * s_max**2`` as in ``ascm``, matters where the treated
    unit lies outside the donors' range. The penalty is chosen at each period by
    the donors' leave-one-out error, which measures interpolation, while the
    treated unit is then predicted by extrapolation. On a floor of
    ``1e-6 * s_max**2`` (near least squares), 13 % of the rows predicted out of sample
    of the deweathered design took the floor. MY1 in the ULEZ design is above every
    donor; one of its held-out blocks took the floor there and its synthetic
    overshot by 35 ug/m3. The raised floor took that to 13. Across the placebo
    sites it lowered the ATT RMSE on all three designs (1.80 -> 1.75, 1.69 -> 1.66,
    1.70 -> 1.58; only the observed-NO2 change is beyond noise), and on
    synthetic factor panels it changed nothing. A single penalty for the whole fit,
    a one-SE rule and a penalty chosen by the treated unit's held-out error did
    no better. On panels where the treated unit's factor loadings exceed every
    donor's, the ATT RMSE was 3.2 against 0.4 inside the range under every rule
    (``robust``: 0.7).

    The block length trades two errors. A held-out error carries more of the slow
    part of the error than an in-sample residual, and each block's own ridge fit
    adds a level of its own; with blocks as long as the post period, two blocks
    split the pre period in halves, and ``pre_trend_test`` (its OLS standard
    error, then the default) read the step as a trend on 16 % of clean toy panels (3 % in sample) and 48 % of AR(0.7) daily
    panels (25 %). With a quarter of the post period it was 8 % and 27 % (HAC
    standard errors: 7 %, 5 % in sample), and 3-6 % on the placebo sites above.
    Shorter blocks leave the neighbours of a block to carry its slow error: with
    AR(0.95) noise the pre-period RMSE was 0.93 against 1.23 after the cutoff
    (1.05 with blocks as long as the post period, 0.81 in sample). The ATT was the
    same under every block length on the synthetic panels.

    ``conformal_inference`` refits this backend with ``pre_fit="in_sample"``: its
    test needs a fit that treats every period alike, and contiguous blocks
    depend on the order of time.

    .. deprecated:: 0.4
        Use :func:`normet.causal.scm_ascm` (``scm_backend="ascm"``) instead.
    """
    warnings.warn(
        "scm() (scm_backend='scm') is deprecated and will be removed in 1.0.0; use scm_ascm() / scm_backend='ascm' "
        "(Ben-Michael et al., 2021 de-meaned Ridge ASCM) instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    if pre_fit not in {"held_out", "in_sample"}:
        raise ValueError(f"pre_fit must be 'held_out' or 'in_sample', got {pre_fit!r}")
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

    n_donors = len(donors)

    def fit_ridge(
        Xd: np.ndarray, Xt: np.ndarray, y_donors: np.ndarray, grid: np.ndarray
    ) -> tuple[float, float, np.ndarray]:
        mask = np.isfinite(y_donors)
        n_fin = int(mask.sum())
        if n_fin == 0:
            return np.nan, np.nan, np.full(n_donors, np.nan, dtype=float)
        if n_fin == 1:
            y_hat = float(y_donors[mask][0])
            pred_d = np.full(n_donors, np.nan, dtype=float)
            pred_d[mask] = y_hat
            return np.nan, y_hat, pred_d
        mdl = RidgeCV(alphas=grid, fit_intercept=True).fit(Xd[mask], y_donors[mask])
        return mdl.alpha_, float(mdl.predict(Xt)[0]), mdl.predict(Xd)

    Y = panel[donors].to_numpy()

    def augment(cols: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The ridge's penalty and predictions at ``rows`` from feature columns ``cols``."""
        Xd, Xt = X_donors[:, cols], X_treated[:, cols]
        grid = _alpha_grid(Xd) if alphas is None else np.asarray(alphas, dtype=float)
        Y_rows = Y[rows]
        if np.isfinite(Y_rows).all() and n_donors >= 3:
            a, mt, md = _ridge_augment(Xd, Xt, Y_rows, grid)
            return (np.array(a, dtype=float), np.array(mt, dtype=float), np.array(md, dtype=float))
        fitted = [fit_ridge(Xd, Xt, y, grid) for y in Y_rows]
        return (
            np.array([f[0] for f in fitted], dtype=float),
            np.array([f[1] for f in fitted], dtype=float),
            np.vstack([f[2] for f in fitted]).astype(float),
        )

    log.info("Fitting ridge augmentation across %d timestamps …", len(panel.index))
    all_cols = np.arange(X_donors.shape[1])
    alphas_arr, m_treated_arr, m_donors_arr = augment(all_cols, np.arange(len(panel.index)))
    n_cols_pre = int(Y_pre.shape[0])
    if pre_fit == "held_out" and n_cols_pre >= 4:
        # A pre-period period is otherwise one of its own features, and with more
        # donors than pre-period rows the ridge copies it. Each block is predicted
        # from the other blocks' columns, as the post period is from columns it is
        # not among. Blocks as long as the post period would give each half of the
        # pre period a level of its own, which ``pre_trend_test`` reads as a trend.
        n_post = int((panel.index >= cutoff_ts).sum())
        pos = panel.index.get_indexer(Y_pre.index)
        block_len = max(round(n_post / 4), 1) if n_post else max(n_cols_pre // 16, 1)
        for blk in _holdout_blocks(np.arange(n_cols_pre), block_len):
            rows = pos[blk]
            alphas_arr[rows], m_treated_arr[rows], m_donors_arr[rows] = augment(
                np.setdiff1d(all_cols, blk), rows
            )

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
