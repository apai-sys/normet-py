"""Shared zero-LAPACK Newey–West / Andrews HAC variance estimators.

Centralised in :mod:`normet.core.hac` so causal inference, world models, and
counterfactual engines share a single HAC implementation rather than
cross-importing private helpers from :mod:`normet.causal._common`.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "_andrews_bartlett_lags",
    "_default_hac_lags",
    "newey_west_se_mean",
    "newey_west_se_slope",
]


def _default_hac_lags(n: int) -> int:
    """Newey–West (1994) automatic plug-in lag truncation ``floor(4*(n/100)^(2/9))``."""
    if n <= 2:
        return 0
    return min(max(0, int(n) - 2), int(np.floor(4.0 * (float(n) / 100.0) ** (2.0 / 9.0))))


def _andrews_bartlett_lags(u: np.ndarray) -> int:
    """Andrews (1991) AR(1) plug-in optimal bandwidth for the Bartlett kernel.

    For strongly autocorrelated hourly air-quality series, the fixed
    Newey–West (1994) rule ``floor(4*(n/100)^(2/9))`` truncates at only 6–11
    lags. Andrews (1991, Econometrica, eq. 6.2/6.4) adapts to the sample lag-1
    autocorrelation ``rho`` via ``S_T = 1.1447 * (alpha_1 * n)^(1/3)`` with
    ``alpha_1 = 4 * rho^2 / (1 - rho)^2``, floored at the Newey–West rule and
    capped at ``min(n - 2, max(1, n // 4))`` to keep variance estimates stable.
    """
    n = u.size
    if n <= 3:
        return 0
    nw = _default_hac_lags(n)
    denom = float(np.dot(u[:-1], u[:-1]))
    if denom <= 0.0:
        return nw
    rho = float(np.dot(u[1:], u[:-1])) / denom
    rho = float(np.clip(rho, -0.97, 0.97))
    alpha1 = (4.0 * rho * rho) / ((1.0 - rho) ** 2)
    s_t = int(np.floor(1.1447 * ((alpha1 * float(n)) ** (1.0 / 3.0))))
    cap = min(n - 2, max(nw, n // 4))
    return int(min(cap, max(nw, s_t)))


def newey_west_se_mean(
    x: np.ndarray,
    *,
    maxlags: int | None = None,
    bandwidth: str = "newey_west",
) -> tuple[float, int]:
    """Zero-LAPACK Newey–West (1987) HAC standard error of the sample mean.

    Uses the Bartlett kernel with ``use_correction=True`` (``n / (n - 1)``),
    matching ``statsmodels`` OLS HAC on an intercept-only regression without
    calling LAPACK ``linalg.inv``.
    """
    arr = np.asarray(x, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n < 2:
        return float("nan"), 0
    u = arr - float(np.mean(arr))
    if maxlags is not None:
        lags = max(0, min(int(maxlags), n - 2))
    elif bandwidth == "andrews":
        lags = _andrews_bartlett_lags(u)
    elif bandwidth == "newey_west":
        lags = _default_hac_lags(n)
    else:
        raise ValueError(
            f"Unknown HAC bandwidth {bandwidth!r}; expected 'newey_west' or 'andrews'."
        )
    meat = float(np.dot(u, u))
    for lag in range(1, lags + 1):
        w = 1.0 - float(lag) / float(lags + 1)
        meat += 2.0 * w * float(np.dot(u[lag:], u[:-lag]))
    var_mean = (float(n) / float(n - 1)) * max(meat, 0.0) / float(n * n)
    return float(np.sqrt(var_mean)), int(lags)


def newey_west_se_slope(
    e: np.ndarray,
    *,
    maxlags: int | None = None,
    bandwidth: str = "newey_west",
) -> tuple[float, float, int]:
    """Zero-LAPACK OLS slope and Newey–West (1987) HAC standard error for ``e_t ~ 1 + t``."""
    arr = np.asarray(e, dtype=float).ravel()
    n = arr.size
    if n < 3:
        return float("nan"), float("nan"), 0
    t = np.arange(n, dtype=float)
    t_mean = 0.5 * float(n - 1)
    t_c = t - t_mean
    s_tt = float(np.dot(t_c, t_c))
    if s_tt <= 0.0:
        return float("nan"), float("nan"), 0
    e_mean = float(np.mean(arr))
    slope = float(np.dot(t_c, arr - e_mean) / s_tt)
    intercept = e_mean - slope * t_mean
    resid = arr - (intercept + slope * t)

    score = t_c * resid
    if maxlags is not None:
        lags = max(0, min(int(maxlags), n - 2))
    elif bandwidth == "andrews":
        lags = _andrews_bartlett_lags(score)
    elif bandwidth == "newey_west":
        lags = _default_hac_lags(n)
    else:
        raise ValueError(
            f"Unknown HAC bandwidth {bandwidth!r}; expected 'newey_west' or 'andrews'."
        )
    meat_11 = float(np.dot(score, score))
    for lag in range(1, lags + 1):
        w = 1.0 - float(lag) / float(lags + 1)
        meat_11 += 2.0 * w * float(np.dot(score[lag:], score[:-lag]))
    var_slope = (float(n) / float(n - 2)) * max(meat_11, 0.0) / (s_tt * s_tt)
    return slope, float(np.sqrt(var_slope)), int(lags)
