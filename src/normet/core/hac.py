"""Shared zero-LAPACK Newey-West / Andrews HAC variance estimators."""

from __future__ import annotations

import numpy as np

__all__ = [
    "_andrews_bartlett_lags",
    "_default_hac_lags",
    "newey_west_se_mean",
    "newey_west_se_slope",
]


def _default_hac_lags(n: int) -> int:
    """Newey-West (1994) plug-in lag truncation ``floor(4*(n/100)^(2/9))``."""
    return (
        0
        if n <= 2
        else min(max(0, int(n) - 2), int(np.floor(4.0 * (float(n) / 100.0) ** (2.0 / 9.0))))
    )


def _andrews_bartlett_lags(u: np.ndarray) -> int:
    """Andrews (1991) AR(1) plug-in optimal bandwidth for the Bartlett kernel.

    ``S_T = 1.1447 * (alpha(1) * n)^(1/3)`` with, for one AR(1) series (Andrews
    1991, eq. 6.4; ``sandwich::bwAndrews``),
    ``alpha(1) = 4 rho^2 / ((1 - rho)^2 (1 + rho)^2)``: the ``(1 - rho)^6 (1 + rho)^2``
    denominator over the ``sigma^4 / (1 - rho)^4`` normaliser. Dropping the
    ``(1 + rho)^2`` overstates the bandwidth by ``(1 + rho)^(2/3)`` for positive
    ``rho`` (x1.53 at 0.9) and understates it for negative ``rho``. Floored at the
    Newey-West rule and capped at ``min(n - 2, max(nw, n // 4))``.
    """
    n = u.size
    if n <= 3:
        return 0
    nw = _default_hac_lags(n)
    denom = float(np.dot(u[:-1], u[:-1]))
    if denom <= 0.0:
        return nw
    rho = float(np.clip(float(np.dot(u[1:], u[:-1])) / denom, -0.97, 0.97))
    alpha1 = (4.0 * rho * rho) / ((1.0 - rho) ** 2 * (1.0 + rho) ** 2)
    s_t = int(np.floor(1.1447 * (alpha1 * float(n)) ** (1.0 / 3.0)))
    return int(min(min(n - 2, max(nw, n // 4)), max(nw, s_t)))


def _bartlett_meat(u: np.ndarray, maxlags: int | None, bandwidth: str) -> tuple[float, int]:
    n = u.size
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
        meat += 2.0 * (1.0 - float(lag) / float(lags + 1)) * float(np.dot(u[lag:], u[:-lag]))
    return max(meat, 0.0), int(lags)


def newey_west_se_mean(
    x: np.ndarray, *, maxlags: int | None = None, bandwidth: str = "newey_west"
) -> tuple[float, int]:
    """Zero-LAPACK Newey-West (1987) HAC standard error of the sample mean."""
    arr = np.asarray(x, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n < 2:
        return float("nan"), 0
    meat, lags = _bartlett_meat(arr - float(np.mean(arr)), maxlags, bandwidth)
    return float(np.sqrt((float(n) / float(n - 1)) * meat / float(n * n))), lags


def newey_west_se_slope(
    e: np.ndarray,
    *,
    maxlags: int | None = None,
    bandwidth: str = "newey_west",
    days: np.ndarray | None = None,
) -> tuple[float, float, int]:
    """OLS slope and Bartlett HAC SE, optionally per elapsed calendar day.

    With day offsets, kernel lags measure calendar days, including gaps.
    """
    arr = np.asarray(e, dtype=float).ravel()
    n = arr.size
    if n < 3:
        return float("nan"), float("nan"), 0
    t = np.arange(n, dtype=float) if days is None else np.asarray(days, dtype=float)
    if days is not None and (
        t.shape != arr.shape or not np.all(np.diff(t) > 0) or not np.all(t == np.floor(t))
    ):
        raise ValueError("days must contain increasing integer day offsets, one per observation")
    t_mean = float(np.mean(t))
    t_c = t - t_mean
    s_tt = float(np.dot(t_c, t_c))
    if s_tt <= 0.0:
        return float("nan"), float("nan"), 0
    e_mean = float(np.mean(arr))
    slope = float(np.dot(t_c, arr - e_mean) / s_tt)
    resid = arr - ((e_mean - slope * t_mean) + slope * t)
    scores = t_c * resid
    if days is not None:
        # Missing calendar days contribute no score and never become adjacent.
        positions = (t - t[0]).astype(int)
        calendar_scores = np.zeros(positions[-1] + 1)
        calendar_scores[positions] = scores
        scores = calendar_scores
    meat, lags = _bartlett_meat(scores, maxlags, bandwidth)
    return slope, float(np.sqrt((float(n) / float(n - 2)) * meat / (s_tt * s_tt))), lags
