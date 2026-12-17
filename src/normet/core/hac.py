"""Shared zero-LAPACK Newey-West / Andrews HAC variance estimators."""

from __future__ import annotations

import numpy as np

__all__ = [
    "_andrews_bartlett_lags",
    "_default_hac_lags",
    "ewc_lrv",
    "low_frequency_slope",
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


def ewc_lrv(
    x: np.ndarray, *, nu: int | None = None, days: np.ndarray | None = None
) -> tuple[float, int]:
    """Equal-weighted cosine long-run variance and its degrees of freedom.

    ``LRV = (1/nu) sum_{j=1..nu} Lambda_j^2`` with
    ``Lambda_j = sqrt(2/T) sum_t x_t cos(pi j (t + 1/2) / T)``: the projections
    of the series on its ``nu`` lowest cosines, each an approximately independent
    ``N(0, LRV)`` draw, so ``nu * LRV_hat / LRV ~ chi2_nu`` and the t statistic
    of the mean is ``t_nu`` (Mueller 2004; Lazarus, Lewis, Stock & Watson 2018,
    whose rule ``nu = floor(0.4 T^(2/3))`` is the default). A Bartlett estimate
    with a plug-in bandwidth instead pairs a downward-biased variance with a
    normal critical value, and on persistent series the two errors compound.
    The cosines are orthogonal to the constant, so the mean needs no removal on
    a contiguous grid (computed by a type-II DCT in ``O(T log T)``). When
    increasing ``days`` offsets contain gaps, observations keep their true grid
    positions and the restricted cosines are re-centred and QR-orthonormalised
    against the constant.
    """
    from scipy.fft import dct

    raw = np.asarray(x, dtype=float).ravel()
    mask = np.isfinite(raw)
    arr = raw[mask]
    n = arr.size
    if n < 4:
        return float("nan"), 0
    k = int(nu) if nu is not None else int(np.floor(0.4 * float(n) ** (2.0 / 3.0)))
    k = max(1, min(k, n - 1))
    if days is not None:
        t_raw = np.asarray(days, dtype=float).ravel()
        if t_raw.shape == raw.shape and t_raw.shape != arr.shape:
            t_raw = t_raw[mask]
        if (
            t_raw.shape != arr.shape
            or not np.all(np.isfinite(t_raw))
            or not np.all(np.diff(t_raw) > 0)
        ):
            raise ValueError("days must contain strictly increasing finite time offsets")
        if not (np.all(t_raw == np.floor(t_raw)) and n == int(t_raw[-1] - t_raw[0]) + 1):
            k_g = min(k, n - 2)
            t = t_raw - float(t_raw[0])
            t_span = float(t[-1] + 1.0)
            C = np.cos(np.pi * np.outer(t + 0.5, np.arange(1, k_g + 1)) / t_span)
            C = C - np.mean(C, axis=0, keepdims=True)
            basis, r_mat = np.linalg.qr(C)
            if r_mat.ndim == 2:
                keep = np.abs(np.diag(r_mat)) > 1e-10
                if not np.any(keep):
                    return float("nan"), 0
                basis = basis[:, keep]
            proj = basis.T @ (arr - float(np.mean(arr)))
            return float(np.mean(proj * proj)), int(basis.shape[1])
    # scipy's DCT-II is y_j = 2 sum_t x_t cos(pi j (2t + 1) / (2n))
    proj = np.sqrt(2.0 / n) * 0.5 * dct(arr, type=2)[1 : k + 1]
    return float(np.mean(proj * proj)), k


def low_frequency_slope(
    e: np.ndarray,
    *,
    q: int | None = None,
    days: np.ndarray | None = None,
) -> tuple[float, float, int]:
    """OLS slope of ``e_t ~ 1 + t``, its low-frequency standard error, and the t degrees of freedom.

    A slope is a low-frequency quantity: its error is set by the residual's
    spectrum near zero, which a persistent series concentrates there. The
    series is projected on its unit trend direction and on ``q`` cosines
    orthogonalised against the constant and the trend. Under weak dependence
    these ``q + 1`` coordinates are about independent ``N(0, omega^2)``, with
    ``omega^2`` the long-run variance. So ``slope / se`` is ``t_q`` under no
    trend (Mueller 2004; Mueller & Watson 2008); ``q`` defaults to
    ``floor(0.4 n^(2/3))`` as in Lazarus, Lewis, Stock & Watson (2018), at
    least 2 and at most ``n - 3``.

    When ``e`` contains ``NaN`` gaps (or explicit increasing ``days`` offsets are
    provided), observations keep their true elapsed grid positions rather than
    being compacted onto ``0..n-1``, and the restricted low-frequency cosines are
    re-centred and QR-orthonormalised against ``(1, t)``.
    """
    raw = np.asarray(e, dtype=float).ravel()
    mask = np.isfinite(raw)
    arr = raw[mask]
    n = arr.size
    if n < 5:
        return float("nan"), float("nan"), 0

    if days is not None:
        t_raw = np.asarray(days, dtype=float).ravel()
        if t_raw.shape == raw.shape and t_raw.shape != arr.shape:
            t_raw = t_raw[mask]
        if (
            t_raw.shape != arr.shape
            or not np.all(np.isfinite(t_raw))
            or not np.all(np.diff(t_raw) > 0)
        ):
            raise ValueError("days must contain strictly increasing finite time offsets")
        t = t_raw - float(t_raw[0])
        t_span = float(t[-1] + 1.0)
        has_gaps = True
    elif not bool(np.all(mask)):
        pos = np.flatnonzero(mask).astype(float)
        t = pos - float(pos[0])
        t_span = float(t[-1] + 1.0)
        has_gaps = True
    else:
        t = np.arange(n, dtype=float)
        t_span = float(n)
        has_gaps = False

    k = int(q) if q is not None else max(2, int(np.floor(0.4 * float(n) ** (2.0 / 3.0))))
    k = max(1, min(k, n - 3))
    tau = t - float(np.mean(t))
    norm = float(np.sqrt(np.dot(tau, tau)))
    if norm <= 0.0:
        return float("nan"), float("nan"), 0
    tau /= norm
    C = np.cos(np.pi * np.outer(t + 0.5, np.arange(1, k + 1)) / t_span)
    if has_gaps:
        arr_use = arr - float(np.mean(arr))
        C = C - np.mean(C, axis=0, keepdims=True)
    else:
        arr_use = arr
    C -= np.outer(tau, tau @ C)
    basis, r_mat = np.linalg.qr(C)
    if has_gaps and r_mat.ndim == 2:
        keep = np.abs(np.diag(r_mat)) > 1e-10
        if not np.any(keep):
            return float("nan"), float("nan"), 0
        basis = basis[:, keep]
    slope = float(np.dot(tau, arr_use)) / norm
    se = float(np.sqrt(np.mean((basis.T @ arr_use) ** 2))) / norm
    return slope, se, int(basis.shape[1])
