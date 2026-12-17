# src/normet/causal/prediagnostics.py
"""Pre-trend tests and Rambachan–Roth HonestDiD sensitivity bounds for SCM fits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..core.hac import low_frequency_slope
from ..utils.logging import get_logger
from ._common import (
    _att_noise_variance,
    _extract_synthetic_df,
    _welch_dof,
    newey_west_se_mean,
    newey_west_se_slope,
)

log = get_logger(__name__)

__all__ = ["HonestDiDResult", "PreTrend", "honest_did_bounds", "pre_trend_test"]

_DEFAULT_MIN_PERIODS = 5


@dataclass(frozen=True)
class PreTrend:
    """Pre-trend residual slope, RMSPE drift ratio, and traffic-light verdict."""

    slope: float
    p_slope: float
    rmpe_drift: float
    n_periods: int
    verdict: str
    se_slope: float = float("nan")
    se_type: str = "hac"
    hac_lags: int = 0
    dof: float = float("nan")
    p_drift: float = float("nan")

    def __str__(self) -> str:  # pragma: no cover
        return self.verdict


@dataclass(frozen=True)
class HonestDiDResult:
    """Rambachan & Roth (2023) sensitivity bounds for parallel-trend violations."""

    table: pd.DataFrame
    att: float
    se: float
    method: str
    ci_level: float
    breakdown_m: float
    breakdown_m_id: float
    reference_scale: float
    pre_slope: float
    n_pre: int
    n_post: int


def _insufficient(n: int, min_periods: int, se_type: str = "lowfreq") -> PreTrend:
    return PreTrend(
        slope=float("nan"),
        p_slope=float("nan"),
        rmpe_drift=float("nan"),
        n_periods=int(n),
        verdict=f"insufficient: {n} pre-period point{'s' if n != 1 else ''}, {min_periods} are needed for a trend test",
        se_slope=float("nan"),
        se_type=se_type,
        hac_lags=0,
    )


def _calendar_period_positions(index: pd.Index) -> np.ndarray:
    """Return period offsets from ``index[0]`` scaled by the median base time step."""
    n = len(index)
    if n <= 1 or not isinstance(index, pd.DatetimeIndex):
        return np.arange(n, dtype=float)
    ns = index.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    diffs = np.diff(ns)
    pos_diffs = diffs[diffs > 0]
    if pos_diffs.size == 0:
        return np.arange(n, dtype=float)
    step = float(np.median(pos_diffs))
    return (ns - ns[0]).astype(float) / step


def _regular_grid_interpolate(e_fin: np.ndarray, pos_fin: np.ndarray) -> np.ndarray:
    """Embed finite values onto integer period positions and linearly bridge internal gaps."""
    if e_fin.size <= 1:
        return e_fin
    steps = np.diff(pos_fin)
    if not bool(np.any(steps > 1.5)):
        return e_fin
    span = int(round(float(pos_fin[-1] - pos_fin[0]))) + 1
    if span <= e_fin.size or span > max(50_000, 20 * e_fin.size):
        return np.interp(np.linspace(pos_fin[0], pos_fin[-1], max(e_fin.size, 2)), pos_fin, e_fin)
    grid_x = np.arange(span, dtype=float) + float(pos_fin[0])
    return np.interp(grid_x, pos_fin, e_fin)


_DRIFT_DRAWS = 500
_DRIFT_SEED = 7_654_321


def _drift_p_value(e: np.ndarray, drift: float) -> float:
    """Share of AR(1) series like the gap whose drift ratio reaches ``drift``.

    The gap's lag-1 autocorrelation, Kendall-corrected for its downward bias on a
    short record (``phi + (1 + 3 phi) / n``) and held in ``[0, 0.97]``, drives
    ``_DRIFT_DRAWS`` simulated series of the gap's length. A fixed seed keeps the
    verdict reproducible.
    """
    n = e.size
    if n < 6 or not np.isfinite(drift):
        return float("nan")
    u = e - float(np.mean(e))
    den = float(np.dot(u[:-1], u[:-1]))
    phi = float(np.dot(u[1:], u[:-1])) / den if den > 0.0 else 0.0
    phi = float(np.clip(phi + (1.0 + 3.0 * phi) / n, 0.0, 0.97))
    z = np.random.default_rng(_DRIFT_SEED).standard_normal((_DRIFT_DRAWS, n))
    sim = np.empty_like(z)
    sim[:, 0] = z[:, 0] / np.sqrt(1.0 - phi * phi)
    for t in range(1, n):
        sim[:, t] = phi * sim[:, t - 1] + z[:, t]
    third = n // 3
    early = np.sqrt(np.mean(sim[:, : n - third] ** 2, axis=1))
    late = np.sqrt(np.mean(sim[:, n - third :] ** 2, axis=1))
    return float(np.mean(late / early >= drift))


def _rmpe_drift(e: np.ndarray) -> float:
    """RMSPE of the final third of ``e`` divided by that of the first two thirds."""
    n = e.size
    third = n // 3
    if third < 1:
        return float("nan")
    early = float(np.sqrt(np.mean(e[: n - third] ** 2)))
    late = float(np.sqrt(np.mean(e[n - third :] ** 2)))
    return (float("inf") if late > 0.0 else float("nan")) if early <= 0.0 else late / early


def pre_trend_test(
    scm_result: dict[str, Any] | pd.DataFrame,
    cutoff_date: str,
    *,
    alpha: float = 0.05,
    min_periods: int = _DEFAULT_MIN_PERIODS,
    se_type: str = "lowfreq",
    maxlags: int | None = None,
    backend: str | None = None,
) -> PreTrend:
    """Test whether pre-period SCM residuals exhibit a linear trend or late RMSPE drift.

    Parameters
    ----------
    backend : str, optional
        The estimator behind the fit. ``"sdid"`` (also recognised from the
        ``time_weights`` of an ``sdid`` result) gets a note instead of a
        verdict, see below.
    se_type : {"lowfreq", "hac", "ols"}
        The slope's standard error. ``"lowfreq"`` (default) reads the residual's
        long-run variance off its low-frequency cosine projections and refers the
        t statistic to ``t_q`` (:func:`normet.core.hac.low_frequency_slope`).
        ``"hac"`` is Newey-West with a plug-in bandwidth (``maxlags`` overrides
        it) and ``"ols"`` the classical standard error; both refer to
        ``t_{n-2}``.

    Notes
    -----
    The gap between a unit and its synthetic is autocorrelated: the weather,
    the season and the synthetic's own error persist from one period to the
    next. The classical standard error treats the residuals as independent. On
    AR(1) residuals of 27 points (a monthly pre-period of the bundled ULEZ
    design) a 5 % test then rejected 0.25 of the time at phi = 0.5, 0.41 at
    0.7 and 0.63 at 0.9, and Newey-West 0.21, 0.32 and 0.52. The low-frequency
    test rejected 0.072, 0.086 and 0.19; on 365 points, 0.055, 0.064 and
    0.117 (OLS 0.25-0.65). Its power to see a drift of one residual standard
    deviation across the pre-period is lower, 0.15 at phi = 0.7 on 27 points,
    but part of OLS's apparent power is its false alarms.

    On fitted synthetic controls the false alarms fell the same way:

    - AR(0.7) null panels: ``scm`` 0.27 -> 0.00, ``ascm`` 0.08 -> 0.00, ``sdid``
      0.63 -> 0.28;
    - the bundled NO2 panel, each site a placebo unit: ``scm`` 0.06-0.12 ->
      0.04-0.08, ``sdid`` 0.17-0.27 -> 0.03-0.08.

    The drift ratio ``rmpe_drift`` (the RMS gap of the pre period's last third
    over that of its first two thirds) is tested the same way. It is compared
    with its distribution in AR(1) series as persistent as the gap
    (``p_drift``), and the verdict says the fit deteriorates toward the cutoff
    at ``p_drift < alpha``. The former fixed threshold of 1.25 flagged 0.22 of
    trend-free white-noise gaps of 27 points and 0.27 at phi = 0.7 (0.002 and
    0.05 on 365 points); the test flagged 0.03-0.05 everywhere. Against a
    last third whose standard deviation is 1.5 times larger, it caught 0.23 at
    phi = 0.7 on 27 points (fixed threshold 0.64, most of it false alarms) and
    0.93 on 365 points (0.91).

    ``sdid`` does not assume a flat pre-period gap. Its unit weights are shrunk
    towards uniform, and its level is set by time weights on the periods whose
    donor outcomes match the post period's. A gap that wanders through the
    early pre period does not bias it, so the slope is reported with a note
    pointing to Placebo in time, not with ok or fail. On AR(0.7) null panels
    0.25 of ``sdid`` fits had a significant slope, yet their ATT error was no
    larger (mean squared 0.32 against 0.38 unflagged). Testing only the
    stretch the time weights cover did no better (0.41 against 0.36). Its own
    placebo in time read the error's size: fake-ATT RMSE 0.67 against 0.60,
    and 1.43-1.94 against 1.51-1.90 on the bundled NO2 panel's placebo sites,
    where the sites with the largest fake effects had 1.4-2.5 times the mean
    squared error of the rest.
    """
    se_mode = (se_type or "lowfreq").lower()
    if se_mode not in {"lowfreq", "hac", "ols"}:
        raise ValueError(f"se_type must be 'lowfreq', 'hac' or 'ols', got {se_type!r}")

    synth, _ = _extract_synthetic_df(scm_result, require_cols=("observed", "synthetic"))
    pre = synth[synth.index < pd.to_datetime(cutoff_date)]
    if pre.empty:
        return _insufficient(0, min_periods, se_mode)

    obs, syn = pre["observed"].to_numpy(dtype=float), pre["synthetic"].to_numpy(dtype=float)
    fin_mask = np.isfinite(obs) & np.isfinite(syn)
    e = (obs - syn)[fin_mask]
    n = int(e.size)
    if n < max(min_periods, 3):
        return _insufficient(n, min_periods, se_mode)
    pos_all = _calendar_period_positions(pre.index)
    pos_fin = pos_all[fin_mask]
    has_gaps = bool(n >= 2 and np.any(np.diff(pos_fin) > 1.5))

    dof = n - 2
    lags_used = 0
    if se_mode == "lowfreq":
        e_spec = _regular_grid_interpolate(e, pos_fin) if has_gaps else e
        slope, se_slope, dof_raw = low_frequency_slope(e_spec)
        dof = min(int(dof_raw), max(n - 2, 1)) if has_gaps else dof_raw
    elif se_mode == "hac":
        e_spec = _regular_grid_interpolate(e, pos_fin) if has_gaps else e
        slope, se_slope, lags_used = newey_west_se_slope(e_spec, maxlags=maxlags)
    else:
        lags_used = 0
        t_vec = pos_fin if has_gaps else np.arange(n, dtype=float)
        x = np.vstack([np.ones(n), t_vec]).T
        beta, _, _, _ = np.linalg.lstsq(x, e, rcond=None)
        s2 = float(np.sum((e - x @ beta) ** 2)) / dof
        t_c = t_vec - float(np.mean(t_vec))
        s_tt = float(np.dot(t_c, t_c))
        se_slope = float(np.sqrt(max(s2, 0.0) / s_tt)) if s_tt > 0.0 else float("nan")
        slope = float(beta[1])

    if se_slope > 0.0 and np.isfinite(se_slope):
        from scipy import stats

        p = float(2.0 * stats.t.sf(abs(float(slope) / se_slope), dof))
    elif np.isfinite(slope) and se_slope == 0.0:
        p = 0.0 if abs(slope) > 0.0 else 1.0
    else:
        p = float("nan")

    drift = _rmpe_drift(e)
    p_drift = _drift_p_value(e, drift)
    if not (np.isfinite(p) and np.isfinite(drift)):
        verdict = f"indeterminate: the test could not be computed (p={p:.3g}, drift={drift:.3g})"
    elif p < 0.01:
        verdict = f"fail: significant pre-trend (p={p:.3g}, drift={drift:.2f}) -- the pre-period was not parallel"
    elif p < alpha:
        verdict = f"caution: borderline pre-trend (p={p:.3g}, drift={drift:.2f})"
    elif np.isfinite(p_drift) and p_drift < alpha:
        verdict = f"caution: the pre-period fit deteriorates toward the cutoff (p={p:.3g}, drift={drift:.2f}, p_drift={p_drift:.3g})"
    else:
        verdict = f"ok: no significant pre-trend (p={p:.3g}, drift={drift:.2f})"

    is_sdid = (backend or "").lower() == "sdid" or (
        isinstance(scm_result, dict) and "time_weights" in scm_result
    )
    if is_sdid and not verdict.startswith("indeterminate"):
        verdict = (
            f"note: sdid does not assume a flat pre-period gap -- its time weights set the level "
            f"from the periods nearest the cutoff -- so this slope (p={p:.3g}, drift={drift:.2f}) "
            "does not test it; judge sdid by Placebo in time"
        )

    log.info("pre-trend (%s) on %d pre-period points: %s", se_mode, n, verdict)
    return PreTrend(
        slope=slope,
        p_slope=p,
        rmpe_drift=drift,
        n_periods=n,
        verdict=verdict,
        se_slope=se_slope,
        se_type=se_mode,
        hac_lags=int(lags_used),
        dof=float(dof),
        p_drift=p_drift,
    )


def _imbens_manski_cv(half_width: float, se: float, alpha: float, dof: float = np.inf) -> float:
    """Critical value solving ``F(c + 2*hw/se) - F(-c) == 1 - alpha``, ``F`` the t_dof cdf."""
    from scipy.optimize import brentq
    from scipy.stats import norm, t

    dist = norm if not np.isfinite(dof) else t(float(dof))
    z_one, z_two = float(dist.ppf(1.0 - alpha)), float(dist.ppf(1.0 - 0.5 * alpha))
    if not np.isfinite(se) or se <= 0.0 or half_width <= 0.0:
        return z_two
    delta = 2.0 * float(half_width) / float(se)
    if delta > 38.0:
        return z_one

    def _fn(c: float) -> float:
        return float(dist.cdf(c + delta) - dist.cdf(-c) - (1.0 - alpha))

    if _fn(z_one) >= 0.0:
        return z_one
    if _fn(z_two) <= 0.0:
        return z_two
    return float(brentq(_fn, z_one, z_two))


def honest_did_bounds(
    scm_result: dict[str, Any] | pd.DataFrame,
    cutoff_date: str,
    *,
    method: str = "relative_magnitude",
    m_grid: list[float] | np.ndarray | None = None,
    ci_level: float = 0.95,
    se: float | None = None,
    maxlags: int | None = None,
    horizon: int | None = None,
) -> HonestDiDResult:
    """Compute Rambachan & Roth (2023) sensitivity bounds with Imbens–Manski robust CIs.

    The ATT's standard error is ``conformal_effect_interval``'s when ``se`` is not
    given. It adds the post-period noise of the mean effect and the pre-period
    level error that every post-period effect inherits, each from its
    equal-weighted cosine long-run variance, with Welch-Satterthwaite degrees of
    freedom and t critical values. It uses held-out pre-period effects
    (``effect_holdout``) where the result has them. Under ``smoothness`` the
    centre also carries the pre-period slope forward, and its standard error
    adds that slope's low-frequency error times the distance carried. A given
    ``se`` is used with normal critical values, as before; ``maxlags`` asks for
    the former Newey-West standard error of the post-period mean with that many
    lags, used the same way.

    The former default was a Newey-West standard error of the post-period mean
    alone, with normal critical values. On null panels with AR(0.7) noise it
    left out the level error. The ``M = 0`` intervals, plain confidence
    intervals, then covered the truth less often than their nominal 95 %:
    0.68 / 0.62 / 0.59 for ``scm`` / ``ascm`` / ``sdid`` in the same construction
    ``conformal_effect_interval`` replaced.
    """
    method_eff = (method or "relative_magnitude").lower()
    if method_eff not in {"relative_magnitude", "level_magnitude", "smoothness"}:
        raise ValueError(
            f"method must be 'relative_magnitude', 'level_magnitude', or 'smoothness', got {method!r}"
        )
    if not (0.0 < float(ci_level) < 1.0):
        raise ValueError(f"ci_level must be in (0, 1), got {ci_level}")

    synth, _ = _extract_synthetic_df(scm_result, require_cols=("observed", "synthetic"))
    cutoff_ts = pd.to_datetime(cutoff_date)
    pre, post = synth[synth.index < cutoff_ts], synth[synth.index >= cutoff_ts]
    if horizon is not None:
        if int(horizon) < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")
        post = post.iloc[: int(horizon)]

    e_pre_raw = (pre["observed"] - pre["synthetic"]).to_numpy(dtype=float)
    fin_pre_mask = np.isfinite(e_pre_raw)
    e_pre = e_pre_raw[fin_pre_mask]
    pos_pre_all = _calendar_period_positions(pre.index)
    pos_pre = pos_pre_all[fin_pre_mask]
    has_pre_gaps = bool(e_pre.size >= 2 and np.any(np.diff(pos_pre) > 1.5))
    e_post = (post["observed"] - post["synthetic"]).to_numpy(dtype=float)
    e_post = e_post[np.isfinite(e_post)]
    n_pre, n_post = int(e_pre.size), int(e_post.size)
    if n_pre < 3:
        raise ValueError(f"Need at least 3 finite pre-period residuals, got {n_pre}.")
    if n_post < 1:
        raise ValueError("No finite post-period observations.")

    att = float(np.mean(e_post))
    e_level = e_pre
    if "effect_holdout" in synth.columns:
        held = synth.loc[synth.index < cutoff_ts, "effect_holdout"].to_numpy(dtype=float)
        held = held[np.isfinite(held)]
        if held.size >= 4:
            e_level = held
    var_parts: list[tuple[float, float]] = []
    if se is None and maxlags is not None and n_post >= 3:
        # an explicit lag count asks for the former Newey-West error of the post mean
        se = newey_west_se_mean(e_post, maxlags=maxlags)[0]
    if se is None:
        v1, v0, _lrv0, nu1, nu0 = _att_noise_variance(e_post, e_level)
        if np.isfinite(v1):
            var_parts = [(v1, float(nu1)), (v0 if np.isfinite(v0) else 0.0, float(nu0))]
        elif n_post >= 2:
            var_parts = [(float(np.var(e_post, ddof=1)) / n_post, float(n_post - 1))]
        else:
            var_parts = [(float(np.var(e_pre, ddof=1)), float(n_pre - 1))]
    else:
        se_given = float(se)

    pre_slope = bias_center = 0.0
    if method_eff == "relative_magnitude":
        step_gaps = np.maximum(1.0, np.diff(pos_pre)) if has_pre_gaps else np.ones(n_pre - 1)
        ref = float(np.max(np.abs(np.diff(e_pre)) / step_gaps))
        hw_per_m, default_grid = 0.5 * float(n_post + 1) * ref, [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
    elif method_eff == "level_magnitude":
        ref = float(np.max(np.abs(e_pre)))
        hw_per_m, default_grid = ref, [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
    else:
        t_raw = pos_pre if has_pre_gaps else np.arange(n_pre, dtype=float)
        t_mean = float(np.mean(t_raw))
        t_c = t_raw - t_mean
        s_tt = float(np.dot(t_c, t_c))
        pre_mean = float(np.mean(e_pre))
        pre_slope = float(np.dot(t_c, e_pre - pre_mean) / s_tt) if s_tt > 0 else 0.0
        # Under smoothness the bias is the pre-period gap's line carried on:
        # centred at t_mean, the post period starts after pre's calendar span.
        pre_end_pos = (
            float(pos_pre_all[-1]) if (has_pre_gaps and pos_pre_all.size) else float(n_pre - 1)
        )
        reach = (pre_end_pos - t_mean) + 0.5 * float(n_post + 1)
        bias_center = pre_mean + pre_slope * reach
        if se is None:
            e_spec = _regular_grid_interpolate(e_pre, pos_pre) if has_pre_gaps else e_pre
            _, se_slope, q = low_frequency_slope(e_spec)
            if np.isfinite(se_slope) and q > 0:
                var_parts.append(((reach * se_slope) ** 2, float(min(int(q), max(n_pre - 2, 1)))))
        hw_per_m = float((n_post + 1) * (n_post + 2)) / 6.0
        e_diff_src = _regular_grid_interpolate(e_pre, pos_pre) if has_pre_gaps else e_pre
        diffs = np.diff(e_diff_src, n=2) if e_diff_src.size >= 4 else np.diff(e_diff_src)
        ref = float(np.std(diffs, ddof=1 if diffs.size >= 2 else 0))
        default_grid = (
            [0.0, 0.1 * ref, 0.25 * ref, 0.5 * ref, 1.0 * ref, 2.0 * ref]
            if (ref > 0.0 and np.isfinite(ref))
            else [0.0, 0.01, 0.05, 0.1, 0.25, 0.5]
        )

    if se is None:
        se_eff = float(np.sqrt(sum(v for v, _ in var_parts)))
        dof = _welch_dof(var_parts)
    else:
        se_eff, dof = se_given, float("inf")
    if not np.isfinite(se_eff) or se_eff < 0.0:
        se_eff = 0.0

    grid_arr = np.asarray(default_grid if m_grid is None else list(m_grid), dtype=float)
    if np.any(grid_arr < 0.0) or not np.all(np.isfinite(grid_arr)):
        raise ValueError("All values in m_grid must be finite and non-negative.")

    alpha, center = 1.0 - float(ci_level), att - bias_center
    rows = []
    for m_val in grid_arr:
        hw = float(m_val) * hw_per_m
        id_lo, id_hi = center - hw, center + hw
        c_im = _imbens_manski_cv(hw, se_eff, alpha, dof)
        ci_lo, ci_hi = id_lo - c_im * se_eff, id_hi + c_im * se_eff
        rows.append(
            {
                "M": float(m_val),
                "id_low": float(id_lo),
                "id_high": float(id_hi),
                "ci_low": float(ci_lo),
                "ci_high": float(ci_hi),
                "contains_zero_id": bool(id_lo <= 0.0 <= id_hi),
                "contains_zero_ci": bool(ci_lo <= 0.0 <= ci_hi),
            }
        )

    breakdown_id = (
        0.0
        if abs(center) == 0.0
        else (float("inf") if hw_per_m <= 0.0 else float(abs(center) / hw_per_m))
    )
    if abs(center) <= _imbens_manski_cv(0.0, se_eff, alpha, dof) * se_eff:
        breakdown_ci = 0.0
    elif hw_per_m <= 0.0:
        breakdown_ci = float("inf")
    else:
        from scipy.optimize import brentq

        def _margin(m_val: float) -> float:
            hw = float(m_val) * hw_per_m
            return hw + _imbens_manski_cv(hw, se_eff, alpha, dof) * se_eff - abs(center)

        breakdown_ci = float(brentq(_margin, 0.0, abs(center) / hw_per_m + 1.0))

    return HonestDiDResult(
        table=pd.DataFrame(rows),
        att=att,
        se=se_eff,
        method=method_eff,
        ci_level=float(ci_level),
        breakdown_m=breakdown_ci,
        breakdown_m_id=breakdown_id,
        reference_scale=ref,
        pre_slope=pre_slope,
        n_pre=n_pre,
        n_post=n_post,
    )
