# src/normet/analysis/trend.py
"""Trend testing (Mann-Kendall), Theil-Sen slopes, block-bootstrap inference, and trend-break detection."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd

from ..core.exceptions import ConfigError, DataError
from ..utils.logging import get_logger

log = get_logger(__name__)

__all__ = [
    "TrendTest",
    "TrendSlope",
    "TrendResult",
    "TrendBreaks",
    "mann_kendall",
    "theil_sen",
    "trend",
    "detect_trend_breaks",
    "infer_seasonal_period",
]

_THEIL_SEN_LARGE = 4_000


def require_scipy_stats() -> Any:
    """Lazy-import ``scipy.stats`` so package startup stays fast."""
    from scipy import stats  # noqa: PLC0415

    return stats


def _fmt_index(value: Any) -> str:
    return value.strftime("%Y-%m-%d %H:%M") if isinstance(value, pd.Timestamp) else str(value)


@dataclass(frozen=True)
class TrendTest:
    """Result of a Mann-Kendall trend test."""

    S: int
    var_S: float
    z: float
    p: float
    n: int
    seasonal: bool = False
    n_periods: int | None = None

    @property
    def direction(self) -> str:
        if self.p < 0.05 and self.S > 0:
            return "increasing"
        if self.p < 0.05 and self.S < 0:
            return "decreasing"
        return "none"


@dataclass(frozen=True)
class TrendSlope:
    """Theil-Sen slope against time (per day for datetime indices, else per step)."""

    slope: float
    ci_low: float
    ci_high: float
    n: int
    time_unit: str = "step"
    slope_per_year: float | None = None
    ci_low_per_year: float | None = None
    ci_high_per_year: float | None = None
    seasonal_period: int | None = None


@dataclass
class TrendResult:
    """Combined Mann-Kendall, Theil-Sen, AR(1) diagnostic, and optional block-bootstrap result."""

    name: str
    n: int
    n_dropped: int
    test: TrendTest
    slope: TrendSlope
    ar1_acf: float
    ar1_p: float
    ar_autocorrelated: bool
    boot_slope_se: float | None = None
    boot_ci_low: float | None = None
    boot_ci_high: float | None = None
    p_wald_boot: float | None = None
    block_length: int | None = None
    n_bootstrap: int | None = None
    notes: list[str] = field(default_factory=list)

    def summary(self) -> pd.DataFrame:
        """Tidy two-column summary (``metric``, ``value``)."""
        is_day = self.slope.time_unit == "day"
        rows: list[tuple[str, Any]] = [
            ("n", self.n),
            ("n_missing_dropped", self.n_dropped),
            ("MK_S", self.test.S),
            ("MK_z", round(self.test.z, 3)),
            ("MK_p_two_sided", round(self.test.p, 5)),
            ("direction", self.test.direction),
            *(
                [("slope_estimator", f"seasonal Kendall ({self.slope.seasonal_period} slots)")]
                if self.slope.seasonal_period is not None
                else []
            ),
            ("slope_per_day" if is_day else "slope_per_step", self.slope.slope),
            (
                "slope_95ci",
                f"[{self.slope.ci_low:.4g}, {self.slope.ci_high:.4g}]"
                + (" /day" if is_day else " /step"),
            ),
            ("ar1_residual_acf", round(self.ar1_acf, 3)),
            ("ar1_p", round(self.ar1_p, 5)),
        ]
        if self.ar_autocorrelated:
            rows += [
                (
                    "bootstrap_SE",
                    None if self.boot_slope_se is None else round(self.boot_slope_se, 4),
                ),
                (
                    "bootstrap_95ci",
                    None
                    if self.boot_ci_low is None
                    else f"[{self.boot_ci_low:.4g}, {self.boot_ci_high:.4g}]",
                ),
                (
                    "p_wald_block_bootstrap",
                    None if self.p_wald_boot is None else round(self.p_wald_boot, 5),
                ),
                ("block_length", self.block_length),
                ("n_bootstrap", self.n_bootstrap),
            ]
        return pd.DataFrame(rows, columns=["metric", "value"])

    def __str__(self) -> str:
        s = self.slope
        unit = "u/m3/day" if s.time_unit == "day" else "u/step"
        line = (
            f"{self.name}: n={self.n}"
            + (f" (dropped {self.n_dropped} missing)" if self.n_dropped else "")
            + f" | MK p={self.test.p:.3g} ({self.test.direction})"
            + f" | slope {s.slope:.4g} {unit} | 95% CI [{s.ci_low:.4g}, {s.ci_high:.4g}]"
        )
        if self.ar_autocorrelated:
            if self.boot_slope_se is not None and self.p_wald_boot is not None:
                line += f" | AR(1) acf={self.ar1_acf:.2f} -> block bootstrap: SE={self.boot_slope_se:.4g}, p={self.p_wald_boot:.3g}"
            else:
                line += (
                    f" | AR(1) acf={self.ar1_acf:.2f} -> block bootstrap unavailable (see notes)"
                )
        return line


@dataclass
class TrendBreaks:
    """Piecewise (segmented) trend test result with BIC + block-bootstrap gating."""

    name: str
    n: int
    n_dropped: int
    time_unit: str
    starts: list[Any]
    ends: list[Any]
    segments: list[TrendSlope]
    n_segments: int
    best_break: Any | None = None
    best_split_pct: float = 0.0
    sse_single: float | None = None
    sse_segmented: float | None = None
    improvement_pct: float | None = None
    bic_single: float | None = None
    bic_segmented: float | None = None
    p_value: float | None = None
    significant: bool = False
    alpha: float = 0.05
    max_segments: int = 2
    min_segment: int | None = None
    block_length: int | None = None
    n_bootstrap: int | None = None
    seasonal: str | None = None
    fitted_ols: pd.Series | None = field(default=None, repr=False)
    fitted_theil_sen: pd.Series | None = field(default=None, repr=False)
    ols_slopes: list[float] = field(default_factory=list)
    boundary_constrained: bool = False
    notes: list[str] = field(default_factory=list)

    def summary(self) -> pd.DataFrame:
        """One row per segment (start, end, n, explicit slope units, CI, OLS slope, boundary flag)."""
        per_year = self.time_unit == "day"
        rows = []
        for idx_s, (seg, start, end) in enumerate(
            zip(self.segments, self.starts, self.ends, strict=True)
        ):
            at_min = (
                self.min_segment is not None and self.n_segments > 1 and seg.n <= self.min_segment
            )
            row: dict[str, Any] = {
                "start": start,
                "end": end,
                "n": seg.n,
                "time_unit": self.time_unit,
                "slope": seg.slope,
                "ci_low": seg.ci_low,
                "ci_high": seg.ci_high,
                "at_min_segment": bool(at_min),
            }
            if idx_s < len(self.ols_slopes):
                row["ols_slope"] = self.ols_slopes[idx_s]
            if per_year and seg.slope_per_year is not None:
                row.update(
                    {
                        "slope_per_day": seg.slope,
                        "slope_per_year": seg.slope_per_year,
                        "ci_low_per_year": seg.ci_low_per_year,
                        "ci_high_per_year": seg.ci_high_per_year,
                    }
                )
            rows.append(row)
        return pd.DataFrame(rows)

    def __str__(self) -> str:
        unit = "u/m3/day" if self.time_unit == "day" else "u/step"
        line = f"{self.name}: n={self.n}" + (
            f" (dropped {self.n_dropped} missing)" if self.n_dropped else ""
        )
        if self.n_segments > 1:
            line += f" | {self.n_segments} segments | break at {_fmt_index(self.best_break)} | SSE -{self.improvement_pct:.1f}%"
            for i, seg in enumerate(self.segments, 1):
                line += f" | seg{i} slope {seg.slope:.3g} {unit}"
            line += f" | p={self.p_value:.3g}" + (
                "" if self.significant else " (no break; single regime reported)"
            )
        else:
            seg = self.segments[0]
            line += f" | 1 segment | slope {seg.slope:.3g} {unit} | 95% CI [{seg.ci_low:.3g}, {seg.ci_high:.3g}]"
            if self.best_break is not None:
                ptxt = f", p={self.p_value:.3g}" if self.p_value is not None else ""
                line += f" | best cut at {_fmt_index(self.best_break)} (SSE {self.best_split_pct:.1f}% lower{ptxt}) -- not reported as a break"
        return line


def _to_series(series: pd.Series | pd.DataFrame, value_col: str | None) -> tuple[pd.Series, bool]:
    if isinstance(series, pd.DataFrame):
        if value_col is None:
            raise ValueError("`value_col` is required when passing a DataFrame.")
        if value_col not in series.columns:
            raise ValueError(f"Column '{value_col}' not in DataFrame.")
        s = series[value_col]
    else:
        s = series
    idx = s.index
    positional = not isinstance(idx, pd.DatetimeIndex) and (
        isinstance(idx, pd.RangeIndex) or pd.api.types.is_numeric_dtype(idx.dtype)
    )
    s = s.astype(float)
    if not positional:
        s = s.copy()
        if not isinstance(idx, pd.DatetimeIndex):
            s.index = pd.DatetimeIndex(s.index)
        if s.index.hasnans:
            s = s[~pd.isna(s.index)]
    return s.sort_index(), positional


def _finite_values(s: pd.Series) -> pd.Series:
    return s[np.isfinite(s.to_numpy())]


def _time_grid(s: pd.Series, x: pd.Series, positional: bool) -> np.ndarray:
    if not positional:
        assert isinstance(x.index, pd.DatetimeIndex)
        return np.asarray(
            x.index.to_numpy(dtype="datetime64[ns]").astype("int64") / (10**9 * 86400),
            dtype=float,
        )
    finite = np.isfinite(s.to_numpy())
    assert int(finite.sum()) == x.size
    return np.asarray(s.index, dtype=float)[finite]


def _median_index_days(s: pd.Series, is_dt: bool) -> float | None:
    if not is_dt or len(s) < 2:
        return None
    deltas = np.diff(s.index.to_numpy("datetime64[ns]").astype("int64"))
    deltas = deltas[deltas > 0]
    if deltas.size == 0:
        return None
    med = float(np.median(deltas)) / (10**9 * 86400)
    return med if med > 0 else None


def _has_time_spacing(s: pd.Series, is_dt: bool) -> bool:
    return _median_index_days(s, is_dt) is not None


def _s_statistic(group: np.ndarray) -> int:
    """Mann-Kendall S = sum_{i<j} sign(y_j - y_i), using Safe-Rust when available."""
    n = group.size
    if n < 2:
        return 0
    from ..core.rust_accel import load_rust

    if (rs := load_rust()) is not None:
        return int(rs.mann_kendall_s(np.ascontiguousarray(group, dtype=np.float64))[0])
    total, chunk = 0, max(1, int(2_000_000 // n))
    for i in range(0, n, chunk):
        d = group[i + 1 : n] - group[i : i + chunk, None]
        rows, cols = d.shape
        total += int(np.sign(d[np.arange(cols)[None, :] >= np.arange(rows)[:, None]]).sum())
    return total


def _tie_correction(counts: pd.Series) -> int:
    t = counts[counts > 1].to_numpy(dtype=np.float64)
    return 0 if t.size == 0 else int(np.sum(t * (t - 1) * (2 * t + 5)))


def _grid_positions(s: pd.Series) -> np.ndarray:
    """Each value's step on the record's time grid, gaps counted rather than closed up.

    On a fixed-step grid (hourly, daily, an integer index) the step is the time
    itself, so a missing value or a missing row leaves every later value in its
    own slot. A calendar step (monthly: 28-31 days) is not a fixed length; there
    the row position is used, which still counts a missing value as a step.
    """
    idx = s.index
    if len(s) >= 2:
        t = (
            idx.to_numpy(dtype="datetime64[ns]").astype(np.int64)
            if isinstance(idx, pd.DatetimeIndex)
            else (
                np.asarray(idx, dtype=np.int64)
                if pd.api.types.is_integer_dtype(idx.dtype)
                else None
            )
        )
        if t is not None:
            d = np.diff(t)
            step = int(d[d > 0].min()) if (d > 0).any() else 0
            if step > 0 and not np.any((t - t[0]) % step):
                return (t - t[0]) // step
    return np.arange(len(s))


def infer_seasonal_period(index: pd.Index, n_observed: int | None = None) -> int | None:
    """The cycle a record's step implies: 24 h a day (or 48 half-hours), 7 days a week, 12 months a year.

    ``None`` when the index is not dated, the step is a year or more, or there are
    fewer than 15 observed values -- a record the seasonal test cannot use.
    """
    if (
        not isinstance(index, pd.DatetimeIndex)
        or len(index) < 2
        or (n_observed if n_observed is not None else len(index)) < 15
    ):
        return None
    med = pd.Series(index).diff().median()
    if pd.isna(med) or med <= pd.Timedelta(0):
        return None
    sec = float(med.total_seconds())
    if sec <= 86400 * 0.25:
        return max(2, int(round(86400 / sec)))
    if sec <= 86400 * 1.5:
        return 7
    return 12 if sec <= 45 * 86400 else None


def _resolve_seasonal_period(s: pd.Series, seasonal_period: int | str | None) -> int | None:
    if isinstance(seasonal_period, str):
        if seasonal_period.strip().lower() != "auto":
            raise ConfigError(
                f"seasonal_period is an integer, 'auto' or None, got {seasonal_period!r}."
            )
        return infer_seasonal_period(s.index, int(np.isfinite(s.to_numpy()).sum()))
    return None if seasonal_period is None else int(seasonal_period)


def mann_kendall(
    series: pd.Series | pd.DataFrame,
    *,
    value_col: str | None = None,
    seasonal_period: int | str | None = None,
) -> TrendTest:
    """Classical or seasonal (Hirsch, Slack & Smith 1982) Mann-Kendall test with tie correction.

    The seasonal test compares each value only with the values in its own slot of
    the cycle (hour 14 with hour 14), slots read off the time grid so that a gap
    does not shift what follows it. Its variance is the sum of each slot's, so the
    slots need not hold equal counts.
    """
    s, _ = _to_series(series, value_col)
    x = _finite_values(s)
    if x.size < 8:
        raise DataError(f"mann_kendall needs at least 8 observed values, got {x.size}.")

    if (period_or_none := _resolve_seasonal_period(s, seasonal_period)) is not None:
        period = period_or_none
        if period < 2:
            raise DataError(f"seasonal_period must be >= 2, got {period}.")
        vals = s.to_numpy(dtype=float)
        finite, slot = np.isfinite(vals), _grid_positions(s) % period
        groups = [vals[finite & (slot == m)] for m in range(period)]
        S = sum(map(_s_statistic, groups))
        var_S = (
            float(
                sum(
                    g.size * (g.size - 1) * (2 * g.size + 5)
                    - _tie_correction(pd.Series(g).value_counts())
                    for g in groups
                )
            )
            / 18.0
        )
        n_periods_out: int | None = period
    else:
        S = _s_statistic(x.to_numpy())
        var_S = (
            float(x.size * (x.size - 1) * (2 * x.size + 5)) - _tie_correction(x.value_counts())
        ) / 18.0
        n_periods_out = None

    if var_S <= 0:
        return TrendTest(
            S=0,
            var_S=0.0,
            z=0.0,
            p=1.0,
            n=x.size,
            seasonal=n_periods_out is not None,
            n_periods=n_periods_out,
        )
    z = (S - 1) / np.sqrt(var_S) if S > 0 else ((S + 1) / np.sqrt(var_S) if S < 0 else 0.0)
    return TrendTest(
        S=int(S),
        var_S=var_S,
        z=float(z),
        p=float(2.0 * (1.0 - NormalDist().cdf(abs(z)))),
        n=x.size,
        seasonal=n_periods_out is not None,
        n_periods=n_periods_out,
    )


def _theil_sen_large(x: np.ndarray, y: np.ndarray, stats: Any) -> tuple[float, float, float]:
    """Memory-bounded exact Theil-Sen slope and Sen (1968) 95% interval matching scipy."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.size > 1 and not bool(np.all(x[1:] >= x[:-1])):
        order = np.argsort(x, kind="stable")
        x, y = x[order], y[order]
    n = x.size
    earlier = np.searchsorted(x, x, side="left")
    m = int(earlier.sum())
    if m == 0:
        warnings.warn("All `x` coordinates are identical.", RuntimeWarning, stacklevel=3)
        return float("nan"), float("nan"), float("nan")
    slopes = np.empty(m)
    pos = 0
    for j in range(1, n):
        if k := int(earlier[j]):
            slopes[pos : pos + k] = (y[j] - y[:k]) / (x[j] - x[:k])
            pos += k
    _, nx = np.unique(x, return_counts=True)
    _, ny = np.unique(y, return_counts=True)
    sigsq = (
        n * (n - 1) * (2 * n + 5)
        - sum(int(k) * (int(k) - 1) * (2 * int(k) + 5) for k in nx)
        - sum(int(k) * (int(k) - 1) * (2 * int(k) + 5) for k in ny)
    ) / 18.0
    z, sigma = float(stats.norm.ppf(0.025)), float(np.sqrt(max(sigsq, 0.0)))
    ru = min(int(np.round((m - z * sigma) / 2.0)), m - 1)
    rl = max(int(np.round((m + z * sigma) / 2.0)) - 1, 0)
    mid_lo, mid_hi = (m - 1) // 2, m // 2
    slopes.partition(sorted({mid_lo, mid_hi, rl, ru}))
    slope = float(slopes[mid_hi]) if m % 2 else float(slopes[mid_lo] + slopes[mid_hi]) / 2.0
    return slope, float(slopes[rl]), float(slopes[ru])


_SEASONAL_SEN_MAX_PAIRS = 50_000_000


def _seasonal_theil_sen(
    xtime: np.ndarray, y: np.ndarray, slot: np.ndarray, period: int, stats: Any
) -> tuple[float, float, float] | None:
    """Seasonal Kendall slope (Hirsch, Slack & Smith 1982) and its Sen interval.

    The median of the slopes between values in the same slot of the cycle only,
    so the cycle never enters a slope: a record that starts or ends part-way
    through a cycle does not tilt it. The interval ranks those slopes with the
    seasonal Mann-Kendall variance (the sum of each slot's), as
    :func:`_theil_sen_large` does with the classical one. ``None`` when the
    slopes would not fit in memory (over ``_SEASONAL_SEN_MAX_PAIRS``).
    """
    sizes = np.bincount(slot, minlength=period).astype(np.float64)
    n_within_pairs = float(np.sum(sizes * (sizes - 1.0) / 2.0))
    if n_within_pairs > _SEASONAL_SEN_MAX_PAIRS:
        log.info(
            "Within-season pair count (%.0f) exceeds %d; falling back to classical Theil-Sen slope.",
            n_within_pairs,
            _SEASONAL_SEN_MAX_PAIRS,
        )
        return None
    parts: list[np.ndarray] = []
    sigsq = 0.0
    for m in range(period):
        sel = slot == m
        xg, yg = xtime[sel], y[sel]
        n = xg.size
        if n < 2:
            continue
        order = np.argsort(xg, kind="stable")
        xg, yg = xg[order], yg[order]
        earlier = np.searchsorted(xg, xg, side="left")
        for j in range(1, n):
            if k := int(earlier[j]):
                parts.append((yg[j] - yg[:k]) / (xg[j] - xg[:k]))
        _, nx = np.unique(xg, return_counts=True)
        _, ny = np.unique(yg, return_counts=True)
        sigsq += (
            n * (n - 1) * (2 * n + 5)
            - sum(int(c) * (int(c) - 1) * (2 * int(c) + 5) for c in nx)
            - sum(int(c) * (int(c) - 1) * (2 * int(c) + 5) for c in ny)
        ) / 18.0
    if not parts:
        return float("nan"), float("nan"), float("nan")
    slopes = np.concatenate(parts)
    m_all = slopes.size
    z, sigma = float(stats.norm.ppf(0.025)), float(np.sqrt(max(sigsq, 0.0)))
    ru = min(int(np.round((m_all - z * sigma) / 2.0)), m_all - 1)
    rl = max(int(np.round((m_all + z * sigma) / 2.0)) - 1, 0)
    mid_lo, mid_hi = (m_all - 1) // 2, m_all // 2
    slopes.partition(sorted({mid_lo, mid_hi, rl, ru}))
    slope = float(slopes[mid_hi]) if m_all % 2 else float(slopes[mid_lo] + slopes[mid_hi]) / 2.0
    return slope, float(slopes[rl]), float(slopes[ru])


def _canonical_zero(value: float) -> float:
    return value + 0.0


def _auto_backend() -> str:
    """``"rust"`` when the compiled extension loads, else ``"python"`` (same numbers either way)."""
    from ..core.rust_accel import load_rust

    return "rust" if load_rust() is not None else "python"


def _theil_sen_rust(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    from ..utils._rust import rust_core

    z = float(require_scipy_stats().norm.ppf(0.025))
    slope, low, high, _, degenerate = rust_core().theil_sen_interval(
        np.ascontiguousarray(x, dtype=float), np.ascontiguousarray(y, dtype=float), z
    )
    if degenerate:
        warnings.warn("All `x` coordinates are identical.", RuntimeWarning, stacklevel=3)
    return float(slope), float(low), float(high)


def _make_slope(
    slope: float,
    ci_low: float,
    ci_high: float,
    n: int,
    *,
    positional: bool,
    with_per_year: bool,
    seasonal_period: int | None = None,
) -> TrendSlope:
    return TrendSlope(
        slope=slope,
        ci_low=ci_low,
        ci_high=ci_high,
        n=n,
        time_unit="step" if positional else "day",
        slope_per_year=slope * 365.25 if with_per_year else None,
        ci_low_per_year=ci_low * 365.25 if with_per_year else None,
        ci_high_per_year=ci_high * 365.25 if with_per_year else None,
        seasonal_period=seasonal_period,
    )


def theil_sen(
    series: pd.Series | pd.DataFrame,
    *,
    value_col: str | None = None,
    backend: str = "python",
    seasonal_period: int | str | None = None,
) -> TrendSlope:
    """Robust Theil-Sen slope and Sen (1968) 95% interval (``backend='python'`` or ``'rust'``).

    With ``seasonal_period`` (an integer or ``'auto'``) it is the seasonal Kendall
    slope that goes with the seasonal Mann-Kendall test: only values in the same
    slot of the cycle are paired, so the cycle cannot bias the slope. Past
    ``_SEASONAL_SEN_MAX_PAIRS`` within-slot pairs the classical slope is returned,
    and ``seasonal_period`` on the result is ``None``.
    """
    if backend not in ("python", "rust"):
        raise ConfigError(f"`backend` must be 'python' or 'rust', got {backend!r}.")
    stats = require_scipy_stats()
    s, positional = _to_series(series, value_col)
    x = _finite_values(s)
    if x.size < 4:
        raise DataError(f"theil_sen needs at least 4 observed values, got {x.size}.")
    xtime, y = _time_grid(s, x, positional), x.to_numpy(dtype=float)
    if (period := _resolve_seasonal_period(s, seasonal_period)) is not None:
        if period < 2:
            raise DataError(f"seasonal_period must be >= 2, got {period}.")
        slot = (_grid_positions(s) % period)[np.isfinite(s.to_numpy(dtype=float))]
        if (seasonal := _seasonal_theil_sen(xtime, y, slot, period, stats)) is not None:
            s_slope, s_low, s_high = seasonal
            return _make_slope(
                _canonical_zero(s_slope),
                _canonical_zero(s_low),
                _canonical_zero(s_high),
                x.size,
                positional=positional,
                with_per_year=_has_time_spacing(s, is_dt=not positional),
                seasonal_period=period,
            )
    if backend == "rust":
        slope, ci_low, ci_high = _theil_sen_rust(xtime, y)
    elif x.size > _THEIL_SEN_LARGE:
        slope, ci_low, ci_high = _theil_sen_large(xtime, y, stats)
    else:
        res = stats.theilslopes(y, xtime)
        slope, ci_low, ci_high = float(res.slope), float(res.low_slope), float(res.high_slope)
    return _make_slope(
        _canonical_zero(slope),
        _canonical_zero(ci_low),
        _canonical_zero(ci_high),
        x.size,
        positional=positional,
        with_per_year=_has_time_spacing(s, is_dt=not positional),
    )


def _remove_slot_means(
    y: np.ndarray, xtime: np.ndarray, slot: np.ndarray, slope: float
) -> np.ndarray:
    """*y* less each slot's mean departure from the line of slope *slope*.

    The cycle is estimated about the trend, not from raw slot means, so a slot
    observed mostly late in the record does not take part of the trend with it.
    The record's level and trend are kept.
    """
    resid = y - slope * xtime
    counts = np.bincount(slot)
    effect = np.bincount(slot, weights=resid) / np.maximum(counts, 1)
    return y - effect[slot] + float(resid.mean())


def _ar1_residuals_acf(
    y: np.ndarray, x: np.ndarray, *, grid_pos: np.ndarray | None = None
) -> tuple[float, float]:
    n = y.size
    if n < 8:
        return float("nan"), float("nan")
    xc = x - float(np.mean(x))
    yc = y - float(np.mean(y))
    sxx = float(np.dot(xc, xc))
    slope = float(np.dot(xc, yc) / sxx) if sxx > 0.0 else 0.0
    resid = yc - slope * xc
    denom = float(np.dot(resid, resid))
    if denom <= 0.0:
        return 0.0, 1.0
    if grid_pos is not None and grid_pos.size == n:
        steps = np.diff(np.asarray(grid_pos, dtype=np.int64))
        if np.any(steps > 1):
            adj = steps == 1
            n_adj = int(np.sum(adj))
            if n_adj >= 6:
                r_prev = resid[:-1][adj]
                r_next = resid[1:][adj]
                d_adj = float(np.sqrt(np.dot(r_prev, r_prev) * np.dot(r_next, r_next)))
                if d_adj <= 0.0:
                    return 0.0, 1.0
                acf1_adj = float(np.clip(float(np.dot(r_next, r_prev)) / d_adj, -1.0, 1.0))
                return acf1_adj, float(
                    2.0 * (1.0 - NormalDist().cdf(abs(acf1_adj * np.sqrt(n_adj))))
                )
    acf1 = float(np.sum(resid[1:] * resid[:-1])) / denom
    return float(acf1), float(2.0 * (1.0 - NormalDist().cdf(abs(acf1 * np.sqrt(n)))))


def _politis_white_block_length(resid: np.ndarray, *, grid_pos: np.ndarray | None = None) -> float:
    """Automatic block length for the moving/circular block bootstrap.

    Politis & White (2004), with the correction of Patton, Politis & White (2009):
    ``b = (2 G^2 / D)^(1/3) n^(1/3)``, where ``G = sum |k| R(k)`` and
    ``D = (4/3) (sum R(k))^2``. Both sums use a flat-top lag window, truncated at
    twice the first lag after which ``K_N`` sample autocorrelations stay inside
    ``2 sqrt(log10(n) / n)``. The block grows with the dependence, which a rule
    in ``n`` alone cannot do. The lag search runs to ``n / 5`` rather than to
    ``sqrt(n) + K_N``, so a very persistent series is not truncated.
    """
    raw = np.asarray(resid, dtype=float)
    fin = np.isfinite(raw)
    e = raw[fin]
    n = e.size
    if n < 20:
        return 1.0
    e = e - float(e.mean())

    g_use: np.ndarray | None = None
    if grid_pos is not None and grid_pos.size == raw.size:
        g_cand = np.asarray(grid_pos, dtype=np.int64)[fin]
        if g_cand.size == n and np.all(np.diff(g_cand) > 0) and np.any(np.diff(g_cand) > 1):
            g_cand = g_cand - int(g_cand[0])
            if int(g_cand[-1]) + 1 <= max(10 * n, 50_000):
                g_use = g_cand

    if g_use is not None:
        n_grid = int(g_use[-1]) + 1
        k_n = max(5, int(np.ceil(np.sqrt(np.log10(n)))))
        m_max = min(n_grid - 1, max(int(np.ceil(np.sqrt(n_grid))) + k_n, n_grid // 5))
        z = np.zeros(n_grid, dtype=float)
        ind = np.zeros(n_grid, dtype=float)
        z[g_use] = e
        ind[g_use] = 1.0
        spec_z = np.fft.rfft(z, 2 * n_grid)
        spec_i = np.fft.rfft(ind, 2 * n_grid)
        num_cov = np.fft.irfft(spec_z * np.conj(spec_z), 2 * n_grid)[: m_max + 1]
        cnt_cov = np.fft.irfft(spec_i * np.conj(spec_i), 2 * n_grid)[: m_max + 1]
        if num_cov[0] <= 0.0 or cnt_cov[0] <= 0.0:
            return 1.0
        acov = np.where(cnt_cov >= 5.0, num_cov / np.maximum(cnt_cov, 1.0), 0.0)
        acov[0] = num_cov[0] / cnt_cov[0]
        crit = 2.0 * np.sqrt(np.log10(n) / np.maximum(cnt_cov, float(max(n // 4, 1))))
        rho = acov / acov[0]
        m_hat = m_max - k_n
        for m in range(0, m_max - k_n + 1):
            if np.all(np.abs(rho[m + 1 : m + k_n + 1]) < crit[m + 1 : m + k_n + 1]):
                m_hat = m
                break
    else:
        k_n = max(5, int(np.ceil(np.sqrt(np.log10(n)))))
        # The published search stops at sqrt(n) + K_N lags. That truncates the window
        # of a strongly persistent series: about 60 instead of 120 at phi = 0.97. So
        # the search runs to n / 5.
        m_max = min(n - 1, max(int(np.ceil(np.sqrt(n))) + k_n, n // 5))
        spec = np.fft.rfft(e, 2 * n)
        acov = np.fft.irfft(spec * np.conj(spec), 2 * n)[: m_max + 1] / n
        if acov[0] <= 0.0:
            return 1.0
        rho = acov / acov[0]
        crit_s = 2.0 * np.sqrt(np.log10(n) / n)
        m_hat = m_max - k_n
        for m in range(0, m_max - k_n + 1):
            if np.all(np.abs(rho[m + 1 : m + k_n + 1]) < crit_s):
                m_hat = m
                break

    big_m = int(min(max(1, 2 * m_hat), m_max))
    lags = np.arange(-big_m, big_m + 1)
    t = np.abs(lags) / big_m
    lam = np.where(t <= 0.5, 1.0, np.where(t <= 1.0, 2.0 * (1.0 - t), 0.0))
    r = acov[np.abs(lags)]
    g_sum = float(np.sum(lam * np.abs(lags) * r))
    g0 = float(np.sum(lam * r))
    d_cb = (4.0 / 3.0) * g0**2
    if d_cb <= 0.0:
        return 1.0
    return float((2.0 * g_sum**2 / d_cb) ** (1.0 / 3.0) * n ** (1.0 / 3.0))


def _default_block_length(n: int, med_days: float | None = None) -> int:
    length = int(max(3, round(3 * n ** (1.0 / 3.0))))
    if med_days is not None and 0 < med_days < 1:
        length = max(length, int(-(-7 // med_days)))
    return int(min(length, n // 3)) if n >= 9 else 3


def _ols_slope(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2:
        return float("nan")
    xc = x - float(np.mean(x))
    yc = y - float(np.mean(y))
    denom = float(np.dot(xc, xc))
    var_x = float(np.var(x)) if x.size else 0.0
    tol = max(1e-30, 1e-13 * x.size * var_x)
    return float("nan") if denom <= tol else float(np.dot(xc, yc)) / denom


def _block_indices(n: int, block_length: int, rng: np.random.Generator) -> np.ndarray:
    positions = np.arange(n)
    n_starts = n - block_length + 1
    full, remain = divmod(n, block_length)
    idx = (
        np.concatenate(
            [positions[s : s + block_length] for s in rng.integers(0, n_starts, size=full)]
        )
        if full
        else np.empty(0, dtype=int)
    )
    if remain > 0 and n_starts > 0:
        s0 = int(rng.integers(0, n_starts))
        idx = np.concatenate([idx, positions[s0 : s0 + remain]])
    return idx


def _block_bootstrap_slopes(
    x: np.ndarray,
    y: np.ndarray,
    *,
    block_length: int,
    n_bootstrap: int,
    seed: int,
    scheme: str = "moving",
    estimator: str = "ols",
) -> np.ndarray:
    """Moving- or residual-block bootstrap of trend slopes (with Safe-Rust OLS acceleration)."""
    n = x.size
    rng = np.random.default_rng(seed)
    n_starts = n - block_length + 1
    full, remain = divmod(n, block_length)
    fit = resid = None
    if scheme == "residual":
        stats = require_scipy_stats()
        if n > _THEIL_SEN_LARGE:
            base_slope = _theil_sen_large(x, y, stats)[0]
            base_intercept = float(np.median(y) - base_slope * np.median(x))
        else:
            base_slope, base_intercept, _, _ = stats.theilslopes(y, x)
        fit = base_intercept + base_slope * x
        resid = y - fit

    from ..core.rust_accel import load_rust

    if estimator == "ols" and (rs := load_rust()) is not None and n_starts > 0:
        starts_mat = np.empty((n_bootstrap, full), dtype=np.int64)
        rem_arr = np.empty(n_bootstrap if remain > 0 else 0, dtype=np.int64)
        for b in range(n_bootstrap):
            if full:
                starts_mat[b] = rng.integers(0, n_starts, size=full)
            if remain > 0:
                rem_arr[b] = int(rng.integers(0, n_starts))
        if scheme == "residual":
            assert fit is not None and resid is not None
            return np.asarray(
                rs.block_bootstrap_ols_residual(
                    np.ascontiguousarray(x, dtype=np.float64),
                    np.ascontiguousarray(fit, dtype=np.float64),
                    np.ascontiguousarray(resid, dtype=np.float64),
                    starts_mat,
                    int(block_length),
                    rem_arr,
                    int(remain),
                ),
                dtype=np.float64,
            )
        return np.asarray(
            rs.block_bootstrap_ols_moving(
                np.ascontiguousarray(x, dtype=np.float64),
                np.ascontiguousarray(y, dtype=np.float64),
                starts_mat,
                int(block_length),
                rem_arr,
                int(remain),
            ),
            dtype=np.float64,
        )

    use_rust_ts = estimator == "theil-sen" and _auto_backend() == "rust"
    stats_ts = require_scipy_stats() if estimator == "theil-sen" and not use_rust_ts else None
    slopes = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        idx = _block_indices(n, block_length, rng)
        if scheme == "residual":
            assert fit is not None and resid is not None
            xb, yb = x, fit + resid[idx]
        else:
            xb, yb = x[idx], y[idx]
        if estimator == "theil-sen":
            if use_rust_ts:
                slopes[b] = _theil_sen_rust(xb, yb)[0]
            elif xb.size > _THEIL_SEN_LARGE:
                slopes[b] = _theil_sen_large(xb, yb, stats_ts)[0]
            else:
                assert stats_ts is not None
                slopes[b] = float(stats_ts.theilslopes(yb, xb)[0])
        else:
            slopes[b] = _ols_slope(xb, yb)
    return slopes


def _prefix_sums(
    x: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if x.size > 0:
        xc = np.asarray(x, dtype=float) - float(np.mean(x))
        yc = np.asarray(y, dtype=float) - float(np.mean(y))
    else:
        xc = np.asarray(x, dtype=float)
        yc = np.asarray(y, dtype=float)
    zero = np.zeros(1, dtype=float)
    return (
        np.concatenate([zero, np.cumsum(xc)]),
        np.concatenate([zero, np.cumsum(yc)]),
        np.concatenate([zero, np.cumsum(xc * xc)]),
        np.concatenate([zero, np.cumsum(yc * yc)]),
        np.concatenate([zero, np.cumsum(xc * yc)]),
    )


def _sxx_tol(pre: tuple[np.ndarray, ...], m: int | np.ndarray) -> float | np.ndarray:
    Sxx = pre[2]
    n_tot = max(1, int(Sxx.size) - 1)
    var_x = float(Sxx[-1]) / float(n_tot) if Sxx.size > 1 else 0.0
    return np.maximum(1e-30, 1e-13 * m * var_x)


def _sse_floor(pre: tuple[np.ndarray, ...]) -> float:
    Syy = pre[3]
    syy_tot = float(Syy[-1]) if Syy.size > 1 else 0.0
    return max(1e-300, 1e-15 * syy_tot) if syy_tot > 0.0 else 1e-300


def _segment_sse(pre: tuple[np.ndarray, ...], i: int, j: int) -> float:
    Sx, Sy, Sxx, Syy, Sxy = pre
    m = j - i
    if m < 2:
        return float("nan")
    sx, sy, sxx, syy, sxy = (
        Sx[j] - Sx[i],
        Sy[j] - Sy[i],
        Sxx[j] - Sxx[i],
        Syy[j] - Syy[i],
        Sxy[j] - Sxy[i],
    )
    sxx_c = sxx - sx * sx / m
    syy_c = syy - sy * sy / m
    tol = float(_sxx_tol(pre, m))
    if sxx_c <= tol:
        return float(max(0.0, syy_c))
    sxy_c = sxy - sx * sy / m
    return float(max(0.0, syy_c - sxy_c * sxy_c / sxx_c))


def _sse_slices(
    pre: tuple[np.ndarray, ...], lo: int | np.ndarray, hi: int | np.ndarray
) -> np.ndarray:
    Sx, Sy, Sxx, Syy, Sxy = pre
    m = hi - lo
    sx, sy = Sx[hi] - Sx[lo], Sy[hi] - Sy[lo]
    sxx_c = (Sxx[hi] - Sxx[lo]) - sx * sx / m
    syy_c = (Syy[hi] - Syy[lo]) - sy * sy / m
    sxy_c = (Sxy[hi] - Sxy[lo]) - sx * sy / m
    tol = _sxx_tol(pre, m)
    with np.errstate(invalid="ignore", divide="ignore"):
        sse = np.where(
            sxx_c > tol, syy_c - sxy_c * sxy_c / np.where(sxx_c > tol, sxx_c, 1.0), syy_c
        )
    return np.clip(sse, 0.0, None)


def _segment_sse_range(pre: tuple[np.ndarray, ...], i: int, j: int, c: np.ndarray) -> np.ndarray:
    return _sse_slices(pre, i, c) + _sse_slices(pre, c, j)


def _bic(sse: float, n: int, n_segments: int, floor: float = 1e-300) -> float:
    sse_eff = max(float(sse), max(floor, 1e-300))
    return float(n * np.log(sse_eff / n) + 3.0 * n_segments * np.log(n))


def _scan_split(
    pre: tuple[np.ndarray, ...], i: int, j: int, min_segment: int
) -> tuple[int | None, float, float]:
    now = _segment_sse(pre, i, j)
    lo, hi = i + min_segment, j - min_segment
    if hi < lo:
        return None, now, float("inf")
    c = np.arange(lo, hi + 1)
    after = _segment_sse_range(pre, i, j, c)
    k = int(np.argmin(after))
    return int(c[k]), now, float(after[k])


def _greedy_segments(
    x: np.ndarray, y: np.ndarray, max_segments: int, min_segment: int
) -> tuple[list[tuple[int, int]], float, int, tuple[int, float] | None]:
    """Global BIC-optimal piecewise linear segmentation via dynamic programming."""
    n = x.size
    pre = _prefix_sums(x, y)
    floor = _sse_floor(pre)
    sse_1 = _segment_sse(pre, 0, n)
    bic_1 = _bic(sse_1, n, 1, floor)
    c_best, _, sse_2 = _scan_split(pre, 0, n, min_segment)
    if c_best is None:
        return [(0, n)], sse_1, 1, None
    pct_1 = 100.0 * max(0.0, sse_1 - sse_2) / sse_1 if sse_1 > floor else 0.0
    first_candidate: tuple[int, float] | None = (c_best, pct_1)

    best_k = 1
    best_sse = sse_1
    best_bic = bic_1
    best_segs: list[tuple[int, int]] = [(0, n)]
    if sse_1 - sse_2 > floor:
        bic_2 = _bic(sse_2, n, 2, floor)
        if bic_2 < best_bic:
            best_k, best_sse, best_bic = 2, sse_2, bic_2
            best_segs = [(0, c_best), (c_best, n)]

    if max_segments <= 2 or n < 3 * min_segment:
        return best_segs, best_sse, best_k, first_candidate

    stride = 1 if n <= 600 else max(1, n // 400)
    if stride == 1:
        nodes = np.arange(0, n + 1, dtype=np.int64)
    else:
        inner = np.arange(min_segment, n - min_segment + 1, stride, dtype=np.int64)
        nodes = np.unique(
            np.concatenate([np.array([0], dtype=np.int64), inner, np.array([n], dtype=np.int64)])
        )
    m_nodes = nodes.size
    seg_sse = np.full((m_nodes, m_nodes), np.inf, dtype=float)
    for ui in range(m_nodes - 1):
        i_pos = int(nodes[ui])
        valid = nodes[ui + 1 :] - i_pos >= min_segment
        if not np.any(valid):
            break
        ujs = np.arange(ui + 1, m_nodes)[valid]
        seg_sse[ui, ujs] = _sse_slices(pre, i_pos, nodes[ujs])

    dp = np.full((max_segments + 1, m_nodes), np.inf, dtype=float)
    parent = np.full((max_segments + 1, m_nodes), -1, dtype=np.int64)
    dp[1, :] = seg_sse[0, :]
    parent[1, :] = 0
    for k_seg in range(2, max_segments + 1):
        for uj in range(k_seg, m_nodes):
            if int(nodes[uj]) < k_seg * min_segment:
                continue
            cand = dp[k_seg - 1, 1:uj] + seg_sse[1:uj, uj]
            rel = int(np.argmin(cand))
            if np.isfinite(cand[rel]):
                dp[k_seg, uj] = float(cand[rel])
                parent[k_seg, uj] = 1 + rel

    for k_seg in range(3, max_segments + 1):
        sse_k = float(dp[k_seg, m_nodes - 1])
        if not np.isfinite(sse_k):
            continue
        cuts_rev = [n]
        cur = m_nodes - 1
        ok = True
        for kk in range(k_seg, 1, -1):
            prev = int(parent[kk, cur])
            if prev <= 0:
                ok = False
                break
            cuts_rev.append(int(nodes[prev]))
            cur = prev
        if not ok:
            continue
        cuts = [0, *reversed(cuts_rev)]
        if stride > 1:
            for _ in range(2):
                for r in range(1, k_seg):
                    lo_r = max(cuts[r - 1] + min_segment, cuts[r] - 2 * stride)
                    hi_r = min(cuts[r + 1] - min_segment, cuts[r] + 2 * stride)
                    if hi_r >= lo_r:
                        c_cand = np.arange(lo_r, hi_r + 1)
                        loc = _segment_sse_range(pre, cuts[r - 1], cuts[r + 1], c_cand)
                        cuts[r] = int(c_cand[int(np.argmin(loc))])
            sse_k = float(sum(_segment_sse(pre, cuts[r], cuts[r + 1]) for r in range(k_seg)))
        bic_k = _bic(sse_k, n, k_seg, floor)
        if sse_1 - sse_k > floor and bic_k < best_bic:
            best_k, best_sse, best_bic = k_seg, sse_k, bic_k
            best_segs = [(cuts[r], cuts[r + 1]) for r in range(k_seg)]

    return best_segs, best_sse, best_k, first_candidate


_ANNUAL_DAYS = 365.25
_ANNUAL_HARMONICS = 3


def _remove_cycle(y: np.ndarray, xtime: np.ndarray, cycle: np.ndarray) -> np.ndarray:
    """*y* less the part of *cycle*'s columns fitted jointly with one line.

    The cycle is estimated under the no-break model, so the bootstrap p-value keeps
    its meaning. It is fitted with the line, not from raw slot means: those carry
    the within-cycle part of a trend and would turn a line into a staircase. The
    columns are centred, so the record's level and trend are kept.
    """
    c = cycle - cycle.mean(axis=0)
    design = np.column_stack([np.ones_like(xtime), xtime - xtime.mean(), c])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    return np.asarray(y - c @ beta[2:], dtype=float)


def parse_seasonal_period(value: int | str | None) -> int | str | None:
    """A ``seasonal_period`` from text: an integer number of steps, ``'auto'``, ``'annual'`` or None."""
    if value is None or isinstance(value, int):
        return value
    text = str(value).strip().lower()
    if text in ("", "none"):
        return None
    if text.isdigit():
        return int(text)
    if text in ("auto", "annual"):
        return text
    raise ConfigError(
        f"seasonal_period is an integer number of steps, 'auto' or 'annual', got {value!r}."
    )


def _break_cycle(
    s: pd.Series, x: pd.Series, xtime: np.ndarray, seasonal_period: int | str | None
) -> tuple[np.ndarray | None, str | None]:
    """The cycle columns for ``detect_trend_breaks(seasonal_period=...)`` and a label."""
    if seasonal_period is None:
        return None, None
    if isinstance(seasonal_period, str) and seasonal_period.strip().lower() == "annual":
        if not isinstance(x.index, pd.DatetimeIndex):
            raise DataError("seasonal_period='annual' needs a DatetimeIndex.")
        span = float(xtime[-1] - xtime[0])
        if span < 2 * _ANNUAL_DAYS:
            raise DataError(
                f"seasonal_period='annual' needs at least two years to tell a cycle from a "
                f"trend or a break; the record spans {span:.0f} days."
            )
        w = 2.0 * np.pi * xtime / _ANNUAL_DAYS
        cols = [f(h * w) for h in range(1, _ANNUAL_HARMONICS + 1) for f in (np.cos, np.sin)]
        return np.column_stack(cols), f"annual cycle ({_ANNUAL_HARMONICS} harmonics of 365.25 days)"
    period = _resolve_seasonal_period(s, seasonal_period)
    if period is None:
        return None, None
    if period < 2:
        raise DataError(f"seasonal_period must be >= 2, got {period}.")
    slot = (_grid_positions(s) % period)[np.isfinite(s.to_numpy(dtype=float))]
    if x.size < 2 * period:
        raise DataError(
            f"seasonal_period={period} needs at least two cycles ({2 * period} values), got {x.size}."
        )
    return np.eye(period)[slot], f"{period}-slot cycle"


def _break_search_p(
    x: np.ndarray,
    y: np.ndarray,
    segs: list[tuple[int, int]],
    max_segments: int,
    min_segment: int,
    improvement_obs: float,
    block_length: int,
    n_bootstrap: int,
    seed: int,
    extra_df: int = 0,
) -> float:
    """Shaman-Stine bias-corrected AR(1)-sieve moving-block bootstrap on fixed ordered time."""
    from scipy.signal import lfilter

    n, rng, ge = x.size, np.random.default_rng(seed), 0
    k_fit = max(len(segs), 2)
    e_seg = np.empty(n, dtype=float)
    num_ac = 0.0
    den_ac = 0.0
    for i0, j0 in segs:
        xc_s = x[i0:j0] - float(np.mean(x[i0:j0]))
        yc_s = y[i0:j0] - float(np.mean(y[i0:j0]))
        sxx_s = float(np.dot(xc_s, xc_s))
        b_s = float(np.dot(xc_s, yc_s) / sxx_s) if sxx_s > 0.0 else 0.0
        r_s = yc_s - b_s * xc_s
        e_seg[i0:j0] = r_s
        if j0 - i0 >= 2:
            num_ac += float(np.dot(r_s[1:], r_s[:-1]))
            den_ac += float(np.dot(r_s[:-1], r_s[:-1]))
    if den_ac <= 1e-30:
        return 1.0 / float(1 + n_bootstrap)

    phi_raw = num_ac / den_ac
    m_eff = float(n) / (1.5 * float(k_fit) + 0.5 * float(extra_df))
    phi_bc = (m_eff * phi_raw + 1.0) / max(m_eff - 3.0, 1.0) if m_eff > 6.0 else phi_raw
    if phi_bc > 0.0:
        phi_max = 0.0 if block_length <= 1 else max(0.0, 1.0 - 2.0 / float(block_length))
        phi_hat = float(np.clip(min(max(phi_raw, phi_bc), phi_max), -0.99, 0.99))
    else:
        phi_hat = float(np.clip(phi_bc, -0.99, 0.0))

    stat_scale = float(np.sqrt(max(1.0 - phi_hat * phi_hat, 1e-4)))
    innov = np.empty(n, dtype=float)
    for i0, j0 in segs:
        r_s = e_seg[i0:j0]
        innov[i0] = r_s[0] * stat_scale
        if j0 - i0 >= 2:
            innov[i0 + 1 : j0] = r_s[1:] - phi_hat * r_s[:-1]
    innov -= float(np.mean(innov))
    dof_used = min(n // 2, 3 * k_fit + int(extra_df))
    innov *= float(np.sqrt(float(n) / float(max(1, n - dof_used))))

    bl_in = max(1, block_length // 4)
    a_filt = np.array([1.0, -phi_hat], dtype=float)
    b_filt = np.array([1.0], dtype=float)
    for _ in range(n_bootstrap):
        idx = _block_indices(n, bl_in, rng)
        w = innov[idx].copy()
        w[0] /= stat_scale
        yb = np.asarray(lfilter(b_filt, a_filt, w), dtype=float)
        sse_single_rep = _segment_sse(_prefix_sums(x, yb), 0, n)
        _, sse_best_rep, _, _ = _greedy_segments(x, yb, max_segments, min_segment)
        if sse_single_rep - sse_best_rep >= improvement_obs - 1e-9:
            ge += 1
    return (1 + ge) / (1 + n_bootstrap)


def _segment_theil_sen(
    xtime: np.ndarray, y: np.ndarray, i: int, j: int, *, positional: bool
) -> TrendSlope:
    stats = require_scipy_stats()
    if _auto_backend() == "rust":
        # Bit-identical to theilslopes below the switch and to _theil_sen_large above.
        slope, ci_low, ci_high = _theil_sen_rust(xtime[i:j], y[i:j])
    elif j - i > _THEIL_SEN_LARGE:
        slope, ci_low, ci_high = _theil_sen_large(xtime[i:j], y[i:j], stats)
    else:
        res = stats.theilslopes(y[i:j], xtime[i:j])
        slope, ci_low, ci_high = float(res.slope), float(res.low_slope), float(res.high_slope)
    return _make_slope(
        slope, ci_low, ci_high, j - i, positional=positional, with_per_year=not positional
    )


def detect_trend_breaks(
    series: pd.Series | pd.DataFrame,
    *,
    value_col: str | None = None,
    name: str | None = None,
    max_segments: int = 2,
    min_segment: int | None = None,
    alpha: float = 0.05,
    block_length: int | None = None,
    n_bootstrap: int = 500,
    seed: int = 7_654_321,
    seasonal_period: int | str | None = None,
) -> TrendBreaks:
    """Piecewise (segmented) trend break test gated by BIC and moving-block bootstrap.

    ``seasonal_period`` removes a cycle before the search, fitted jointly with one line
    (the no-break model). An integer or ``'auto'`` (:func:`infer_seasonal_period`) takes
    slot means, as :func:`trend` does: right for 12 months, 24 hours or 7 days, with
    several cycles per slot. ``'annual'`` takes three harmonics of 365.25 days, for a daily
    or sub-daily record of two years or more, where a slot per day of the year would have
    too few values. A cycle left in sets the residuals' block length and swamps the SSE
    gain of a real break. With a cycle of three noise SDs the test found no slope change
    or step in 10 monthly or 3 daily years; with the cycle removed it found 56% and 23%
    (monthly) and 95% and 70% (daily). Segments and slopes then refer to the deseasonalised
    series.
    """
    s, positional = _to_series(series, value_col)
    x = _finite_values(s)
    n, n_dropped = x.size, int(s.size - x.size)
    if n < 40:
        raise DataError(f"detect_trend_breaks needs at least 40 observed values, got {n}.")
    if int(max_segments) < 2:
        raise DataError(f"max_segments must be at least 2, got {max_segments}.")
    if not 0.0 < alpha < 1.0:
        raise DataError(f"alpha must lie in (0, 1), got {alpha}.")
    if int(n_bootstrap) < 50:
        raise DataError(f"n_bootstrap must be at least 50, got {n_bootstrap}.")
    min_seg = int(min_segment) if min_segment is not None else max(28, n // 20)
    if min_seg < 2:
        raise DataError(f"min_segment must be at least 2, got {min_seg}.")
    if 2 * min_seg > n:
        raise DataError(
            f"min_segment={min_seg} leaves no room for two segments ({2 * min_seg} > {n} observed values)."
        )

    xtime, y = _time_grid(s, x, positional), x.to_numpy(dtype=float)
    cycle, cycle_label = _break_cycle(s, x, xtime, seasonal_period)
    if cycle is not None:
        y = _remove_cycle(np.asarray(y, dtype=float), np.asarray(xtime, dtype=float), cycle)
    # The single-regime slope is reported on the series the search saw.
    s_fit = pd.Series(y, index=x.index, name=s.name) if cycle is not None else s
    pre_obs = _prefix_sums(xtime, y)
    floor_obs = _sse_floor(pre_obs)
    sse_single = _segment_sse(pre_obs, 0, n)
    segs, sse_final, k, first_candidate = _greedy_segments(xtime, y, int(max_segments), min_seg)
    result = TrendBreaks(
        name=name or (str(s.name) if s.name is not None else "series"),
        n=n,
        n_dropped=n_dropped,
        time_unit="day" if not positional else "step",
        starts=[],
        ends=[],
        segments=[],
        n_segments=1,
        best_break=None if first_candidate is None else x.index[first_candidate[0]],
        best_split_pct=0.0 if first_candidate is None else float(first_candidate[1]),
        sse_single=sse_single,
        sse_segmented=sse_final,
        improvement_pct=0.0 if sse_single <= 0 else 100.0 * (1.0 - sse_final / sse_single),
        bic_single=_bic(sse_single, n, 1, floor_obs),
        bic_segmented=_bic(sse_final, n, k, floor_obs),
        alpha=float(alpha),
        max_segments=int(max_segments),
        min_segment=min_seg,
        seasonal=cycle_label,
    )
    if cycle_label is not None:
        result.notes.append(
            f"The {cycle_label} was fitted with one line and removed before the search; "
            "segments and slopes refer to the deseasonalised series."
        )

    def _populate_segment_fits(active_segs: list[tuple[int, int]]) -> None:
        fit_ols_arr = np.empty(n, dtype=float)
        fit_ts_arr = np.empty(n, dtype=float)
        ols_list: list[float] = []
        for idx_seg, (i0, j0) in enumerate(active_segs):
            xs_sub = xtime[i0:j0]
            ys_sub = y[i0:j0]
            xc_sub = xs_sub - float(np.mean(xs_sub))
            sxx_sub = float(np.dot(xc_sub, xc_sub))
            b_ols = (
                float(np.dot(xc_sub, ys_sub - float(np.mean(ys_sub))) / sxx_sub)
                if sxx_sub > 0.0
                else 0.0
            )
            ols_list.append(b_ols)
            fit_ols_arr[i0:j0] = float(np.mean(ys_sub)) + b_ols * xc_sub
            b_ts = float(result.segments[idx_seg].slope)
            fit_ts_arr[i0:j0] = float(np.median(ys_sub) - b_ts * np.median(xs_sub)) + b_ts * xs_sub
        result.ols_slopes = ols_list
        result.fitted_ols = pd.Series(fit_ols_arr, index=x.index, name="fitted_ols").reindex(
            s.index
        )
        result.fitted_theil_sen = pd.Series(
            fit_ts_arr, index=x.index, name="fitted_theil_sen"
        ).reindex(s.index)

    if k == 1:
        result.notes.append(
            f"No split passed the BIC gate; the record is one regime. The search's best candidate cut is recorded "
            f"(best_break={_fmt_index(result.best_break)}, best_split_pct={result.best_split_pct:.1f})."
        )
        result.segments, result.starts, result.ends = (
            [theil_sen(s_fit, backend=_auto_backend())],
            [x.index[0]],
            [x.index[-1]],
        )
        _populate_segment_fits([(0, n)])
        return result

    # As in trend(): the block must outlast the residuals' dependence. With the
    # n-rule alone, a no-break series with a 33-day correlation time was given a
    # significant break 55% of the time at alpha 0.05, and 10% at 8.6 days.
    #
    # The length is estimated from the segmented fit's residuals, not one line's.
    # A line fitted across a real break leaves a misfit that reads as
    # persistence: on a 50 -> 120 -> 130 staircase with unit noise it stretched
    # the block to n/3 and hid both breaks (p = 0.08). That is the
    # non-monotonic power of null-based variance estimates in change-point tests.
    # The segmented residuals keep power (a +2/yr slope change at 8.6 days was
    # found 88% of the time, against 90% before). They cut the false-break rate
    # to 7% at 8.6 days and 18% at 33 days; at that persistence the test is still
    # liberal.
    finite_mask = np.isfinite(s.to_numpy(dtype=float))
    grid_pos = _grid_positions(s)[finite_mask]
    bl_rule = _default_block_length(n, med_days=_median_index_days(s, is_dt=not positional))
    if block_length is None:
        xt, yv = np.asarray(xtime, dtype=float), np.asarray(y, dtype=float)
        resid = np.empty_like(yv)
        for i, j in segs:
            xc_s = xt[i:j] - float(np.mean(xt[i:j]))
            yc_s = yv[i:j] - float(np.mean(yv[i:j]))
            sxx_s = float(np.dot(xc_s, xc_s))
            a_ols = float(np.dot(xc_s, yc_s) / sxx_s) if sxx_s > 0.0 else 0.0
            resid[i:j] = yc_s - a_ols * xc_s
        pw_len = _politis_white_block_length(resid, grid_pos=grid_pos)
        bl_auto = max(bl_rule, int(np.ceil(pw_len))) if np.isfinite(pw_len) else bl_rule
    bl = max(1, min(int(block_length) if block_length is not None else bl_auto, n // 3))
    extra_df = max(0, int(cycle.shape[1]) - 1) if cycle is not None else 0
    p = _break_search_p(
        xtime,
        y,
        segs,
        int(max_segments),
        min_seg,
        sse_single - sse_final,
        bl,
        int(n_bootstrap),
        int(seed),
        extra_df=extra_df,
    )
    result.block_length, result.n_bootstrap, result.p_value, result.significant = (
        bl,
        int(n_bootstrap),
        float(p),
        p < alpha,
    )
    log.debug(
        "detect_trend_breaks(%s): %d segments, SSE %.4g -> %.4g, bootstrap p=%.4g",
        result.name,
        k,
        sse_single,
        sse_final,
        p,
    )

    if not result.significant:
        result.notes.append(
            f"Best split at {_fmt_index(result.best_break)} cuts the SSE by {result.improvement_pct:.1f}%, "
            f"but the same search on {int(n_bootstrap)} block-bootstrapped resamples reaches an improvement at least "
            f"that large with p={p:.3g} >= alpha={alpha}: one regime reported, no break claimed."
        )
        result.segments, result.starts, result.ends = (
            [theil_sen(s_fit, backend=_auto_backend())],
            [x.index[0]],
            [x.index[-1]],
        )
        _populate_segment_fits([(0, n)])
        return result

    result.n_segments = k
    result.best_break = x.index[segs[1][0]]
    result.starts = [x.index[i] for i, _ in segs]
    result.ends = [x.index[j - 1] for _, j in segs]
    result.segments = [_segment_theil_sen(xtime, y, i, j, positional=positional) for i, j in segs]
    _populate_segment_fits(segs)
    hit_segs = [idx_s + 1 for idx_s, (i0, j0) in enumerate(segs) if j0 - i0 <= min_seg]
    if hit_segs:
        result.boundary_constrained = True
        result.notes.append(
            f"Segment(s) {hit_segs} hit the `min_segment={min_seg}` length constraint; "
            "adjacent break dates are boundary-constrained and should not be over-interpreted as exact calendar causal timestamps."
        )
    nbreaks = f"{k - 1} break" + ("" if k - 1 == 1 else "s")
    result.notes.append(
        f"{nbreaks} accepted: each passed the BIC gate and the block-bootstrap gate (p={p:.3g} < alpha={alpha}, "
        f"{n_bootstrap} resamples, block length {bl}). Segment slopes are Theil-Sen per segment."
    )
    return result


def trend(
    series: pd.Series | pd.DataFrame,
    *,
    value_col: str | None = None,
    name: str | None = None,
    seasonal_period: int | str | None = None,
    test_alpha: float = 0.05,
    block_length: int | None = None,
    n_bootstrap: int = 1000,
    seed: int = 7_654_321,
    bootstrap_scheme: str = "moving",
    replicate_estimator: str = "ols",
) -> TrendResult:
    """Run Mann-Kendall, Theil-Sen, AR(1) residual check, and optional block-bootstrap SE/Wald p.

    ``seasonal_period='auto'`` takes the cycle the record's step implies
    (:func:`infer_seasonal_period`) and runs the classical test where there is none.
    """
    s, positional = _to_series(series, value_col)
    x = _finite_values(s)
    if x.size < 15:
        raise DataError(f"trend() needs at least 15 observed values, got {x.size}.")

    test = mann_kendall(s, seasonal_period=seasonal_period)
    slope = theil_sen(
        s,
        backend=_auto_backend(),
        seasonal_period=test.n_periods if test.seasonal else None,
    )
    finite_mask = np.isfinite(s.to_numpy(dtype=float))
    grid_pos = _grid_positions(s)[finite_mask]
    xtime, y = _time_grid(s, x, positional), x.to_numpy(dtype=float)
    deseasonalised = False
    if test.seasonal and test.n_periods is not None and np.isfinite(slope.slope):
        # Under the seasonal model y = a + b t + s(slot) + e the AR(1) check and the
        # bootstrap are about e. Left in, a smooth cycle reads as strong lag-1
        # autocorrelation (it fired on every iid record) and inflates the replicate
        # slopes' spread (4x on a monthly cycle), so the "corrected" p lost its power.
        slot = grid_pos % test.n_periods
        y = _remove_slot_means(y, xtime, slot, slope.slope)
        deseasonalised = True
    acf1, acf_p = _ar1_residuals_acf(y, xtime, grid_pos=grid_pos)
    autocorrelated = bool(np.isfinite(acf_p) and acf_p < test_alpha)
    result = TrendResult(
        name=name or (str(s.name) if s.name is not None else "series"),
        n=x.size,
        n_dropped=int(s.size - x.size),
        test=test,
        slope=slope,
        ar1_acf=acf1,
        ar1_p=acf_p,
        ar_autocorrelated=autocorrelated,
    )
    if deseasonalised:
        result.notes.append(
            f"The {test.n_periods}-slot cycle (slot means about the seasonal slope) was removed before the AR(1) residual check and any block bootstrap."
        )
    if test.seasonal and slope.seasonal_period is None:
        result.notes.append(
            f"Too many within-season pairs for the seasonal Kendall slope; the slope is the classical Theil-Sen one (the cycle's {test.n_periods} slots pooled)."
        )

    scheme = str(bootstrap_scheme).strip().lower()
    if scheme not in ("moving", "residual"):
        raise DataError(
            f"bootstrap_scheme must be 'moving' or 'residual', got {bootstrap_scheme!r}."
        )
    estimator = str(replicate_estimator).strip().lower().replace("_", "-")
    estimator = "theil-sen" if estimator == "theilsen" else estimator
    if estimator not in ("ols", "theil-sen"):
        raise DataError(
            f"replicate_estimator must be 'ols' or 'theil-sen', got {replicate_estimator!r}."
        )
    ts_max_n = 25_000 if _auto_backend() == "rust" else 5_000
    if estimator == "theil-sen" and x.size > ts_max_n:
        raise DataError(
            f"a Theil-Sen replicate on {x.size:,} points exceeds the {ts_max_n:,}-point cap; aggregate or use replicate_estimator='ols'."
        )

    if not autocorrelated and scheme == "moving":
        result.notes.append(
            "AR(1) residual autocorrelation not significant; the Theil-Sen interval is used as-is."
        )
        return result

    y_boot = y
    huber_bounded = False
    if estimator == "ols" and np.isfinite(slope.slope):
        r_ts = y - slope.slope * xtime
        med_r = float(np.median(r_ts))
        dev_r = r_ts - med_r
        mad_sigma = 1.4826 * float(np.median(np.abs(dev_r)))
        if mad_sigma > 0.0 and float(np.max(np.abs(dev_r))) > 6.0 * mad_sigma:
            cap = 4.5 * mad_sigma
            y_boot = med_r + slope.slope * xtime + np.clip(dev_r, -cap, cap)
            huber_bounded = True

    # The block has to outlast the residuals' dependence. The rule in n alone keeps
    # 31 days on a three-year daily record whatever the persistence: at a 33-day
    # correlation time its 95% interval covered 70%. The Politis-White length
    # grows with the dependence, so the longer of the two is used.
    bl_rule = _default_block_length(x.size, med_days=_median_index_days(x, is_dt=not positional))
    pw_len = float("nan")
    if block_length is None:
        xt, yv = np.asarray(xtime, dtype=float), np.asarray(y_boot, dtype=float)
        xc_t = xt - float(np.mean(xt))
        yc_t = yv - float(np.mean(yv))
        sxx_t = float(np.dot(xc_t, xc_t))
        a_ols = float(np.dot(xc_t, yc_t) / sxx_t) if sxx_t > 0.0 else 0.0
        pw_len = _politis_white_block_length(yc_t - a_ols * xc_t, grid_pos=grid_pos)
        bl_auto = max(bl_rule, int(np.ceil(pw_len))) if np.isfinite(pw_len) else bl_rule
    bl = max(
        1,
        min(int(block_length) if block_length is not None else bl_auto, x.size // 3),
    )
    boots = _block_bootstrap_slopes(
        xtime,
        y_boot,
        block_length=bl,
        n_bootstrap=int(n_bootstrap),
        seed=int(seed),
        scheme=scheme,
        estimator=estimator,
    )
    finite = np.isfinite(boots)
    if finite.sum() < 10:
        result.notes.append(
            f"only {int(finite.sum())} of {n_bootstrap} bootstrap replicates were finite; no bootstrap interval reported."
        )
        return result

    b = boots[finite]
    se = float(b.std(ddof=1))
    lo, hi = (float(q) for q in np.percentile(b, [2.5, 97.5]))
    result.block_length, result.n_bootstrap = bl, int(finite.sum())
    log.debug(
        "trend(%s): block bootstrap %d replicates, block length %d",
        result.name,
        int(finite.sum()),
        bl,
    )
    if se > 0:
        result.boot_slope_se, result.boot_ci_low, result.boot_ci_high = se, lo, hi
        result.p_wald_boot = float(2 * (1 - NormalDist().cdf(abs(slope.slope / se))))
    prefix = (
        f"AR(1) residual autocorrelation {acf1:.2f} (p={acf_p:.2g}) < {test_alpha}: "
        if autocorrelated
        else f"AR(1) residual autocorrelation {acf1:.2f} (p={acf_p:.2g}) not significant; residual block bootstrap requested: "
    )
    if huber_bounded:
        result.notes.append(
            "Gross residual spikes (> 6 MAD from the Theil-Sen line) were Huber-bounded at 4.5 MAD "
            "for the OLS bootstrap surrogate so the interval stays aligned with the robust slope."
        )
    result.notes.append(
        prefix
        + f"{scheme} block bootstrap (length {bl}"
        + (
            f": the longer of the n-rule {bl_rule} and the Politis-White {pw_len:.0f}"
            if block_length is None and np.isfinite(pw_len)
            else ""
        )
        + f", {int(finite.sum())} replicates, {estimator} replicate slope) "
        "used for the slope interval. The Mann-Kendall p-value above is the classical one and is anti-conservative under this autocorrelation; read the bootstrap p_wald as the corrected test."
    )
    return result
