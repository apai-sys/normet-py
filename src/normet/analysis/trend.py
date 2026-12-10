# src/normet/analysis/trend.py
"""Trend analysis for environmental time-series.

The deliverable of de-weathering is an emission-driven series, and the
question every such analysis must answer next is: *is that series trending,
how fast, and can we say so honestly?* Hourly air-quality records are strongly
autocorrelated (diurnal and weekly structure carried through the model), and a
plain Mann-Kendall test on such a series treats its 8760 hourly values as 8760
independent draws -- inflating the significance of every trend it finds.
This module therefore ships the test with the corrections the data demand:

- :func:`mann_kendall` : S statistic with tie correction (Hirsch et al. 1982),
  including the seasonal variant of Sen (1968) for records that carry a
  repeating calendar structure.
- :func:`theil_sen`    : robust median pair-wise slope with the analytic
  Sen (1968) 95 % confidence interval, in units of *per day* when the input
  is a datetime-indexed series, so hourly, daily and monthly records compare.
- :func:`trend`        : the entry point. Runs both, diagnoses serial
  correlation of the trend residuals, and -- when it finds a problem --
  replaces the slope's error estimate with a moving-block bootstrap (block
  length long enough to keep the calendar structure together) and a Wald
  p-value computed from that bootstrap standard error.
- :func:`detect_trend_breaks` : piecewise (segmented) trend, for records
  whose level or slope changes part-way through -- a policy year, a
  lockdown. Splits the record into up to ``max_segments`` linear segments,
  each reported with its own Theil-Sen slope and Sen interval; a split is
  accepted only when it beats the BIC penalty *and* the best possible split
  on moved-block resamples (the search multiplicity corrected), so a record
  with no change is reported as one regime, not as a break the grid happened
  to find.

Nothing here resamples the *weather*; this is statistics on the series the
user has already normalised.
"""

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
]


@dataclass(frozen=True)
class TrendTest:
    """Result of a Mann-Kendall trend test.

    Attributes
    ----------
    S : int
        The Mann-Kendall S statistic (sum of sign terms over all pairs).
    var_S : float
        Variance of S under H0, with tie correction.
    z : float
        Normalised statistic with continuity correction.
    p : float
        Two-sided p-value.
    n : int
        Number of values used (missing values dropped before testing).
    seasonal : bool, default False
        Whether the seasonal (Sen 1968) variant was used.
    n_periods : int or None
        Number of calendar periods (groups) the seasonal test was run on,
        when ``seasonal`` -- for hourly data with ``seasonal_period=24``
        that is 24 (one group per hour-of-day), not the number of days.
    """

    S: int
    var_S: float
    z: float
    p: float
    n: int
    seasonal: bool = False
    n_periods: int | None = None

    @property
    def direction(self) -> str:
        """``"increasing"`` / ``"decreasing"`` at the 5 % level, else ``"none"``."""
        if self.p < 0.05 and self.S > 0:
            return "increasing"
        if self.p < 0.05 and self.S < 0:
            return "decreasing"
        return "none"


@dataclass(frozen=True)
class TrendSlope:
    """Theil-Sen slope of a series against time.

    ``slope`` is per day when the input carried a datetime index, per index
    step otherwise; ``slope_per_year`` converts it to the analyst's units.
    """

    slope: float
    ci_low: float
    ci_high: float
    n: int
    time_unit: str = "step"
    slope_per_year: float | None = None
    ci_low_per_year: float | None = None
    ci_high_per_year: float | None = None


@dataclass
class TrendResult:
    """Everything ``trend`` computed for one series.

    ``boot_*`` fields are ``None`` unless the AR(1) diagnostic flagged
    serial correlation and the bootstrap ran.
    """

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
        """Tidy two-column summary: metric / value, report-ready."""
        rows = [
            ("n", self.n),
            ("n_missing_dropped", self.n_dropped),
            ("MK_S", self.test.S),
            ("MK_z", round(self.test.z, 3)),
            ("MK_p_two_sided", round(self.test.p, 5)),
            ("direction", self.test.direction),
            (
                "slope_per_day" if self.slope.time_unit == "day" else "slope_per_step",
                self.slope.slope,
            ),
            (
                "slope_95ci",
                f"[{self.slope.ci_low:.4g}, {self.slope.ci_high:.4g}]"
                + (" /day" if self.slope.time_unit == "day" else " /step"),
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
            + f" | slope {s.slope:.4g} {unit}"
            + f" | 95% CI [{s.ci_low:.4g}, {s.ci_high:.4g}]"
        )
        if self.ar_autocorrelated:
            # The AR(1) trigger can fire yet leave no bootstrap -- e.g. more
            # than n_bootstrap replicates are finite when many bootstrap
            # blocks land entirely on a single repeated timestamp (collinear
            # x -> undefined OLS slope, filtered out below). Then report the
            # trigger and say the interval is unavailable rather than
            # formatting None.
            if self.boot_slope_se is not None and self.p_wald_boot is not None:
                line += (
                    f" | AR(1) acf={self.ar1_acf:.2f} -> block bootstrap: "
                    f"SE={self.boot_slope_se:.4g}, p={self.p_wald_boot:.3g}"
                )
            else:
                line += (
                    f" | AR(1) acf={self.ar1_acf:.2f} -> block bootstrap unavailable (see notes)"
                )
        return line


@dataclass
class TrendBreaks:
    """Piecewise (segmented) trend: where the series changes regime, if at all.

    ``starts`` / ``ends`` hold the index value of each segment's first and
    last point -- timestamps for a datetime-indexed series, positions for a
    positional one -- and ``segments`` the matching Theil-Sen slope with its
    Sen (1968) interval. ``p_value`` is the moving-block bootstrap p-value
    for "is the best split better than pure noise searched over every
    candidate position", and ``significant`` whether it passed ``alpha``.
    When the gate fails, ``n_segments`` is 1 and the gate's numbers stay in
    ``sse_single`` / ``sse_segmented`` / ``notes`` so a report can say why the
    record was kept as one regime -- and ``p_value`` too when the bootstrap
    gate is what failed, but not when the BIC gate stopped the search first:
    the bootstrap is only run for ``k >= 2``, so a record kept as one regime
    by BIC has ``p_value is None``. ``best_break`` is the position (index
    value) of the first round's best cut -- the start of the would-be second
    regime -- and ``best_split_pct`` its SSE reduction, reported even when the
    gates rejected it.
    """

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
    notes: list[str] = field(default_factory=list)

    def summary(self) -> pd.DataFrame:
        """One row per segment, report-ready (start, end, n, slope, CI)."""
        rows = []
        per_year = self.time_unit == "day"
        for seg, start, end in zip(self.segments, self.starts, self.ends, strict=True):
            row: dict[str, Any] = {
                "start": start,
                "end": end,
                "n": seg.n,
                "slope": seg.slope,
                "ci_low": seg.ci_low,
                "ci_high": seg.ci_high,
            }
            if per_year and seg.slope_per_year is not None:
                row = {
                    **row,
                    "slope_per_year": seg.slope_per_year,
                    "ci_low_per_year": seg.ci_low_per_year,
                    "ci_high_per_year": seg.ci_high_per_year,
                }
            rows.append(row)
        return pd.DataFrame(rows)

    def __str__(self) -> str:
        unit = "u/m3/day" if self.time_unit == "day" else "u/step"
        line = f"{self.name}: n={self.n}"
        if self.n_dropped:
            line += f" (dropped {self.n_dropped} missing)"
        if self.n_segments > 1:
            line += (
                f" | {self.n_segments} segments | break at {_fmt_index(self.best_break)}"
                f" | SSE -{self.improvement_pct:.1f}%"
            )
            for i, seg in enumerate(self.segments, 1):
                line += f" | seg{i} slope {seg.slope:.3g} {unit}"
            line += f" | p={self.p_value:.3g}"
            if not self.significant:
                line += " (no break; single regime reported)"
        else:
            seg = self.segments[0]
            line += (
                f" | 1 segment | slope {seg.slope:.3g} {unit}"
                f" | 95% CI [{seg.ci_low:.3g}, {seg.ci_high:.3g}]"
            )
            if self.best_break is not None:
                ptxt = f", p={self.p_value:.3g}" if self.p_value is not None else ""
                line += (
                    f" | best cut at {_fmt_index(self.best_break)} (SSE "
                    f"{self.best_split_pct:.1f}% lower{ptxt}) -- not reported as a break"
                )
        return line


def _fmt_index(value: Any) -> str:
    """Format an index value for the one-line report (timestamps as date)."""
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d %H:%M")
    return str(value)


def _to_series(series: pd.Series | pd.DataFrame, value_col: str | None) -> tuple[pd.Series, bool]:
    """Reduce a DataFrame via ``value_col``, or pass a Series through.

    Returns the sorted float series and ``positional``: True when the input
    carries no real timestamps -- a numeric index (the 0..n-1 a
    :class:`~pandas.RangeIndex` starts with, and every plain integer or float
    index pandas leaves behind after a mask, a ``dropna``, a sort or a
    ``concat``). Such positional records are tested on the 0..n-1 grid and
    their slopes are per *step* -- the series is not assumed hourly, which a
    blanket ``to_datetime`` conversion of positions would silently be.

    A non-numeric index (dates as strings, ``pd.Timestamp`` objects,
    ``PeriodIndex``) is read as time. The distinction matters: reading an
    integer index as nanoseconds since the epoch -- what the old RangeIndex-only
    test did for anything else -- turned a 0.5-per-step ramp on
    ``pd.Index(arange(n))`` into a slope of 4.3e13 "per day", and left
    ``slope_per_year`` a fabricated 1.6e16.
    """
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
        if not isinstance(idx, pd.DatetimeIndex):
            s = s.copy()
            s.index = pd.DatetimeIndex(s.index)
        else:
            s = s.copy()
        # A NaT is the datetime NaN. Left in, ``_time_grid`` reads it as
        # int64's minimum and puts the row ~2.5e14 days before the record,
        # which tilts every pairwise slope; it has no time coordinate, so it
        # is dropped here and counted in ``n_dropped`` like a missing value.
        if s.index.hasnans:
            s = s[~pd.isna(s.index)]
    return s.sort_index(), positional


def _finite_values(s: pd.Series) -> pd.Series:
    """``s`` with its missing and non-finite (``±inf``) values dropped.

    ``Series.dropna`` keeps ``±inf``, and one infinite value breaks every
    consumer of the record differently: scipy's ``theilslopes`` carries it
    into the pair-wise slopes, the bounded Python selector and the Rust
    kernel see arrays of different lengths, and -- because the positional
    time grid is built from an ``isfinite`` mask over the whole series --
    the grid comes out shorter than the values, a broadcasting crash that
    names neither the row nor the value. An infinite value has no
    measurement behind it, so it is dropped with the NaNs, once, before any
    array is built: both Theil-Sen backends then see the same finite
    record, and ``n`` counts the rows actually used.
    """
    return s[np.isfinite(s.to_numpy())]


def _time_grid(s: pd.Series, x: pd.Series, positional: bool) -> np.ndarray:
    """Time grid for the observed values of ``s`` (``x`` is :func:`_finite_values`).

    Datetime records are measured in days, so hourly, daily and monthly all
    share one unit. Positional records use the *original step indices* with
    gaps preserved: a missing row is a hole in the grid, not a renumbering of
    what survives -- otherwise a positional record with missing values would
    be re-spaced (and, worse, ``trend()`` reading the post-``dropna`` integer
    index as timestamps would silently treat positions 0..n-1 as nanoseconds
    since the epoch). Keeping the original indices makes "per step" mean
    per *real* step and mirror how the datetime branch handles gaps.
    """
    if not positional:
        assert isinstance(x.index, pd.DatetimeIndex)
        return x.index.to_numpy(dtype="datetime64[ns]").astype("int64") / (10**9 * 86400)
    # The index *is* the grid: a RangeIndex gives 0..n-1, and an integer or
    # float index carries the step coordinate the caller meant -- a masked or
    # gap-ed record keeps its real stops instead of being renumbered 0..n_kept.
    # The mask is the same one ``x`` was taken with, so the grid and the
    # values stay one array: an ``±inf`` in the record used to be dropped
    # here but kept in ``x``, and the two arrays went to the estimators at
    # different lengths (a broadcasting error in both backends).
    finite = np.isfinite(s.to_numpy())
    assert int(finite.sum()) == x.size, "the grid and the values must be the same finite record"
    return np.asarray(s.index, dtype=float)[finite]


def _has_time_spacing(s: pd.Series, is_dt: bool) -> bool:
    """Whether a per-year slope conversion is meaningful for this record.

    True only when the index actually measures time (a datetime index with a
    positive median spacing). Positional records get a per-step slope and no
    per-year figure, rather than a conversion that presumes a frequency the
    user never stated.
    """
    return _median_index_days(s, is_dt) is not None


def _median_index_days(s: pd.Series, is_dt: bool) -> float | None:
    """Median spacing of a datetime index in days, else None."""
    if not is_dt or len(s) < 2:
        return None
    deltas = np.diff(s.index.to_numpy("datetime64[ns]").astype("int64"))
    deltas = deltas[deltas > 0]
    if deltas.size == 0:
        return None
    med = float(np.median(deltas)) / (10**9 * 86400)
    return med if med > 0 else None


# ---------------------------------------------------------------------------
# Mann-Kendall
# ---------------------------------------------------------------------------


def _s_statistic(group: np.ndarray) -> int:
    """S = sum over i<j of sign(y_j - y_i) within one group.

    Row-band by row-band so the temporary matrices stay around 2 MB: band row
    r pairs with every later value, and ``d[r, r:]`` is exactly those pairs
    (columns are indexed from ``i+1`` on, so diagonal ``d[r, r]`` is the pair
    ``(i+r, i+r+1)``). Banded in time (O(n^2)), O(n) in memory -- which bounds
    what a classic test can take: a 10-year hourly record in one group is
    ~3.8 billion pairs (tens of seconds, measured); for such records prefer
    the ``seasonal_period`` form, whose groups stay smaller.
    """
    n = group.size
    if n < 2:
        return 0
    from ..core.rust_accel import load_rust

    rs = load_rust()
    if rs is not None:
        s_val, _ = rs.mann_kendall_s(np.ascontiguousarray(group, dtype=np.float64))
        return int(s_val)
    total = 0
    chunk = max(1, int(2_000_000 // n))
    for i in range(0, n, chunk):
        # d[r, c] = group[i + r] - group[i + 1 + c]; valid pair when i+1+c > i+r,
        # i.e. c >= r; row i+r itself (r on the band's top row when the band is
        # shorter than its remaining columns) has no later partner and is skipped.
        d = group[i + 1 : n] - group[i : i + chunk, None]
        rows, cols = d.shape
        mask = np.arange(cols)[None, :] >= np.arange(rows)[:, None]
        total += int(np.sign(d[mask]).sum())
    return total


def _tie_correction(counts: pd.Series) -> int:
    """Sum over tied value-groups of t(t-1)(2t+5); counts holds value frequencies."""
    t = counts[counts > 1].to_numpy(dtype=np.float64)
    if t.size == 0:
        return 0
    return int(np.sum(t * (t - 1) * (2 * t + 5)))


def mann_kendall(
    series: pd.Series | pd.DataFrame,
    *,
    value_col: str | None = None,
    seasonal_period: int | None = None,
) -> TrendTest:
    """Mann-Kendall trend test on one series.

    Parameters
    ----------
    series : Series or DataFrame
        Datetime-indexed (or positionally ordered) values. Missing values are
        dropped and reported in ``n``.
    value_col : str, optional
        Column to test when ``series`` is a DataFrame.
    seasonal_period : int, optional
        Group the test into calendar periods of this length (Sen 1968),
        e.g. 24 for hourly-with-diurnal-structure, 7 for daily-with-weekly,
        12 for monthly-with-annual. The record must contain a whole number of
        full periods after dropping missing values; anything else raises
        :class:`~normet.core.exceptions.DataError` rather than testing uneven
        groups, which is where the variance formula silently breaks. Grouping
        is by *record position* (value ``m`` of each block of ``period``), so
        the alignment assumes a gap-free record: missing hours shift what
        lands in each slot.

    Returns
    -------
    TrendTest
        S, tie-corrected variance, continuity-corrected z and two-sided p.
    """
    s, _ = _to_series(series, value_col)
    x = _finite_values(s)
    if x.size < 8:
        raise DataError(
            f"mann_kendall needs at least 8 observed values, got {x.size} "
            f"(the test's normal approximation is the wrong tool before that)."
        )

    if seasonal_period is not None:
        period = int(seasonal_period)
        if period < 2:
            raise DataError(f"seasonal_period must be >= 2, got {period}.")
        n_periods, remainder = divmod(x.size, period)
        if remainder != 0:
            raise DataError(
                f"a seasonal test with period {period} needs a whole number of "
                f"periods, but the record holds {x.size} values "
                f"({n_periods} full periods + {remainder}). Drop the trailing "
                f"partial period or leave seasonal_period=None."
            )
        g = period
        arr = x.to_numpy()
        # Sen (1968): the S statistic is the sum of the classical S computed
        # *within each calendar slot* -- for a 24 h period, slot m is every
        # value recorded at hour m of the day, ordered by day. Grouping
        # consecutive periods instead (a whole 24 h stretch as one group)
        # measures the cycle's own rise-then-fall shape, not the between-year
        # trend, and comes out systematically signed for any cyclic signal.
        groups = [arr[m::g] for m in range(g)]
        S = sum(map(_s_statistic, groups))
        tie_sum = sum(_tie_correction(pd.Series(gr).value_counts()) for gr in groups)
        # Variance: each slot is an independent classical test with n = the
        # number of groups it holds; the groups are equal in length because
        # the whole-number-of-periods check above passed.
        n_slots = g
        # Per-slot classical variance, summed across the 24 slots:
        # Var(S) of one group of size m is m(m-1)(2m+5)/18 (see Hirsch
        # et al. 1982); the slots are disjoint so their variances add.
        m = len(groups[0])
        var_S = float(n_slots * (m * (m - 1) * (2 * m + 5)) / 18 - tie_sum / 18)
        n_periods_out: int | None = n_slots
    else:
        y = x.to_numpy()
        S = _s_statistic(y)
        # Standard MK variance with tie correction (Hirsch et al. 1982):
        # Var(S) = [n(n-1)(2n+5) - sum_t t(t-1)(2t+5)] / 18.
        var_S = (
            float(x.size * (x.size - 1) * (2 * x.size + 5)) - _tie_correction(x.value_counts())
        ) / 18.0
        n_periods_out = None

    if var_S <= 0:
        # Every value identical: S is 0 and its variance is 0 by the same
        # formula. Report no trend rather than dividing by zero.
        return TrendTest(
            S=0, var_S=0.0, z=0.0, p=1.0, n=x.size, seasonal=False, n_periods=n_periods_out
        )

    if S > 0:
        z = (S - 1) / np.sqrt(var_S)
    elif S < 0:
        z = (S + 1) / np.sqrt(var_S)
    else:
        z = 0.0

    p = 2.0 * (1.0 - NormalDist().cdf(abs(z)))
    return TrendTest(
        S=int(S),
        var_S=var_S,
        z=float(z),
        p=float(p),
        n=x.size,
        seasonal=seasonal_period is not None,
        n_periods=n_periods_out,
    )


# ---------------------------------------------------------------------------
# Theil-Sen
# ---------------------------------------------------------------------------

#: Above this many points, :func:`_theil_sen_large` replaces
#: ``scipy.stats.theilslopes``. scipy's implementation materialises two n x n
#: difference matrices, their boolean mask and the n(n-1)/2 pairwise slopes
#: (plus two masked copies while dividing): ~11 GB of temporaries at n=20,000,
#: measured at 28 s, growing with n^2 -- a three-year hourly record (n~26,000)
#: asks for ~19 GB, an out-of-memory on a laptop. The replacement keeps only
#: the slopes vector and selects in place: 0.9 s at n=20,000 (6.8 s at
#: n=26,280, measured) and no matrix at all. Below the threshold scipy's path
#: is kept, so every result it computes stays bit-identical.
_THEIL_SEN_LARGE = 4_000


def _theil_sen_large(x: np.ndarray, y: np.ndarray, stats: Any) -> tuple[float, float, float]:
    """Theil-Sen slope and Sen (1968) 95 % interval, exactly as
    :func:`scipy.stats.theilslopes` returns them, in O(n^2) time and O(n^2/2)
    memory.

    The median of the pairwise slopes and the two order statistics Sen's
    interval names are selections from the same multiset scipy sorts; this
    builds that multiset row by row -- each point against the earlier ones,
    which is the ``x_i > x_j`` triangle scipy masks -- and selects from it
    in place. No difference matrix, no boolean mask, no masked copies: at
    n=20,000 the 200 M slopes (1.6 GB) are all that is held, and the
    one-pass construction and introselect take under a second instead of 28.

    ``x`` must not have to be sorted; it is sorted on entry to the arithmetic
    of scipy's mask, with ``y`` along. Pairs with equal ``x`` are excluded,
    and a record whose ``x`` has no distinct pair warns and returns NaN, as
    scipy does. The values are bit-identical to scipy's: each slope is the
    same subtraction and division, and the interval's ranks use the same
    formula and the same ``norm.ppf``. The test suite pins that equality.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size > 1 and not bool(np.all(x[1:] >= x[:-1])):
        order = np.argsort(x, kind="stable")
        x, y = x[order], y[order]
    n = x.size
    # The number of earlier points with a strictly smaller x is the width of
    # that point's row in scipy's mask.
    earlier = np.searchsorted(x, x, side="left")
    m = int(earlier.sum())
    if m == 0:
        warnings.warn("All `x` coordinates are identical.", RuntimeWarning, stacklevel=3)
        return float("nan"), float("nan"), float("nan")
    slopes = np.empty(m)
    pos = 0
    for j in range(1, n):
        k = int(earlier[j])
        if k:
            slopes[pos : pos + k] = (y[j] - y[:k]) / (x[j] - x[:k])
            pos += k
    # Sen (1968) equation 2.6, as scipy computes it: the interval's ranks
    # from the tie-corrected variance of the Mann-Kendall S.
    _, nx = np.unique(x, return_counts=True)
    _, ny = np.unique(y, return_counts=True)
    sigsq = (
        n * (n - 1) * (2 * n + 5)
        - sum(int(k) * (int(k) - 1) * (2 * int(k) + 5) for k in nx)
        - sum(int(k) * (int(k) - 1) * (2 * int(k) + 5) for k in ny)
    ) / 18.0
    z = float(stats.norm.ppf(0.025))
    sigma = float(np.sqrt(max(sigsq, 0.0)))
    ru = min(int(np.round((m - z * sigma) / 2.0)), m - 1)
    rl = max(int(np.round((m + z * sigma) / 2.0)) - 1, 0)
    mid_hi = m // 2
    mid_lo = (m - 1) // 2
    slopes.partition(sorted({mid_lo, mid_hi, rl, ru}))
    slope = float(slopes[mid_hi]) if m % 2 else float(slopes[mid_lo] + slopes[mid_hi]) / 2.0
    return slope, float(slopes[rl]), float(slopes[ru])


def _canonical_zero(value: float) -> float:
    """``value`` with a negative zero made positive; every other value exact.

    The pair-slope multiset can hold both signed zeros (a record with runs of
    ``0.0`` and ``-0.0``, or a difference of two equal values appearing in
    both signs). NumPy's ``partition`` -- the Python path -- may then select
    the negative one where the Rust kernel's key order selects the positive,
    which is the only disagreement the backend parity fuzz ever found. Adding
    ``+0.0`` is an exact identity for every non-zero value (and for ``inf``)
    and maps ``-0.0`` to ``+0.0``, so the two backends agree bit for bit
    without moving a number.
    """
    return value + 0.0


def _theil_sen_rust(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Theil-Sen slope and Sen interval from the optional Rust kernel.

    The kernel repeats the pairwise arithmetic of :func:`_theil_sen_large`
    (and of scipy's ``theilslopes``) and selects the same order statistics,
    so the values agree bit for bit; the normal quantile is passed in from
    here because the interval ranks are a function of the host's ``ppf``.
    The one exception is the *sign* of zero when the pair multiset holds
    both signed zeros: the kernel's unsigned key order puts ``-0.0`` first,
    while NumPy's selection may not. :func:`theil_sen` canonicalises that
    sign away (:func:`_canonical_zero`), so the public backends still agree
    bit for bit.
    Requires the ``normet_rust`` extension; see
    :func:`normet.utils._rust.rust_core`.
    """
    from ..utils._rust import rust_core

    core = rust_core()
    stats = require_scipy_stats()
    z = float(stats.norm.ppf(0.025))
    slope, low, high, _n_pairs, degenerate = core.theil_sen_interval(
        np.ascontiguousarray(x, dtype=float),
        np.ascontiguousarray(y, dtype=float),
        z,
    )
    if degenerate:
        warnings.warn("All `x` coordinates are identical.", RuntimeWarning, stacklevel=3)
    return float(slope), float(low), float(high)


def theil_sen(
    series: pd.Series | pd.DataFrame,
    *,
    value_col: str | None = None,
    backend: str = "python",
) -> TrendSlope:
    """Robust Theil-Sen slope against time.

    ``backend="rust"`` runs the same estimator through the optional
    ``normet_rust`` extension (built from ``rust/normet-python``): identical
    numbers, but the pairwise slopes are built in compiled code instead of a
    per-row Python loop, and above a few thousand points the kernel avoids
    scipy's quadratic temporaries at every n rather than above the 4 000-point
    threshold. The default ``"python"`` path is untouched.

    The slope is the median pair-wise slope (``scipy.stats.theilslopes``),
    robust to the occasional extreme spike a pollution event leaves in the
    record. ``ci_low`` / ``ci_high`` are the analytic Sen (1968) 95 %
    interval on the slope (equation 2.6 there, as implemented by scipy),
    which unlike a percentile of pair slopes does account for the number of
    pairs and shrinks as the record grows.

    Above :data:`_THEIL_SEN_LARGE` points the same three numbers come from
    :func:`_theil_sen_large`, which builds the pairwise slopes without
    scipy's n x n temporaries -- a multi-year hourly record would otherwise
    need gigabytes for a matrix it immediately discards.

    Missing values **and non-finite values (``±inf``)** are dropped before
    either backend is called, so the two see the same finite record and
    agree on input containing an infinite spike (previously the Python
    backend carried the infinity through while the Rust kernel rejected the
    whole call). A negative zero slope/limit is reported as ``+0.0``: the
    sign of zero is not a number the estimators can promise, and
    canonicalising it keeps the backends bit-identical.
    """
    if backend not in ("python", "rust"):
        raise ConfigError(f"`backend` must be 'python' or 'rust', got {backend!r}.")
    stats = require_scipy_stats()
    s, positional = _to_series(series, value_col)
    x = _finite_values(s)
    if x.size < 4:
        raise DataError(f"theil_sen needs at least 4 observed values, got {x.size}.")
    xtime = _time_grid(s, x, positional)
    y = x.to_numpy()
    if backend == "rust":
        slope, ci_low, ci_high = _theil_sen_rust(xtime, y)
    elif x.size > _THEIL_SEN_LARGE:
        slope, ci_low, ci_high = _theil_sen_large(xtime, y, stats)
    else:
        res = stats.theilslopes(y, xtime)
        slope, ci_low, ci_high = float(res.slope), float(res.low_slope), float(res.high_slope)
    # The sign of a zero slope is the one bit the two backends may disagree on;
    # canonicalise it here so "identical numbers" means identical bits too.
    slope, ci_low, ci_high = (
        _canonical_zero(slope),
        _canonical_zero(ci_low),
        _canonical_zero(ci_high),
    )
    out = TrendSlope(
        slope=slope,
        ci_low=ci_low,
        ci_high=ci_high,
        n=x.size,
        time_unit="step" if positional else "day",
    )
    if _has_time_spacing(s, is_dt=not positional):
        # xtime is in days, so the slope is per day; per-year is the fixed
        # 365.25 days regardless of sampling frequency.
        days = 365.25
        return TrendSlope(
            slope=out.slope,
            ci_low=out.ci_low,
            ci_high=out.ci_high,
            n=out.n,
            time_unit=out.time_unit,
            slope_per_year=out.slope * days,
            ci_low_per_year=out.ci_low * days,
            ci_high_per_year=out.ci_high * days,
        )
    return out


# ---------------------------------------------------------------------------
# Serial-correlation diagnostic + block bootstrap
# ---------------------------------------------------------------------------


def _ar1_residuals_acf(y: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    """ACF(1) of the OLS trend residuals and a large-sample p-value.

    ``acf1 = sum(r_t r_{t-1}) / sum(r_t^2)`` is the sample autocorrelation
    (the divisor is the summed squares, not divided by n again -- a
    ``/n`` on the numerator that survives to the division would scale the
    statistic by 1/n and make it always read as zero). Returns ``(acf1, p)``
    with ``p = 2(1-Phi(|acf1| * sqrt(n)))``: under a no-autocorrelation
    null the sample ACF(1) is approximately N(0, 1/n). The divisor for OLS
    residuals is slightly different in principle (they are constrained to
    sum to zero), but for the diagnostic's purpose the plain sample formula
    is the right size.
    """
    n = y.size
    if n < 8:
        return float("nan"), float("nan")
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (slope * x + intercept)
    denom = float(np.sum(resid**2))
    if denom <= 0:
        return 0.0, 1.0
    acf1 = float(np.sum(resid[1:] * resid[:-1])) / denom
    z = acf1 * np.sqrt(n)
    p = 2.0 * (1.0 - NormalDist().cdf(abs(z)))
    return float(acf1), float(p)


def _default_block_length(n: int, med_days: float | None = None) -> int:
    """Moving-block length: the longer of ``3 n^(1/3)`` and one calendar week.

    The Politis-Romano ``3 n^(1/3)`` asymptote is what consistency needs as
    n grows; the week floor is what the *data* needs while n is still small
    -- for hourly records it keeps the weekly cycle inside a block, which the
    raw heuristic would not (``3 * 8760^(1/3)`` is only ~2.6 days). The floor
    applies to sub-daily records; daily and coarser records use the plain
    heuristic, whose annual-scale blocks already cover their cycle.
    """
    length = int(max(3, round(3 * n ** (1.0 / 3.0))))
    if med_days is not None and 0 < med_days < 1:
        length = max(length, int(-(-7 // med_days)))  # ceil of one week
    return int(min(length, n // 3)) if n >= 9 else 3


def _ols_slope(x: np.ndarray, y: np.ndarray) -> float:
    """Ordinary-least-squares slope for one bootstrap replicate (O(n))."""
    sx = x.sum()
    sy = y.sum()
    sxy = float(np.dot(x, y))
    sxx = float(np.dot(x, x))
    denom = x.size * sxx - sx * sx
    if denom == 0:
        return float("nan")
    return (x.size * sxy - sx * sy) / denom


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
    """Block bootstrap of the trend slope.

    ``scheme="moving"`` (default) draws blocks of ``block_length`` contiguous
    points from ``(x, y)`` with replacement and recomputes the slope -- the
    moving-block bootstrap, which repairs serial correlation in the series.
    ``scheme="residual"`` fits the Theil-Sen line once, then resamples
    contiguous blocks of its residuals and adds them back to the fitted values,
    holding the time grid fixed: the residual block bootstrap, which preserves
    the trend and resamples only its low-frequency noise (the protocol a
    published monthly trend interval may state).

    ``estimator`` is the per-replicate slope: ``"ols"`` (default, O(n) and the
    only practical one on a long record) or ``"theil-sen"`` (robust, O(n^2) per
    draw; meant for a monthly or otherwise short series).
    """
    n = x.size
    rng = np.random.default_rng(seed)
    positions = np.arange(n)
    n_starts = n - block_length + 1
    full = n // block_length
    remain = n - full * block_length
    fit = resid = None
    if scheme == "residual":
        stats = require_scipy_stats()
        # The full-record Theil-Sen fit here is the same n x n allocation the
        # public ``theil_sen`` now bounds for long records; an hourly record of
        # three years would take ~19 GB before the first draw. Use the bounded
        # selector above the threshold as well, and read the intercept the way
        # scipy does by default (``median(y) - slope * median(x)``, the
        # ``method="separate"`` line of scipy >= 1.13).
        if n > _THEIL_SEN_LARGE:
            base_slope = _theil_sen_large(x, y, stats)[0]
            base_intercept = float(np.median(y) - base_slope * np.median(x))
        else:
            base_slope, base_intercept, _, _ = stats.theilslopes(y, x)
        fit = base_intercept + base_slope * x
        resid = y - fit
    slopes = np.empty(n_bootstrap)
    from ..core.rust_accel import load_rust

    rs = load_rust()
    if estimator == "ols" and rs is not None and n_starts > 0:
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

    for b in range(n_bootstrap):
        starts = rng.integers(0, n_starts, size=full)
        idx = (
            np.concatenate([positions[s : s + block_length] for s in starts])
            if full
            else np.empty(0, dtype=int)
        )
        if remain > 0 and n_starts > 0:
            s0 = int(rng.integers(0, n_starts))
            idx = np.concatenate([idx, positions[s0 : s0 + remain]])
        if scheme == "residual":
            assert fit is not None and resid is not None
            xb, yb = x, fit + resid[idx]
        else:
            xb, yb = x[idx], y[idx]
        if estimator == "theil-sen":
            slopes[b] = float(require_scipy_stats().theilslopes(yb, xb)[0])
        else:
            slopes[b] = _ols_slope(xb, yb)
    return slopes


# ---------------------------------------------------------------------------
# Piecewise (segmented) trend breaks
# ---------------------------------------------------------------------------


def _prefix_sums(
    x: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cumulative sums of the five quantities an OLS fit on any sub-range needs.

    Each array is padded with a leading zero, so the sum of the open range
    ``[i, j)`` is the difference of two entries, ``S[j] - S[i]``, and the
    OLS residual sum of squares of any segment is O(1) -- ``SSE = Syy_c -
    Sxy_c^2 / Sxx_c`` on centered moments. That is what lets the whole-grid
    split search below run in O(n) per segment instead of O(n^2).
    """
    zero = np.zeros(1)
    return (
        np.concatenate([zero, np.cumsum(x)]),
        np.concatenate([zero, np.cumsum(y)]),
        np.concatenate([zero, np.cumsum(x * x)]),
        np.concatenate([zero, np.cumsum(y * y)]),
        np.concatenate([zero, np.cumsum(x * y)]),
    )


def _segment_sse(
    pre: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    i: int,
    j: int,
) -> float:
    """OLS residual sum of squares of the points ``[i, j)``, from prefix sums."""
    Sx, Sy, Sxx, Syy, Sxy = pre
    m = j - i
    if m < 2:
        return float("nan")
    sx = Sx[j] - Sx[i]
    sy = Sy[j] - Sy[i]
    sxx = Sxx[j] - Sxx[i]
    syy = Syy[j] - Syy[i]
    sxy = Sxy[j] - Sxy[i]
    sxx_c = sxx - sx * sx / m  # centered second moment of x
    if sxx_c <= 1e-12:
        # x (nearly) constant: only a mean is identifiable; the squared
        # deviation of y from its own mean is the attainable fit.
        return float(max(0.0, syy - sy * sy / m))
    syy_c = syy - sy * sy / m
    sxy_c = sxy - sx * sy / m
    sse = syy_c - sxy_c * sxy_c / sxx_c
    return float(max(0.0, sse))


def _bic(sse: float, n: int, n_segments: int) -> float:
    """BIC of a piecewise-linear fit: each segment carries slope + intercept.

    Three parameters per segment (slope, intercept, noise variance). ``-inf``
    for a perfect fit (SSE = 0) keeps the comparisons below total: two
    perfect fits tie, so an exact linear record stops at one segment instead
    of splitting on numerical noise.
    """
    if sse <= 0.0:
        return float("-inf")
    return float(n * np.log(sse / n) + 3.0 * n_segments * np.log(n))


def _segment_sse_range(
    pre: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    i: int,
    j: int,
    c: np.ndarray,
) -> np.ndarray:
    """Two-segment OLS SSE, for every candidate split at once.

    For each candidate ``k`` in the vector ``c``, returns the SSE of the
    piecewise-linear fit with one break at ``k`` over the range ``[i, j)``
    -- the SSE of ``[i, k)`` plus the SSE of ``[k, j)`` -- evaluated from
    the prefix sums. One vectorised pass over all candidates instead of one
    O(1) call per candidate is what keeps the bootstrap search (which
    replays this scan ``n_bootstrap`` times) cheap. Small numerical
    negatives are clipped at zero, same as :func:`_segment_sse`.
    """
    Sx, Sy, Sxx, Syy, Sxy = pre
    # left pieces [i, k) + right pieces [k, j), both at once:
    return _sse_vec(Sx, Sy, Sxx, Syy, Sxy, i, c) + _sse_vec_rev(Sx, Sy, Sxx, Syy, Sxy, c, j)


def _sse_vec(
    Sx: np.ndarray,
    Sy: np.ndarray,
    Sxx: np.ndarray,
    Syy: np.ndarray,
    Sxy: np.ndarray,
    i: int,
    c: np.ndarray,
) -> np.ndarray:
    """SSE of the pieces ``[i, k)`` for each candidate end ``k`` in ``c``."""
    m = c - i
    sx = Sx[c] - Sx[i]
    sy = Sy[c] - Sy[i]
    sxx = Sxx[c] - Sxx[i]
    syy = Syy[c] - Syy[i]
    sxy = Sxy[c] - Sxy[i]
    sxx_c = sxx - sx * sx / m
    syy_c = syy - sy * sy / m
    sxy_c = sxy - sx * sy / m
    # A piece whose x values coincide (duplicate timestamps) has no slope to
    # fit; the mean is the whole fit, as in ``_segment_sse``. Without the
    # guard the division was 0/0 and a NaN SSE won the split search.
    with np.errstate(invalid="ignore", divide="ignore"):
        sse = np.where(
            sxx_c > 1e-12,
            syy_c - sxy_c * sxy_c / np.where(sxx_c > 1e-12, sxx_c, 1.0),
            syy_c,
        )
    return np.clip(sse, 0.0, None)


def _sse_vec_rev(
    Sx: np.ndarray,
    Sy: np.ndarray,
    Sxx: np.ndarray,
    Syy: np.ndarray,
    Sxy: np.ndarray,
    c: np.ndarray,
    j: int,
) -> np.ndarray:
    """SSE of the pieces ``[k, j)`` for each candidate start ``k`` in ``c``."""
    m = j - c
    sx = Sx[j] - Sx[c]
    sy = Sy[j] - Sy[c]
    sxx = Sxx[j] - Sxx[c]
    syy = Syy[j] - Syy[c]
    sxy = Sxy[j] - Sxy[c]
    sxx_c = sxx - sx * sx / m
    syy_c = syy - sy * sy / m
    sxy_c = sxy - sx * sy / m
    with np.errstate(invalid="ignore", divide="ignore"):
        sse = np.where(
            sxx_c > 1e-12,
            syy_c - sxy_c * sxy_c / np.where(sxx_c > 1e-12, sxx_c, 1.0),
            syy_c,
        )
    return np.clip(sse, 0.0, None)


def _scan_split(
    pre: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    i: int,
    j: int,
    min_segment: int,
) -> tuple[int | None, float, float]:
    """Best single split of segment ``[i, j)`` by SSE reduction.

    Vectorised over every admissible candidate position at once (both
    pieces at least ``min_segment`` points; the break sits *after* point
    ``c-1``, so a candidate ``c`` means the new regime starts at point
    ``c``). Returns ``(best_c, sse_before, sse_after)`` -- ``best_c`` is
    None when the segment is too short to split.
    """
    now = _segment_sse(pre, i, j)
    lo = i + min_segment
    hi = j - min_segment
    if hi < lo:
        return None, now, float("inf")
    c = np.arange(lo, hi + 1)
    after = _segment_sse_range(pre, i, j, c)
    k = int(np.argmin(after))
    return int(c[k]), now, float(after[k])


def _greedy_segments(
    x: np.ndarray,
    y: np.ndarray,
    max_segments: int,
    min_segment: int,
) -> tuple[list[tuple[int, int]], float, int, tuple[int, float] | None]:
    """Greedy forward segmentation: repeatedly split the worst segment.

    Each round picks the split (over all current segments) with the largest
    SSE reduction, and accepts it only when BIC says the extra parameters
    earn their keep -- BIC is the per-round *stopping* rule, the bootstrap
    gate in :func:`detect_trend_breaks` being the one that decides what is
    reported. Returns ``(segments, sse, n_segments, first_candidate)``;
    ``segments`` is sorted by start, and ``first_candidate`` is
    ``(position, sse_reduction_pct)`` of the best split the first round
    found *before* the BIC gate -- so a record that ends up as one regime
    still shows where the search wanted to cut and how much it gained.
    """
    n = x.size
    pre = _prefix_sums(x, y)
    total = _segment_sse(pre, 0, n)
    segs: list[tuple[int, int]] = [(0, n)]
    first_candidate: tuple[int, float] | None = None
    k = 1
    while k < max_segments:
        best_gain: float | None = None
        best_cut: tuple[int, int, int] | None = None  # (i, j, c)
        bic_now = _bic(total, n, k)
        for i, j in segs:
            c, now, after = _scan_split(pre, i, j, min_segment)
            if c is None:
                continue
            if k == 1 and i == 0:
                # positive pct = the split's SSE reduction, recorded even
                # when the BIC gate below rejects the split.
                first_candidate = (c, 100.0 * (now - after) / now) if now > 0 else (c, 0.0)
            gain = now - after
            if not np.isfinite(gain) or gain <= 0.0 or _bic(total - gain, n, k + 1) >= bic_now:
                continue
            if best_gain is None or gain > best_gain:
                best_gain = gain
                best_cut = (i, j, c)
        if best_cut is None or best_gain is None:
            break
        i, j, c = best_cut
        segs = [seg for seg in segs if seg != (i, j)] + [(i, c), (c, j)]
        total -= best_gain
        k += 1
    segs.sort()
    return segs, total, k, first_candidate


def _block_indices(n: int, block_length: int, rng: np.random.Generator) -> np.ndarray:
    """Indices of one moved-block resample of ``n`` points (same scheme as
    :func:`_block_bootstrap_slopes`: full blocks, truncated tail)."""
    positions = np.arange(n)
    n_starts = n - block_length + 1
    full = n // block_length
    remain = n - full * block_length
    idx = (
        np.concatenate(
            [positions[s : s + block_length] for s in rng.integers(0, n_starts, size=full)]
        )
        if full
        else np.empty(0, dtype=int)
    )
    if remain > 0:
        s0 = int(rng.integers(0, n_starts))
        idx = np.concatenate([idx, positions[s0 : s0 + remain]])
    return idx


def _break_search_p(
    x: np.ndarray,
    y: np.ndarray,
    max_segments: int,
    min_segment: int,
    improvement_obs: float,
    block_length: int,
    n_bootstrap: int,
    seed: int,
) -> float:
    """Block-bootstrap p-value for the best-split improvement.

    Each replicate re-runs the *entire* greedy search on a moved-block
    resample of the (time, value) pairs and records how much pure-noise
    searching improved over that replicate's single-segment fit. Comparing
    the observed improvement against that null distribution corrects for
    having looked at n-1 possible positions (and for the autocorrelation,
    which the block sampling preserves) -- the two things a grid search and
    a classical F-test both get wrong on this kind of record.
    """
    n = x.size
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_bootstrap):
        idx = _block_indices(n, block_length, rng)
        xb, yb = x[idx], y[idx]
        pre = _prefix_sums(xb, yb)
        sse_single_rep = _segment_sse(pre, 0, n)
        _, sse_best_rep, _, _ = _greedy_segments(xb, yb, max_segments, min_segment)
        if sse_single_rep - sse_best_rep >= improvement_obs - 1e-9:
            ge += 1
    return (1 + ge) / (1 + n_bootstrap)


def _segment_theil_sen(
    xtime: np.ndarray,
    y: np.ndarray,
    i: int,
    j: int,
    *,
    positional: bool,
) -> TrendSlope:
    """Theil-Sen slope of one segment ``[i, j)`` straight off the time grid.

    The fit goes on the *time coordinates themselves*, not on a re-sliced
    original series: slicing a positional record would renumber its index
    (or leave the hole ``trend()`` documents) and a datetime slice would
    re-run the whole ``_to_series`` machinery for no reason. The per-year
    conversion is applied when the spacing is temporal, mirroring
    :func:`theil_sen`.
    """
    stats = require_scipy_stats()
    if j - i > _THEIL_SEN_LARGE:
        # A break on a multi-year hourly record leaves segments far above the
        # threshold, and scipy's n x n temporaries would be gigabytes for the
        # reporting fit alone -- the same allocation ``theil_sen`` bounds.
        slope, ci_low, ci_high = _theil_sen_large(xtime[i:j], y[i:j], stats)
    else:
        res = stats.theilslopes(y[i:j], xtime[i:j])
        slope = float(res.slope)
        ci_low = float(res.low_slope)
        ci_high = float(res.high_slope)
    out = TrendSlope(
        slope=slope,
        ci_low=ci_low,
        ci_high=ci_high,
        n=j - i,
        time_unit="step" if positional else "day",
    )
    if not positional:
        out = TrendSlope(
            slope=out.slope,
            ci_low=out.ci_low,
            ci_high=out.ci_high,
            n=out.n,
            time_unit=out.time_unit,
            slope_per_year=out.slope * 365.25,
            ci_low_per_year=out.ci_low * 365.25,
            ci_high_per_year=out.ci_high * 365.25,
        )
    return out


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
) -> TrendBreaks:
    """Piecewise (segmented) trend test: where does the trend break, if it does.

    A single-slope record that changes level or slope part-way through
    (a policy year, a lockdown) either shows the change diluted into a
    weaker, muddier trend or hides it behind the significance threshold --
    the honest question is *where* the regime changes and *how* the slope
    differs between regimes. This function splits the record into at most
    ``max_segments`` linear segments, each reported with its own Theil-Sen
    slope and Sen (1968) interval (robust to the spikes a pollution event
    leaves inside a segment).

    The split itself comes from a full O(n) grid search -- the two-segment
    SSE of every candidate position is O(1) from prefix sums -- and it is
    accepted only under a two-part gate, because a grid searched over n-1
    positions *always* finds something:

    1. per round, the split must improve the BIC over the current fit, so
       the extra slope + intercept earn their keep;
    2. the SSE improvement of the final fit over the single-segment fit is
       compared with the same search re-run on moved-block resamples of the
       series: the p-value of observing an improvement at least that large
       is what a record without a break would produce, and it is the
       multiple-testing-corrected, autocorrelation-aware test.

    A break is reported only when both gates pass; otherwise the record is
    reported as one regime, with the best split's position and p kept in
    ``p_value`` and ``notes`` so a report can say what was looked at.

    Parameters
    ----------
    series : Series or DataFrame
        The series to segment -- typically the emission component from
        :func:`normet.decompose`. Missing values are dropped and counted.
    value_col : str, optional
        Column when ``series`` is a DataFrame.
    name : str, optional
        Label for the one-line report; defaults to the series name.
    max_segments : int, default 2
        Upper bound on segments (one split with the default). Greedy
        forward segmentation stops earlier when no further split improves
        the BIC.
    min_segment : int, optional
        Minimum points per segment. Defaults to the longer of 28 and 5 % of
        the record, which for hourly data keeps each regime at least a few
        days and bars splits pinned to one end of the record.
    alpha : float, default 0.05
        Threshold the bootstrap p-value must fall below for a break to be
        reported.
    block_length : int, optional
        Bootstrap block length in points; defaults to the same heuristic as
        :func:`trend` (longer of ``3 n^(1/3)`` and a calendar week for
        sub-daily records).
    n_bootstrap : int, default 500
        Replicates of the search under the block-bootstrapped null.
    seed : int, default 7654321
        RNG seed; the result is bit-identical across runs.

    Returns
    -------
    TrendBreaks
    """
    s, positional = _to_series(series, value_col)
    x = _finite_values(s)
    n_dropped = int(s.size - x.size)
    n = x.size
    if n < 40:
        raise DataError(
            f"detect_trend_breaks needs at least 40 observed values, got {n} -- "
            "a split test on fewer is a statement about the noise, not the record."
        )
    if int(max_segments) < 2:
        raise DataError(f"max_segments must be at least 2, got {max_segments}.")
    if not 0.0 < alpha < 1.0:
        raise DataError(f"alpha must lie in (0, 1), got {alpha}.")
    if int(n_bootstrap) < 50:
        raise DataError(
            f"n_bootstrap must be at least 50 (the p-value's resolution is "
            f"1/{n_bootstrap}), got {n_bootstrap}."
        )

    min_seg = int(min_segment) if min_segment is not None else max(28, n // 20)
    if min_seg < 2:
        raise DataError(f"min_segment must be at least 2, got {min_seg}.")
    if 2 * min_seg > n:
        raise DataError(
            f"min_segment={min_seg} leaves no room for two segments "
            f"({2 * min_seg} > {n} observed values); pass a smaller min_segment."
        )

    xtime = _time_grid(s, x, positional)
    y = x.to_numpy()

    pre = _prefix_sums(xtime, y)
    sse_single = _segment_sse(pre, 0, n)
    segs, sse_final, k, first_candidate = _greedy_segments(xtime, y, int(max_segments), min_seg)
    bic_single = _bic(sse_single, n, 1)
    bic_final = _bic(sse_final, n, k)
    # The first round's best candidate is the *reportable* break: it exists
    # whether or not the BIC gate accepted it, so a record reported as one
    # regime still says where the search wanted to cut.
    best_break = None if first_candidate is None else x.index[first_candidate[0]]
    best_split_pct = 0.0 if first_candidate is None else float(first_candidate[1])

    result = TrendBreaks(
        name=name or (str(s.name) if s.name is not None else "series"),
        n=n,
        n_dropped=n_dropped,
        time_unit="day" if not positional else "step",
        starts=[],
        ends=[],
        segments=[],
        n_segments=1,
        best_break=best_break,
        best_split_pct=best_split_pct,
        sse_single=sse_single,
        sse_segmented=sse_final,
        improvement_pct=0.0 if sse_single <= 0 else 100.0 * (1.0 - sse_final / sse_single),
        bic_single=bic_single,
        bic_segmented=bic_final,
        alpha=float(alpha),
        max_segments=int(max_segments),
        min_segment=min_seg,
    )

    if k == 1:
        result.notes.append(
            "No split passed the BIC gate; the record is one regime. The "
            f"search's best candidate cut is recorded (best_break="
            f"{_fmt_index(result.best_break)}, best_split_pct="
            f"{result.best_split_pct:.1f})."
        )
        result.segments = [theil_sen(s)]
        result.starts = [x.index[0]]
        result.ends = [x.index[-1]]
        return result

    bl = (
        int(block_length)
        if block_length is not None
        else _default_block_length(n, med_days=_median_index_days(s, is_dt=not positional))
    )
    bl = max(1, min(bl, n // 3))
    improvement_obs = sse_single - sse_final
    p = _break_search_p(
        xtime,
        y,
        int(max_segments),
        min_seg,
        improvement_obs,
        bl,
        int(n_bootstrap),
        int(seed),
    )
    result.block_length = bl
    result.n_bootstrap = int(n_bootstrap)
    result.p_value = float(p)
    result.significant = p < alpha
    log.debug(
        "detect_trend_breaks(%s): %d segments, SSE %.4g -> %.4g, bootstrap p=%.4g",
        result.name,
        k,
        sse_single,
        sse_final,
        p,
    )

    if not result.significant:
        # The grid found a split and BIC liked it, but the search under the
        # null found splits just as good: report one regime and say why.
        result.notes.append(
            f"Best split at {_fmt_index(result.best_break)} cuts the SSE by "
            f"{result.improvement_pct:.1f}%, but the same search on "
            f"{int(n_bootstrap)} block-bootstrapped resamples reaches an "
            f"improvement at least that large with p={p:.3g} >= alpha="
            f"{alpha}: one regime reported, no break claimed."
        )
        result.segments = [theil_sen(s)]
        result.starts = [x.index[0]]
        result.ends = [x.index[-1]]
        return result

    result.n_segments = k
    result.starts = [x.index[i] for i, _ in segs]
    result.ends = [x.index[j - 1] for _, j in segs]
    # Theil-Sen per segment, fit on the time grid directly (see
    # _segment_theil_sen) so a positional record with holes is neither
    # renumbered nor misread, and the Sen interval / per-year units follow
    # the whole-record code path. min_segment keeps each piece long enough
    # for a median-of-pairs to mean anything.
    result.segments = [_segment_theil_sen(xtime, y, i, j, positional=positional) for i, j in segs]
    nbreaks = f"{k - 1} break" + ("" if k - 1 == 1 else "s")
    result.notes.append(
        f"{nbreaks} accepted: each passed the BIC gate and the block-"
        f"bootstrap gate (p={p:.3g} < alpha={alpha}, {n_bootstrap} resamples, "
        f"block length {bl}). Segment slopes are Theil-Sen per segment; "
        "compare adjacent segments against their Sen intervals rather than "
        "re-testing the split."
    )
    return result


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def require_scipy_stats() -> Any:
    # Deferred: ~0.8 s to import, and `import normet` should stay fast (see
    # normet.utils.metrics for the same call). scipy ships without type
    # stubs for this purpose and the call sites treat the result as Any.
    from scipy import stats  # noqa: PLC0415

    return stats


def trend(
    series: pd.Series | pd.DataFrame,
    *,
    value_col: str | None = None,
    name: str | None = None,
    seasonal_period: int | None = None,
    test_alpha: float = 0.05,
    block_length: int | None = None,
    n_bootstrap: int = 1000,
    seed: int = 7_654_321,
    bootstrap_scheme: str = "moving",
    replicate_estimator: str = "ols",
) -> TrendResult:
    """Trend test + robust slope + honest error bars, for one series.

    Runs :func:`mann_kendall` and :func:`theil_sen`, then asks whether the
    residuals of a linear fit are autocorrelated. If they are (which hourly
    normalised almost always is), the Theil-Sen interval -- which assumes
    independent sampling -- is supplemented with a moving-block bootstrap
    standard error, bootstrap interval and a Wald p-value from that
    bootstrap SE. The Mann-Kendall p-value is always the classical one:
    there is no equally standard autocorrelated variant, so the result
    carries an explicit note rather than pretending it was corrected.

    A known asymmetry, documented rather than hidden: the bootstrap SE is
    estimated from OLS replicate slopes (fast, O(n) per replicate), while the
    point estimate and the classical interval are Theil-Sen. The block
    sampling is what repairs the autocorrelation in either case, but on a
    record riddled with extreme spikes the OLS variance -- not the robust
    variance -- is what the bootstrap measures, so read ``p_wald_boot`` as
    the corrected significance of the *OLS* trend.

    Parameters
    ----------
    series : Series or DataFrame
        The series to test -- typically the emission component from
        :func:`normet.decompose` or a deweathered ``normalised`` column.
    value_col : str, optional
        Column when ``series`` is a DataFrame.
    name : str, optional
        Label reported in ``str(result)``; defaults to the series name.
    seasonal_period : int, optional
        Forwarded to :func:`mann_kendall` (Sen 1968 seasonal test).
    test_alpha : float, default 0.05
        Threshold at which the AR(1) diagnostic triggers the bootstrap.
    block_length : int, optional
        Bootstrap block length in points. Defaults to the longer of the
        Politis-Romano ``3 n^(1/3)`` heuristic and one calendar week for
        sub-daily records, so the weekly cycle stays inside a block.
    n_bootstrap : int, default 1000
        Bootstrap replicates.
    seed : int, default 7654321
        RNG seed; the bootstrap output is bit-identical across runs.
    bootstrap_scheme : {"moving", "residual"}, default "moving"
        How the block bootstrap resamples. "moving" draws contiguous blocks of
        the series and recomputes the slope, repairing serial correlation in
        the values themselves. "residual" holds the fitted Theil-Sen line and
        resamples blocks of its residuals, adding them back to the fitted
        values -- the trend is preserved and only its low-frequency noise is
        resampled (the monthly residual-block protocol).
    replicate_estimator : {"ols", "theil-sen"}, default "ols"
        Slope recomputed in each replicate. "ols" is O(n) per draw and the
        only practical choice on a long record; "theil-sen" is robust but
        O(n^2) per draw, meant for a monthly or otherwise short series.

    Returns
    -------
    TrendResult
    """
    s, positional = _to_series(series, value_col)
    x = _finite_values(s)
    n_dropped = int(s.size - x.size)
    if x.size < 15:
        raise DataError(
            f"trend() needs at least 15 observed values, got {x.size} -- a trend "
            "test on fewer is a statement about the noise, not the trend."
        )

    # The *original* series goes to both sub-tests: each re-runs
    # ``_to_series`` internally, and feeding them the post-``dropna`` series
    # would change what an integer index resolves to (a ``RangeIndex`` with a
    # hole becomes a plain int index, which a fresh ``_to_series`` would read
    # as nanoseconds-since-epoch timestamps).
    from ..core.rust_accel import load_rust

    test = mann_kendall(s, seasonal_period=seasonal_period)
    slope = theil_sen(s, backend="rust" if load_rust() is not None else "python")

    xtime = _time_grid(s, x, positional)
    y = x.to_numpy()
    acf1, acf_p = _ar1_residuals_acf(y, xtime)
    autocorrelated = bool(np.isfinite(acf_p) and acf_p < test_alpha)

    result = TrendResult(
        name=name or (str(s.name) if s.name is not None else "series"),
        n=x.size,
        n_dropped=n_dropped,
        test=test,
        slope=slope,
        ar1_acf=acf1,
        ar1_p=acf_p,
        ar_autocorrelated=autocorrelated,
    )
    scheme = str(bootstrap_scheme).strip().lower()
    if scheme not in ("moving", "residual"):
        raise DataError(
            f"bootstrap_scheme must be 'moving' or 'residual', got {bootstrap_scheme!r}."
        )
    estimator = str(replicate_estimator).strip().lower().replace("_", "-")
    if estimator == "theilsen":
        estimator = "theil-sen"
    if estimator not in ("ols", "theil-sen"):
        raise DataError(
            f"replicate_estimator must be 'ols' or 'theil-sen', got {replicate_estimator!r}."
        )
    if estimator == "theil-sen" and x.size > 5_000:
        raise DataError(
            f"a Theil-Sen replicate on {x.size:,} points is O(n^2) -- seconds per "
            "draw, so hours over a default bootstrap; aggregate the series "
            "(e.g. monthly means), lower n_bootstrap, or use "
            "replicate_estimator='ols'."
        )
    # The moving-block bootstrap is the autocorrelation correction: without AR(1)
    # residuals the Theil-Sen interval stands.  A residual bootstrap is an explicit
    # request for that interval and runs whether or not the diagnostic fired.
    if not autocorrelated and scheme == "moving":
        result.notes.append(
            "AR(1) residual autocorrelation not significant; the Theil-Sen interval is used as-is."
        )
        return result
    bl = (
        int(block_length)
        if block_length is not None
        else _default_block_length(x.size, med_days=_median_index_days(x, is_dt=not positional))
    )
    bl = max(1, min(bl, x.size // 3))
    boots = _block_bootstrap_slopes(
        xtime,
        y,
        block_length=bl,
        n_bootstrap=int(n_bootstrap),
        seed=int(seed),
        scheme=scheme,
        estimator=estimator,
    )
    finite = np.isfinite(boots)
    if finite.sum() < 10:
        result.notes.append(
            f"only {int(finite.sum())} of {n_bootstrap} bootstrap replicates were "
            "finite; no bootstrap interval reported."
        )
        return result

    b = boots[finite]
    se = float(b.std(ddof=1))
    lo, hi = (float(q) for q in np.percentile(b, [2.5, 97.5]))
    result.block_length = bl
    result.n_bootstrap = int(finite.sum())
    log.debug(
        "trend(%s): block bootstrap %d replicates, block length %d",
        result.name,
        int(finite.sum()),
        bl,
    )
    if se > 0:
        result.boot_slope_se = se
        result.boot_ci_low = lo
        result.boot_ci_high = hi
        z_wald = slope.slope / se
        result.p_wald_boot = float(2 * (1 - NormalDist().cdf(abs(z_wald))))
    result.notes.append(
        (
            f"AR(1) residual autocorrelation {acf1:.2f} (p={acf_p:.2g}) < {test_alpha}: "
            if autocorrelated
            else f"AR(1) residual autocorrelation {acf1:.2f} (p={acf_p:.2g}) not "
            "significant; residual block bootstrap requested: "
        )
        + f"{scheme} block bootstrap (length {bl}, {int(finite.sum())} replicates, "
        f"{estimator} replicate slope) used for the slope interval. The Mann-Kendall "
        "p-value above is the classical one and is anti-conservative under this "
        "autocorrelation; read the bootstrap p_wald as the corrected test."
    )
    return result
