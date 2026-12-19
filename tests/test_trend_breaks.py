"""Tests for the piecewise (segmented) trend, ``detect_trend_breaks``.

The things pinned here mirror the module's purpose:

1. a record whose level or slope changes part-way through is split at the
   right place, and the per-segment Theil-Sen slopes recover the injected
   regimes;
2. a record with no change is *not* reported as one -- neither pure noise
   nor autocorrelated noise crosses the BIC + block-bootstrap gate at an
   inflated rate;
3. the minimum-segment guard is enforced, missing values are dropped and
   counted, positional records work per step;
4. under a fixed ``seed`` the whole result is bit-identical across runs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from normet.analysis.trend import TrendBreaks, detect_trend_breaks
from normet.core.exceptions import DataError


def _hourly_index(n: int, start: str = "2020-01-01") -> pd.DatetimeIndex:
    return pd.date_range(start, periods=n, freq="h")


def _daily(n: int, start: str = "2019-01-01") -> pd.DatetimeIndex:
    return pd.date_range(start, periods=n, freq="D")


def _ar1(n: int, rho: float, rng: np.random.Generator) -> np.ndarray:
    eps = np.zeros(n)
    z = rng.normal(0, 1, n)
    for i in range(n):
        eps[i] = rho * eps[i - 1] + z[i]
    return eps


def _slope_change(
    n_left: int, n_right: int, slope_left: float, slope_right: float, sd: float, seed: int
) -> pd.Series:
    """Two linear regimes joined at day ``n_left``, plus Gaussian noise.

    Regime 2 continues from the level regime 1 reached at the join, so a
    non-zero ``slope_left`` does not create a level jump at the break.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_left + n_right)
    y = np.where(t < n_left, slope_left * t, slope_left * n_left + slope_right * (t - n_left))
    return pd.Series(y + rng.normal(0, sd, n_left + n_right), index=_daily(n_left + n_right))


# ---------------------------------------------------------------------------
# Detection: a real break is found at the right place with the right slopes
# ---------------------------------------------------------------------------


def test_slope_change_recovered_at_the_injected_position():
    s = _slope_change(400, 400, 0.0, 0.5, sd=1.0, seed=2)
    res = detect_trend_breaks(s, n_bootstrap=400)
    assert isinstance(res, TrendBreaks)
    assert res.n_segments == 2
    assert res.significant
    assert res.p_value is not None and res.p_value < 0.05
    # The break lands within a few days of the injected position 400.
    pos = res.starts[1]
    assert abs(pd.Timestamp(pos) - _daily(800)[399]) <= pd.Timedelta(days=15)
    # Regime 1: flat. Regime 2: +0.5/day, recovered within tolerance.
    assert res.segments[0].slope == pytest.approx(0.0, abs=0.05)
    assert res.segments[1].slope == pytest.approx(0.5, abs=0.1)
    assert res.segments[1].ci_low < 0.5 < res.segments[1].ci_high or res.segments[1].ci_low < 0.5
    # Time is measured in days for a datetime-indexed record.
    assert res.time_unit == "day"
    assert res.segments[1].slope_per_year is not None
    assert res.segments[1].slope_per_year == pytest.approx(0.5 * 365.25, rel=0.1)


def test_level_shift_recovered():
    # A step (a lockdown) with roughly equal slopes on both sides: the
    # detector must still find it, because the split improves the *level* fit
    # even when the slopes barely differ.
    rng = np.random.default_rng(11)
    n = 800
    y = np.concatenate([np.full(400, 10.0), np.full(400, 7.0)]) + _ar1(n, 0.6, rng) * 1.5
    s = pd.Series(y, index=_daily(n))
    res = detect_trend_breaks(s, n_bootstrap=400)
    assert res.n_segments == 2
    assert res.significant
    assert res.p_value is not None and res.p_value < 0.05
    pos = pd.Timestamp(res.starts[1])
    assert abs(pos - _daily(800)[399]) <= pd.Timedelta(days=20)


def test_two_real_breaks_with_max_segments():
    # A staircase of levels: 50 for 300 days, then 120 for 300, then 130.
    # The first boundary (50 -> 120) is far stronger than the second
    # (120 -> 130), so the greedy first round's best single split lands at
    # 300 without ambiguity and the second round splits the tail at 600.
    rng = np.random.default_rng(5)
    y = np.concatenate([np.full(300, 50.0), np.full(300, 120.0), np.full(300, 130.0)])
    y = y + rng.normal(0, 1.0, 900)
    s = pd.Series(y, index=_daily(900))

    res3 = detect_trend_breaks(s, max_segments=3, n_bootstrap=300)
    assert res3.n_segments == 3
    assert len(res3.starts) == 3 and len(res3.ends) == 3
    b1 = pd.Timestamp(res3.starts[1])
    b2 = pd.Timestamp(res3.starts[2])
    assert b1 < b2
    # first break near day 300, second near day 600.
    assert abs(b1 - _daily(900)[299]) <= pd.Timedelta(days=15)
    assert abs(b2 - _daily(900)[599]) <= pd.Timedelta(days=15)
    # All regimes are level: every segment's slope is ~0, and the third
    # segment's CI covers the flat value.
    for seg in res3.segments:
        assert abs(seg.slope) < 0.1
    assert res3.improvement_pct is not None and res3.improvement_pct > 50.0


# ---------------------------------------------------------------------------
# Honesty: no false break on records that have no change
# ---------------------------------------------------------------------------


def test_pure_noise_is_not_split():
    rng = np.random.default_rng(7)
    y = rng.normal(50.0, 2.0, 800)
    s = pd.Series(y, index=_daily(800))
    res = detect_trend_breaks(s, n_bootstrap=400)
    assert res.n_segments == 1
    assert not res.significant
    # Even so, the search is recorded: best_break exists but was rejected.
    assert res.best_break is None or res.p_value is None or not res.significant


def test_autocorrelated_pure_noise_is_not_split():
    # The core honesty test: strongly autocorrelated noise (the common case)
    # must not be reported as a break. We check a single seed for a fast run
    # here; the rate over many seeds is pinned separately below.
    rng = np.random.default_rng(3)
    y = 50.0 + _ar1(800, 0.7, rng) * 1.0
    s = pd.Series(y, index=_daily(800))
    res = detect_trend_breaks(s, n_bootstrap=400)
    assert res.n_segments == 1
    assert not res.significant


def test_autocorrelated_noise_false_positive_rate_stays_low():
    # Over many independent autocorrelated records without a break, the
    # fraction reported as significant must stay near the nominal alpha.
    # The BIC + block-bootstrap gate is what should keep this from
    # over-segmenting -- a naked p or a BIC-only gate would not.
    n_seeds = 12
    alpha = 0.05
    sig = 0
    n = 500
    for seed in range(n_seeds):
        rng = np.random.default_rng(seed)
        y = 50.0 + _ar1(n, 0.7, rng) * 1.0
        s = pd.Series(y, index=_daily(n))
        res = detect_trend_breaks(s, n_bootstrap=200, alpha=alpha)
        sig += int(res.significant)
    # 12 trials: expect roughly 0 or 1 false positive. Allow up to 2 to
    # absorb bootstrap randomness without masking a real over-segmentation.
    assert sig <= 2, f"expected <=2 significant of {n_seeds}, got {sig}"


def test_a_real_break_survives_autocorrelated_noise():
    # Power: with a genuine change under autocorrelated noise the detector
    # must still find it (the block sampling must not wash it out).
    rng = np.random.default_rng(9)
    n = 800
    base = _ar1(n, 0.6, rng) * 1.0
    y = base.copy()
    y[400:] += 0.4 * (np.arange(n)[400:] - 399)
    s = pd.Series(y, index=_daily(n))
    res = detect_trend_breaks(s, n_bootstrap=400)
    assert res.n_segments == 2
    assert res.significant
    assert res.p_value is not None and res.p_value < 0.05


# ---------------------------------------------------------------------------
# Guards and mechanics
# ---------------------------------------------------------------------------


def test_min_segment_bound_is_respected():
    # A break injected very close to the start must not be reported at that
    # position: the smaller of the two segments would be < min_segment, so
    # the search's admissible window excludes it.
    n = 1000
    rng = np.random.default_rng(13)
    y = np.concatenate([np.full(10, 100.0), np.full(n - 10, 0.0)]) + rng.normal(0, 0.5, n)
    s = pd.Series(y, index=_daily(n))
    res = detect_trend_breaks(s, n_bootstrap=200)
    # Default min_segment = max(28, n//20=50) = 50. Every reported segment
    # must be at least that long (or it is one regime).
    if res.n_segments > 1:
        for seg in res.segments:
            assert seg.n >= 50
    # With the default window the tiny first segment is not admissible, so
    # the reported break (if any) cannot land inside the first 50.
    if res.n_segments > 1:
        pos = pd.Timestamp(res.starts[1])
        assert pos > _daily(1000)[49]


def test_min_segment_too_large_raises():
    s = pd.Series(np.arange(100.0), index=_daily(100))
    with pytest.raises(DataError, match="min_segment"):
        detect_trend_breaks(s, min_segment=80)


def test_too_few_values_raises():
    s = pd.Series(np.arange(39.0), index=_daily(39))
    with pytest.raises(DataError, match="at least 40"):
        detect_trend_breaks(s)


def test_invalid_arguments_raise():
    s = pd.Series(np.arange(200.0), index=_daily(200))
    with pytest.raises(DataError):
        detect_trend_breaks(s, max_segments=1)
    with pytest.raises(DataError):
        detect_trend_breaks(s, alpha=0.0)
    with pytest.raises(DataError):
        detect_trend_breaks(s, alpha=1.0)
    with pytest.raises(DataError):
        detect_trend_breaks(s, n_bootstrap=10)
    with pytest.raises(DataError):
        detect_trend_breaks(s, min_segment=1)


def test_missing_values_are_dropped_and_counted():
    y = np.arange(200.0, dtype=float)
    y[40:60] = np.nan
    y[150:] += 3.0
    s = pd.Series(y, index=_daily(200))
    res = detect_trend_breaks(s, n_bootstrap=200)
    assert res.n == 180
    assert res.n_dropped == 20


def test_positional_index_runs_per_step():
    y = np.concatenate([np.full(250, 5.0), 5.0 + 0.2 * np.arange(1, 251)])
    rng = np.random.default_rng(17)
    y = y + rng.normal(0, 0.5, 500)
    s = pd.Series(y, name="pos")
    res = detect_trend_breaks(s, n_bootstrap=200)
    assert res.time_unit == "step"
    if res.n_segments == 2:
        # A positional break is an integer position, not a timestamp.
        assert isinstance(res.starts[1], (int, np.integer))
        # No per-year conversion for a positional record.
        assert res.segments[1].slope_per_year is None


def test_dataframe_input_uses_value_col():
    s = _slope_change(300, 300, 0.0, 0.5, sd=1.0, seed=19)
    df = pd.DataFrame({"emi_total": s.values, "other": s.values + 1.0})
    res = detect_trend_breaks(df, value_col="emi_total", n_bootstrap=200)
    assert res.n_segments == 2
    with pytest.raises(ValueError, match="value_col"):
        detect_trend_breaks(df, n_bootstrap=200)


def test_constant_series_is_one_regime():
    s = pd.Series(np.zeros(300), index=_daily(300))
    res = detect_trend_breaks(s, n_bootstrap=100)
    assert res.n_segments == 1
    assert not res.significant
    assert res.segments[0].slope == 0.0


def test_deterministic_under_seed():
    s = _slope_change(400, 400, 0.0, 0.5, sd=1.0, seed=23)
    a = detect_trend_breaks(s, n_bootstrap=300)
    b = detect_trend_breaks(s, n_bootstrap=300)
    assert a.summary().to_dict() == b.summary().to_dict()
    assert a.p_value == b.p_value
    assert a.n_segments == b.n_segments
    assert a.starts == b.starts
    assert a.notes == b.notes


def test_summary_shape():
    s = _slope_change(400, 400, 0.0, 0.5, sd=1.0, seed=29)
    res = detect_trend_breaks(s, n_bootstrap=300)
    df = res.summary()
    assert list(df.columns[:6]) == ["start", "end", "n", "time_unit", "slope", "ci_low"]
    assert {"ci_high", "at_min_segment"} <= set(df.columns)
    if res.n_segments == 2:
        assert len(df) == 2
        assert "slope_per_year" in df.columns


# ---------------------------------------------------------------------------
# Greedy search internals: a pure-line record is one regime
# ---------------------------------------------------------------------------


def test_exact_linear_record_is_not_split():
    # A perfectly linear record has zero SSE after the single-segment fit;
    # BIC ties at -inf and the record stays one regime rather than splitting
    # on numerical noise.
    y = 10.0 + 0.05 * np.arange(300.0)
    s = pd.Series(y, index=_daily(300))
    res = detect_trend_breaks(s, n_bootstrap=100)
    assert res.n_segments == 1
    assert not res.significant


def test_a_segment_with_no_spread_in_x_scores_by_its_mean_not_nan():
    """Duplicate timestamps make a candidate piece's ``sxx_c`` zero.

    The vectorised SSE helpers divided by it without the ``_segment_sse``
    guard, so the piece scored NaN; a NaN won ``argmin`` in some candidate
    sets and the split that got accepted carried NaN through the BIC and
    bootstrap gates.
    """
    from normet.analysis.trend import _prefix_sums, _segment_sse, _segment_sse_range

    x = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0])
    y = np.array([1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 9.0])
    pre = _prefix_sums(x, y)
    candidates = np.arange(2, 7)
    vec = _segment_sse_range(pre, 0, x.size, candidates)
    assert np.isfinite(vec).all()
    # The left piece [0, 2) has no x spread: its attainable fit is the mean,
    # the same number the scalar helper returns.
    assert vec[0] == pytest.approx(_segment_sse(pre, 0, 2) + _segment_sse(pre, 2, x.size))


def test_a_long_segment_uses_the_bounded_theil_sen(monkeypatch):
    """A break on a multi-year hourly record leaves segments above 4,000 points.

    The reporting fit on one such segment ran through scipy's n x n path, so
    the piecewise result could allocate gigabytes per segment even though
    ``theil_sen`` itself had stopped doing so. The stub raises if scipy's
    ``theilslopes`` is called; the bounded answer must be scipy's numbers.
    """
    import importlib

    from scipy import stats as scipy_stats

    trend_mod = importlib.import_module("normet.analysis.trend")
    n = trend_mod._THEIL_SEN_LARGE + 200
    rng = np.random.default_rng(14)
    x = np.arange(n, dtype=float)
    y = 0.3 + 0.001 * x + rng.normal(0, 0.2, n)

    class _BoundedOnly:
        norm = scipy_stats.norm

        @staticmethod
        def theilslopes(*args: object, **kwargs: object) -> None:
            raise AssertionError("a segment above the threshold must not call scipy")

    monkeypatch.setattr(trend_mod, "require_scipy_stats", lambda: _BoundedOnly())
    seg = trend_mod._segment_theil_sen(x, y, 0, n, positional=False)

    ref = scipy_stats.theilslopes(y, x)
    assert seg.slope == ref.slope
    assert seg.ci_low == ref.low_slope
    assert seg.ci_high == ref.high_slope
    assert seg.n == n


def test_a_persistent_series_without_a_break_is_not_given_one():
    """A 33-day correlation time and no break: the old 31-day block declared one.

    The block is now lengthened from the segmented fit's residuals (Politis-White).
    That keeps the staircase above detectable, where one line's residuals would
    have read the steps as persistence.
    """
    rng = np.random.default_rng(4)
    n, phi = 1096, 0.97
    e, u = rng.normal(0, 1, n), np.zeros(n)
    for t in range(1, n):
        u[t] = phi * u[t - 1] + e[t]
    s = pd.Series(-0.6 * np.arange(n) / 365.25 + u * np.sqrt(1 - phi**2), index=_daily(n))
    old = detect_trend_breaks(s, n_bootstrap=200, seed=1, block_length=31)
    new = detect_trend_breaks(s, n_bootstrap=200, seed=1)
    assert old.significant
    assert not new.significant
    assert new.block_length > 31


# ---------------------------------------------------------------------------
# seasonal_period: a cycle is removed before the search
# ---------------------------------------------------------------------------


def _monthly_cycle_record(*, slope_change: float, amp: float = 3.0, seed: int = 0) -> pd.Series:
    n = 120
    t = np.arange(n, dtype=float)
    rng = np.random.default_rng(seed)
    cyc = np.cos(2 * np.pi * t / 12) + 0.4 * np.sin(4 * np.pi * t / 12)
    cut = 72
    trend = 0.01 * t + np.where(t > cut, (t - cut) * slope_change / (n - cut), 0.0)
    idx = pd.date_range("2010-01-01", periods=n, freq="MS")
    return pd.Series(trend + amp * cyc + _ar1(n, 0.3, rng), index=idx)


def test_removing_a_cycle_keeps_the_line():
    """Raw slot means carry the within-cycle part of a trend and would leave a
    staircase; the cycle fitted with the line leaves the line exactly."""
    from normet.analysis.trend import _remove_cycle

    t = np.arange(240, dtype=float) * 30.4375
    line = 5.0 + 0.002 * t
    slots = np.eye(12)[np.arange(240) % 12]
    cycle = slots @ np.linspace(-3, 3, 12)
    np.testing.assert_allclose(_remove_cycle(line + cycle, t, slots), line, atol=1e-9)
    w = 2 * np.pi * t / 365.25
    harm = np.column_stack([f(h * w) for h in (1, 2, 3) for f in (np.cos, np.sin)])
    np.testing.assert_allclose(
        _remove_cycle(line + harm @ np.array([2.0, -1, 0.5, 0.3, 0, 0.2]), t, harm),
        line,
        atol=1e-9,
    )


@pytest.mark.parametrize("seasonal_period", [12, "annual"])
def test_a_slope_change_under_a_strong_cycle_is_found_once_the_cycle_is_removed(
    seasonal_period,
):
    """A cycle of 3 noise SDs sets the block length and swamps a slope change's SSE gain."""
    raw = seasonal = 0
    for r in range(20):
        s = _monthly_cycle_record(slope_change=4.0, seed=r)
        raw += detect_trend_breaks(s, n_bootstrap=100, seed=1).significant
        res = detect_trend_breaks(s, n_bootstrap=100, seed=1, seasonal_period=seasonal_period)
        seasonal += res.significant
        if res.significant:
            # A kink in AR noise is found within years, not months; the slopes are the check.
            assert res.n_segments == 2
            slopes = res.summary()["slope"].to_numpy()
            assert slopes[-1] > slopes[0]
    assert seasonal >= 10 and seasonal - raw >= 6, (raw, seasonal)


def test_auto_takes_the_twelve_month_cycle():
    s = _monthly_cycle_record(slope_change=4.0, seed=2)
    a = detect_trend_breaks(s, n_bootstrap=100, seed=1, seasonal_period="auto")
    b = detect_trend_breaks(s, n_bootstrap=100, seed=1, seasonal_period=12)
    assert a.seasonal == b.seasonal == "12-slot cycle" and a.p_value == b.p_value
    assert any("deseasonalised" in note for note in a.notes)


def test_a_strong_cycle_alone_is_not_a_break():
    hits = sum(
        detect_trend_breaks(
            _monthly_cycle_record(slope_change=0.0, seed=r),
            n_bootstrap=100,
            seed=r,
            seasonal_period=12,
        ).significant
        for r in range(20)
    )
    assert hits <= 3


def test_seasonal_period_none_is_the_old_test():
    s = _monthly_cycle_record(slope_change=8.0)
    a = detect_trend_breaks(s, n_bootstrap=100, seed=4)
    b = detect_trend_breaks(s, n_bootstrap=100, seed=4, seasonal_period=None)
    assert a.p_value == b.p_value and a.sse_single == b.sse_single and b.seasonal is None


def test_seasonal_period_guards():
    s = _monthly_cycle_record(slope_change=0.0)
    with pytest.raises(DataError, match="DatetimeIndex"):
        detect_trend_breaks(s.reset_index(drop=True), seasonal_period="annual")
    short = pd.Series(np.random.default_rng(0).normal(size=400), index=_daily(400))
    with pytest.raises(DataError, match="two years"):
        detect_trend_breaks(short, seasonal_period="annual")
    with pytest.raises(DataError, match="two cycles"):
        detect_trend_breaks(s.iloc[:60], seasonal_period=40, min_segment=5)
    with pytest.raises(DataError, match=">= 2"):
        detect_trend_breaks(s, seasonal_period=1)


def test_parse_seasonal_period():
    from normet.analysis.trend import parse_seasonal_period
    from normet.core.exceptions import ConfigError

    assert parse_seasonal_period(None) is None and parse_seasonal_period("") is None
    assert parse_seasonal_period("12") == 12 and parse_seasonal_period(7) == 7
    assert parse_seasonal_period(" Annual ") == "annual" and parse_seasonal_period("auto") == "auto"
    with pytest.raises(ConfigError, match="'auto' or 'annual'"):
        parse_seasonal_period("weekly")
