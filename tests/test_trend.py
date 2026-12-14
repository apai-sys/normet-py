"""Tests for normet.analysis.trend (PR 1 of the 1.1 plan).

The tests pin the three things the module exists for:

1. the classical Mann-Kendall S / tie correction / continuity correction
   against hand-computed and cross-checked values;
2. the Theil-Sen slope against the median of all pair-wise slopes;
3. the reason the module exists at all -- an AR(1) record inflates the
   classical p-value, and the block-bootstrap correction must bring the
   inference back to the nominal level.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from normet.analysis.trend import (
    TrendResult,
    mann_kendall,
    theil_sen,
    trend,
)
from normet.core.exceptions import DataError


def _hourly_index(n: int, start: str = "2020-01-01") -> pd.DatetimeIndex:
    return pd.date_range(start, periods=n, freq="h")


# ---------------------------------------------------------------------------
# mann_kendall
# ---------------------------------------------------------------------------


def test_mk_hand_computed_two_groups_equivalence():
    # A record whose values repeat in an exact period: S, the tie correction
    # and the classical formula must all agree with the small case computed
    # by brute force here.
    y = np.array([1.0, 2.0, 1.0, 3.0, 2.0, 3.0, 2.0, 4.0])
    n = len(y)
    iu = np.triu_indices(n, k=1)
    S_brute = int(np.sign(y[iu[1]] - y[iu[0]]).sum())  # sign(y_j - y_i) for i<j
    res = mann_kendall(pd.Series(y, index=_hourly_index(n)))
    assert S_brute == res.S
    # Variance with ties: n(n-1)(2n+5)/18 minus sum t(t-1)(2t+5)/18
    counts = pd.Series(y).value_counts().to_numpy(dtype=float)
    tie = np.sum(counts * (counts - 1) * (2 * counts + 5))
    var = (n * (n - 1) * (2 * n + 5) - tie) / 18
    assert res.var_S == pytest.approx(var, rel=1e-12)


def test_mk_direction_and_p_on_obvious_trends():
    up = pd.Series(np.arange(60, dtype=float), index=_hourly_index(60))
    dn = pd.Series(-np.arange(60, dtype=float), index=_hourly_index(60))
    assert mann_kendall(up).direction == "increasing"
    assert mann_kendall(dn).direction == "decreasing"
    assert mann_kendall(up).p < 1e-6
    assert mann_kendall(dn).p < 1e-6


def test_mk_flat_series_no_trend():
    flat = pd.Series(np.full(50, 3.2), index=_hourly_index(50))
    res = mann_kendall(flat)
    assert res.S == 0
    assert res.p == 1.0
    assert res.direction == "none"


def test_mk_missing_values_dropped():
    idx = _hourly_index(20)
    y = np.arange(20, dtype=float)
    y[[3, 9, 15]] = np.nan
    res = mann_kendall(pd.Series(y, index=idx))
    assert res.n == 17


def test_mk_too_few_values_raises():
    with pytest.raises(DataError):
        mann_kendall(pd.Series([1.0, 2.0, 3.0, 4.0], index=_hourly_index(4)))


def _seasonal_by_hand(values: np.ndarray, slots: np.ndarray, period: int) -> tuple[int, float]:
    S, var = 0, 0.0
    for m in range(period):
        g = values[(slots % period == m) & np.isfinite(values)]
        S += sum(int(np.sign(g[j] - g[i])) for i in range(g.size) for j in range(i + 1, g.size))
        _, t = np.unique(g, return_counts=True)
        var += (g.size * (g.size - 1) * (2 * g.size + 5) - np.sum(t * (t - 1) * (2 * t + 5))) / 18.0
    return S, var


def _within_slot_slopes(values: np.ndarray, period: int) -> np.ndarray:
    out = []
    for m in range(period):
        t = np.arange(m, values.size, period, dtype=float)
        v = values[m::period]
        t, v = t[np.isfinite(v)], v[np.isfinite(v)]
        i, j = np.triu_indices(v.size, 1)
        out.append((v[j] - v[i]) / (t[j] - t[i]))
    return np.concatenate(out)


def test_seasonal_slope_is_the_median_of_within_slot_slopes():
    # Hirsch, Slack & Smith (1982): pair only values in the same slot of the cycle.
    rng = np.random.default_rng(5)
    n = 131
    y = 0.01 * np.arange(n) + 3.0 * np.sin(2 * np.pi * np.arange(n) / 12) + rng.normal(0, 1, n)
    y[rng.choice(n, 13, replace=False)] = np.nan
    res = theil_sen(pd.Series(y), seasonal_period=12)
    slopes = _within_slot_slopes(y, 12)
    assert res.seasonal_period == 12
    assert res.slope == pytest.approx(float(np.median(slopes)), abs=1e-15)
    assert np.sum(slopes < res.ci_low) < slopes.size / 2 < np.sum(slopes <= res.ci_high)


def test_trend_pairs_the_seasonal_test_with_the_seasonal_slope():
    # A record that starts and ends part-way through its cycle tilts the
    # classical slope (the cycle's phase is correlated with time); the
    # seasonal Kendall slope only compares like months, so it does not.
    rng = np.random.default_rng(11)
    true_per_month = 0.02
    classical, seasonal = [], []
    for _ in range(60):
        n = 12 * 6 + 5
        t = np.arange(n)
        cycle = 24.0 * ((t % 12) < 3) + 4.0 * np.sin(2 * np.pi * t / 12)
        s = pd.Series(
            true_per_month * t + cycle + rng.normal(0, 1.0, n),
            index=pd.date_range("2015-04-01", periods=n, freq="MS"),
        )
        res = trend(s, seasonal_period="auto", block_length=3, n_bootstrap=50)
        assert res.slope.seasonal_period == 12 and res.test.n_periods == 12
        seasonal.append(res.slope.slope_per_year / 12)
        classical.append(theil_sen(s).slope_per_year / 12)
    assert abs(np.mean(seasonal) - true_per_month) < 0.002
    assert abs(np.mean(classical) - true_per_month) > 0.005
    assert "slope_estimator" in set(res.summary()["metric"])


def _monthly_cycle(noise: np.ndarray) -> pd.Series:
    t = np.arange(noise.size)
    y = 0.02 * t + 6.0 * np.sin(2 * np.pi * t / 12) + 3.0 * np.cos(4 * np.pi * t / 12) + noise
    return pd.Series(y, index=pd.date_range("2010-01-01", periods=t.size, freq="MS"))


def test_the_seasonal_cycle_is_not_read_as_autocorrelation():
    # With the cycle left in the residuals, the AR(1) check fired on every
    # record with independent noise and the bootstrap SE came out ~4x too wide.
    flagged = [
        trend(
            _monthly_cycle(np.random.default_rng(seed).normal(0.0, 1.0, 120)),
            seasonal_period=12,
            n_bootstrap=50,
        ).ar_autocorrelated
        for seed in range(20)
    ]
    assert sum(flagged) <= 4
    res = trend(_monthly_cycle(np.random.default_rng(0).normal(0.0, 1.0, 120)), seasonal_period=12)
    assert any("12-slot cycle" in note for note in res.notes)


def test_autocorrelated_noise_under_a_cycle_is_still_caught():
    rng = np.random.default_rng(1)
    e = rng.normal(0.0, 1.0, 120)
    noise = np.empty_like(e)
    noise[0] = e[0]
    for i in range(1, e.size):
        noise[i] = 0.7 * noise[i - 1] + e[i]
    res = trend(_monthly_cycle(noise), seasonal_period=12, n_bootstrap=200)
    assert res.ar_autocorrelated and res.boot_slope_se is not None


def test_a_seasonal_slope_too_large_to_hold_falls_back_and_says_so(monkeypatch):
    import sys

    trend_mod = sys.modules[theil_sen.__module__]  # normet.analysis.trend, not the function
    monkeypatch.setattr(trend_mod, "_SEASONAL_SEN_MAX_PAIRS", 10)
    s = pd.Series(np.arange(48.0) + np.tile(np.arange(24.0), 2), index=_hourly_index(48))
    assert theil_sen(s, seasonal_period=24).seasonal_period is None
    res = trend(s, seasonal_period=24)
    assert res.slope.seasonal_period is None
    assert any("classical Theil-Sen" in note for note in res.notes)


def test_mk_seasonal_takes_slots_of_unequal_size():
    # The seasonal variance is the sum of each slot's (Hirsch, Slack & Smith
    # 1982), which holds for slots of unequal size: 10 values in 7 slots.
    s = pd.Series(np.array([3.0, 1, 4, 1, 5, 9, 2, 6, 5, 3]), index=_hourly_index(10))
    res = mann_kendall(s, seasonal_period=7)
    S, var = _seasonal_by_hand(s.to_numpy(), np.arange(10), 7)
    assert (res.S, res.var_S, res.n_periods) == (S, pytest.approx(var), 7)


@pytest.mark.parametrize("gap", ["nan", "missing_row"])
def test_mk_seasonal_slots_do_not_shift_across_a_gap(gap):
    # A diurnal sawtooth and no trend. Compacting the record before slotting (as
    # the test once did) moved every value after a gap into a later hour's slot,
    # so each slot held two levels of the cycle -- one before the gap, one after
    # -- and this cycle with no trend in it tested as increasing at p = 3e-4.
    rng = np.random.default_rng(0)
    n = 24 * 60
    t = np.arange(n)
    y = (t % 24).astype(float) + rng.normal(0, 0.5, n)
    s = pd.Series(y, index=_hourly_index(n))
    lost = np.r_[48 + np.arange(6), n - 24 + np.arange(18)]  # 6 h lost early, 18 h late
    s = s.drop(s.index[lost]) if gap == "missing_row" else s.where(~np.isin(t, lost))
    res = mann_kendall(s, seasonal_period=24)
    full = pd.Series(y, index=_hourly_index(n)).where(~np.isin(t, lost))
    S, var = _seasonal_by_hand(full.to_numpy(), t, 24)
    assert (res.S, res.var_S) == (S, pytest.approx(var))
    assert res.p > 0.05


def test_mk_seasonal_monthly_calendar_slots_by_row():
    # Months are 28-31 days long, so there is no fixed step: the slot is the
    # row, and a missing month (NaN) still counts as one.
    rng = np.random.default_rng(2)
    idx = pd.date_range("2000-01-01", periods=12 * 8, freq="MS")
    y = 5.0 * np.cos(2 * np.pi * np.arange(idx.size) / 12) + rng.normal(0, 0.3, idx.size)
    y[[3, 40, 77]] = np.nan
    res = mann_kendall(pd.Series(y, index=idx), seasonal_period=12)
    S, var = _seasonal_by_hand(y, np.arange(idx.size), 12)
    assert (res.S, res.var_S) == (S, pytest.approx(var))


def test_mk_seasonal_detects_trend_under_diurnality():
    # One year of hourly, diurnal cycle on a rising ramp: the seasonal test
    # must detect the ramp while the seasonal cycle stays a group, not noise.
    rng = np.random.default_rng(1)
    n_years = 3
    n = n_years * 8760
    t = np.arange(n)
    season = 3.0 * np.sin(2 * np.pi * t / 24.0)
    y = 0.002 * t / 24.0 + season + rng.normal(0, 1.0, n)
    s = pd.Series(y, index=_hourly_index(n))
    classical = mann_kendall(s)
    seasonal = mann_kendall(s, seasonal_period=24)
    assert seasonal.n_periods == 24
    # Both must call this a rising trend; the seasonal one is the honest one.
    assert classical.direction == "increasing"
    assert seasonal.direction == "increasing"
    assert classical.p < 0.05
    assert seasonal.p < 0.05


def test_mk_accepts_dataframe_with_value_col():
    y = np.linspace(0, 10, 30)
    df = pd.DataFrame({"a": np.ones(30), "target": y}, index=_hourly_index(30))
    res = mann_kendall(df, value_col="target")
    assert res.direction == "increasing"


def test_mk_dataframe_requires_value_col():
    df = pd.DataFrame({"a": np.ones(30)}, index=_hourly_index(30))
    with pytest.raises(ValueError, match="value_col.*is required"):
        mann_kendall(df)


# ---------------------------------------------------------------------------
# theil_sen
# ---------------------------------------------------------------------------


def test_theil_sen_equals_brute_force_median_pairwise_slope():
    rng = np.random.default_rng(2)
    n = 120
    x = np.arange(n, dtype=float)
    y = 1.5 + 0.04 * x + rng.normal(0, 0.5, n)
    iu = np.triu_indices(n, k=1)
    slopes = np.median((y[iu[1]] - y[iu[0]]) / (x[iu[1]] - x[iu[0]]))
    res = theil_sen(pd.Series(y, index=pd.date_range("2020-01-01", periods=n, freq="D")))
    assert res.slope == pytest.approx(slopes, rel=1e-9)
    # CI ordered, slope inside it
    assert res.ci_low < res.slope < res.ci_high
    # A true slope of 0.04/day must land inside the 95% interval here.
    assert res.ci_low < 0.04 < res.ci_high


def test_theil_sen_large_record_is_bit_identical_to_scipy():
    """The memory-bounded path returns exactly scipy's three numbers.

    scipy's ``theilslopes`` materialises two n x n difference matrices --
    ~0.5 GB at n=4,200 and ~13 GB at a three-year hourly record -- for a
    median it could select from the pairwise slopes alone. The comparison
    runs just above the switch, where scipy still fits a test's memory, on
    dates with repeats and values with ties so the equal-x exclusion and the
    tie correction are both exercised.
    """
    from scipy import stats as scipy_stats

    from normet.analysis.trend import _THEIL_SEN_LARGE, _theil_sen_large

    rng = np.random.default_rng(11)
    n = _THEIL_SEN_LARGE + 200
    x = np.sort(rng.integers(0, n // 2, n)).astype(float)  # duplicate days
    y = np.round(0.02 * x + rng.normal(0, 1.0, n), 1)  # tied values
    ref = scipy_stats.theilslopes(y, x)
    got = _theil_sen_large(x, y, scipy_stats)
    assert got[0] == ref.slope
    assert got[1] == ref.low_slope
    assert got[2] == ref.high_slope
    # The helper sorts what it is given; the pairwise multiset is the same,
    # so an out-of-order record must give the same three numbers.
    order = rng.permutation(n)
    assert _theil_sen_large(x[order], y[order], scipy_stats) == got


def test_theil_sen_above_the_threshold_is_scipys_answer():
    """The public function's switch to the large path changes no number."""
    from scipy import stats as scipy_stats

    from normet.analysis.trend import _THEIL_SEN_LARGE

    n = _THEIL_SEN_LARGE + 200
    rng = np.random.default_rng(12)
    idx = _hourly_index(n)
    y = 0.5 + 0.0002 * np.arange(n) + rng.normal(0, 0.1, n)
    res = theil_sen(pd.Series(y, index=idx))
    # The same day grid ``_time_grid`` builds for a datetime index.
    x = idx.to_numpy(dtype="datetime64[ns]").astype("int64") / (10**9 * 86400)
    ref = scipy_stats.theilslopes(y, x)
    assert res.slope == ref.slope
    assert res.ci_low == ref.low_slope
    assert res.ci_high == ref.high_slope


def test_residual_bootstrap_bounds_its_full_record_theil_sen(monkeypatch):
    """The residual scheme's base fit uses the bounded selector on long records.

    The per-replicate estimator was already bounded by a guard in ``trend``,
    but the one full-record Theil-Sen fit the residual scheme starts from ran
    through scipy's n x n path regardless -- the allocation ``theil_sen`` no
    longer makes above 4,000 points. The stub raises if scipy's
    ``theilslopes`` is called at all, and the bounded answer is compared with
    the scipy path below the threshold (forced by raising it).
    """
    # The package re-exports the ``trend`` *function* under the same name, so
    # the module has to come from the import system, not an attribute lookup.
    import importlib

    from scipy import stats as scipy_stats

    trend_mod = importlib.import_module("normet.analysis.trend")

    n = trend_mod._THEIL_SEN_LARGE + 200
    rng = np.random.default_rng(13)
    x = np.arange(n, dtype=float)
    y = 0.5 + 0.0002 * x + rng.normal(0, 0.1, n)
    real_require = trend_mod.require_scipy_stats

    class _BoundedOnly:
        norm = scipy_stats.norm

        @staticmethod
        def theilslopes(*args: object, **kwargs: object) -> None:
            raise AssertionError("the full-record scipy Theil-Sen must not run above the threshold")

    monkeypatch.setattr(trend_mod, "require_scipy_stats", lambda: _BoundedOnly())
    bounded = trend_mod._block_bootstrap_slopes(
        x, y, block_length=50, n_bootstrap=3, seed=0, scheme="residual"
    )

    monkeypatch.setattr(trend_mod, "require_scipy_stats", real_require)
    monkeypatch.setattr(trend_mod, "_THEIL_SEN_LARGE", n + 1)
    via_scipy = trend_mod._block_bootstrap_slopes(
        x, y, block_length=50, n_bootstrap=3, seed=0, scheme="residual"
    )
    assert np.array_equal(bounded, via_scipy)


def test_theil_sen_robust_to_outlier_spike():
    # A 100x spike at one point: the median pair-wise slope barely moves.
    n = 200
    x = np.arange(n, dtype=float)
    y = 0.1 + 0.01 * x
    y[100] = 1000.0
    res = theil_sen(pd.Series(y, index=pd.date_range("2020-01-01", periods=n, freq="D")))
    assert res.slope == pytest.approx(0.01, abs=5e-3)


def test_theil_sen_positional_index_reports_steps():
    y = np.linspace(0, 10, 50)
    res = theil_sen(pd.Series(y))
    assert res.time_unit == "step"
    # 10 units over 49 steps
    assert res.slope == pytest.approx(10.0 / 49)
    assert res.slope_per_year is None


def test_theil_sen_datetime_reports_per_day_and_per_year():
    y = np.linspace(0, 365.25, 8760)  # +1/day over one year of hourly data
    res = theil_sen(pd.Series(y, index=_hourly_index(8760)))
    assert res.time_unit == "day"
    assert res.slope == pytest.approx(1.0, rel=1e-3)
    assert res.slope_per_year == pytest.approx(365.25, rel=1e-3)
    assert res.ci_low_per_year is not None and res.ci_high_per_year is not None


def test_theil_sen_too_few_values_raises():
    with pytest.raises(DataError):
        theil_sen(pd.Series([1.0, 2.0], index=_hourly_index(2)))


def test_positional_series_with_nan_stays_per_step():
    # Regression: dropping NaNs from a RangeIndex leaves a plain int index,
    # which a re-derivation of "positional" used to misread as timestamps
    # (positions 0..n-1 as nanoseconds since epoch), giving a slope of
    # ~1e13 "per day" for what is a per-step ramp.
    y = np.linspace(0, 10, 100)
    y[10:15] = np.nan
    direct = theil_sen(pd.Series(y))
    assert direct.time_unit == "step"
    assert direct.slope_per_year is None
    res = trend(pd.Series(y, name="ramp"))
    assert res.slope.time_unit == "step"
    assert res.slope.slope_per_year is None
    # Same values, same steps -> same slope, whether or not NaNs were dropped
    # first; both must be the per-step ramp (~10 units / 99 steps).
    full = theil_sen(pd.Series(np.linspace(0, 10, 100)))
    assert direct.slope == pytest.approx(full.slope, rel=1e-9)
    assert res.slope.slope == pytest.approx(full.slope, rel=1e-9)


def test_positional_gap_preserves_real_stops():
    # A hole in a positional record is a missing stop, not a renumbering:
    # the per-step slope of the ramp survives the gap, and the datetime
    # analogue behaves identically.
    y = np.linspace(0, 10, 24)
    y[11:13] = np.nan
    res = trend(pd.Series(y))
    assert res.slope.time_unit == "step"
    assert res.slope.slope == pytest.approx(10.0 / 23, rel=1e-9)


# ---------------------------------------------------------------------------
# trend(): the autocorrelation correction is the point of the module
# ---------------------------------------------------------------------------


def _independent_series(slope_per_day: float, n_hours: int, sd: float, seed: int = 3):
    rng = np.random.default_rng(seed)
    n = n_hours
    noise = rng.normal(0, sd, n)
    y = slope_per_day * n / 24.0 * (np.arange(n) / n) + noise
    return pd.Series(y, index=_hourly_index(n))


def test_trend_rejects_on_independent_data_with_no_trend():
    # No trend, independent errors: the classical p should not be significant.
    s = _independent_series(0.0, 8760, sd=5.0)
    res = trend(s)
    assert isinstance(res, TrendResult)
    assert res.test.p > 0.05
    assert not res.ar_autocorrelated
    assert res.boot_slope_se is None
    assert res.slope.slope == pytest.approx(0.0, abs=0.05)


def test_trend_detects_a_real_trend_with_correlated_noise():
    # A 2 ug/m3/year rise in hourly data, AR(1) error at rho=0.5: the
    # classical MK says "insanely significant", but it is overconfident.
    rng = np.random.default_rng(4)
    n = 8760 * 2
    eps = np.zeros(n)
    rho = 0.5
    z = rng.normal(0, 1, n)
    for i in range(n):
        eps[i] = rho * eps[i - 1] + z[i] if i else z[0]
    y = (2.0 / 365.25) * (np.arange(n) / 24.0) + eps
    s = pd.Series(y, index=_hourly_index(n))
    res = trend(s)
    assert res.ar_autocorrelated
    assert res.ar1_acf > 0.4
    # The trend must be found by BOTH tests: classical (inflated) and
    # bootstrap-corrected.
    assert res.test.p < 0.05
    assert res.p_wald_boot is not None
    assert res.p_wald_boot < 0.05
    assert res.boot_slope_se is not None and res.boot_slope_se > 0
    assert res.boot_ci_low is not None and res.boot_ci_high is not None
    assert res.slope.slope_per_year is not None
    assert res.slope.slope_per_year == pytest.approx(2.0, abs=0.3)


def test_trend_bootstrap_se_wider_than_classical_under_autocorrelation():
    # The whole reason for the bootstrap: under AR(1), the independence-based
    # Theil-Sen interval is too narrow. The bootstrap SE must come out wider
    # than the Sen (1968) analytic half-width.
    rng = np.random.default_rng(5)
    n = 8760
    rho = 0.6
    eps = np.zeros(n)
    z = rng.normal(0, 1, n)
    for i in range(n):
        eps[i] = rho * eps[i - 1] + z[i] if i else z[0]
    y = (1.0 / 365.25) * (np.arange(n) / 24.0) + eps
    s = pd.Series(y, index=_hourly_index(n))
    res = trend(s, block_length=24, n_bootstrap=400, seed=11)
    analytic_half = res.slope.ci_high - res.slope.slope
    assert res.boot_slope_se * 1.96 > analytic_half


def test_trend_independent_record_uses_sen_interval_without_bootstrap():
    # White noise (no trend): no AR(1) trigger, classical interval kept.
    s = _independent_series(0.0, 4380, sd=3.0, seed=6)
    res = trend(s)
    assert not res.ar_autocorrelated
    assert "AR(1) residual autocorrelation not significant" in res.notes[0]
    assert res.p_wald_boot is None


def test_trend_is_bit_identical_under_seed():
    # AR(1) errors so the block bootstrap actually runs (the point of the
    # fixed-seed comparison is that replicate set is reproducible, not just
    # the classical test that is deterministic regardless).
    rng = np.random.default_rng(7)
    n = 8760
    rho = 0.5
    eps = np.zeros(n)
    z = rng.normal(0, 1, n)
    for i in range(n):
        eps[i] = rho * eps[i - 1] + z[i] if i else z[0]
    y = (0.5 / 365.25) * (np.arange(n) / 24.0) + eps
    s = pd.Series(y, index=_hourly_index(n))
    a = trend(s, block_length=24, n_bootstrap=200, seed=42)
    b = trend(s, block_length=24, n_bootstrap=200, seed=42)
    assert a.ar_autocorrelated
    assert a.boot_slope_se == b.boot_slope_se
    assert a.boot_ci_low == b.boot_ci_low
    assert a.p_wald_boot == b.p_wald_boot
    # A different seed moves the bootstrap, and only the bootstrap.
    c = trend(s, block_length=24, n_bootstrap=200, seed=43)
    assert c.boot_slope_se != a.boot_slope_se
    assert a.test.S == c.test.S


def test_trend_requires_minimum_length():
    with pytest.raises(DataError, match="at least 15"):
        trend(pd.Series(np.arange(12, dtype=float), index=_hourly_index(12)))


def test_trend_nan_rows_reported_not_silently_dropped():
    y = np.arange(100, dtype=float) * 0.01
    y[10:20] = np.nan
    s = pd.Series(y, index=_hourly_index(100))
    res = trend(s)
    assert res.n == 90
    assert res.n_dropped == 10
    assert "dropped 10 missing" in str(res)


def test_trend_summary_is_a_dataframe():
    s = _independent_series(0.0 / 365.25, 4380, sd=1.0, seed=8)
    res = trend(s)
    df = res.summary()
    assert list(df.columns) == ["metric", "value"]
    metrics = set(df["metric"])
    assert {"MK_S", "MK_p_two_sided", "direction"} <= metrics
    assert "slope_per_day" in metrics


def test_trend_str_reports_correction_when_applied():
    rng = np.random.default_rng(9)
    n = 4380
    eps = np.zeros(n)
    for i in range(n):
        eps[i] = 0.5 * eps[i - 1] + rng.normal(0, 1) if i else rng.normal(0, 1)
    y = (1.0 / 365.25) * (np.arange(n) / 24.0) + eps
    s = pd.Series(y, index=_hourly_index(n))
    res = trend(s, block_length=24, n_bootstrap=200)
    line = str(res)
    assert "AR(1)" in line
    assert "block bootstrap" in line


def test_trend_explicit_block_length_respected():
    s = _independent_series(0.0, 4380, sd=1.0, seed=10)
    res = trend(s, block_length=168)
    # Force the bootstrap to run by lowering the alpha for the trigger.
    assert res.block_length is None  # white noise, no trigger
    res2 = trend(s, block_length=168, test_alpha=2.0)  # trigger always on
    assert res2.block_length == 168
    assert res2.n_bootstrap == 1000


def test_str_does_not_crash_when_bootstrap_not_ran():
    # Regression: str() used to format boot_slope_se / p_wald_boot
    # unconditionally. When the AR(1) trigger fires but the bootstrap
    # produced no usable replicate (e.g. all blocks collinear), those
    # fields stayed None and str() raised TypeError.
    from normet.analysis.trend import TrendResult, TrendSlope, TrendTest

    res = TrendResult(
        name="degenerate",
        n=1000,
        n_dropped=0,
        test=TrendTest(S=500, var_S=1000.0, z=15.8, p=0.0, n=1000),
        slope=TrendSlope(slope=0.3, ci_low=0.1, ci_high=0.5, n=1000),
        ar1_acf=0.8,
        ar1_p=1e-6,
        ar_autocorrelated=True,
        # boot_* intentionally left at the None defaults
    )
    line = str(res)
    assert "AR(1)" in line
    assert "bootstrap unavailable" in line
    # summary() must still work in the same state
    df = res.summary()
    assert "p_wald_block_bootstrap" in set(df["metric"])
    assert df.loc[df["metric"] == "p_wald_block_bootstrap", "value"].iloc[0] is None


def test_a_nat_index_entry_is_dropped_not_read_as_the_int64_minimum():
    """A value with no timestamp cannot sit on the time grid.

    ``_time_grid`` converts the index to int64; NaT becomes the int64
    minimum, placing the row about 2.5e14 days before the record and tilting
    every pairwise slope. The row is dropped (and counted in ``n_dropped``)
    rather than silently distorting the fit.
    """
    idx = pd.DatetimeIndex(
        list(pd.date_range("2020-01-01", periods=60, freq="D"))[:30]
        + [pd.NaT]
        + list(pd.date_range("2020-01-31", periods=60, freq="D"))[:30]
    )
    y = 1.0 + 0.02 * np.arange(len(idx), dtype=float)
    s = pd.Series(y, index=idx)

    res = theil_sen(s)
    ref = theil_sen(s[s.index.notna()])
    assert res.slope == ref.slope
    assert res.ci_low == ref.ci_low
    assert res.n == len(y) - 1
    assert res.time_unit == "day"


# ---------------------------------------------------------------------------
# A non-datetime, non-RangeIndex index is a grid of steps, not a clock
# ---------------------------------------------------------------------------


def test_a_plain_integer_index_is_positional_not_nanoseconds():
    """``pd.Index(arange(n))`` used to be read as ns since the epoch.

    That is what a boolean mask, a ``.loc``, a ``dropna`` or a ``concat``
    leaves behind, and it turned a 0.5-per-step ramp into a slope of ~4.3e13
    "per day" with a fabricated ``slope_per_year`` of 1.6e16 -- while
    ``mann_kendall`` on the same series stayed correct, so a report could show
    a valid test beside a slope thirteen orders of magnitude wrong.
    """
    y = 0.5 * np.arange(120) + 10.0
    res = theil_sen(pd.Series(y, index=pd.Index(np.arange(120))))
    assert res.time_unit == "step"
    assert res.slope == pytest.approx(0.5, rel=1e-12)
    assert res.slope_per_year is None


def test_a_masked_integer_index_keeps_its_own_step_coordinates():
    """The gap is real: two index units between kept rows, not one."""
    kept = np.arange(240) % 2 == 0
    s = pd.Series(np.arange(240, dtype=float)[kept], index=pd.Index(np.arange(240)[kept]))
    res = theil_sen(s)
    assert res.time_unit == "step"
    assert res.slope == pytest.approx(1.0, rel=1e-12)  # 2 units of value per 2 units of step


def test_a_shifted_step_index_reports_the_same_slope():
    y = 3.0 + 0.25 * np.arange(80)
    res = theil_sen(pd.Series(y, index=pd.Index(np.arange(1000, 1080))))
    assert res.slope == pytest.approx(0.25, rel=1e-12)
    assert res.time_unit == "step"


def test_date_strings_are_still_read_as_time():
    """The fix is about numeric indices; date-like text keeps its calendar."""
    idx = pd.Index([str(d)[:10] for d in pd.date_range("2020-01-01", periods=120, freq="D")])
    res = theil_sen(pd.Series(0.5 * np.arange(120) + 10.0, index=idx))
    assert res.time_unit == "day"
    assert res.slope == pytest.approx(0.5, rel=1e-12)
    assert res.slope_per_year == pytest.approx(0.5 * 365.25, rel=1e-12)


# ---------------------------------------------------------------------------
# Regression tests: +/-inf handling across backends and zero sign parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("positional", [False, True])
def test_theil_sen_drops_inf_and_matches_across_backends(positional):
    """±inf is treated as missing (like NaN) so both backends see the same
    finite record and positional indices keep their real step coordinates."""
    from normet.utils._rust import rust_available

    vals = [1.0, 2.0, 3.0, np.inf, 5.0, 6.0, -np.inf, 8.0, 9.0]
    if positional:
        s = pd.Series(vals)
        ref = pd.Series([1.0, 2.0, 3.0, np.nan, 5.0, 6.0, np.nan, 8.0, 9.0])
    else:
        idx = pd.date_range("2020-01-01", periods=len(vals), freq="D")
        s = pd.Series(vals, index=idx)
        ref = pd.Series([1.0, 2.0, 3.0, np.nan, 5.0, 6.0, np.nan, 8.0, 9.0], index=idx)

    py = theil_sen(s, backend="python")
    expected = theil_sen(ref, backend="python")
    assert py == expected
    assert py.n == 7
    assert py.slope == pytest.approx(1.0, rel=1e-12)
    if rust_available():
        rs = theil_sen(s, backend="rust")
        assert rs == py


def test_mann_kendall_trend_and_breaks_drop_inf_cleanly():
    """mann_kendall, trend and detect_trend_breaks must all drop ±inf with NaN."""
    from normet.analysis.trend import detect_trend_breaks

    mk = mann_kendall(pd.Series([1.0, 2.0, 3.0, np.inf, 5.0, 6.0, -np.inf, 8.0, 9.0, np.inf, 11.0]))
    assert mk.n == 8
    assert mk.S == 28

    vals = [float(i) for i in range(25)]
    vals[5] = np.inf
    vals[15] = -np.inf
    tr = trend(pd.Series(vals))
    assert tr.n == 23
    assert tr.n_dropped == 2
    assert tr.test.n == 23
    assert tr.slope.n == 23
    assert tr.slope.slope == pytest.approx(1.0, rel=1e-12)

    long_vals = [float(i) for i in range(60)]
    long_vals[20] = np.inf
    long_vals[40] = -np.inf
    br = detect_trend_breaks(pd.Series(long_vals), n_bootstrap=50)
    assert br.n == 58
    assert br.n_dropped == 2
    assert br.segments[0].n == 58


def test_theil_sen_canonicalises_negative_zero_across_backends():
    """Mixed +0.0/-0.0 slopes above _THEIL_SEN_LARGE must not differ in sign bit."""
    from normet.utils._rust import rust_available

    n = 4100
    s = pd.Series(np.where(np.arange(n) % 2 == 0, 0.0, -0.0))
    py = theil_sen(s, backend="python")
    for val in (py.slope, py.ci_low, py.ci_high):
        assert val == 0.0 and not np.signbit(val)
    if rust_available():
        rs = theil_sen(s, backend="rust")
        assert rs.slope.hex() == py.slope.hex() == "0x0.0p+0"
        assert rs.ci_low.hex() == py.ci_low.hex() == "0x0.0p+0"
        assert rs.ci_high.hex() == py.ci_high.hex() == "0x0.0p+0"


def _ar1_daily(phi: float, n: int = 1096, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    e, u = rng.normal(0, 1, n), np.zeros(n)
    for t in range(1, n):
        u[t] = phi * u[t - 1] + e[t]
    return pd.Series(-0.6 * np.arange(n) / 365.25 + u, index=pd.date_range("2021-01-01", periods=n))


def _ar1_resid(phi: float, n: int, seed: int) -> np.ndarray:
    """The detrended residuals trend() hands to the block-length rule."""
    return _ar1_daily(phi, n, seed).to_numpy() + 0.6 * np.arange(n) / 365.25


def test_politis_white_block_length_follows_the_dependence():
    """b = (2 G^2 / D)^(1/3) n^(1/3); for an AR(1) that is (6 phi^2 / ((1-phi)(1+phi))^2)^(1/3) n^(1/3)."""
    from normet.analysis.trend import _politis_white_block_length

    n = 1096
    for phi, lo, hi in ((0.5, 0.7, 1.3), (0.89, 0.5, 1.3)):
        analytic = (6 * phi**2 / ((1 - phi) ** 2 * (1 + phi) ** 2)) ** (1 / 3) * n ** (1 / 3)
        got = np.median([_politis_white_block_length(_ar1_resid(phi, n, s)) for s in range(9)])
        assert lo * analytic < got < hi * analytic
    assert _politis_white_block_length(np.random.default_rng(1).normal(size=n)) < 3
    assert _politis_white_block_length(np.ones(5)) == 1.0


def test_trend_lengthens_the_block_for_persistent_residuals():
    """The n-rule keeps 31 days whatever the persistence; a 33-day correlation time needs more."""
    from normet.analysis.trend import _default_block_length

    rule = _default_block_length(1096, med_days=1.0)
    weak = trend(_ar1_daily(0.5), n_bootstrap=50)
    strong = trend(_ar1_daily(0.97), n_bootstrap=50)
    assert weak.block_length == rule
    assert strong.block_length > 1.5 * rule
    assert any("Politis-White" in note for note in strong.notes)
    fixed = trend(_ar1_daily(0.97), n_bootstrap=50, block_length=20)
    assert fixed.block_length == 20
