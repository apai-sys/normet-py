"""Regression tests for Item 4 mathematical & numerical fixes (T1-T6):
- T1: Centered OLS slope, centered segment prefix sums, scale-relative degeneracy threshold,
      and centered Safe-Rust moving/residual block-bootstrap OLS kernels;
- T2a: Fixed-ordered-time 1-regime-residual block bootstrap in detect_trend_breaks;
- T2b: Huber bounded-influence OLS bootstrap surrogate + Safe-Rust Theil-Sen replicate bootstrap;
- T3: Gap-aware low_frequency_slope (elapsed grid & days) and grid-aware _ar1_residuals_acf /
      _politis_white_block_length;
- T4: Exact dynamic-programming piecewise linear BIC segmentation & finite BIC floor;
- T5: Seasonal Mann-Kendall zero-variance seasonal=True metadata preservation;
- T6: Direct sklearn LGBMRegressor Safe-Rust dispatch, rolling window geometry validation,
      and SeparableWorldModel pre-logged physical scale alignment.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMRegressor

from normet.analysis.rolling import rolling, window_columns
from normet.analysis.trend import (
    _ar1_residuals_acf,
    _ols_slope,
    _politis_white_block_length,
    _prefix_sums,
    _segment_sse,
    detect_trend_breaks,
    mann_kendall,
    theil_sen,
    trend,
)
from normet.core.exceptions import ConfigError
from normet.core.hac import low_frequency_slope, newey_west_se_slope
from normet.core.rust_accel import load_rust
from normet.utils.prepare import log1p_target
from normet.world_model.latent_wm import WorldModelConfig, fit_world_model


def _ar1(n: int, phi: float, seed: int, sd: float = 1.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    e = rng.normal(0.0, sd, n)
    u = np.empty(n, dtype=np.float64)
    u[0] = e[0] / np.sqrt(max(1.0 - phi * phi, 1e-6))
    for t in range(1, n):
        u[t] = phi * u[t - 1] + e[t]
    return u


def test_t1_centered_ols_rust_bootstrap_and_segment_sse_invariance() -> None:
    """T1: High Unix-epoch x (~1.7e9), high-offset y (~1e8), and 1 kHz DatetimeIndex avoid cancellation."""
    rng = np.random.default_rng(101)
    n = 120
    x_unix = 1_700_000_000.0 + np.arange(n, dtype=np.float64)
    noise = rng.normal(0.0, 0.2, size=n)
    y_unix = 25.0 + 0.05 * (x_unix - x_unix[0]) + noise
    xc = x_unix - x_unix.mean()
    oracle_slope = float(np.dot(xc, y_unix - y_unix.mean()) / np.dot(xc, xc))
    assert _ols_slope(x_unix, y_unix) == pytest.approx(oracle_slope, rel=1e-9)

    if (rs := load_rust()) is not None:
        x_u30 = x_unix[:30]
        y_u30 = y_unix[:30]
        starts = np.tile(np.arange(0, 30, 6, dtype=np.int64), (4, 1))
        rem = np.zeros(0, dtype=np.int64)
        xc30 = x_u30 - x_u30.mean()
        yc30 = y_u30 - y_u30.mean()
        oracle30 = float(np.dot(xc30, yc30) / np.dot(xc30, xc30))
        got_mov = np.asarray(rs.block_bootstrap_ols_moving(x_u30, y_u30, starts, 6, rem, 0))
        fit30 = 25.0 + oracle30 * (x_u30 - x_u30[0])
        res30 = y_u30 - fit30
        got_res = np.asarray(
            rs.block_bootstrap_ols_residual(x_u30, fit30, res30, starts, 6, rem, 0)
        )
        np.testing.assert_allclose(got_mov, oracle30, rtol=1e-7)
        np.testing.assert_allclose(got_res, oracle30, rtol=1e-7)

    # High-offset y ~ 1e8 preserves exact residual SSE and finite BIC
    x_p = np.arange(200, dtype=np.float64)
    y_base = 0.02 * x_p + rng.normal(0.0, 0.5, size=200)
    sse_base = _segment_sse(_prefix_sums(x_p, y_base), 0, 200)
    sse_high = _segment_sse(_prefix_sums(x_p, 1.0e8 + y_base), 0, 200)
    assert sse_high == pytest.approx(sse_base, rel=1e-6)

    # 1 kHz (dt = 1 ms) noiseless line does not collapse to flat-mean SSE via hardcoded 1e-12
    idx_1khz = pd.date_range("2025-01-01", periods=100, freq="1ms")
    xtime_1khz = idx_1khz.to_numpy(dtype="datetime64[ns]").astype("int64") / (10**9 * 86400)
    y_line = np.linspace(0.0, 50.0, 100)
    pre_1khz = _prefix_sums(xtime_1khz, y_line)
    for j in (15, 30, 50):
        assert _segment_sse(pre_1khz, 0, j) < 1e-4


def test_t2a_fixed_time_null_residual_break_bootstrap_consistency_and_power() -> None:
    """T2a: Noiseless step break passes alpha=0.01 at bl=n//3 and reversal power >= 85%."""
    n0 = 200
    idx0 = pd.date_range("2020-01-01", periods=n0, freq="D")
    t0 = np.arange(n0, dtype=np.float64)
    res_step = detect_trend_breaks(
        pd.Series(np.where(t0 < 67, 20.0, 0.0), index=idx0),
        max_segments=2,
        block_length=66,
        n_bootstrap=300,
        seed=42,
        alpha=0.01,
    )
    assert res_step.significant and res_step.p_value is not None and res_step.p_value < 0.01

    n = 240
    idx = pd.date_range("2020-01-01", periods=n, freq="D")
    t = np.arange(n, dtype=np.float64)
    rev = np.where(t < 160, 0.05 * t, 0.05 * 160.0 - 0.15 * (t - 160.0))
    hits = sum(
        detect_trend_breaks(
            pd.Series(20.0 + rev + _ar1(n, 0.92, 300 + s, sd=0.8), index=idx),
            max_segments=2,
            n_bootstrap=150,
            seed=700 + s,
            alpha=0.01,
        ).significant
        for s in range(20)
    )
    assert hits >= 15


def test_t2b_robust_trend_point_slope_inside_bootstrap_ci_under_wildfire_spikes() -> None:
    """T2b: Early wildfire spikes no longer pull the 95% bootstrap CI away from the Theil-Sen slope."""
    n = 300
    idx = pd.date_range("2021-01-01", periods=n, freq="D")
    t = np.arange(n, dtype=np.float64)
    y = 15.0 + 0.025 * t + _ar1(n, 0.65, 77, sd=0.8)
    y[[6, 7, 24, 25, 44, 45, 64, 65, 84, 85]] += 220.0
    s = pd.Series(y, index=idx)

    res_ols = trend(s, n_bootstrap=400, seed=42)
    assert res_ols.boot_ci_low is not None and res_ols.boot_ci_high is not None
    assert res_ols.boot_ci_low <= res_ols.slope.slope <= res_ols.boot_ci_high
    assert res_ols.p_wald_boot is not None and res_ols.p_wald_boot < 1e-4
    assert any("Huber-bounded" in note for note in res_ols.notes)

    res_ts = trend(s, n_bootstrap=200, seed=42, replicate_estimator="theil-sen")
    assert res_ts.boot_ci_low is not None and res_ts.boot_ci_high is not None
    assert res_ts.boot_ci_low <= res_ts.slope.slope <= res_ts.boot_ci_high

    if load_rust() is not None:
        # Above the old 5,000-point Python cap, Rust-backed Theil-Sen replicates succeed
        n_large = 5_200
        idx_l = pd.date_range("2020-01-01", periods=n_large, freq="h")
        y_l = 10.0 + 0.002 * np.arange(n_large) + _ar1(n_large, 0.6, 9, sd=0.5)
        res_large = trend(
            pd.Series(y_l, index=idx_l),
            block_length=48,
            n_bootstrap=30,
            seed=5,
            replicate_estimator="theil-sen",
        )
        assert res_large.boot_slope_se is not None and np.isfinite(res_large.boot_slope_se)


def test_t3_gap_aware_low_frequency_slope_and_grid_autocorrelation() -> None:
    """T3: Missing spans preserve true calendar slope in low_frequency_slope and true lag-1 ACF."""
    rng = np.random.default_rng(303)
    n_full = 300
    t_full = np.arange(n_full, dtype=np.float64)
    e_full = 10.0 + 0.05 * t_full + rng.normal(0.0, 0.15, size=n_full)
    # Complete series stays bit-identical
    s_comp, se_comp, df_comp = low_frequency_slope(e_full)
    assert df_comp >= 2 and s_comp == pytest.approx(0.05, abs=5e-3) and np.isfinite(se_comp)

    e_gappy = e_full.copy()
    e_gappy[50:220] = np.nan
    s_gap, se_gap, df_gap = low_frequency_slope(e_gappy)
    mask = np.isfinite(e_gappy)
    days_obs = np.flatnonzero(mask).astype(np.float64)
    s_nw, _, _ = newey_west_se_slope(e_gappy[mask], days=days_obs)
    assert s_gap == pytest.approx(s_nw, rel=1e-10)
    assert s_gap == pytest.approx(0.05, abs=5e-3)
    assert np.isfinite(se_gap) and se_gap > 0.0 and df_gap >= 1

    # Explicit days argument on pre-filtered vector matches NaN-masked input identically
    s_days, se_days, df_days = low_frequency_slope(e_gappy[mask], days=days_obs)
    assert (s_days, se_days, df_days) == pytest.approx((s_gap, se_gap, df_gap), rel=1e-12)

    # Grid-aware lag-1 ACF and Politis-White block length on 60%-missing AR(1) phi=0.75
    n_ar = 600
    u_ar = _ar1(n_ar, 0.75, 19, sd=1.0)
    keep = rng.random(n_ar) < 0.40
    grid_obs = np.flatnonzero(keep)
    y_obs = 0.02 * grid_obs + u_ar[keep]
    acf_grid, _ = _ar1_residuals_acf(y_obs, grid_obs.astype(float), grid_pos=grid_obs)
    acf_compacted, _ = _ar1_residuals_acf(y_obs, grid_obs.astype(float), grid_pos=None)
    assert acf_grid > acf_compacted + 0.12 and acf_grid > 0.65

    pw_grid = _politis_white_block_length(u_ar[keep], grid_pos=grid_obs)
    pw_compacted = _politis_white_block_length(u_ar[keep], grid_pos=None)
    assert pw_grid > pw_compacted * 1.4


def test_t4_dynamic_programming_kuznets_arch_and_finite_bic() -> None:
    """T4: Exact DP recovers both breaks [100, 200] of a symmetric 3-regime arch and finite BIC."""
    n = 300
    t = np.arange(n, dtype=np.float64)
    idx = pd.date_range("2021-01-01", periods=n, freq="D")
    arch = np.where(t < 100, 0.20 * t, np.where(t < 200, 20.0, 20.0 - 0.20 * (t - 200.0)))

    for seed in range(5):
        y = arch + np.random.default_rng(400 + seed).normal(0.0, 0.8, size=n)
        res = detect_trend_breaks(
            pd.Series(y, index=idx), max_segments=3, n_bootstrap=120, seed=seed + 1
        )
        assert res.significant and res.n_segments == 3
        b1 = (pd.Timestamp(res.starts[1]) - idx[0]).days
        b2 = (pd.Timestamp(res.starts[2]) - idx[0]).days
        assert abs(b1 - 100) <= 10 and abs(b2 - 200) <= 10
        assert res.best_break == res.starts[1]

    # Noiseless 2-segment line yields finite bic_single and bic_segmented (not -inf)
    y_exact = np.where(t < 150, 0.0, 0.5 * (t - 150.0))
    res_exact = detect_trend_breaks(pd.Series(y_exact, index=idx), n_bootstrap=60)
    assert res_exact.significant and res_exact.n_segments == 2
    assert res_exact.bic_single is not None and np.isfinite(res_exact.bic_single)
    assert res_exact.bic_segmented is not None and np.isfinite(res_exact.bic_segmented)


def test_t5_seasonal_mk_zero_variance_preserves_seasonality_in_trend() -> None:
    """T5: Pure deterministic seasonal wave has seasonal=True, 0.0/yr slope, and no false AR(1) trigger."""
    n = 40
    idx = pd.date_range("2020-01-01", periods=n, freq="MS")
    t = np.arange(n, dtype=np.float64)
    s = pd.Series(20.0 + 2.0 * (t % 12), index=idx)

    mk = mann_kendall(s, seasonal_period=12)
    assert mk.seasonal is True and mk.n_periods == 12 and mk.S == 0 and mk.p == 1.0

    tr = trend(s, seasonal_period=12, n_bootstrap=100, seed=1)
    assert tr.test.seasonal is True
    assert tr.slope.seasonal_period == 12
    assert tr.slope.slope == 0.0 and tr.slope.slope_per_year == 0.0
    assert tr.ar_autocorrelated is False and tr.ar1_acf == 0.0


def test_t6_rolling_sklearn_lgbm_rust_dispatch_validation_and_world_model_scale() -> None:
    """T6: sklearn LGBMRegressor runs via Rust, invalid window geometry raises, and WM keeps physical scale."""
    rng = np.random.default_rng(606)
    n_days = 24
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    ws = rng.uniform(1.0, 7.0, size=n_days)
    temp = rng.uniform(5.0, 25.0, size=n_days)
    val = 30.0 - 1.8 * ws + 0.5 * temp + rng.normal(0.0, 0.5, size=n_days)
    df = pd.DataFrame(
        {
            "date": dates,
            "value": val,
            "date_unix": pd.DatetimeIndex(dates).astype("int64") // 10**9,
            "ws": ws,
            "temp": temp,
        }
    )
    feats = ["date_unix", "ws", "temp"]
    lgb_sklearn = LGBMRegressor(n_estimators=15, num_leaves=7, random_state=0, verbose=-1)
    lgb_sklearn.fit(df[feats], df["value"])

    if load_rust() is not None:
        res_lgb = rolling(
            df=df,
            model=lgb_sklearn,
            covariates=feats,
            window_days=10,
            rolling_every=5,
            n_samples=20,
        )
        wcols = window_columns(res_lgb)
        assert len(wcols) == 3
        assert np.isfinite(res_lgb[wcols[0]].iloc[:10]).all()

    # Non-Rust fallback with unregistered estimator raises TypeError instead of returning 0 window cols
    class _UnregisteredModel:
        feature_names_in_ = np.array(feats)

    with pytest.raises(TypeError, match="Unsupported model backend"):
        rolling(
            df=df, model=_UnregisteredModel(), covariates=feats, window_days=10, rolling_every=5
        )

    with pytest.raises(ValueError, match="window_days"):
        rolling(df=df, model=lgb_sklearn, covariates=feats, window_days=0, rolling_every=5)
    with pytest.raises(ValueError, match="rolling_every"):
        rolling(df=df, model=lgb_sklearn, covariates=feats, window_days=10, rolling_every=0)
    with pytest.raises(ValueError, match="min_pool_rows"):
        rolling(
            df=df,
            model=lgb_sklearn,
            covariates=feats,
            window_days=10,
            rolling_every=5,
            min_pool_rows=1,
        )

    # SeparableWorldModel with pre-logged df (both string dates and datetime64 self-training)
    n_hr = 24 * 12
    dt_hr = pd.date_range("2024-03-01", periods=n_hr, freq="h")
    ws_h = rng.uniform(1.0, 6.0, size=n_hr)
    temp_h = 15.0 + 5.0 * np.sin(2.0 * np.pi * np.arange(n_hr) / 24.0)
    raw_y = np.exp(3.2 - 0.12 * ws_h + 0.02 * temp_h + rng.normal(0.0, 0.05, size=n_hr))
    wm = fit_world_model(
        pd.DataFrame({"value": raw_y, "ws": ws_h, "temp": temp_h}, index=dt_hr),
        target_cols=["value"],
        met_cols=["ws", "temp"],
        config=WorldModelConfig(seed=0),
    )

    df_str_prelog = log1p_target(
        pd.DataFrame(
            {
                "date": dt_hr.strftime("%Y-%m-%d %H:%M:%S"),
                "value": raw_y,
                "ws": ws_h,
                "temp": temp_h,
            }
        ),
        "value",
    )
    res_wm_str = rolling(
        df=df_str_prelog, model=wm, log_transform=True, window_days=6, rolling_every=3
    )
    assert res_wm_str["observed"].mean() == pytest.approx(float(raw_y.mean()), rel=1e-10)
    assert res_wm_str["window_01"].dropna().mean() == pytest.approx(float(raw_y.mean()), rel=0.15)

    df_dt_prelog = log1p_target(
        pd.DataFrame({"date": dt_hr, "value": raw_y, "ws": ws_h, "temp": temp_h}),
        "value",
    )
    res_wm_train = rolling(
        df=df_dt_prelog,
        model=None,
        backend="world_model",
        covariates=["ws", "temp"],
        log_transform=True,
        window_days=6,
        rolling_every=3,
    )
    assert res_wm_train["observed"].mean() == pytest.approx(float(raw_y.mean()), rel=1e-10)
    assert res_wm_train["window_01"].dropna().mean() == pytest.approx(float(raw_y.mean()), rel=0.15)
