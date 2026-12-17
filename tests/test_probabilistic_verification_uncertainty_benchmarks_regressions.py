"""Regression tests for Item 5 mathematical audit fixes (P1-P6):
Probabilistic Verification & 0-ULP Rust CRPS Parity, Two-Way Random-Effects Uncertainty
Decomposition, Forecast Evaluation Metrics & Influence-Function Diebold-Mariano Testing,
Panel-Safe Temporal Cross-Validation, and Noise-Orthogonal Synthetic Benchmarks.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from normet.analysis.uncertainty import decompose_uncertainty
from normet.analysis.verification import (
    _crps_rows,
    _crps_rows_rust,
    crps_from_quantiles,
    interval_coverage,
    interval_score,
    pit_diagnostics,
)
from normet.backends import backend_registry
from normet.core.exceptions import ConfigError, DataError
from normet.eval.benchmarks import (
    _compute_weather_channels,
    _titration_species,
    evaluate_benchmark,
    make_synthetic_benchmark,
)
from normet.utils.cv import blocked_time_cv, cv_score, time_series_cv
from normet.utils.metrics import _fac2, compare_models, modStats
from normet.utils.prepare import log1p_target


class _RegLinModel:
    backend = "item5_reg_lin"

    def __init__(self, coef: float, intercept: float, features: tuple[str, ...]) -> None:
        self.coef = coef
        self.intercept = intercept
        self.feature_names_in_ = features

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        x = pd.to_numeric(X[self.feature_names_in_[0]]).to_numpy(dtype=float)
        return self.intercept + self.coef * x


class _RegLinBackend:
    name = "item5_reg_lin"

    def train(
        self,
        df: pd.DataFrame,
        target: str = "value",
        covariates: list[str] | None = None,
        variables: list[str] | None = None,
        model_config: dict[str, Any] | None = None,
        seed: int = 0,
        verbose: bool = False,
        n_cores: int | None = None,
        cache: Any = None,
    ) -> _RegLinModel:
        feats = tuple(covariates or variables or ("ws",))
        x = pd.to_numeric(df[feats[0]]).to_numpy(dtype=float)
        y = pd.to_numeric(df[target]).to_numpy(dtype=float)
        xc, yc = x - x.mean(), y - y.mean()
        denom = float(np.dot(xc, xc))
        b = float(np.dot(xc, yc) / denom) if denom > 0.0 else 0.0
        a = float(y.mean() - b * x.mean()) + 0.02 * ((int(seed) % 5) - 2)
        return _RegLinModel(b, a, feats)

    def save(self, model: Any, path: str = ".", filename: str = "m.joblib") -> str:
        return path

    def load(self, path: str = ".", filename: str | None = None) -> Any:
        raise NotImplementedError


@pytest.fixture(scope="module", autouse=True)
def _register_item5_backend() -> None:
    if not backend_registry.has("item5_reg_lin"):
        backend_registry.register(_RegLinBackend())


def test_p1_compare_models_influence_function_dm_aligns_with_r2_kge_nse() -> None:
    """P1: DM test on R2/KGE/NSE uses functional EIF rather than squared-error MSE differential."""
    rng = np.random.default_rng(91)
    n = 240
    dates = pd.date_range("2024-01-01", periods=n, freq="h")
    signal = 30.0 + 10.0 * np.sin(2.0 * np.pi * np.arange(n) / 24.0) + rng.normal(0.0, 2.0, n)
    # Model A: superior shape tracking (R2 ~ 0.998, KGE ~ 0.80) with +6.0 offset (larger MSE)
    pred_a = signal + 6.0 + rng.normal(0.0, 0.4, n)
    # Model B: heavily damped / noisy forecast (R2 ~ 0.63, KGE ~ 0.45) with zero offset (smaller MSE)
    pred_b = (
        float(np.mean(signal)) + 0.35 * (signal - float(np.mean(signal))) + rng.normal(0.0, 2.2, n)
    )

    df = pd.DataFrame({"date": dates, "value": signal, "set": "testing"})
    res_r2 = compare_models(
        df,
        object(),
        object(),
        metric="R2",
        block_size=12,
        n_bootstrap=300,
        predictor_a=lambda _m, _d: pred_a,
        predictor_b=lambda _m, _d: pred_b,
        seed=42,
    )
    res_kge = compare_models(
        df,
        object(),
        object(),
        metric="KGE",
        block_size=12,
        n_bootstrap=300,
        predictor_a=lambda _m, _d: pred_a,
        predictor_b=lambda _m, _d: pred_b,
        seed=42,
    )

    # Both diff (score_b - score_a < 0) and dm_stat (< 0, A has lower generalized loss) agree!
    assert res_r2["diff"] < -0.30 and res_r2["ci_high"] < -0.25
    assert res_r2["dm_stat"] < -5.0 and res_r2["dm_pvalue"] < 1e-5
    assert res_kge["diff"] < -0.25 and res_kge["ci_high"] < -0.15
    assert res_kge["dm_stat"] < -4.0 and res_kge["dm_pvalue"] < 1e-4

    # R2 DM statistic must be strictly invariant to positive affine transformation a + b * pred_a
    res_r2_affine = compare_models(
        df,
        object(),
        object(),
        metric="R2",
        block_size=12,
        n_bootstrap=50,
        predictor_a=lambda _m, _d: 100.0 + 3.5 * pred_a,
        predictor_b=lambda _m, _d: pred_b,
        seed=42,
    )
    assert res_r2_affine["dm_stat"] == pytest.approx(res_r2["dm_stat"], rel=1e-11)


def test_p2_fac2_scale_homogeneity_and_modstats_physical_haze_no_overflow() -> None:
    """P2: _fac2 preserves scale homogeneity at 1e-10 & modStats avoids expm1 overflow on physical data."""
    for scale in (1.0e-12, 1.0e-10, -1.0e-9, 1.0, 1.0e6):
        y = np.array([1.0, 2.0, 4.0]) * scale
        assert _fac2(y, y) == 1.0
        assert _fac2(1.8 * y, y) == 1.0
        assert _fac2(2.5 * y, y) == 0.0

    dates = pd.date_range("2024-01-01", periods=30, freq="h")
    y_phys = np.linspace(50.0, 800.0, 30)
    df_phys = pd.DataFrame({"date": dates, "value": y_phys, "ws": np.linspace(1.0, 5.0, 30)})
    st_auto = modStats(
        df_phys,
        object(),
        statistic=["n", "RMSE", "MB", "FAC2"],
        log_transform=True,
        predictor=lambda _m, d: np.log1p(d["value"].to_numpy(dtype=float)),
    )
    assert int(st_auto.loc[0, "n"]) == 30
    assert float(st_auto.loc[0, "RMSE"]) == pytest.approx(0.0, abs=1e-11)
    assert float(st_auto.loc[0, "FAC2"]) == pytest.approx(1.0)


def test_p3_pit_diagnostics_rejects_bimodal_spikes_and_identifies_bias_plus_rearrange() -> None:
    """P3: pit_diagnostics rejects 2-spike empty-bin distributions, catches location bias, & supports rearrange."""
    n, k = 1_000, 99
    ens_grid = np.tile(np.arange(k, dtype=float), (n, 1))
    obs_2spike = np.where(np.arange(n) < n // 2, 20.2, 77.8)
    pit_2spike = pit_diagnostics(ens_grid, obs_2spike, n_bins=10, seed=0)
    assert int(np.sum(pit_2spike["counts"] == 0)) >= 8
    assert pit_2spike["ks_pvalue"] < 1e-50
    assert pit_2spike["chisq_pvalue"] < 1e-50
    assert pit_2spike["diagnosis"] != "well_calibrated"
    assert pit_2spike["diagnosis"] == "miscalibrated"

    rng = np.random.default_rng(17)
    samples_norm = rng.normal(0.0, 1.0, size=(n, 60))
    obs_biased = rng.normal(0.22, 0.92, size=n)
    pit_biased = pit_diagnostics(samples_norm, obs_biased, n_bins=10, seed=0)
    assert pit_biased["ks_pvalue"] < 1e-6
    assert pit_biased["diagnosis"] == "biased"

    # Crossed quantiles: default raises DataError in interval_coverage; rearrange=True resolves & lowers CRPS
    q_df = pd.DataFrame(
        {
            "q050": [10.0, 19.0, 12.0],
            "q500": [14.0, 14.0, 16.0],
            "q950": [20.0, 11.0, 22.0],
        }
    )
    obs_q = np.array([13.0, 14.5, 17.0])
    with pytest.raises(DataError):
        interval_coverage(preds=q_df, obs=obs_q, rearrange=False)
    cov_rearr = interval_coverage(preds=q_df, obs=obs_q, rearrange=True)
    assert int(cov_rearr.loc[0, "n"]) == 3
    assert np.isfinite(float(cov_rearr.loc[0, "interval_score"]))
    assert interval_score([10.0, 19.0], [20.0, 11.0], [13.0, 14.5], rearrange=True) > 0.0

    crps_raw = crps_from_quantiles(q_df, obs_q, rearrange=False)
    crps_rearr = crps_from_quantiles(q_df, obs_q, rearrange=True)
    assert crps_rearr <= crps_raw + 1e-12

    # Verify 0-ULP Python vs Safe-Rust CRPS parity remains untouched when Rust is built
    from normet.core.rust_accel import load_rust

    q_mat = rng.normal(20.0, 4.0, size=(40, 19))
    lev = list(np.linspace(0.05, 0.95, 19))
    y_vec = rng.normal(20.0, 5.0, size=40)
    py_val = _crps_rows(q_mat, lev, y_vec)
    assert np.isfinite(py_val)
    if load_rust() is not None:
        rs_val = _crps_rows_rust(q_mat, lev, y_vec)
        assert int(np.float64(py_val).view(np.uint64)) == int(np.float64(rs_val).view(np.uint64))


def test_p4_uncertainty_prelogged_idempotence_and_paired_config_error() -> None:
    """P4: decompose_uncertainty prevents double-log1p collapse and raises ConfigError on paired_mode=False."""
    rng = np.random.default_rng(33)
    n = 96
    dates = pd.date_range("2024-02-01", periods=n, freq="h")
    ws = rng.uniform(1.0, 10.0, n)
    raw_val = np.exp(3.6 + 0.18 * ws + rng.normal(0.0, 0.1, n))
    df_raw = pd.DataFrame({"date": dates, "value": raw_val, "ws": ws})
    df_prelog = log1p_target(df_raw.copy(), "value")

    u_raw = decompose_uncertainty(
        df_raw,
        "value",
        backend="item5_reg_lin",
        covariates=["ws"],
        variables_resample=["ws"],
        n_models=3,
        n_samples=16,
        log_transform=True,
        bootstrap_train=True,
        seed=7,
    )
    u_prelog = decompose_uncertainty(
        df_prelog,
        "value",
        backend="item5_reg_lin",
        covariates=["ws"],
        variables_resample=["ws"],
        n_models=3,
        n_samples=16,
        log_transform=True,
        bootstrap_train=True,
        seed=7,
    )
    np.testing.assert_allclose(u_prelog.var_total, u_raw.var_total, rtol=1e-11, atol=1e-11)

    with pytest.raises(ConfigError, match="paired_mode"):
        decompose_uncertainty(
            df_raw,
            "value",
            backend="item5_reg_lin",
            covariates=["ws"],
            n_models=2,
            n_samples=4,
            estimate="paired",
            paired_mode=False,
        )


def test_p5_cv_prelogged_scale_parity_and_multisite_panel_timestamp_isolation() -> None:
    """P5: cv_score matches physical RMSE on pre-logged input & panel CV never leaks co-temporal rows."""
    rng = np.random.default_rng(505)
    n = 80
    dates = pd.date_range("2024-04-01", periods=n, freq="h")
    ws = rng.uniform(1.0, 8.0, n)
    raw_y = np.exp(3.5 + 0.12 * ws + rng.normal(0.0, 0.03, n))
    df_raw = pd.DataFrame({"date": dates, "value": raw_y, "ws": ws})
    df_prelog = log1p_target(df_raw.copy(), "value")

    cv_raw = cv_score(
        df_raw,
        target="value",
        covariates=["ws"],
        backend="item5_reg_lin",
        n_splits=3,
        log_transform=True,
    )
    cv_prelog = cv_score(
        df_prelog,
        target="value",
        covariates=["ws"],
        backend="item5_reg_lin",
        n_splits=3,
        log_transform=True,
    )
    np.testing.assert_allclose(
        cv_prelog["RMSE"].to_numpy(dtype=float),
        cv_raw["RMSE"].to_numpy(dtype=float),
        rtol=1e-11,
        atol=1e-11,
    )

    # Multi-site panel: 6 stations x 30 hours = 180 rows
    panel_dates = np.repeat(pd.date_range("2024-05-01", periods=30, freq="h"), 6)
    df_panel = pd.DataFrame(
        {"date": panel_dates, "value": rng.normal(20.0, 2.0, 180), "ws": rng.uniform(1, 6, 180)}
    )
    for tr_idx, te_idx in blocked_time_cv(df_panel, n_splits=4, embargo=2):
        tr_t = pd.DatetimeIndex(df_panel["date"].iloc[tr_idx])
        te_t = pd.DatetimeIndex(df_panel["date"].iloc[te_idx])
        assert set(tr_t).isdisjoint(set(te_t))
        min_diff_hours = float(
            np.min(np.abs(tr_t.asi8[:, None] - te_t.asi8[None, :])) / (3600 * 1_000_000_000)
        )
        assert min_diff_hours >= 3.0 - 1e-9

    for tr_idx, te_idx in time_series_cv(df_panel, n_splits=3, test_size=4, gap=2):
        tr_t = pd.DatetimeIndex(df_panel["date"].iloc[tr_idx])
        te_t = pd.DatetimeIndex(df_panel["date"].iloc[te_idx])
        assert set(tr_t).isdisjoint(set(te_t))
        assert len(te_idx) == 4 * 6
        gap_hours = float((te_t.min() - tr_t.max()).total_seconds() / 3600.0)
        assert gap_hours >= 3.0 - 1e-9


def test_p6_f3_titration_noise_free_weather_true_and_exact_pool_truth() -> None:
    """P6: F3_titration weather_true is noise-invariant & exact full-pool truth removes 512-draw jitter."""
    bm_quiet = make_synthetic_benchmark("F3_titration", n_days=25, noise_sd=0.0, seed=19)
    bm_noisy = make_synthetic_benchmark("F3_titration", n_days=25, noise_sd=90.0, seed=19)

    np.testing.assert_allclose(
        bm_quiet.truth["emission_true"].to_numpy(dtype=float),
        bm_noisy.truth["emission_true"].to_numpy(dtype=float),
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        bm_quiet.truth["weather_true"].to_numpy(dtype=float),
        bm_noisy.truth["weather_true"].to_numpy(dtype=float),
        rtol=0.0,
        atol=0.0,
    )

    pure_noise_o3 = bm_noisy.truth["observed"].to_numpy(dtype=float) - bm_quiet.truth[
        "observed"
    ].to_numpy(dtype=float)
    paired_oracle = pd.DataFrame(
        {"normalised": bm_noisy.truth["emission_true"].to_numpy(dtype=float) + pure_noise_o3},
        index=bm_noisy.truth.index,
    )
    scores = evaluate_benchmark(bm_noisy, paired_oracle)
    assert scores["mrf_linear"] > 0.985

    # Exact full-pool expectation check (zero Monte-Carlo error for n=600 <= 4096)
    ox_emi_mol = bm_quiet.truth["Ox_true_deweathered"].to_numpy(dtype=float) / 48.0
    nox_emi_mol = bm_quiet.truth["NOx_true_deweathered"].to_numpy(dtype=float) / 46.0055
    _, phi_dil = _compute_weather_channels(bm_quiet.df)
    o3_exact = (
        _titration_species(
            ox_emi_mol[:, None],
            nox_emi_mol[:, None],
            phi_dil[None, :],
            bm_quiet.df["ssrd"].to_numpy(dtype=float)[None, :],
            bm_quiet.df["t2m"].to_numpy(dtype=float)[None, :],
        )[0].mean(axis=1)
        * 48.0
    )
    np.testing.assert_allclose(
        bm_quiet.truth["emission_true"].to_numpy(dtype=float), o3_exact, rtol=0.0, atol=1e-12
    )
