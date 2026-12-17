"""Regression test suite for Item 3 mathematical & implementation fixes (A1-A7):
- A1: Extended & cyclical time features (`year`, `month`, `doy_sin`, `hour_sin`, etc.) in decomposition
- A2: Mediation G-formula in `normalise_regime_conditioned` & out-of-fold / `no_col=None` `normalise_ox_invariant`
- A3: Parallel Welford variance & grid validation in `pdp`/`exact_tree_pdp_one` + true geometric `ale`
- A4: Clamped non-negative `expm1` / LMDI closure under negative log predictions & `decom_met_treeshap` categorical/log support
- A5: Balanced QMC zero full-pool error, `return_uncertainty=True` point-estimate invariance on trees, & batched `decom_emi_shapley`
- A6: Global-baseline LMDI re-anchoring & factor-product closure in `cross_fit_decompose`
- A7: Directional filtering & `NaN` outage masking in `events.py`, plus window-scoped `hindsight_episode_counterfactual`
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from normet.analysis.chemistry import (
    normalise_ox_invariant,
    normalise_regime_conditioned,
)
from normet.analysis.decomposition import (
    _lmdi_weight,
    cross_fit_decompose,
    decom_emi,
    decom_emi_shapley,
    decom_met,
    decom_met_treeshap,
    suggest_met_groups,
)
from normet.analysis.events import (
    anomaly_scores,
    detect_events,
    hindsight_episode_counterfactual,
)
from normet.analysis.normalise import normalise
from normet.analysis.pdp import ale, pdp
from normet.core.rust_accel import extract_tree_ensemble, rust_exact_pdp_one
from normet.model.predict import ml_predict
from normet.model.train import train_model
from normet.utils.prepare import add_date_variables


def _lgb_fast_cfg(nrounds: int = 50) -> dict[str, Any]:
    return {
        "n_trials": 1,
        "cv_folds": 2,
        "nrounds": nrounds,
        "deterministic": True,
    }


def test_a1_extended_and_cyclical_time_features_are_held_as_emission_timescales() -> None:
    pytest.importorskip("lightgbm")
    rng = np.random.default_rng(1001)
    n = 24 * 50
    dates = pd.date_range("2023-12-10", periods=n, freq="h")
    year = dates.year.to_numpy(dtype=float)
    doy = dates.dayofyear.to_numpy(dtype=float)
    hour = dates.hour.to_numpy(dtype=float)
    doy_sin = np.sin(2.0 * np.pi * doy / 365.25)
    doy_cos = np.cos(2.0 * np.pi * doy / 365.25)
    hour_sin = np.sin(2.0 * np.pi * hour / 24.0)
    hour_cos = np.cos(2.0 * np.pi * hour / 24.0)
    ws = rng.uniform(0.5, 7.0, size=n)
    temp = rng.normal(8.0, 4.0, size=n)

    true_emi = 45.0 - 15.0 * (year >= 2024).astype(float) + 6.0 * hour_sin + 2.5 * doy_cos
    met_effect = -2.5 * (ws - np.mean(ws)) + 0.8 * (temp - np.mean(temp))
    df = pd.DataFrame(
        {
            "date": dates,
            "year": year,
            "doy_sin": doy_sin,
            "doy_cos": doy_cos,
            "hour_sin": hour_sin,
            "hour_cos": hour_cos,
            "ws": ws,
            "temp": temp,
            "value": true_emi + met_effect,
        }
    )
    covs = ["year", "doy_sin", "doy_cos", "hour_sin", "hour_cos", "ws", "temp"]
    model = train_model(
        df=df,
        target="value",
        backend="lightgbm",
        covariates=covs,
        model_config=_lgb_fast_cfg(60),
        seed=42,
        n_cores=1,
        verbose=False,
    )

    suggested = suggest_met_groups(covs)
    assert "other" not in suggested
    assert set(suggested["dynamics"]) == {"ws"}
    assert set(suggested["thermodynamics"]) == {"temp"}

    norm_df = normalise(df, model, covariates=covs, n_samples=150, seed=42, n_cores=1)
    dmet = decom_met(df, model, covariates=covs, attribution="shapley", seed=42, n_cores=1)
    demi = decom_emi(df, model, covariates=covs, seed=42, n_cores=1)
    demi_sh = decom_emi_shapley(df, model, covariates=covs, seed=42, n_cores=1)

    for time_col in ("year", "doy_sin", "doy_cos", "hour_sin", "hour_cos"):
        assert time_col not in dmet.columns
        assert time_col in demi.columns
        assert time_col in demi_sh.columns

    y23 = np.asarray(pd.DatetimeIndex(dmet.index).year == 2023, dtype=bool)
    y24 = np.asarray(pd.DatetimeIndex(dmet.index).year == 2024, dtype=bool)
    dmet_jump = float(
        np.mean(dmet["emi_total"].to_numpy()[y24]) - np.mean(dmet["emi_total"].to_numpy()[y23])
    )
    norm_jump = float(
        np.mean(norm_df["normalised"].to_numpy()[y24])
        - np.mean(norm_df["normalised"].to_numpy()[y23])
    )
    assert abs(dmet_jump - (-15.0)) < 1.0
    np.testing.assert_allclose(
        dmet["emi_total"].to_numpy(), demi["emi_total"].to_numpy(), atol=1e-10
    )
    np.testing.assert_allclose(
        dmet["emi_total"].to_numpy(), demi_sh["emi_total"].to_numpy(), atol=1e-10
    )
    assert abs(dmet_jump - norm_jump) < 0.25


def test_a2a_regime_conditioned_recovers_nonlinear_mediation_g_formula() -> None:
    pytest.importorskip("lightgbm")
    rng = np.random.default_rng(2002)
    n = 600
    dates = pd.date_range("2024-07-01", periods=n, freq="h")
    w = rng.normal(0.0, 1.5, size=n)
    e_p = 20.0 + 3.0 * np.linspace(0.0, 1.0, n)
    eta_p = rng.normal(0.0, 6.0, size=n)
    p_obs = e_p + 3.0 * w + eta_p
    # True G-formula regime shift = -gamma * alpha * Var(W) = -2 * 3 * 2.25 = -13.5
    y_sec = 10.0 + 1.5 * p_obs + 2.0 * p_obs * w + rng.normal(0.0, 0.3, size=n)
    df_rc = add_date_variables(
        pd.DataFrame({"date": dates, "O3_sec": y_sec, "NOx_prec": p_obs, "stag": w})
    )
    covs_rc = ["date_unix", "day_julian", "weekday", "hour", "stag"]

    for method in ("standard", "crossfit", "dml"):
        rc = normalise_regime_conditioned(
            df_rc,
            target="O3_sec",
            precursors=["NOx_prec"],
            covariates=covs_rc,
            method=method,
            backend="lightgbm",
            model_config={
                "n_estimators": 80,
                "max_depth": 4,
                "num_leaves": 15,
                "min_child_samples": 8,
            },
            cutoff_days=10.0,
            n_splits=4,
            embargo=6,
            n_samples=120,
            seed=42,
            n_cores=1,
        )
        mean_eff = float(rc.precursor_regime_effect.mean())
        assert mean_eff < -6.0, f"method={method} failed to capture regime effect: {mean_eff}"


def test_a2b_a2c_ox_invariant_prevents_day_julian_memorization_and_no_absent_bias() -> None:
    pytest.importorskip("lightgbm")
    rng = np.random.default_rng(2026)
    n_days = 150
    dates_d = pd.date_range("2024-01-01", periods=n_days, freq="D")
    ws_d = rng.uniform(1.0, 6.0, size=n_days)
    temp_d = (
        15.0
        + 10.0 * np.sin(2.0 * np.pi * np.arange(n_days) / 365.0)
        + rng.normal(0.0, 2.0, size=n_days)
    )
    ox_m = np.full(n_days, 2.0)
    nox_m = np.full(n_days, 1.8)
    f_obs = np.clip(0.40 + rng.normal(0.0, 0.18, size=n_days), 0.08, 0.85)
    no2_m = f_obs * ox_m
    o3_m = ox_m - no2_m
    no_m = nox_m - no2_m
    df_ox = add_date_variables(
        pd.DataFrame(
            {
                "date": dates_d,
                "O3": o3_m * 48.0,
                "NO2": no2_m * 46.0055,
                "NO": no_m * 30.0061,
                "ws": ws_d,
                "temp": temp_d,
            }
        )
    )
    ox_res = normalise_ox_invariant(
        df_ox,
        covariates=["date_unix", "day_julian", "weekday", "ws", "temp"],
        method="crossfit",
        backend="lightgbm",
        model_config=_lgb_fast_cfg(50),
        n_splits=5,
        embargo=2,
        n_samples=100,
        seed=42,
        n_cores=1,
    )
    f_norm = ox_res.species["f_no2_normalised"].to_numpy()
    shock_corr = abs(float(np.corrcoef(f_norm, f_obs)[0, 1])) if np.std(f_norm) > 1e-12 else 0.0
    assert shock_corr < 0.25
    assert float(np.std(f_norm)) < 0.03
    assert ox_res.conservation_max_err < 1e-14

    ox_no_absent = normalise_ox_invariant(
        df_ox.drop(columns=["NO"]),
        no_col=None,
        covariates=["date_unix", "day_julian", "weekday", "ws", "temp"],
        method="crossfit",
        backend="lightgbm",
        model_config=_lgb_fast_cfg(40),
        n_splits=5,
        embargo=2,
        n_samples=60,
        use_paired=False,
        seed=42,
        n_cores=1,
    )
    standalone_no2 = (
        ox_no_absent.nox_result["normalised"].reindex(ox_no_absent.species.index).to_numpy()
        * 46.0055
    )
    np.testing.assert_allclose(
        ox_no_absent.species["NO2_normalised"].to_numpy(), standalone_no2, atol=1e-12
    )
    assert ox_no_absent.conservation_max_err < 1e-14


def test_a3_pdp_high_offset_std_quantile_validation_and_geometric_ale() -> None:
    pytest.importorskip("lightgbm")
    from sklearn.ensemble import RandomForestRegressor

    rng = np.random.default_rng(3003)
    n = 200
    x1 = rng.uniform(0.0, 10.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)
    df_hi_x = pd.DataFrame({"x1": x1, "x2": x2})
    y_hi = 1.0e8 + 0.2 * np.sin(x1) + 0.05 * x2
    rf_hi = RandomForestRegressor(n_estimators=40, max_depth=5, random_state=42).fit(df_hi_x, y_hi)
    ens_hi = extract_tree_ensemble(rf_hi)
    assert ens_hi is not None
    x_mat_hi = ens_hi.prepare_matrix(df_hi_x)
    assert x_mat_hi is not None
    from normet.core.rust_accel import load_rust

    if load_rust() is not None:
        grid_hi = np.linspace(0.5, 9.5, 12)
        out_hi = rust_exact_pdp_one(
            ens_hi,
            x_mat_hi,
            0,
            np.ascontiguousarray(grid_hi, dtype=np.float64),
            back_transform_mode=0,
            smearing_factor=1.0,
        )
        assert out_hi is not None
        true_std = np.array(
            [
                float(np.std(rf_hi.predict(pd.DataFrame({"x1": np.full(n, g), "x2": x2}))))
                for g in grid_hi
            ]
        )
        np.testing.assert_allclose(out_hi[1], true_std, rtol=1e-5, atol=1e-8)

        # Descending / unsorted direct grid to Rust kernel must also remain exact
        grid_desc = grid_hi[::-1].copy()
        out_desc = rust_exact_pdp_one(
            ens_hi,
            x_mat_hi,
            0,
            np.ascontiguousarray(grid_desc, dtype=np.float64),
            back_transform_mode=0,
            smearing_factor=1.0,
        )
        assert out_desc is not None
        np.testing.assert_allclose(out_desc[0], out_hi[0][::-1], rtol=1e-12, atol=1e-9)

    # pdp() must reject reversed quantile_range and invalid grid_points
    df_log = pd.DataFrame({"x1": x1, "x2": x2, "value": 1.5 + 0.25 * x1 + 1.1 * x2})
    model_log = train_model(
        df=df_log,
        target="value",
        backend="lightgbm",
        covariates=["x1", "x2"],
        model_config=_lgb_fast_cfg(50),
        seed=42,
        n_cores=1,
        verbose=False,
    )
    with pytest.raises(ValueError, match="quantile_range"):
        pdp(df_log, model_log, var_list=["x1"], quantile_range=(0.95, 0.05))
    with pytest.raises(ValueError, match="grid_points"):
        pdp(df_log, model_log, var_list=["x1"], grid_points=0)

    # Geometric ALE vs arithmetic ALE under high log-variance
    ale_geom = ale(
        df_log,
        model_log,
        var_list=["x1"],
        n_bins=15,
        log_transform=True,
        back_transform="geometric",
        training_only=False,
        n_cores=1,
    )
    ale_arith = ale(
        df_log,
        model_log,
        var_list=["x1"],
        n_bins=15,
        log_transform=True,
        back_transform="arithmetic",
        training_only=False,
        n_cores=1,
    )
    span_ratio = float(np.ptp(ale_arith["ale"].to_numpy()) / np.ptp(ale_geom["ale"].to_numpy()))
    assert span_ratio > 1.25


def test_a4_negative_log_lmdi_closure_and_treeshap_categorical_and_log_scale() -> None:
    lgb = pytest.importorskip("lightgbm")
    from sklearn.linear_model import Ridge

    rng = np.random.default_rng(4004)
    n = 140
    dates = pd.date_range("2024-02-01", periods=n, freq="h")
    ws = rng.uniform(0.0, 12.0, size=n)
    temp = rng.normal(10.0, 6.0, size=n)
    df = add_date_variables(pd.DataFrame({"date": dates, "ws": ws, "temp": temp}))
    conc = np.maximum(
        0.0, 2.5 - 0.03 * np.arange(n) - 0.35 * ws + 0.08 * temp + rng.normal(0.0, 0.15, size=n)
    )
    df_log = df.assign(value=np.log1p(conc))
    covs = ["date_unix", "day_julian", "weekday", "hour", "ws", "temp"]
    sk_ridge = Ridge(alpha=1.0).fit(df_log[covs], df_log["value"])

    class _RidgeLogModel:
        backend = "lightgbm"
        feature_names_in_ = np.array(covs, dtype=object)

        def predict(self, X: pd.DataFrame, **_kw: Any) -> np.ndarray:
            return np.asarray(sk_ridge.predict(X[covs]), dtype=float)

    ridge_log = _RidgeLogModel()
    dmet_mult = decom_met(
        df_log,
        ridge_log,
        covariates=covs,
        log_transform=True,
        scale="multiplicative",
        include_diagnostics=True,
        n_samples=n,
        seed=42,
        n_cores=1,
    )
    actual_pred_c = np.maximum(np.expm1(ml_predict(ridge_log, df_log, num_threads=1)), 0.0)
    assert float(dmet_mult["predicted"].min()) >= 0.0
    assert float(dmet_mult["emi_total"].min()) >= 0.0
    np.testing.assert_allclose(dmet_mult["predicted"].to_numpy(), actual_pred_c, atol=1e-12)

    demi_mult = decom_emi(
        df_log,
        ridge_log,
        covariates=covs,
        log_transform=True,
        scale="multiplicative",
        n_samples=n,
        seed=42,
        n_cores=1,
    )
    emi_sum = (
        demi_mult["emi_base"]
        + demi_mult["emi_noise"]
        + demi_mult["date_unix"]
        + demi_mult["day_julian"]
        + demi_mult["weekday"]
        + demi_mult["hour"]
    )
    assert float(demi_mult["emi_total"].min()) >= 0.0
    np.testing.assert_allclose(emi_sum.to_numpy(), demi_mult["emi_total"].to_numpy(), atol=1e-12)

    # Categorical feature support on fitted LGBMRegressor
    df_cat = df.assign(
        wind_sector=pd.Categorical(np.where(ws > 6.0, "strong_N", "calm_S")),
        value=conc + 10.0,
    )
    cat_feats = ["date_unix", "hour", "ws", "wind_sector"]
    lgb_cat = lgb.LGBMRegressor(
        n_estimators=25, max_depth=3, num_leaves=8, min_child_samples=5, random_state=42, verbose=-1
    ).fit(df_cat[cat_feats], df_cat["value"])
    tshap_cat = decom_met_treeshap(df_cat, lgb_cat, include_diagnostics=True)
    np.testing.assert_allclose(
        (tshap_cat["emi_total"] + tshap_cat["ws"] + tshap_cat["wind_sector"]).to_numpy(),
        lgb_cat.predict(df_cat[cat_feats]),
        atol=1e-8,
    )

    # Log-space tree model support via log_transform=True & scale="multiplicative"
    df_log_high = df.assign(value=np.log1p(conc * 20.0 + 25.0))
    lgb_log = train_model(
        df=df_log_high,
        target="value",
        backend="lightgbm",
        covariates=covs,
        model_config=_lgb_fast_cfg(35),
        seed=42,
        n_cores=1,
        verbose=False,
    )
    tshap_log = decom_met_treeshap(
        df_log_high, lgb_log, log_transform=True, scale="multiplicative", include_diagnostics=True
    )
    pred_phys = np.maximum(np.expm1(ml_predict(lgb_log, df_log_high, num_threads=1)), 0.0)
    np.testing.assert_allclose(tshap_log["predicted"].to_numpy(), pred_phys, atol=1e-10)
    assert "ws_factor" in tshap_log.columns and "temp_factor" in tshap_log.columns


def test_a5_balanced_full_pool_exactness_and_uncertainty_point_invariance() -> None:
    pytest.importorskip("lightgbm")
    rng = np.random.default_rng(5005)
    n = 100
    dates = pd.date_range("2024-04-01", periods=n, freq="h")
    ws = rng.uniform(0.5, 9.0, size=n)
    temp = rng.normal(16.0, 5.0, size=n)
    rh = rng.uniform(25.0, 95.0, size=n)
    df = add_date_variables(pd.DataFrame({"date": dates, "ws": ws, "temp": temp, "rh": rh}))
    df["value"] = (
        40.0 - 2.8 * ws + 0.9 * temp + 0.15 * rh - 0.12 * ws * temp + rng.normal(0.0, 0.5, size=n)
    )
    covs = ["date_unix", "day_julian", "weekday", "hour", "ws", "temp", "rh"]
    lgb_model = train_model(
        df=df,
        target="value",
        backend="lightgbm",
        covariates=covs,
        model_config=_lgb_fast_cfg(50),
        seed=42,
        n_cores=1,
        verbose=False,
    )

    dmet_exact = decom_met(
        df, lgb_model, covariates=covs, attribution="shapley", n_samples=n, seed=42, n_cores=1
    )
    dmet_mc_fused = decom_met(
        df,
        lgb_model,
        covariates=covs,
        attribution="shapley",
        normalise_method="mc",
        n_samples=n,
        seed=42,
        n_cores=1,
    )
    from normet.core.rust_accel import load_rust

    dmet_40 = decom_met(
        df,
        lgb_model,
        covariates=covs,
        attribution="shapley",
        return_uncertainty=False,
        n_samples=40,
        seed=42,
        n_cores=1,
    )
    dmet_unc = decom_met(
        df,
        lgb_model,
        covariates=covs,
        attribution="shapley",
        return_uncertainty=True,
        n_samples=40,
        seed=42,
        n_cores=1,
    )
    dmet_unc_full = decom_met(
        df,
        lgb_model,
        covariates=covs,
        attribution="shapley",
        return_uncertainty=True,
        n_samples=n,
        seed=42,
        n_cores=1,
    )

    for col in ("emi_total", "ws", "temp", "rh"):
        np.testing.assert_allclose(
            dmet_mc_fused[col].to_numpy(), dmet_exact[col].to_numpy(), atol=1e-11
        )
        np.testing.assert_allclose(
            dmet_unc_full[col].to_numpy(), dmet_exact[col].to_numpy(), atol=1e-12
        )
        np.testing.assert_allclose(dmet_unc[col].to_numpy(), dmet_40[col].to_numpy(), atol=1e-12)
        if load_rust() is not None:
            np.testing.assert_allclose(
                dmet_unc[col].to_numpy(), dmet_exact[col].to_numpy(), atol=1e-12
            )
    # Full-pool balanced draws must have identically zero MC SE
    np.testing.assert_allclose(dmet_unc_full["emi_total_se"].to_numpy(), 0.0, atol=1e-14)
    np.testing.assert_allclose(dmet_unc_full["ws_se"].to_numpy(), 0.0, atol=1e-14)


def test_a6_cross_fit_decompose_multiplicative_global_lmdi_closure() -> None:
    pytest.importorskip("lightgbm")
    rng = np.random.default_rng(6006)
    n = 240
    dates = pd.date_range("2024-01-01", periods=n, freq="h")
    ws = rng.uniform(0.5, 7.0, size=n)
    temp = rng.normal(12.0, 4.0, size=n)
    trend = np.linspace(90.0, 15.0, n)
    df = add_date_variables(pd.DataFrame({"date": dates, "ws": ws, "temp": temp}))
    df["value"] = np.maximum(
        2.0,
        trend
        + 8.0 * np.sin(2.0 * np.pi * df["hour"].to_numpy() / 24.0)
        - 2.2 * (ws - 3.5)
        + 0.7 * (temp - 12.0),
    )
    covs = ["date_unix", "day_julian", "weekday", "hour", "ws", "temp"]
    cf = cross_fit_decompose(
        df,
        covariates=covs,
        backend="lightgbm",
        model_config=_lgb_fast_cfg(50),
        method="emission_shapley",
        scale="multiplicative",
        resample_pool="train",
        exact_base=True,
        n_folds=4,
        seed=42,
        n_cores=1,
    )
    # With exact_base=True, within-fold MC noise is identically zero across all folds
    np.testing.assert_allclose(cf["emi_noise"].to_numpy(), 0.0, atol=1e-11)

    time_cols = ["date_unix", "day_julian", "weekday", "hour"]
    factor_prod = (cf["emi_fold_offset_factor"] * cf["emi_noise_factor"]).to_numpy()
    add_sum = (cf["emi_base"] + cf["emi_noise"] + cf["emi_fold_offset"]).to_numpy()
    for t in time_cols:
        factor_prod *= cf[f"{t}_factor"].to_numpy()
        add_sum = add_sum + cf[t].to_numpy()
    reconstructed_total = (1.0 + cf["emi_base"].to_numpy()) * factor_prod - 1.0
    np.testing.assert_allclose(reconstructed_total, cf["emi_total"].to_numpy(), atol=1e-10)
    np.testing.assert_allclose(add_sum, cf["emi_total"].to_numpy(), atol=1e-10)

    w_global = _lmdi_weight(
        cf["emi_total"].to_numpy(), np.full(len(cf), float(cf["emi_base"].iloc[0]))
    )
    np.testing.assert_allclose(
        cf["date_unix"].to_numpy(), w_global * np.log(cf["date_unix_factor"].to_numpy()), atol=1e-10
    )


def test_a7_events_direction_nan_masking_and_hindsight_scope() -> None:
    rng = np.random.default_rng(7007)
    n = 240
    idx = pd.date_range("2024-08-01", periods=n, freq="h")
    vals = 50.0 + 4.0 * np.sin(2.0 * np.pi * np.arange(n) / 24.0) + rng.normal(0.0, 1.0, size=n)
    vals[80:85] = 5.0  # pure negative dip
    s_low = pd.Series(vals, index=idx, name="PM25")

    for method in ("iqr", "stl_residual", "isolation"):
        assert detect_events(s_low, method=method, k=3.5, min_length=2, direction="high").empty
    assert len(detect_events(s_low, method="iqr", k=3.5, direction="low")) == 1
    assert len(detect_events(s_low, method="stl_residual", k=3.5, direction="low")) >= 1
    with pytest.raises(ValueError, match="direction"):
        detect_events(s_low, method="iqr", direction="upward")

    vals_gap = (
        50.0 + 18.0 * np.sin(2.0 * np.pi * np.arange(n) / 24.0) + rng.normal(0.0, 0.5, size=n)
    )
    vals_gap[120:138] = np.nan
    s_gap = pd.Series(vals_gap, index=idx, name="O3")
    for method in ("iqr", "isolation", "stl_residual"):
        sc = anomaly_scores(s_gap, method=method)
        assert sc.iloc[120:138].isna().all()

    df_ep = pd.DataFrame(
        {
            "observed": np.full(100, 40.0),
            "factual": np.full(100, 25.0),
            "normalised": np.full(100, 25.0),
        },
        index=pd.date_range("2024-09-01", periods=100, freq="h"),
    )
    df_ep.iloc[40:50, df_ep.columns.get_loc("factual")] = 50.0
    df_ep.iloc[40:50, df_ep.columns.get_loc("observed")] = 80.0
    res_clean = hindsight_episode_counterfactual(
        df_ep,
        episode_start=df_ep.index[40],
        episode_end=df_ep.index[49],
        coordinate="auto",
        alternative_residual="pre_mean",
    )
    df_ep_dirty = df_ep.copy()
    df_ep_dirty.iloc[95, df_ep_dirty.columns.get_loc("observed")] = -0.02
    res_dirty = hindsight_episode_counterfactual(
        df_ep_dirty,
        episode_start=df_ep_dirty.index[40],
        episode_end=df_ep_dirty.index[49],
        coordinate="auto",
        alternative_residual="pre_mean",
    )
    assert res_clean.summary_metrics["coordinate"] == "log1p"
    assert res_dirty.summary_metrics["coordinate"] == "log1p"
    assert res_clean.counterfactual_mean == pytest.approx(res_dirty.counterfactual_mean, abs=1e-12)

    df_gap_ac = pd.DataFrame(
        {
            "observed": 20.0 + np.array([((-1.0) ** t) * 4.0 + 0.3 * t for t in range(20)]),
            "factual": np.full(20, 20.0),
        },
        index=pd.date_range("2024-09-10", periods=20, freq="h"),
    )
    df_gap_ac.iloc[1::2, df_gap_ac.columns.get_loc("observed")] = np.nan
    res_gap_ac = hindsight_episode_counterfactual(
        df_gap_ac,
        episode_start=df_gap_ac.index[0],
        episode_end=df_gap_ac.index[19],
        coordinate="raw",
    )
    assert np.isnan(res_gap_ac.summary_metrics["episode_residual_autocorr"])
