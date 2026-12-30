# tests/test_eiv.py
"""First-principles synthetic ground-truth and unit tests for Trap 3 (EIV & stability proxies)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import normet
from normet import (
    add_met_physics_features,
    audit_diurnal_eiv,
    calibrate_met_errors,
    simex_deweather,
)
from normet.analysis.eiv import DiurnalEIVAudit, MetCalibrationResult, SimexResult
from normet.core.exceptions import ConfigError, DataError


def _make_nocturnal_eiv_data(
    *,
    n_days: int = 365,
    true_trend_per_year: float = -4.0,
    nocturnal_stagnation_drift: float = -0.35,
    night_log_noise_sd: float = 0.70,
    day_log_noise_sd: float = 0.10,
    seed: int = 101,
) -> pd.DataFrame:
    """Hourly synthetic dataset where ERA5 nocturnal BLH suffers severe state-dependent EIV."""
    rng = np.random.default_rng(seed)
    n = n_days * 24
    dates = pd.date_range("2022-01-01", periods=n, freq="h")
    t_yr = np.arange(n, dtype=float) / (24.0 * 365.25)
    hour = dates.hour.to_numpy(dtype=float)
    doy = dates.dayofyear.to_numpy(dtype=float)

    is_night = np.isin(hour.astype(int), [22, 23, 0, 1, 2, 3, 4, 5])

    # Clear-sky synoptic stability factor (slowly strengthens over time at night).
    synoptic = rng.normal(0.0, 1.0, n_days)
    syn_h = np.repeat(synoptic, 24)
    clear_sky = np.clip(0.5 + 0.35 * syn_h + 0.2 * t_yr, 0.0, 1.5)

    # Temperature has larger diurnal amplitude on clear stable nights.
    t_base = 12.0 - 8.0 * np.cos(2.0 * np.pi * doy / 365.25)
    t_diurnal = -(4.0 + 4.0 * clear_sky) * np.cos(2.0 * np.pi * (hour - 2.0) / 24.0)
    t2m = t_base + t_diurnal + rng.normal(0.0, 0.5, n)

    # Upper-air 100m temperature shows positive potential-temperature inversion on clear nights.
    inv_strength = np.where(is_night, 1.2 + 2.8 * clear_sky, -0.8)
    t_100m = t2m - 0.98 + inv_strength + rng.normal(0.0, 0.2, n)

    ws = np.clip(
        3.5 - 1.2 * clear_sky * np.where(is_night, 1.0, 0.3) + rng.normal(0.0, 0.5, n),
        0.4,
        10.0,
    )

    # True BLH: deep in afternoon (~1100 m), shallow on stable nights (drifting shallower over time).
    blh_day_base = 1000.0 + 200.0 * np.sin(2.0 * np.pi * (hour - 8.0) / 24.0)
    blh_night_true = 180.0 * np.exp(-0.55 * clear_sky + nocturnal_stagnation_drift * t_yr)
    blh_true = np.where(
        is_night,
        np.clip(blh_night_true + rng.normal(0.0, 12.0, n), 25.0, 600.0),
        np.clip(blh_day_base - 120.0 * clear_sky + rng.normal(0.0, 70.0, n), 150.0, 2200.0),
    )

    # ERA5 noisy BLH: biased high and very noisy at night, relatively accurate in daytime.
    log_err = np.where(
        is_night,
        0.45 + rng.normal(0.0, night_log_noise_sd, n),
        rng.normal(0.0, day_log_noise_sd, n),
    )
    blh_era5 = np.clip(blh_true * np.exp(log_err), 25.0, 3000.0)
    # Second independent reanalysis product (MERRA-2 style) for ensemble spread estimation.
    log_err_2 = np.where(
        is_night,
        0.30 + rng.normal(0.0, night_log_noise_sd, n),
        rng.normal(0.0, day_log_noise_sd, n),
    )
    blh_merra2 = np.clip(blh_true * np.exp(log_err_2), 25.0, 3000.0)

    # True log-additive concentration: identical emission trend day & night!
    log_e_true = np.log(40.0) + (true_trend_per_year / 40.0) * t_yr
    log_c = (
        log_e_true
        - 0.65 * (np.log(blh_true) - np.log(400.0))
        - 0.25 * (np.log(ws) - np.log(3.0))
        + rng.normal(0.0, 0.08, n)
    )
    conc = np.exp(log_c)

    # Sparse 00Z / 12Z radiosonde validation column (available only every 12 hours on first 180 days).
    sonde = np.full(n, np.nan, dtype=float)
    sonde_mask = ((dates.hour == 0) | (dates.hour == 12)) & (np.arange(n) < 180 * 24)
    sonde[sonde_mask] = blh_true[sonde_mask] * np.exp(rng.normal(0.0, 0.05, int(sonde_mask.sum())))

    return pd.DataFrame(
        {
            "date": dates,
            "value": conc,
            "blh": blh_era5,
            "blh_merra2": blh_merra2,
            "blh_true": blh_true,
            "blh_sonde": sonde,
            "ws": ws,
            "wd": (180.0 + 60.0 * np.sin(2.0 * np.pi * hour / 24.0)) % 360.0,
            "t2m": t2m,
            "t_100m": t_100m,
            "rh": np.clip(60.0 - 1.5 * (t2m - 12.0), 20.0, 95.0),
            "net_lw": np.where(is_night, -65.0 * clear_sky, -25.0),
            "u_star": np.maximum(0.05, 0.09 * ws),
        }
    )


class TestStabilityPhysicsFeatures:
    """Verify additive stability proxies and bit-identity of existing features."""

    def test_existing_features_unchanged_by_default(self) -> None:
        df = _make_nocturnal_eiv_data(n_days=10, seed=1)
        out_default = add_met_physics_features(df, include_memory=True)
        expected_base = {
            "u_wind",
            "v_wind",
            "ventilation_coef",
            "vpd",
            "dewpoint_depression",
            "stagnation_memory",
        }
        assert expected_base <= set(out_default.columns)
        # None of the new opt-in stability columns appear unless requested.
        for new_col in (
            "nocturnal_cooling_rate",
            "diurnal_temp_range",
            "shear_stability_proxy",
            "hdd",
            "cdd",
            "dtheta_dz",
            "bulk_richardson",
            "radiative_cooling_flux",
            "mechanical_mixing_scale",
        ):
            assert new_col not in out_default.columns

    def test_stability_proxies_exact_physics_and_group_isolation(self) -> None:
        df = _make_nocturnal_eiv_data(n_days=10, seed=2)
        out = add_met_physics_features(
            df,
            upper_temp_col="t_100m",
            upper_height_m=100.0,
            net_lw_col="net_lw",
            friction_velocity_col="u_star",
            include_stability=True,
            heating_base_c=18.0,
            cooling_base_c=24.0,
        )
        for col in (
            "nocturnal_cooling_rate",
            "diurnal_temp_range",
            "shear_stability_proxy",
            "hdd",
            "cdd",
            "dtheta_dz",
            "bulk_richardson",
            "radiative_cooling_flux",
            "mechanical_mixing_scale",
        ):
            assert col in out.columns

        # Check exact dry-adiabatic potential temperature gradient: dtheta/dz = (T100 - T2 + 0.98) K/100m.
        expected_dtheta = (df["t_100m"] - df["t2m"]) + 0.98
        assert np.allclose(out["dtheta_dz"], expected_dtheta, equal_nan=True)
        assert np.allclose(out["radiative_cooling_flux"], -df["net_lw"])
        assert np.allclose(out["hdd"], np.maximum(0.0, 18.0 - df["t2m"]))
        # Nocturnal inversion should have positive dtheta_dz and bulk_richardson on average.
        night_m = df["date"].dt.hour.isin([0, 1, 2, 3])
        day_m = df["date"].dt.hour.isin([13, 14, 15])
        assert float(out.loc[night_m, "dtheta_dz"].mean()) > float(
            out.loc[day_m, "dtheta_dz"].mean()
        )
        assert float(out.loc[night_m, "bulk_richardson"].mean()) > 0.0

        # Pressure-level hypsometric calculation works too.
        out_p = add_met_physics_features(
            df, upper_temp_col="t_100m", upper_pressure_hpa=950.0, surface_pressure_hpa=1013.25
        )
        assert np.all(np.isfinite(out_p["dtheta_dz"]))

        # Multi-site group isolation: site B should not inherit site A's temperature history.
        df_a = df.iloc[:48].copy()
        df_b = df.iloc[:48].copy()
        df_b["t2m"] = df_b["t2m"] + 25.0
        df_a["site"] = "A"
        df_b["site"] = "B"
        panel = pd.concat([df_a, df_b], ignore_index=True)
        out_panel = add_met_physics_features(panel, include_stability=True, group_col="site")
        out_b_alone = add_met_physics_features(df_b, include_stability=True)
        sub_b = out_panel.loc[out_panel["site"] == "B"].reset_index(drop=True)
        assert np.allclose(
            sub_b["nocturnal_cooling_rate"].to_numpy(),
            out_b_alone["nocturnal_cooling_rate"].to_numpy(),
            equal_nan=True,
        )
        assert np.allclose(
            sub_b["diurnal_temp_range"].to_numpy(),
            out_b_alone["diurnal_temp_range"].to_numpy(),
            equal_nan=True,
        )


class TestCalibrateMetErrors:
    """Verify Regression Calibration reduces nocturnal BLH RMSE & bias out of fold."""

    def test_sparse_sonde_calibration_improves_nocturnal_blh(self) -> None:
        df = _make_nocturnal_eiv_data(n_days=240, seed=41)
        df_feat = add_met_physics_features(
            df, upper_temp_col="t_100m", upper_height_m=100.0, include_stability=True
        )
        cal = calibrate_met_errors(
            df_feat,
            met_col="blh",
            reference_col="blh_sonde",
            conditioning_cols=["ws", "t2m", "dtheta_dz", "diurnal_temp_range"],
            log_positive=True,
            model_type="ridge",
        )
        assert isinstance(cal, MetCalibrationResult)
        assert cal.output_col == "blh_calibrated"
        assert cal.n_validation >= 300
        # Daytime reliability must be higher than nocturnal reliability on ERA5-like data.
        assert cal.reliability_day > cal.reliability_night
        # Out-of-fold nocturnal RMSE and bias must improve substantially.
        assert cal.night_rmse_after < cal.night_rmse_before * 0.75
        assert abs(cal.night_bias_after) < abs(cal.night_bias_before) * 0.5
        assert cal.corr_after > cal.corr_before
        assert np.all(cal.df["blh_calibrated"] > 0.0)
        assert "Regression Calibration" in cal.summary()

        # Verify separate reference_df merge_asof path + replace=True.
        ref_only = df_feat.loc[df_feat["blh_sonde"].notna(), ["date", "blh_sonde"]].copy()
        cal2 = calibrate_met_errors(
            df_feat.drop(columns=["blh_sonde"]),
            met_col="blh",
            reference_df=ref_only,
            reference_col="blh_sonde",
            conditioning_cols=["ws", "dtheta_dz"],
            replace=True,
        )
        assert cal2.output_col == "blh"
        assert "blh_raw" in cal2.df.columns


class TestSimexDeweather:
    """Verify model-agnostic SIMEX recovers attenuated trends under classical EIV."""

    def test_simex_debiases_attenuated_trend_exact_synthetic(self) -> None:
        # Pure classical log-EIV where BLH drifts downward while emission trend is -5/yr.
        # Naive deweathering attenuates the BLH coefficient, leaking the BLH drift
        # (which raises concentration) into the deweathered trend -> naive trend is too high!
        rng = np.random.default_rng(77)
        n = 500
        dates = pd.date_range("2021-01-01", periods=n, freq="2D")
        t_yr = np.arange(n, dtype=float) * 2.0 / 365.25

        # True log(BLH) drifts downward over time (more stagnation in later years).
        log_blh_true = np.log(400.0) - 0.35 * t_yr + rng.normal(0.0, 0.45, n)
        sigma_eta = 0.45
        log_blh_obs = log_blh_true + rng.normal(0.0, sigma_eta, n)

        # True log(C) = intercept + true_slope * t - 1.0 * log(BLH_true) + eps.
        # In linear coordinates around mean ~ 30, use linear-in-log-BLH simple deweatherer.
        true_trend = -4.0
        y = (
            40.0
            + true_trend * t_yr
            - 14.0 * (log_blh_true - np.log(400.0))
            + rng.normal(0.0, 1.0, n)
        )

        df = pd.DataFrame(
            {
                "date": dates,
                "value": y,
                "blh": np.exp(log_blh_obs),
                "blh_rep2": np.exp(log_blh_true + rng.normal(0.0, sigma_eta, n)),
                "ws": np.clip(3.0 + rng.normal(0.0, 0.7, n), 0.5, 8.0),
            }
        )

        # Fast OLS-in-log-BLH deweathering callable to test exact classical EIV mechanics.
        def _ols_deweather(frame: pd.DataFrame) -> pd.Series:
            x = np.log(np.maximum(frame["blh"].to_numpy(dtype=float), 1.0))
            t = (pd.DatetimeIndex(frame["date"]) - dates[0]).total_seconds().to_numpy() / (
                86400.0 * 365.25
            )
            X = np.column_stack([np.ones(len(frame)), t, x - np.mean(x)])
            coef = np.linalg.lstsq(X, frame["value"].to_numpy(dtype=float), rcond=None)[0]
            y_dw = frame["value"].to_numpy(dtype=float) - coef[2] * (x - np.mean(x))
            return pd.Series(y_dw, index=pd.DatetimeIndex(frame["date"]))

        res = simex_deweather(
            df,
            target="value",
            covariates=["blh"],
            noise_sd={"blh": sigma_eta},
            noise_mode="multiplicative",
            lambdas=(0.0, 0.5, 1.0, 1.5, 2.0),
            n_sim=12,
            extrapolant="quadratic",
            trend_estimator="ols",
            deweather_fn=_ols_deweather,
            seed=77,
        )
        assert isinstance(res, SimexResult)
        # Because BLH drifts down (raising C) and is attenuated, naive trend is biased UPWARD
        # (less negative than -4.0); quadratic SIMEX cuts the bias in half conservatively,
        # and Cook & Stefanski's exact rational extrapolant recovers close to truth.
        assert res.trend_naive_per_year > true_trend + 0.8
        assert (
            abs(res.trend_simex_per_year - true_trend)
            < abs(res.trend_naive_per_year - true_trend) * 0.55
        )
        assert len(res.curve) == 5
        assert "SIMEX EIV Debiasing" in res.summary()

        res_rat = simex_deweather(
            df,
            target="value",
            covariates=["blh"],
            noise_sd={"blh": sigma_eta},
            noise_mode="multiplicative",
            lambdas=(0.0, 0.5, 1.0, 1.5, 2.0),
            n_sim=12,
            extrapolant="rational",
            trend_estimator="ols",
            deweather_fn=_ols_deweather,
            seed=77,
        )
        assert res_rat.extrapolant == "rational"
        trajectory = np.polyfit(t_yr, res_rat.df["normalised"], 1)[0]
        assert res_rat.trend_simex_per_year == pytest.approx(trajectory)
        assert res_rat.trajectory_trend_per_year == pytest.approx(trajectory)
        fallback = simex_deweather(
            df,
            covariates=["blh"],
            noise_sd={"blh": sigma_eta},
            lambdas=(0, 1, 2),
            extrapolant="rational",
            trend_estimator="ols",
            deweather_fn=_ols_deweather,
            seed=77,
        )
        assert fallback.extrapolant == "quadratic"
        assert fallback.trend_simex_per_year == pytest.approx(fallback.trajectory_trend_per_year)
        assert (
            abs(res_rat.trend_simex_per_year - true_trend)
            < abs(res_rat.trend_naive_per_year - true_trend) * 0.30
        )

        # Also test automatic ensemble spread estimation via reanalysis_cols + world_model backend.
        res_wm = simex_deweather(
            df,
            target="value",
            covariates=["blh", "ws"],
            reanalysis_cols={"blh": ["blh", "blh_rep2"]},
            noise_mode="multiplicative",
            lambdas=(0.0, 0.5, 1.0, 1.5),
            n_sim=4,
            method="world_model",
            seed=78,
        )
        assert 0.25 < res_wm.noise_sd["blh"] < 0.70
        assert len(res_wm.df) == len(df)
        assert {"observed", "normalised", "naive_normalised"} <= set(
            res_wm.to_normet_frame().columns
        )

    def test_simex_validation_errors(self) -> None:
        df = _make_nocturnal_eiv_data(n_days=5)
        with pytest.raises(ConfigError):
            simex_deweather(df, covariates=["blh"])
        with pytest.raises(ConfigError):
            simex_deweather(df, covariates=["blh"], noise_sd={"blh": 0.2}, lambdas=(0.5, 1.0))


class TestAuditDiurnalEIV:
    """Verify zero-external-data diurnal well-mixed layer EIV leakage detection."""

    def test_detects_nocturnal_blh_leakage_vs_clean_reference(self) -> None:
        df = _make_nocturnal_eiv_data(
            n_days=240,
            true_trend_per_year=-4.0,
            nocturnal_stagnation_drift=-0.50,
            night_log_noise_sd=0.80,
            seed=55,
        )
        df_feat = add_met_physics_features(
            df, upper_temp_col="t_100m", upper_height_m=100.0, include_stability=True
        )

        # 1) Naive log-linear deweathering using noisy ERA5 BLH only -> nocturnal leakage!
        x_noisy = np.log(df_feat["blh"].to_numpy(dtype=float))
        x_ws = np.log(df_feat["ws"].to_numpy(dtype=float))
        y_log = np.log(df_feat["value"].to_numpy(dtype=float))
        X_n = np.column_stack(
            [np.ones(len(df_feat)), x_noisy - np.mean(x_noisy), x_ws - np.mean(x_ws)]
        )
        c_n = np.linalg.lstsq(X_n, y_log, rcond=None)[0]
        y_norm_noisy = np.exp(
            y_log - c_n[1] * (x_noisy - np.mean(x_noisy)) - c_n[2] * (x_ws - np.mean(x_ws))
        )

        df_norm_noisy = pd.DataFrame(
            {"date": df_feat["date"], "observed": df_feat["value"], "normalised": y_norm_noisy}
        )
        audit_bad = audit_diurnal_eiv(df_norm_noisy, df_feat)
        assert isinstance(audit_bad, DiurnalEIVAudit)
        assert audit_bad.severity in ("moderate", "high")
        assert audit_bad.night_proxy_leakage_r2 > audit_bad.day_proxy_leakage_r2 + 0.05
        # Afternoon well-mixed anchor trend should be much closer to true -4.0/yr than nocturnal trend.
        assert abs(audit_bad.trend_day_anchor_per_year - (-4.0)) < abs(
            audit_bad.trend_night_per_year - (-4.0)
        )
        assert "Diurnal Well-Mixed Layer EIV Audit" in audit_bad.summary()

        # 2) Clean oracle deweathering using noiseless true BLH -> low leakage severity!
        x_true = np.log(df_feat["blh_true"].to_numpy(dtype=float))
        X_t = np.column_stack(
            [np.ones(len(df_feat)), x_true - np.mean(x_true), x_ws - np.mean(x_ws)]
        )
        c_t = np.linalg.lstsq(X_t, y_log, rcond=None)[0]
        y_norm_clean = np.exp(
            y_log - c_t[1] * (x_true - np.mean(x_true)) - c_t[2] * (x_ws - np.mean(x_ws))
        )
        df_norm_clean = pd.DataFrame(
            {"date": df_feat["date"], "observed": df_feat["value"], "normalised": y_norm_clean}
        )
        audit_ok = audit_diurnal_eiv(df_norm_clean, df_feat)
        assert audit_ok.night_proxy_leakage_r2 < audit_bad.night_proxy_leakage_r2 * 0.25
        assert audit_ok.severity == "low"

    def test_top_level_exports(self) -> None:
        for name in (
            "LatentBLHResult",
            "calibrate_met_errors",
            "simex_deweather",
            "audit_diurnal_eiv",
            "fuse_latent_blh",
        ):
            assert hasattr(normet, name)
        for result_cls in ("MetCalibrationResult", "SimexResult", "DiurnalEIVAudit"):
            assert hasattr(normet.analysis, result_cls)


class TestAutocorrelatedSimexAndLatentBLH:
    """First-principles tests for AR(1) SIMEX and zero-sonde RTS Kalman latent BLH fusion."""

    def test_simex_ar1_unit_variance_and_autocorrelated_debiasing(self) -> None:
        from normet.analysis.eiv import _generate_unit_ar1_noise

        rng_chk = np.random.default_rng(123)
        dt = np.ones(4000, dtype=float)
        u = _generate_unit_ar1_noise(rng_chk, 4000, dt, error_tau_hours=8.0)
        assert abs(float(np.var(u)) - 1.0) < 0.10
        lag1 = float(np.corrcoef(u[:-1], u[1:])[0, 1])
        assert abs(lag1 - float(np.exp(-1.0 / 8.0))) < 0.05

        # Autocorrelated synoptic BLH error with downward true BLH drift (large N_eff).
        rng = np.random.default_rng(88)
        n = 1500
        dates = pd.date_range("2020-01-01", periods=n, freq="D")
        t_yr = np.arange(n, dtype=float) / 365.25
        log_blh_true = np.log(400.0) - 0.35 * t_yr + rng.normal(0.0, 0.45, n)
        sigma_eta = 0.45
        eta_ar = sigma_eta * _generate_unit_ar1_noise(rng, n, np.full(n, 24.0), error_autocorr=0.75)
        log_blh_obs = log_blh_true + eta_ar
        true_trend = -4.0
        y = (
            40.0
            + true_trend * t_yr
            - 14.0 * (log_blh_true - np.log(400.0))
            + rng.normal(0.0, 1.0, n)
        )
        df = pd.DataFrame({"date": dates, "value": y, "blh": np.exp(log_blh_obs)})

        def _ols_dw(frame: pd.DataFrame) -> pd.Series:
            x = np.log(np.maximum(frame["blh"].to_numpy(dtype=float), 1.0))
            t = (pd.DatetimeIndex(frame["date"]) - dates[0]).total_seconds().to_numpy() / (
                86400.0 * 365.25
            )
            X = np.column_stack([np.ones(len(frame)), t, x - np.mean(x)])
            coef = np.linalg.lstsq(X, frame["value"].to_numpy(dtype=float), rcond=None)[0]
            return pd.Series(
                frame["value"].to_numpy(dtype=float) - coef[2] * (x - np.mean(x)),
                index=pd.DatetimeIndex(frame["date"]),
            )

        res = simex_deweather(
            df,
            target="value",
            covariates=["blh"],
            noise_sd={"blh": sigma_eta},
            noise_mode="multiplicative",
            error_autocorr=0.75,
            lambdas=(0.0, 0.5, 1.0, 1.5, 2.0),
            n_sim=16,
            extrapolant="rational",
            trend_estimator="ols",
            deweather_fn=_ols_dw,
            seed=88,
        )
        assert res.error_autocorr == pytest.approx(0.75)
        assert res.to_dict()["error_autocorr"] == pytest.approx(0.75)
        assert (
            abs(res.trend_simex_per_year - true_trend)
            < abs(res.trend_naive_per_year - true_trend) * 0.45
        )

    def test_fuse_latent_blh_zero_sonde_improves_nocturnal_blh_and_cuts_eiv_leakage(self) -> None:
        from normet import LatentBLHResult, fuse_latent_blh

        df = _make_nocturnal_eiv_data(
            n_days=240,
            true_trend_per_year=-4.0,
            nocturnal_stagnation_drift=-0.50,
            night_log_noise_sd=0.80,
            day_log_noise_sd=0.10,
            seed=61,
        )
        # Drop external sonde completely: zero external validation data!
        df_no_sonde = df.drop(columns=["blh_sonde", "blh_merra2"])
        df_feat = add_met_physics_features(
            df_no_sonde,
            upper_temp_col="t_100m",
            upper_height_m=100.0,
            net_lw_col="net_lw",
            include_stability=True,
        )

        fused = fuse_latent_blh(df_feat, blh_col="blh")
        assert isinstance(fused, LatentBLHResult)
        assert fused.output_col == "blh_latent"
        assert "blh" not in fused.proxy_cols
        assert "ventilation_coef" not in fused.proxy_cols
        # Automatically discovers nocturnal noise >> daytime noise without soundings.
        assert fused.estimated_night_noise_sd > fused.estimated_day_noise_sd * 2.0
        # Daytime Kalman gain stays high (trusts CBL ERA5), nocturnal gain drops sharply.
        assert fused.kalman_weight_day > fused.kalman_weight_night + 0.25
        assert "Latent Multi-Proxy BLH Fusion" in fused.summary()
        assert fused.to_dict()["output_col"] == "blh_latent"

        # Compare against unseen ground-truth blh_true on nocturnal SBL hours.
        night_m = df_feat["date"].dt.hour.isin([22, 23, 0, 1, 2, 3, 4, 5]).to_numpy()
        log_true = np.log(df_feat["blh_true"].to_numpy(dtype=float))
        log_raw = np.log(df_feat["blh"].to_numpy(dtype=float))
        log_fused = np.log(fused.df["blh_latent"].to_numpy(dtype=float))

        corr_raw = float(np.corrcoef(log_raw[night_m], log_true[night_m])[0, 1])
        corr_fused = float(np.corrcoef(log_fused[night_m], log_true[night_m])[0, 1])
        assert corr_fused > corr_raw + 0.20

        # Centered nocturnal log-error SD drops dramatically (classical random EIV crushed).
        sd_raw = float(np.std((log_raw - log_true)[night_m]))
        sd_fused = float(np.std((log_fused - log_true)[night_m]))
        assert sd_fused < sd_raw * 0.65

        # Downstream deweathering with blh_latent sharply reduces nocturnal EIV leakage.
        y_log = np.log(df_feat["value"].to_numpy(dtype=float))
        x_ws = np.log(df_feat["ws"].to_numpy(dtype=float))

        def _dw_with(blh_arr: np.ndarray) -> pd.DataFrame:
            xb = np.log(blh_arr)
            X = np.column_stack([np.ones(len(xb)), xb - np.mean(xb), x_ws - np.mean(x_ws)])
            c = np.linalg.lstsq(X, y_log, rcond=None)[0]
            y_n = np.exp(y_log - c[1] * (xb - np.mean(xb)) - c[2] * (x_ws - np.mean(x_ws)))
            return pd.DataFrame(
                {"date": df_feat["date"], "observed": df_feat["value"], "normalised": y_n}
            )

        aud_raw = audit_diurnal_eiv(_dw_with(df_feat["blh"].to_numpy(dtype=float)), df_feat)
        aud_fused = audit_diurnal_eiv(
            _dw_with(fused.df["blh_latent"].to_numpy(dtype=float)), df_feat
        )
        assert aud_fused.night_proxy_leakage_r2 < aud_raw.night_proxy_leakage_r2 * 0.50

        # Guardrail: passing blh-dependent columns in proxy_cols raises ConfigError.
        with pytest.raises(ConfigError):
            fuse_latent_blh(df_feat, blh_col="blh", proxy_cols=["ws", "ventilation_coef"])


def test_diurnal_audit_uses_elapsed_days_across_gaps() -> None:
    dates = pd.date_range("2020-01-01", periods=480, freq="h").append(
        pd.date_range("2020-10-01", periods=480, freq="h")
    )
    night = dates.hour.isin([22, 23, 0, 1, 2, 3, 4, 5])
    days = (dates.normalize() - dates[0]).days.to_numpy()
    frame = pd.DataFrame({"date": dates, "normalised": 20 + night * days / 365.25})
    audit = audit_diurnal_eiv(frame)
    assert audit.trend_night_minus_day_per_year == pytest.approx(1)


def test_calibration_counts_independent_launches_and_preserves_wind_units() -> None:
    dates = pd.date_range("2022-01-01", periods=800, freq="h")
    wind = np.random.default_rng(79).uniform(2, 7, len(dates))
    frame = pd.DataFrame({"date": dates, "ws": wind})
    ref = frame.iloc[10::40].rename(columns={"ws": "sonde"})
    with pytest.raises(DataError, match="got 5"):
        calibrate_met_errors(frame, "ws", reference_df=ref.iloc[:5])
    result = calibrate_met_errors(frame, "ws", reference_df=ref)
    assert result.n_validation == 20
    assert result.df[result.output_col].median() < 8


def test_calibration_includes_long_term_time_by_default() -> None:
    rng = np.random.default_rng(181)
    t = np.linspace(-np.sqrt(3), np.sqrt(3), 6000)
    truth = t + rng.normal(size=t.size)
    frame = pd.DataFrame(
        {
            "date": pd.date_range("1990-01-01", periods=t.size),
            "w": truth + rng.normal(size=t.size),
            "ref": truth,
        }
    )
    result = calibrate_met_errors(frame, "w", reference_col="ref", log_positive=False)
    design = np.column_stack((np.ones(len(t)), t, result.df[result.output_col]))
    assert abs(np.linalg.lstsq(design, truth, rcond=None)[0][1]) < 0.02


def test_simex_pair_means_and_wind_product_spread() -> None:
    rng = np.random.default_rng(10)
    wind = rng.uniform(2, 5, 100)
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=100),
            "ws": wind,
            "rep": wind * np.exp(rng.normal(0, 0.1, 100)),
            "value": 20.0,
        }
    )
    res = simex_deweather(
        frame,
        covariates=["ws"],
        reanalysis_cols={"ws": ["ws", "rep"]},
        deweather_fn=lambda f: np.log(f["ws"]),
        trend_estimator="ols",
        n_sim=6,
    )
    assert res.noise_sd["ws"] > 0
    assert res.trend_simex_se_per_year < 1e-12


def test_calibration_does_not_extrapolate_time_beyond_the_validation_window() -> None:
    rng = np.random.default_rng(404)
    dates = pd.date_range("2020-01-01", periods=3 * 365 * 4, freq="6h")
    truth = 800.0 * np.exp(rng.normal(0, 0.3, len(dates)))
    frame = pd.DataFrame({"date": dates, "blh": truth * np.exp(rng.normal(0, 0.25, len(dates)))})
    # Launches in the first 60 days only, with a spurious within-window drift.
    window = frame["date"] < frame["date"].iloc[0] + pd.Timedelta(days=60)
    ramp = np.linspace(0.0, 0.15, int(window.sum()))
    ref = frame.loc[window, ["date"]].assign(sonde=truth[window.to_numpy()] * np.exp(ramp))
    result = calibrate_met_errors(frame, "blh", reference_df=ref, model_type="ridge")
    cal = result.df[result.output_col].to_numpy()
    late = frame["date"] >= frame["date"].iloc[-1] - pd.Timedelta(days=365)
    edge = (frame["date"] >= frame["date"].iloc[0] + pd.Timedelta(days=50)) & window
    # Held at the window's edge, not extrapolated: the last year sits near the edge level.
    ratio = np.median(cal[late] / truth[late]) / np.median(cal[edge] / truth[edge])
    assert 0.9 < ratio < 1.1
    assert any("outside the validation launches' time span" in w for w in result.warnings)


def test_surface_pressure_column_in_add_met_physics_features() -> None:
    """P2 regression: `surface_pressure_hpa` accepts either a scalar float or a column name."""
    df = pd.DataFrame(
        {
            "date": pd.date_range("2022-01-01", periods=24, freq="h"),
            "t2m": np.linspace(5.0, 15.0, 24),
            "t_750": np.linspace(-2.0, 6.0, 24),
            "ws": np.full(24, 3.0),
            "sp_hpa": np.full(24, 850.0),
        }
    )
    out_scalar = add_met_physics_features(
        df,
        upper_temp_col="t_750",
        upper_pressure_hpa=750.0,
        surface_pressure_hpa=850.0,
        include_stability=True,
    )
    out_col = add_met_physics_features(
        df,
        upper_temp_col="t_750",
        upper_pressure_hpa=750.0,
        surface_pressure_hpa="sp_hpa",
        include_stability=True,
    )
    assert np.allclose(out_scalar["dtheta_dz"].to_numpy(), out_col["dtheta_dz"].to_numpy())
    assert np.allclose(
        out_scalar["bulk_richardson"].to_numpy(), out_col["bulk_richardson"].to_numpy()
    )


def test_calibration_conditional_smearing_and_transition_hour_guard() -> None:
    """CP4 regressions: heteroscedastic smearing preserves clean daytime CBL; transition-only launches suppress diurnal harmonics."""
    rng = np.random.default_rng(41)
    n = 365 * 24
    dates = pd.date_range("2022-01-01", periods=n, freq="h")
    hour = dates.hour.to_numpy()
    is_night = np.isin(hour, [22, 23, 0, 1, 2, 3, 4, 5])
    is_day = np.isin(hour, [11, 12, 13, 14, 15, 16])

    blh_true = np.where(
        is_night,
        150.0 * np.exp(rng.normal(0.0, 0.60, n)),
        1200.0 * np.exp(rng.normal(0.0, 0.15, n)),
    )
    blh_obs = np.where(
        is_night,
        blh_true * np.exp(0.40 + rng.normal(0.0, 0.85, n)),
        blh_true * np.exp(rng.normal(0.0, 0.05, n)),
    )
    sonde_6h = np.where(np.isin(hour, [0, 6, 12, 18]), blh_true, np.nan)
    df_6h = pd.DataFrame({"date": dates, "blh": blh_obs, "blh_sonde": sonde_6h})
    cal = calibrate_met_errors(df_6h, met_col="blh", reference_col="blh_sonde", model_type="ridge")
    assert cal.day_rmse_after < cal.day_rmse_before * 1.40
    m_hat = cal.df["blh_calibrated"].to_numpy(dtype=float)
    assert abs(float(np.mean(m_hat[is_day] - blh_true[is_day]))) < 65.0

    # Transition-only 08:00 / 20:00 launches (e.g. WMO 00Z/12Z in UTC+8) suppress unidentifiable diurnal harmonics.
    sonde_bjt = np.where(np.isin(hour, [8, 20]), blh_true, np.nan)
    df_bjt = pd.DataFrame({"date": dates, "blh": blh_obs, "blh_sonde": sonde_bjt})
    probe_rows = pd.DataFrame(
        {
            "date": pd.to_datetime(["2022-03-15 02:30:00", "2022-03-15 14:30:00"]),
            "blh": [500.0, 500.0],
            "blh_sonde": [np.nan, np.nan],
        }
    )
    cal_bjt = calibrate_met_errors(
        pd.concat([df_bjt, probe_rows], ignore_index=True),
        met_col="blh",
        reference_col="blh_sonde",
        model_type="ridge",
    )
    assert any(
        "diurnal CBL-vs-SBL calibration harmonics were suppressed" in w for w in cal_bjt.warnings
    )
    p_vals = cal_bjt.df.loc[cal_bjt.df["date"].isin(probe_rows["date"]), "blh_calibrated"].to_numpy(
        dtype=float
    )
    assert p_vals[0] == pytest.approx(p_vals[1], rel=1e-4)


def test_calibration_holds_hour_dependence_to_validated_hours() -> None:
    """R3: the hour dependence is fitted at launch hours; other hours borrow from their neighbours.

    Before the fix the diurnal harmonics were extrapolated to never-sounded hours, and with
    4x-daily launches the nocturnal hours between them came out worse than the raw reanalysis
    while the out-of-fold errors, computed at launch hours, looked fine.
    """
    from normet.analysis.eiv import _hour_support_plan

    night = (22, 23, 0, 1, 2, 3, 4, 5)
    a, b, w = _hour_support_plan(np.arange(24), np.array([0, 6, 12, 18]), night)
    assert (a[3], b[3], w[3]) == (0.0, 0.0, 1.0)  # night borrows from night only
    assert (a[22], b[22]) == (0.0, 0.0)
    assert (a[20], b[20]) == (18.0, 18.0)  # evening transition never takes the night
    assert (a[9], b[9], w[9]) == (6.0, 12.0, 0.5)  # same group both sides: interpolate
    a_f, b_f, w_f = _hour_support_plan(np.arange(24), np.arange(24), night)
    assert np.array_equal(a_f, np.arange(24.0)) and np.array_equal(b_f, a_f)
    assert np.all(w_f == 1.0)

    df = _make_nocturnal_eiv_data(n_days=240, seed=300)
    hour = df["date"].dt.hour.to_numpy()
    rng = np.random.default_rng(300)
    noise = np.exp(rng.normal(0.0, 0.05, len(df)))
    df["sonde"] = np.where(np.isin(hour, [0, 6, 12, 18]), df["blh_true"] * noise, np.nan)
    cal = calibrate_met_errors(df, "blh", reference_col="sonde", conditioning_cols=["ws", "t2m"])
    assert cal.validated_hours == [0, 6, 12, 18]
    assert cal.unvalidated_hour_fraction == pytest.approx(20.0 / 24.0)
    assert any("Validation covers hours 0, 6, 12, 18 only" in w for w in cal.warnings)
    assert cal.to_dict()["validated_hours"] == [0, 6, 12, 18]

    unsounded_night = np.isin(hour, [22, 23, 1, 2, 3, 4, 5])
    log_true = np.log(df["blh_true"].to_numpy(dtype=float))[unsounded_night]
    err_raw = np.log(df["blh"].to_numpy(dtype=float))[unsounded_night] - log_true
    err_cal = np.log(cal.df["blh_calibrated"].to_numpy(dtype=float))[unsounded_night] - log_true
    assert np.sqrt(np.mean(err_cal**2)) < 0.5 * np.sqrt(np.mean(err_raw**2))
    assert abs(np.mean(err_cal)) < 0.5 * abs(np.mean(err_raw))

    # Every hour validated: the support rule is the identity and nothing is reported.
    df["lidar"] = np.where(np.arange(len(df)) < 60 * 24, df["blh_true"] * noise, np.nan)
    cal_all = calibrate_met_errors(df, "blh", reference_col="lidar")
    assert cal_all.validated_hours == list(range(24))
    assert cal_all.unvalidated_hour_fraction == 0.0
    assert not any("Validation covers hours" in w for w in cal_all.warnings)


def test_simex_refreshes_derived_ventilation_and_nonzero_mc_se0() -> None:
    """CP5 regressions: SIMEX refreshes `ventilation_coef` when perturbing `blh` and estimates SE_0 > 0 for stochastic models."""
    rng = np.random.default_rng(77)
    n = 320
    dates = pd.date_range("2021-01-01", periods=n, freq="2D")
    t_yr = np.arange(n, dtype=float) * 2.0 / 365.25
    ws = np.exp(rng.normal(np.log(3.0), 0.35, n))
    log_blh_true = np.log(400.0) - 0.35 * t_yr + rng.normal(0.0, 0.45, n)
    sigma_eta = 0.45
    log_blh_obs = log_blh_true + rng.normal(0.0, sigma_eta, n)
    log_vent_true = np.log(ws) + log_blh_true
    y = (
        40.0
        - 4.0 * t_yr
        - 14.0 * (log_vent_true - np.mean(log_vent_true))
        + rng.normal(0.0, 1.0, n)
    )

    df_feat = add_met_physics_features(
        pd.DataFrame({"date": dates, "value": y, "ws": ws, "blh": np.exp(log_blh_obs)})
    )

    def _dw_vent_only(frame: pd.DataFrame) -> pd.Series:
        xv = np.log(np.maximum(frame["ventilation_coef"].to_numpy(dtype=float), 1e-3))
        t = (pd.DatetimeIndex(frame["date"]) - dates[0]).total_seconds().to_numpy() / (
            86400.0 * 365.25
        )
        Xd = np.column_stack([np.ones(len(frame)), t, xv - np.mean(xv)])
        coef = np.linalg.lstsq(Xd, frame["value"].to_numpy(dtype=float), rcond=None)[0]
        return pd.Series(
            frame["value"].to_numpy(dtype=float) - coef[2] * (xv - np.mean(xv)),
            index=pd.DatetimeIndex(frame["date"]),
        )

    sim = simex_deweather(
        df_feat,
        covariates=["ws", "blh", "ventilation_coef"],
        noise_sd={"blh": sigma_eta},
        extrapolant="rational",
        trend_estimator="ols",
        n_sim=12,
        deweather_fn=_dw_vent_only,
        seed=77,
    )
    assert abs(sim.trend_simex_per_year - (-4.0)) < abs(sim.trend_naive_per_year - (-4.0)) * 0.50

    sim_std = simex_deweather(
        df_feat.iloc[:140].copy(),
        covariates=["ws", "blh"],
        noise_sd={"blh": sigma_eta},
        method="standard",
        backend="lightgbm",
        model_config={"n_trials": 1, "cv_folds": 2},
        n_samples=20,
        n_sim=4,
        lambdas=(0.0, 1.0, 2.0),
        seed=101,
    )
    assert float(sim_std.curve["trend_se"].iloc[0]) > 0.0


def test_audit_diurnal_eiv_temp_alias_and_contiguous_night_pairing() -> None:
    """CP6 regressions: `temp` column alias matches `t2m`, and cross-midnight nocturnal window groups contiguous physical nights."""
    rng = np.random.default_rng(55)
    n = 120 * 24
    dates = pd.date_range("2022-01-01", periods=n, freq="h")
    hr = dates.hour.to_numpy()
    night = np.isin(hr, [22, 23, 0, 1, 2, 3, 4, 5])
    clear = np.repeat(np.clip(0.6 + 0.4 * rng.normal(0.0, 1.0, 120), 0.0, 1.6), 24)
    temp = (
        14.0
        - (3.0 + 5.0 * clear) * np.cos(2.0 * np.pi * (hr - 2.0) / 24.0)
        + rng.normal(0.0, 0.3, n)
    )
    ws = np.clip(3.2 + rng.normal(0.0, 0.5, n), 0.5, 9.0)
    blh_true = np.where(night, 180.0 * np.exp(-0.7 * clear), 1100.0 * np.exp(-0.1 * clear))
    blh_noisy = np.where(
        night,
        blh_true * np.exp(rng.normal(0.4, 0.9, n)),
        blh_true * np.exp(rng.normal(0.0, 0.08, n)),
    )
    y_obs = 50.0 - 12.0 * (np.log(blh_true) - np.mean(np.log(blh_true))) + rng.normal(0.0, 1.0, n)
    X_nb = np.column_stack([np.ones(n), ws, np.log(blh_noisy), night.astype(float)])
    y_fact = X_nb @ np.linalg.lstsq(X_nb, y_obs, rcond=None)[0]
    y_norm = y_obs - (y_fact - float(np.mean(y_fact)))

    df_norm = pd.DataFrame(
        {"date": dates, "observed": y_obs, "normalised": y_norm, "factual": y_fact}
    )
    df_temp = pd.DataFrame({"date": dates, "ws": ws, "blh": blh_noisy, "temp": temp})
    df_t2m = df_temp.rename(columns={"temp": "t2m"})
    aud_temp = audit_diurnal_eiv(df_norm, df_temp)
    aud_t2m = audit_diurnal_eiv(df_norm, df_t2m)
    assert aud_temp.night_proxy_leakage_r2 == pytest.approx(
        aud_t2m.night_proxy_leakage_r2, rel=1e-6
    )
    assert aud_temp.night_proxy_leakage_r2 > 0.15


def test_fuse_latent_blh_geometric_unbiased_multisite_and_rts_zero_var_parity() -> None:
    """CP7 regressions: log-unbiased default geometric scale, multi-site panel isolation, and Rust/Python obs_var=0 parity."""
    from unittest.mock import patch

    from normet import fuse_latent_blh
    from normet.analysis.eiv import _rts_kalman_smooth_1d

    # 1) Rust and Python RTS smoothers agree identically when obs_var contains 0.0.
    r_obs = np.array([0.5, -1.2, 0.8, 1.5], dtype=float)
    dt_h = np.array([np.nan, 1.0, 1.0, 1.0], dtype=float)
    obs_v = np.array([0.1, 0.0, 0.1, 0.1], dtype=float)
    a_r, p_r, k_r = _rts_kalman_smooth_1d(r_obs, dt_h, obs_v, signal_var=0.5, tau_hours=4.0)
    with patch("normet.core.rust_accel.load_rust", return_value=None):
        a_p, p_p, k_p = _rts_kalman_smooth_1d(r_obs, dt_h, obs_v, signal_var=0.5, tau_hours=4.0)
    assert np.allclose(a_r, a_p, atol=1e-9)
    assert np.allclose(p_r, p_p, atol=1e-9)
    assert np.allclose(k_r, k_p, atol=1e-9)

    # 2) Unbiased log-EIV gives near-zero nocturnal log bias under default scale='geometric', and multi-site panels stay isolated.
    rng = np.random.default_rng(61)
    n = 90 * 24
    dates = pd.date_range("2022-01-01", periods=n, freq="h")
    hr = dates.hour.to_numpy()
    is_night = np.isin(hr, [22, 23, 0, 1, 2, 3, 4, 5])
    clear = np.repeat(np.clip(0.5 + 0.35 * rng.normal(0.0, 1.0, 90), 0.0, 1.5), 24)
    t2m = (
        12.0
        - (4.0 + 4.0 * clear) * np.cos(2.0 * np.pi * (hr - 2.0) / 24.0)
        + rng.normal(0.0, 0.4, n)
    )
    ws = np.clip(
        3.5 - 1.0 * clear * np.where(is_night, 1.0, 0.3) + rng.normal(0.0, 0.5, n), 0.4, 10.0
    )
    blh_true = np.where(is_night, 150.0 * np.exp(-0.5 * clear), 1100.0 * np.exp(-0.1 * clear))
    eta = np.where(is_night, rng.normal(0.0, 0.85, n), rng.normal(0.0, 0.08, n))
    df_a = pd.DataFrame(
        {"date": dates, "blh": blh_true * np.exp(eta), "ws": ws, "t2m": t2m, "site": "A"}
    )
    fused_a = fuse_latent_blh(df_a)
    night_log_bias = float(
        np.mean(np.log(fused_a.df["blh_latent"].to_numpy()[is_night]) - np.log(blh_true[is_night]))
    )
    assert abs(night_log_bias) < 0.05

    df_b = df_a.copy()
    df_b["site"] = "B"
    df_b["blh"] = df_b["blh"] * 8.0
    fused_panel = fuse_latent_blh(pd.concat([df_a, df_b], ignore_index=True))
    a_in_panel = fused_panel.df.loc[fused_panel.df["site"] == "A", "blh_latent"].to_numpy()
    assert np.allclose(a_in_panel, fused_a.df["blh_latent"].to_numpy(), atol=1e-9)


def test_simex_verifies_and_rebuilds_derived_columns() -> None:
    """R4: SIMEX checks derived columns at zero noise, infers input roles, and supports `derive_fn`."""
    rng = np.random.default_rng(77)
    n = 320
    dates = pd.date_range("2021-01-01", periods=n, freq="2D")
    t_yr = np.arange(n, dtype=float) * 2.0 / 365.25
    ws = np.exp(rng.normal(np.log(3.0), 0.35, n))
    wd = rng.uniform(0.0, 360.0, n)
    log_blh_true = np.log(400.0) - 0.35 * t_yr + rng.normal(0.0, 0.45, n)
    sigma_eta = 0.45
    blh_obs = np.exp(log_blh_true + rng.normal(0.0, sigma_eta, n))
    log_vent_true = np.log(ws) + log_blh_true
    y = (
        40.0
        - 4.0 * t_yr
        - 14.0 * (log_vent_true - np.mean(log_vent_true))
        + rng.normal(0.0, 1.0, n)
    )

    def _dw_on(col: str, log: bool = True):
        def _fn(frame: pd.DataFrame) -> pd.Series:
            xv = frame[col].to_numpy(dtype=float)
            xv = np.log(np.maximum(xv, 1e-6)) if log else xv
            t = (pd.DatetimeIndex(frame["date"]) - dates[0]).total_seconds().to_numpy() / (
                86400.0 * 365.25
            )
            Xd = np.column_stack([np.ones(len(frame)), t, xv - np.mean(xv)])
            coef = np.linalg.lstsq(Xd, frame["value"].to_numpy(dtype=float), rcond=None)[0]
            return pd.Series(
                frame["value"].to_numpy(dtype=float) - coef[2] * (xv - np.mean(xv)),
                index=pd.DatetimeIndex(frame["date"]),
            )

        return _fn

    # 1) Non-standard BLH name (`pbl_height`) is recognised via `ventilation_coef = ws * pbl_height`.
    df_std = add_met_physics_features(
        pd.DataFrame({"date": dates, "value": y, "ws": ws, "blh": blh_obs}), blh_col="blh"
    )
    df_alt = add_met_physics_features(
        pd.DataFrame({"date": dates, "value": y, "ws": ws, "pbl_height": blh_obs}),
        blh_col="pbl_height",
    )
    sim_std = simex_deweather(
        df_std,
        covariates=["ws", "blh", "ventilation_coef"],
        noise_sd={"blh": sigma_eta},
        extrapolant="rational",
        trend_estimator="ols",
        n_sim=12,
        deweather_fn=_dw_on("ventilation_coef"),
        seed=77,
    )
    sim_alt = simex_deweather(
        df_alt,
        covariates=["ws", "pbl_height", "ventilation_coef"],
        noise_sd={"pbl_height": sigma_eta},
        extrapolant="rational",
        trend_estimator="ols",
        n_sim=12,
        deweather_fn=_dw_on("ventilation_coef"),
        seed=77,
    )
    assert sim_alt.refreshed_columns == ["ventilation_coef"]
    assert sim_alt.to_dict()["refreshed_columns"] == ["ventilation_coef"]
    assert "Refreshed derived cols  : ventilation_coef" in sim_alt.summary()
    assert sim_alt.trend_simex_per_year == pytest.approx(sim_std.trend_simex_per_year, rel=1e-12)

    # Multi-output wind vector: selecting only `v_wind` in covariates still refreshes `v_wind`.
    df_uv = add_met_physics_features(pd.DataFrame({"date": dates, "value": y, "ws": ws, "wd": wd}))
    _, refreshed_uv, _ = __import__(
        "normet.analysis.eiv", fromlist=["_plan_physics_refresh"]
    )._plan_physics_refresh(df_uv, ["ws"], ["ws", "v_wind"])
    assert refreshed_uv == ["v_wind"]

    # 2) Unreproducible `stagnation_memory` (non-default 48 h tau) raises ConfigError rather than
    #    drifting at zero noise — both for `blh` and when `pbl_height` is identified via ventilation.
    n_h = 24 * 60
    dates_h = pd.date_range("2021-01-01", periods=n_h, freq="h")
    t_h = np.arange(n_h, dtype=float) / (24.0 * 365.25)
    ws_h = np.exp(rng.normal(1.1, 0.3, n_h))
    blh_h = np.exp(rng.normal(6.2, 0.6, n_h))
    df_48 = add_met_physics_features(
        pd.DataFrame(
            {"date": dates_h, "ws": ws_h, "blh": blh_h, "t2m": rng.normal(15.0, 4.0, n_h)}
        ),
        include_memory=True,
        residence_tau_hours=48.0,
    )
    mem_48 = df_48["stagnation_memory"].to_numpy(dtype=float)
    df_48["value"] = (
        30.0
        - 2.0 * t_h
        + 8.0 * (np.log(mem_48) - np.mean(np.log(mem_48)))
        + rng.normal(0.0, 0.5, n_h)
    )
    with pytest.raises(ConfigError, match="stagnation_memory"):
        simex_deweather(
            df_48,
            covariates=["ws", "blh", "stagnation_memory"],
            noise_sd={"blh": 0.3},
            n_sim=4,
            deweather_fn=_dw_on("stagnation_memory"),
            seed=3,
        )

    df_48_alt = add_met_physics_features(
        pd.DataFrame({"date": dates_h, "ws": ws_h, "pbl_height": blh_h, "value": df_48["value"]}),
        blh_col="pbl_height",
        include_memory=True,
        residence_tau_hours=48.0,
    )
    with pytest.raises(ConfigError, match="stagnation_memory"):
        simex_deweather(
            df_48_alt,
            covariates=["ws", "pbl_height", "stagnation_memory"],
            noise_sd={"pbl_height": 0.3},
            n_sim=4,
            deweather_fn=_dw_on("stagnation_memory"),
            seed=3,
        )

    # Perturbing an unrelated thermal variable (`t2m`) raises neither error nor warning.
    sim_t2m = simex_deweather(
        df_48,
        covariates=["t2m"],
        noise_sd={"t2m": 0.5},
        noise_mode="additive",
        n_sim=4,
        deweather_fn=_dw_on("t2m", log=False),
        seed=3,
    )
    assert not any("stagnation_memory" in w for w in sim_t2m.warnings)

    # Dropping `ventilation_coef` leaves `pbl_height` unidentified and warns instead of guessing.
    sim_warn = simex_deweather(
        df_48_alt.drop(columns=["ventilation_coef"]),
        covariates=["ws", "pbl_height", "stagnation_memory"],
        noise_sd={"pbl_height": 0.3},
        n_sim=4,
        deweather_fn=_dw_on("pbl_height"),
        seed=3,
    )
    assert any("stagnation_memory" in w and "pbl_height" in w for w in sim_warn.warnings)

    # 3) `derive_fn`: wrong derivation is rejected at zero noise; matching derivation preserves
    #    the zero-noise invariant (`trend_simex == trend_naive` as `noise_sd -> 0`).
    with pytest.raises(ConfigError, match="derive_fn"):
        simex_deweather(
            df_48,
            covariates=["ws", "blh", "stagnation_memory"],
            noise_sd={"blh": 0.3},
            n_sim=4,
            deweather_fn=_dw_on("stagnation_memory"),
            derive_fn=lambda f: add_met_physics_features(
                f, include_memory=True, residence_tau_hours=12.0
            ),
            seed=3,
        )

    sim_zero = simex_deweather(
        df_48,
        covariates=["ws", "blh", "stagnation_memory"],
        noise_sd={"blh": 1e-9},
        extrapolant="quadratic",
        trend_estimator="ols",
        n_sim=4,
        deweather_fn=_dw_on("stagnation_memory"),
        derive_fn=lambda f: add_met_physics_features(
            f, include_memory=True, residence_tau_hours=48.0
        ),
        seed=3,
    )
    assert sim_zero.refreshed_columns == ["ventilation_coef", "stagnation_memory"]
    assert sim_zero.trend_simex_per_year == pytest.approx(sim_zero.trend_naive_per_year, abs=1e-7)

    # 4) Parallel replicate execution (`n_cores >= 4`) matches single-worker (`n_cores=1`) identically.
    sim_par = simex_deweather(
        df_48,
        covariates=["ws", "blh", "stagnation_memory"],
        noise_sd={"blh": 0.25},
        extrapolant="quadratic",
        trend_estimator="ols",
        n_sim=4,
        deweather_fn=lambda f, n_cores=None: _dw_on("stagnation_memory")(f),
        derive_fn=lambda f: add_met_physics_features(
            f, include_memory=True, residence_tau_hours=48.0
        ),
        seed=3,
        n_cores=4,
    )
    sim_seq = simex_deweather(
        df_48,
        covariates=["ws", "blh", "stagnation_memory"],
        noise_sd={"blh": 0.25},
        extrapolant="quadratic",
        trend_estimator="ols",
        n_sim=4,
        deweather_fn=_dw_on("stagnation_memory"),
        derive_fn=lambda f: add_met_physics_features(
            f, include_memory=True, residence_tau_hours=48.0
        ),
        seed=3,
        n_cores=1,
    )
    np.testing.assert_allclose(
        sim_par.curve["trend_per_year"], sim_seq.curve["trend_per_year"], rtol=1e-12
    )
    assert sim_par.trend_simex_per_year == pytest.approx(sim_seq.trend_simex_per_year, rel=1e-12)

    # 5) Process-parallel SIMEX (`n_cores=4`, 2 processes x 2 inner cores) works cleanly with
    #    `backend='flaml'` (which is not thread-safe due to `flaml.tune` module globals), matches
    #    single-process `n_cores=2` (1 process x 2 inner cores), and preserves zero-noise consistency.
    pytest.importorskip("flaml")
    df_fl = df_48.iloc[:320].copy()
    fl_kw = dict(
        covariates=["ws", "blh"],
        noise_sd={"blh": 1e-11},
        method="dml",
        backend="flaml",
        model_config={"estimator_list": ["lgbm"], "max_iter": 3, "time_budget": -1},
        n_samples=60,
        n_sim=4,
        lambdas=(0.0, 1.0, 2.0),
        log_transform=True,
        paired="log_ratio",
        trend_estimator="ols",
        seed=17,
    )
    sim_flaml_par = simex_deweather(df_fl, n_cores=4, **fl_kw)
    sim_flaml_seq = simex_deweather(df_fl, n_cores=2, **fl_kw)
    np.testing.assert_allclose(
        sim_flaml_par.curve["trend_per_year"],
        sim_flaml_seq.curve["trend_per_year"],
        rtol=1e-10,
    )
    assert abs(sim_flaml_par.trend_simex_per_year - sim_flaml_par.trend_naive_per_year) <= max(
        4.0 * sim_flaml_par.trend_simex_se_per_year, 0.5
    )


def test_stagnation_divergence_coupling_uses_ewc_t_and_handles_gaps() -> None:
    """R6: stagnation-divergence coupling uses gap-aware EWC LRV + t_nu to control persistent-series size."""
    from normet.core.hac import ewc_lrv

    rng = np.random.default_rng(808)
    u_test = rng.standard_normal(80)
    lrv_dct, nu_dct = ewc_lrv(u_test)
    lrv_contig, nu_contig = ewc_lrv(u_test, days=np.arange(80))
    assert (lrv_contig, nu_contig) == (lrv_dct, nu_dct)

    # Algebraically check that the QR-cosine branch on a contiguous grid agrees with DCT-II.
    t_span = 80.0
    C = np.cos(np.pi * np.outer(np.arange(80) + 0.5, np.arange(1, nu_dct + 1)) / t_span)
    basis, _ = np.linalg.qr(C - np.mean(C, axis=0, keepdims=True))
    proj_qr = basis.T @ (u_test - np.mean(u_test))
    assert float(np.mean(proj_qr * proj_qr)) == pytest.approx(lrv_dct, rel=1e-12)

    days_gap = np.sort(rng.choice(110, size=80, replace=False))
    lrv_gap, nu_gap = ewc_lrv(u_test, days=days_gap)
    assert np.isfinite(lrv_gap) and lrv_gap > 0.0 and nu_gap == nu_dct

    # Null size check on independent persistent AR(1) daily night-day anomaly vs stagnation (20% missing days).
    n_days, phi = 120, 0.75
    hours_per_day = np.array([2, 3, 14, 15])
    base_dates = pd.to_datetime("2022-01-01") + pd.to_timedelta(
        np.repeat(np.arange(n_days) * 24, 4) + np.tile(hours_per_day, n_days), unit="h"
    )
    is_night_h = np.tile(np.array([True, True, False, False]), n_days)
    rej = 0
    n_trials = 80
    for tr in range(n_trials):
        r_tr = np.random.default_rng(1200 + tr)
        x_ar, y_ar = np.empty(n_days), np.empty(n_days)
        x_ar[0], y_ar[0] = r_tr.standard_normal(), r_tr.standard_normal()
        sc = np.sqrt(1.0 - phi * phi)
        for i in range(1, n_days):
            x_ar[i] = phi * x_ar[i - 1] + sc * r_tr.standard_normal()
            y_ar[i] = phi * y_ar[i - 1] + sc * r_tr.standard_normal()
        keep_d = np.repeat(r_tr.random(n_days) >= 0.20, 4)
        ws_h = np.where(is_night_h, np.clip(3.5 - 0.8 * np.repeat(x_ar, 4), 0.5, 8.0), 4.0)
        blh_h = np.where(
            is_night_h, np.clip(300.0 * np.exp(-0.4 * np.repeat(x_ar, 4)), 50.0, 1500.0), 1000.0
        )
        y_h = np.where(is_night_h, 30.0 + np.repeat(y_ar, 4), 30.0)
        norm_df = pd.DataFrame(
            {"date": base_dates[keep_d], "observed": y_h[keep_d], "normalised": y_h[keep_d]}
        )
        met_df = pd.DataFrame(
            {"date": base_dates[keep_d], "ws": ws_h[keep_d], "blh": blh_h[keep_d], "t2m": 15.0}
        )
        aud = audit_diurnal_eiv(norm_df, met_df)
        rej += bool(
            np.isfinite(aud.stagnation_divergence_p_value)
            and aud.stagnation_divergence_p_value < 0.05
        )
    assert rej / n_trials <= 0.125
