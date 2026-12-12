# tests/test_mediation.py
"""First-principles synthetic ground-truth and unit tests for normet.analysis.mediation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import normet
from normet import (
    PathConditionalResult,
    ThermalMediationAudit,
    TracerRatioResult,
    audit_thermal_mediation,
    normalise_path_conditional,
    normalise_tracer_ratio,
)
from normet.core.exceptions import ConfigError, DataError


def _make_heating_box_data(
    *,
    n_days: int = 365 * 2,
    heating_gamma: float = 1.8,
    heating_base_c: float = 16.0,
    direct_temp_slope: float = 0.20,
    trend_per_year: float = -3.0,
    switch_jump: float = 0.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Synthetic daily box-model record with correlated T, ws, blh and optional HDD heating."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=n_days, freq="D")
    t_yr = np.arange(n_days, dtype=float) / 365.25
    doy = dates.dayofyear.to_numpy(dtype=float)

    # Seasonal temperature + synoptic variability (spans ~ -2 C to 30 C).
    t2m = 14.0 - 12.0 * np.cos(2.0 * np.pi * (doy - 15.0) / 365.25) + rng.normal(0.0, 3.2, n_days)

    # Dispersion correlates with temperature (colder days -> shallower BLH / calmer wind).
    ws = np.clip(3.2 + 0.04 * (t2m - 14.0) + rng.normal(0.0, 1.1, n_days), 0.5, 12.0)
    blh = np.clip(520.0 + 14.0 * (t2m - 14.0) + rng.normal(0.0, 140.0, n_days), 120.0, 1800.0)
    vent = ws * blh
    vent_ref = float(np.median(vent))

    hdd = np.maximum(0.0, heating_base_c - t2m)
    e_struct = 30.0 + trend_per_year * t_yr
    e_heat = heating_gamma * hdd

    # Optional policy district-heating jump on Nov 15 -> Mar 15.
    heating_on = (
        ((dates.month == 11) & (dates.day >= 15))
        | (dates.month == 12)
        | (dates.month <= 2)
        | ((dates.month == 3) & (dates.day < 15))
    )
    e_policy = np.where(heating_on, switch_jump, 0.0)

    e_total = e_struct + e_heat + e_policy
    # Dilution + smooth direct thermo-chemical response + noise.
    conc = (
        6.0
        + e_total * (vent_ref / vent)
        + direct_temp_slope * (t2m - 14.0)
        + rng.normal(0.0, 1.5, n_days)
    )

    return pd.DataFrame(
        {
            "date": dates,
            "value": np.maximum(0.5, conc),
            "t2m": t2m,
            "ws": ws,
            "blh": blh,
            "activity_gas": e_heat + rng.normal(0.0, 0.3, n_days),
            "true_e_total": e_total,
            "true_e_struct": e_struct,
            "true_hdd": hdd,
        }
    )


def _make_tracer_box_data(*, n_hours: int = 24 * 120, seed: int = 7) -> pd.DataFrame:
    """Two co-emitted species sharing identical true dilution, with heavily noisy observed BLH."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=n_hours, freq="h")
    t_yr = np.arange(n_hours, dtype=float) / (24.0 * 365.25)
    hour = dates.hour.to_numpy(dtype=float)

    # True physical ventilation (strong diurnal & synoptic swings).
    blh_true = np.clip(
        450.0 - 300.0 * np.cos(2.0 * np.pi * (hour - 2.0) / 24.0) + rng.normal(0.0, 90.0, n_hours),
        40.0,
        2000.0,
    )
    ws_true = np.clip(
        2.8 + 1.2 * np.sin(2.0 * np.pi * hour / 24.0) + rng.normal(0.0, 0.9, n_hours), 0.3, 10.0
    )
    vent_true = ws_true * blh_true
    vent_ref = float(np.median(vent_true))

    # Observed BLH is heavily corrupted (EIV), yet tracer ratio should remain unaffected.
    blh_obs = blh_true * np.exp(rng.normal(0.0, 0.65, n_hours))

    # Target has an emission trend of +15 ug/m3/yr; conservative tracer has steady emission.
    e_target = 25.0 + 15.0 * t_yr + 3.0 * np.sin(2.0 * np.pi * t_yr * 4.0)
    e_tracer = np.full(n_hours, 10.0)

    c_target = 5.0 + e_target * (vent_ref / vent_true) + rng.normal(0.0, 0.15, n_hours)
    c_tracer = 1.5 + e_tracer * (vent_ref / vent_true) + rng.normal(0.0, 0.05, n_hours)

    return pd.DataFrame(
        {
            "date": dates,
            "value": np.maximum(0.1, c_target),
            "CO": np.maximum(0.05, c_tracer),
            "ws": ws_true,
            "blh": blh_obs,
            "ssrd": np.maximum(0.0, 400.0 * np.sin(np.pi * (hour - 6.0) / 12.0)),
            "true_target_norm": 5.0 + e_target,
        }
    )


class TestThermalMediationAudit:
    """First-principles RKD/HDD/RDD tests for Trap 1."""

    def test_detects_heating_kink_and_recovers_threshold(self) -> None:
        df = _make_heating_box_data(heating_gamma=2.0, heating_base_c=16.0, seed=10)
        # In multiplicative box-model data C = C_bg + E(T)/V, log space separates E(T)
        # from dilution V so the profile-RSS balance point recovers 16 C accurately.
        res = audit_thermal_mediation(
            df,
            target="value",
            temp_col="t2m",
            dispersion_vars=["ws", "blh"],
            log_transform=True,
        )
        assert isinstance(res, ThermalMediationAudit)
        assert abs(res.heating_base_c - 16.0) <= 2.5
        assert res.heating_kink_slope > 0.02
        assert res.heating_kink_p_value < 0.01
        assert res.hdd_variance_share > 0.35
        assert res.over_adjustment_risk == "high"
        assert "Heating kink" in res.summary()
        assert res.to_dict()["over_adjustment_risk"] == "high"

        # On the raw scale the hinge is significant, but smooth curvature fits better.
        res_raw = audit_thermal_mediation(
            df,
            target="value",
            temp_col="t2m",
            dispersion_vars=["ws", "blh"],
            heating_base_c=16.0,
        )
        assert res_raw.heating_kink_slope > 1.0
        assert res_raw.heating_kink_p_value < 0.01
        assert res_raw.over_adjustment_risk == "low"
        assert any("smooth quadratic" in warning for warning in res_raw.warnings)

    def test_low_risk_when_temperature_effect_is_purely_smooth(self) -> None:
        df = _make_heating_box_data(heating_gamma=0.0, direct_temp_slope=0.6, seed=11)
        res = audit_thermal_mediation(
            df,
            target="value",
            temp_col="t2m",
            dispersion_vars=["ws", "blh"],
            heating_base_c=16.0,
        )
        assert res.over_adjustment_risk == "low"
        assert res.heating_kink_p_value > 0.05
        assert abs(res.smooth_temp_slope - 0.6) < 0.35

    def test_kelvin_autodetection_and_switch_date_rdd(self) -> None:
        df = _make_heating_box_data(heating_gamma=0.8, switch_jump=10.0, seed=12)
        df["t2m_k"] = df["t2m"] + 273.15
        res = audit_thermal_mediation(
            df,
            target="value",
            temp_col="t2m_k",
            dispersion_vars=["ws", "blh"],
            heating_base_c=16.0,
            switch_dates=["2022-11-15", "2023-11-15"],
            rdd_window_days=21.0,
            include_warm_kink=True,
            cooling_base_c=24.0,
        )
        assert res.temp_unit_detected == "K"
        assert res.rdd_jump is not None and res.rdd_jump > 4.0
        assert res.rdd_p_value is not None and res.rdd_p_value < 0.05
        assert res.warm_base_c == 24.0

    def test_validation_errors(self) -> None:
        df = _make_heating_box_data(n_days=60)
        with pytest.raises(ConfigError):
            audit_thermal_mediation(df, smooth_degree=3)
        with pytest.raises(DataError):
            audit_thermal_mediation(df, temp_col="nonexistent")


class TestPathConditionalNormalisation:
    """Verify Estimand A preserves T -> E -> Y while Estimand B removes it."""

    def test_estimand_a_preserves_heating_signal_over_estimand_b(self) -> None:
        df = _make_heating_box_data(n_days=365 * 2, heating_gamma=2.2, seed=21)
        res = normalise_path_conditional(
            df,
            target="value",
            dispersion_vars=["ws", "blh"],
            thermal_vars=["t2m"],
            method="standard",
            backend="lightgbm",
            model_config={"n_trials": 1, "cv_folds": 2},
            conditional_k=45,
            n_samples=60,
            log_transform=True,
            compute_full_reference=True,
            seed=21,
        )
        assert isinstance(res, PathConditionalResult)
        assert {
            "observed",
            "normalised",
            "dispersion_normalised",
            "full_normalised",
            "thermal_divergence",
        } <= set(res.df.columns)
        assert np.allclose(
            res.df["observed"].to_numpy(),
            df.set_index("date")["value"].reindex(res.df.index).to_numpy(),
            rtol=1e-5,
            atol=1e-5,
        )
        # Estimand A retains heating-driven winter emission signal (strong positive corr with HDD).
        hdd = df.set_index("date")["true_hdd"].reindex(res.df.index)
        corr_a_hdd = float(res.df["dispersion_normalised"].corr(hdd))
        corr_b_hdd = float(res.df["full_normalised"].corr(hdd))
        corr_div_hdd = float(res.df["thermal_divergence"].corr(hdd))
        assert corr_a_hdd > 0.65
        assert corr_a_hdd > corr_b_hdd + 0.15
        assert corr_div_hdd > 0.60
        assert res.conditional_support["k"] == 45
        assert "Path-Conditional Deweathering" in res.summary()

        # Both estimands export clean normet frames.
        f_a = res.to_normet_frame("dispersion")
        f_b = res.to_normet_frame("full")
        assert np.allclose(f_a["normalised"], res.df["dispersion_normalised"])
        assert np.allclose(f_b["normalised"], res.df["full_normalised"])

    def test_activity_front_door_and_dml_method(self) -> None:
        df = _make_heating_box_data(n_days=240, heating_gamma=1.5, seed=22)
        res = normalise_path_conditional(
            df,
            target="value",
            dispersion_vars=["ws", "blh"],
            thermal_vars=["t2m"],
            activity_vars=["activity_gas"],
            method="dml",
            backend="lightgbm",
            model_config={"n_trials": 1, "cv_folds": 2},
            conditional_k=30,
            n_samples=25,
            n_splits=3,
            embargo=2,
            compute_full_reference=True,
            seed=22,
        )
        assert res.activity_vars == ["activity_gas"]
        assert res.trend_full_per_year is not None
        assert "full_normalised" in res.df.columns
        assert len(res.df) == len(df)
        # On-manifold P(M_disp, M_dual | A_t) retains strong alignment with the held activity mediator.
        act = df.set_index("date")["activity_gas"].reindex(res.df.index)
        assert float(res.df["full_normalised"].corr(act)) > 0.50

    def test_decouple_direct_thermal_separates_direct_from_kink_emissions(self) -> None:
        # Both strong positive direct T -> Y (+2.5/C, e.g. photochemical/SOA acceleration)
        # and strong winter heating kink (+2.4/C below 16 C).
        df = _make_heating_box_data(
            n_days=365 * 2,
            heating_gamma=2.4,
            heating_base_c=16.0,
            direct_temp_slope=2.5,
            trend_per_year=-2.5,
            seed=29,
        )
        res = normalise_path_conditional(
            df,
            target="value",
            dispersion_vars=["ws", "blh"],
            thermal_vars=["t2m"],
            method="standard",
            backend="lightgbm",
            model_config={"n_trials": 1, "cv_folds": 2},
            conditional_k=45,
            n_samples=60,
            log_transform=False,
            compute_full_reference=True,
            decouple_direct_thermal=True,
            heating_base_c=16.0,
            seed=29,
        )
        assert {
            "mediated_normalised",
            "direct_thermal_effect",
            "thermal_kink_effect",
        } <= set(res.df.columns)
        assert res.trend_mediated_per_year is not None
        assert res.mediation_audit is not None
        assert "Estimand C (mediated)" in res.summary()

        t_aligned = df.set_index("date")["t2m"].reindex(res.df.index)
        warm = t_aligned >= 16.0
        # On the warm side (no heating), Estimand A still rises strongly with T (direct T -> Y),
        # whereas Estimand C removes the smooth direct slope nearly completely.
        slope_a_warm = float(
            np.polyfit(t_aligned[warm], res.df.loc[warm, "dispersion_normalised"], 1)[0]
        )
        slope_c_warm = float(
            np.polyfit(t_aligned[warm], res.df.loc[warm, "mediated_normalised"], 1)[0]
        )
        assert slope_a_warm > 1.0
        assert abs(slope_c_warm) < abs(slope_a_warm) * 0.25

        # Across the full record, Estimand C matches true total emission E_struct + E_heat
        # strictly better than Estimand A (contaminated by direct T -> Y) and Estimand B.
        true_e = df.set_index("date")["true_e_total"].reindex(res.df.index)
        corr_c = float(res.df["mediated_normalised"].corr(true_e))
        corr_a = float(res.df["dispersion_normalised"].corr(true_e))
        corr_b = float(res.df["full_normalised"].corr(true_e))
        assert corr_c > 0.85
        assert corr_c > corr_a + 0.05
        assert corr_c > corr_b + 0.25

        f_c = res.to_normet_frame("mediated")
        assert np.allclose(f_c["normalised"], res.df["mediated_normalised"])

    def test_overlap_and_missing_column_errors(self) -> None:
        df = _make_heating_box_data(n_days=60)
        with pytest.raises(ConfigError):
            normalise_path_conditional(df, dispersion_vars=["ws", "t2m"], thermal_vars=["t2m"])
        with pytest.raises(ConfigError):
            normalise_path_conditional(
                df, dispersion_vars=["ws"], thermal_vars=["t2m"], activity_vars=["ws"]
            )
        with pytest.raises(DataError):
            normalise_path_conditional(df, dispersion_vars=["missing"], thermal_vars=["t2m"])


class TestTracerRatioNormalisation:
    """Verify algebraic cancellation of dispersion & BLH EIV via a conservative tracer."""

    def test_algebraic_dispersion_cancellation_and_trend_recovery(self) -> None:
        df = _make_tracer_box_data(n_hours=24 * 120, seed=31)
        res = normalise_tracer_ratio(
            df,
            target="value",
            tracer_col="CO",
            target_bg=5.0,
            tracer_bg=1.5,
            min_tracer_excess=0.5,
            reference_tracer_excess=10.0,
            dispersion_vars=["ws", "blh"],
        )
        assert isinstance(res, TracerRatioResult)
        # True emission trend is +15.0/yr; algebraic cancellation should recover it tightly.
        assert abs(res.trend_normalised_per_year - 15.0) < 1.5
        # Almost all dispersion variance should be cancelled without fitting a dispersion model.
        assert res.dispersion_wrf is not None and res.dispersion_wrf > 0.85
        # Correlation with true dispersion-free target should be > 0.98.
        truth = df.set_index("date")["true_target_norm"].reindex(res.df.index)
        ok = res.df["normalised"].notna() & truth.notna()
        assert float(res.df.loc[ok, "normalised"].corr(truth.loc[ok])) > 0.98
        assert "Tracer-Ratio" in res.summary()
        assert set(res.to_normet_frame().columns) == {"observed", "normalised", "ratio"}

    def test_quantile_bg_and_chem_vars_adjustment(self) -> None:
        df = _make_tracer_box_data(n_hours=24 * 60, seed=32)
        res = normalise_tracer_ratio(
            df,
            target="value",
            tracer_col="CO",
            target_bg="rolling_quantile",
            tracer_bg="quantile",
            chem_vars=["ssrd"],
            dispersion_vars=["ws"],
        )
        assert np.isfinite(res.target_bg_median)
        assert np.isfinite(res.tracer_bg_median)
        assert 0.0 <= res.masked_low_snr_fraction < 0.5

    def test_top_level_exports(self) -> None:
        for name in (
            "PathConditionalResult",
            "ThermalMediationAudit",
            "TracerRatioResult",
            "normalise_path_conditional",
            "audit_thermal_mediation",
            "normalise_tracer_ratio",
        ):
            assert hasattr(normet, name)


def test_a_per_year_trend_needs_a_time_axis():
    """On an undated index the per-step slope was returned and reported per year."""
    from normet.analysis.mediation import _safe_theil_sen_per_year

    y = np.arange(40, dtype=float)
    dated = pd.Series(y, index=pd.date_range("2020-01-01", periods=40, freq="D"))
    assert _safe_theil_sen_per_year(dated) == pytest.approx(365.25)
    assert np.isnan(_safe_theil_sen_per_year(pd.Series(y)))


def test_support_uses_held_activity_and_within_stratum_pool() -> None:
    from normet.analysis.mediation import _conditional_support_metrics

    target = pd.DataFrame({"t2m": 10.0, "activity": 100.0, "site": ["a"] * 20})
    pool = target.assign(activity=np.tile([0.0, 1.0], 10))
    support = _conditional_support_metrics(target, pool, ["t2m", "activity"], 20)
    assert not support["support_ok"]
    assert support["p95_knn_distance"] > 1.25
    pool["site"] = ["a"] * 3 + ["b"] * 17
    support = _conditional_support_metrics(target, pool, ["t2m"], 20, "site")
    assert support["k"] == 3 and not support["support_ok"]


def test_grid_selection_adjusts_p_and_checks_smooth_curvature() -> None:
    rng = np.random.default_rng(5301)
    t = rng.uniform(4, 28, 220)
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=len(t)),
            "t2m": t,
            "value": 20 + 0.5 * t + rng.normal(size=t.size),
        }
    )
    scan = audit_thermal_mediation(frame)
    fixed = audit_thermal_mediation(frame, heating_base_c=scan.heating_base_c)
    # The searched threshold pays for the search: never below the fixed-threshold
    # p-value, never above Bonferroni over the grid (Davies is usually tighter).
    assert fixed.heating_kink_p_value <= scan.heating_kink_p_value
    assert (
        scan.heating_kink_p_value
        <= min(1.0, len(scan.profile_curve) * fixed.heating_kink_p_value) + 1e-12
    )
    frame["value"] = 20 + 0.05 * (t - 16) ** 2 + rng.normal(0, 0.1, t.size)
    assert audit_thermal_mediation(frame, heating_base_c=16).over_adjustment_risk == "low"
