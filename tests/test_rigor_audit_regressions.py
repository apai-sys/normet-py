"""Regression tests for upstream bugs uncovered during the 5-paper methodological rigor audit."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from normet import (
    SeparableWorldModel,
    WorldModelConfig,
    audit_diurnal_eiv,
    calibrate_met_errors,
    decompose_uncertainty,
)
from normet.backends import backend_registry
from normet.core.exceptions import ConfigError, DataError

_SPY_SEEN_CALLS: list[dict[str, Any]] = []


class _WeightedSpyModel:
    backend = "_weighted_spy_audit"

    def __init__(self, mean_val: float) -> None:
        self.mean_val = mean_val
        self.feature_names_in_ = np.array(["ws"])

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return np.full(len(x), self.mean_val, dtype=float)


class _WeightedSpyBackend:
    name = "_weighted_spy_audit"

    def train(
        self,
        df: pd.DataFrame,
        target: str = "value",
        covariates: list[str] | None = None,
        model_config: dict[str, Any] | None = None,
        seed: int = 0,
        verbose: bool = False,
        n_cores: int | None = None,
        sample_weight: str | np.ndarray | pd.Series | None = None,
    ) -> _WeightedSpyModel:
        tr_mask = (
            (df["set"] == "training").to_numpy() if "set" in df.columns else np.ones(len(df), bool)
        )
        df_tr = df.loc[tr_mask]
        sw = np.asarray(sample_weight, dtype=float)[tr_mask] if sample_weight is not None else None
        _SPY_SEEN_CALLS.append(
            {
                "n_tr_rows": len(df_tr),
                "n_unique_dates": int(df_tr["date"].nunique()),
                "is_monotonic": bool(df_tr["date"].is_monotonic_increasing),
                "sw": sw,
            }
        )
        y = df_tr[target].to_numpy(dtype=float)
        mean_val = float(np.average(y, weights=sw)) if sw is not None else float(np.mean(y))
        return _WeightedSpyModel(mean_val)

    def save(self, model: object, path: str = ".", filename: str = "m.joblib") -> str:
        import joblib

        out = Path(path) / filename
        joblib.dump(model, out)
        return str(out)

    def load(self, path: str = ".", filename: str | None = None) -> object:
        raise NotImplementedError


def test_bootstrap_train_uses_unique_weighted_rows_and_prevents_duplicate_leakage(
    tmp_path: Path,
) -> None:
    """Weighted-bootstrap backends receive unique rows + integer multiplicities (zero duplicates)."""
    _SPY_SEEN_CALLS.clear()
    seen_calls = _SPY_SEEN_CALLS

    rng = np.random.default_rng(11)
    n = 240
    df = pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=n, freq="h"),
            "value": 30.0 + rng.normal(0.0, 5.0, n),
            "ws": rng.uniform(1.0, 8.0, n),
        }
    )
    backend_registry._backends["_weighted_spy_audit"] = _WeightedSpyBackend()
    try:
        res = decompose_uncertainty(
            df,
            "value",
            backend="_weighted_spy_audit",
            covariates=["ws"],
            n_models=4,
            n_samples=6,
            train_fraction=0.75,
            split_method="ts",
            bootstrap_train=True,
            models_dir=tmp_path,
            seed=42,
            n_cores=1,
        )
    finally:
        backend_registry._backends.pop("_weighted_spy_audit", None)

    assert len(seen_calls) == 4
    expected_n_tr = int(round(0.75 * n))
    for call in seen_calls:
        assert call["n_tr_rows"] == call["n_unique_dates"]
        assert call["is_monotonic"] is True
        assert call["sw"] is not None
        assert float(np.sum(call["sw"])) == pytest.approx(float(expected_n_tr))
        assert bool(np.all(call["sw"] >= 1.0))
        assert call["n_tr_rows"] < expected_n_tr
    assert float(np.median(res.var_model)) > 0.0

    import json

    raw_meta = json.loads((tmp_path / "uncertainty_member_00.joblib.meta.json").read_text())
    meta = raw_meta.get("metadata", raw_meta)
    assert meta["n_training_rows"] == expected_n_tr
    assert meta["n_unique_training_rows"] == seen_calls[0]["n_tr_rows"]
    assert meta["bootstrap_weighted"] is True


def test_bootstrap_train_flaml_holdout_does_not_hallucinate_zero_loss() -> None:
    """With weighted unique rows, FLAML holdout on pure noise cannot leak duplicates into validation."""
    pytest.importorskip("flaml")
    rng = np.random.default_rng(123)
    n = 360
    ws = rng.uniform(0.5, 10.0, n)
    t2m = rng.normal(12.0, 4.0, n)
    # Signal R^2 ~ 0.50 (cannot exceed ~0.55 on genuine out-of-sample holdout)
    signal = 2.0 * ws - 0.8 * t2m
    noise = rng.normal(0.0, float(np.std(signal)), n)
    df = pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=n, freq="h"),
            "value": 30.0 + signal + noise,
            "ws": ws,
            "t2m": t2m,
        }
    )
    res = decompose_uncertainty(
        df,
        "value",
        backend="flaml",
        covariates=["ws", "t2m"],
        model_config={"estimator_list": ["lgbm"], "max_iter": 6, "eval_method": "holdout"},
        n_models=2,
        n_samples=6,
        bootstrap_train=True,
        seed=7,
        n_cores=1,
    )
    assert np.all(np.isfinite(res.var_total))


def test_calibrate_met_errors_missing_blh_launch_never_shifts_to_adjacent_hour() -> None:
    """Missing blh at 00:00 UTC must NOT shift 00Z launches onto 23:00 UTC and pollute validated_hours."""
    rng = np.random.default_rng(77)
    n_days = 120
    dates = pd.date_range("2023-01-01", periods=n_days * 24, freq="h")
    hour = dates.hour.to_numpy()
    blh_true = np.where(np.isin(hour, [22, 23, 0, 1, 2, 3, 4, 5]), 200.0, 900.0) * np.exp(
        rng.normal(0.0, 0.25, len(dates))
    )
    blh_obs = blh_true * np.exp(rng.normal(0.2, 0.3, len(dates)))

    # Set 6 midnight 00:00 UTC rows to NaN (like an ERA5 gap at 00Z).
    gap_mask = (hour == 0) & (np.arange(len(dates)) % (24 * 15) == 0)
    assert int(gap_mask.sum()) >= 6
    blh_obs[gap_mask] = np.nan

    df = pd.DataFrame({"date": dates, "blh": blh_obs, "ws": rng.uniform(1.0, 6.0, len(dates))})
    launch_mask = (hour == 0) | (hour == 12)
    ref_df = pd.DataFrame(
        {
            "date": dates[launch_mask],
            "sonde": blh_true[launch_mask] * np.exp(rng.normal(0.0, 0.05, int(launch_mask.sum()))),
        }
    )

    cal = calibrate_met_errors(
        df,
        met_col="blh",
        reference_df=ref_df,
        reference_col="sonde",
        conditioning_cols=["ws"],
        merge_tolerance_hours=1.0,
    )
    assert cal.validated_hours == [0, 12]
    n_fin = int(np.sum(np.isfinite(blh_obs)))
    n_unval_fin = int(np.sum(np.isfinite(blh_obs) & ~np.isin(hour, [0, 12])))
    assert cal.unvalidated_hour_fraction == pytest.approx(n_unval_fin / n_fin)
    expected_finite = int(np.sum(launch_mask & np.isfinite(blh_obs)))
    assert cal.n_validation == expected_finite

    # Half-hour offset grid still matches within tolerance when exact timestamp does not exist.
    df_half = df.copy()
    df_half["date"] = df_half["date"] + pd.Timedelta(minutes=30)
    df_half["blh"] = blh_true * np.exp(rng.normal(0.2, 0.3, len(dates)))
    cal_half = calibrate_met_errors(
        df_half,
        met_col="blh",
        reference_df=ref_df,
        reference_col="sonde",
        merge_tolerance_hours=1.0,
    )
    assert cal_half.n_validation == int(launch_mask.sum())

    with pytest.raises(ConfigError, match="merge_tolerance_hours"):
        calibrate_met_errors(
            df,
            met_col="blh",
            reference_df=ref_df,
            reference_col="sonde",
            merge_tolerance_hours=-0.5,
        )
    with pytest.raises(ConfigError, match="merge_tolerance_hours"):
        calibrate_met_errors(
            df,
            met_col="blh",
            reference_df=ref_df,
            reference_col="sonde",
            merge_tolerance_hours=float("nan"),
        )


def test_audit_diurnal_eiv_eliminates_proportional_scale_and_seasonal_artifacts() -> None:
    """Zero-EIV proportional decline across unequal day/night levels must NOT trigger EIV severity."""
    rng = np.random.default_rng(314)
    n_days = 365 * 3
    dates = pd.date_range("2021-01-01", periods=n_days * 24, freq="h")
    hour = dates.hour.to_numpy()
    doy = dates.dayofyear.to_numpy(dtype=float)
    t_yr = np.arange(len(dates), dtype=float) / (24.0 * 365.25)

    # Pure proportional decline (-12%/yr) with daytime 2x higher than nighttime, ZERO BLH EIV!
    diurnal_level = np.where(np.isin(hour, [13, 14, 15, 16]), 60.0, 30.0)
    seasonal_mult = 1.0 + 0.25 * np.cos(2.0 * np.pi * doy / 365.25)
    y_norm = diurnal_level * seasonal_mult * np.exp(-0.12 * t_yr)

    # Summer-peaking diurnal temperature range + seasonal BLH/wind (creates strong seasonal DTR)
    dtr_amp = 4.0 - 2.5 * np.cos(2.0 * np.pi * doy / 365.25)
    t2m = (
        12.0
        - 7.0 * np.cos(2.0 * np.pi * doy / 365.25)
        - dtr_amp * np.cos(2.0 * np.pi * (hour - 2.0) / 24.0)
    )
    ws = np.clip(
        3.5 + 0.5 * np.cos(2.0 * np.pi * doy / 365.25) + rng.normal(0.0, 0.6, len(dates)), 0.5, 10.0
    )
    blh = np.clip(
        500.0
        + 200.0 * np.sin(2.0 * np.pi * (hour - 8.0) / 24.0)
        + rng.normal(0.0, 40.0, len(dates)),
        50.0,
        2000.0,
    )

    df_norm = pd.DataFrame(
        {"date": dates, "observed": y_norm, "normalised": y_norm, "factual": y_norm}
    )
    df_met = pd.DataFrame({"date": dates, "t2m": t2m, "ws": ws, "blh": blh})

    aud = audit_diurnal_eiv(df_norm, df_met)
    assert aud.trend_night_minus_day_per_year > 1.5
    assert aud.trend_diff_p_value < 0.01
    assert abs(aud.log_ratio_trend_per_year) < 0.01
    assert aud.scale_artifact_suspected is True
    assert aud.scale_used == "relative"
    assert aud.severity == "low"
    assert (not np.isfinite(aud.stagnation_divergence_spearman)) or abs(
        aud.stagnation_divergence_spearman
    ) < 0.15
    assert any("log-ratio scale" in w for w in aud.warnings)

    # Separable log1p-geometric model (expm1(m(t) + g_hour)) is also caught as a scale artifact.
    y_expm1 = np.expm1(np.log1p(diurnal_level * seasonal_mult) - 0.12 * t_yr)
    df_norm_expm1 = pd.DataFrame(
        {"date": dates, "observed": y_expm1, "normalised": y_expm1, "factual": y_expm1}
    )
    aud_expm1 = audit_diurnal_eiv(df_norm_expm1, df_met)
    assert aud_expm1.trend_night_minus_day_per_year > 1.5
    assert aud_expm1.scale_artifact_suspected is True
    assert aud_expm1.severity == "low"

    # Explicit additive scale preserves legacy physical-scale detection when requested.
    aud_add = audit_diurnal_eiv(df_norm, df_met, scale="additive")
    assert aud_add.scale_used == "additive"
    assert aud_add.severity == "moderate"

    with pytest.raises(ConfigError, match="scale"):
        audit_diurnal_eiv(df_norm, df_met, scale="bogus")

    df_neg = df_norm.assign(normalised=df_norm["normalised"] - 100.0)
    with pytest.raises(DataError, match="non-negative"):
        audit_diurnal_eiv(df_neg, df_met, scale="relative")


def test_world_model_certificate_flags_ood_scenarios_and_persists_train_range(
    tmp_path: Path,
) -> None:
    """Separability certificate audits counterfactual support and rejects OOD extrapolation."""
    rng = np.random.default_rng(2025)
    n = 24 * 60
    idx = pd.date_range("2023-05-01", periods=n, freq="h")
    temp = 15.0 + 4.0 * np.sin(2.0 * np.pi * idx.hour.to_numpy() / 24.0) + rng.normal(0.0, 2.0, n)
    # Strongly correlated ws and temp so an opposite-corner shift is jointly OOD
    ws = np.clip(4.0 + 0.35 * (temp - 15.0) + rng.normal(0.0, 0.4, n), 0.5, 10.0)
    y = 25.0 + 1.2 * (temp - 15.0) - 2.0 * (ws - 4.0) + rng.normal(0.0, 0.6, n)
    df = pd.DataFrame({"y": y, "temp": temp, "ws": ws}, index=idx)

    wm = SeparableWorldModel(
        WorldModelConfig(fixed_gamma=1.0, met_head="linear", ar_persistence=False, seed=3)
    ).fit(df, target_cols="y", met_cols=["temp", "ws"])

    s, e = idx[24 * 20], idx[24 * 24 - 1]
    cert_id = wm.counterfactual_rollout(df, start=s, end=e).separability_certificate
    assert cert_id["model_separable"] is True
    assert cert_id["scenario_in_support"] is True
    assert cert_id["scenario_out_of_range_cols"] == []
    assert cert_id["reliable"] is True

    # Univariate range OOD: +18 C pushes temp well beyond training max
    cert_ood = wm.counterfactual_rollout(
        df, start=s, end=e, met_shifts={"temp": +18.0}
    ).separability_certificate
    assert cert_ood["model_separable"] is True
    assert cert_ood["scenario_in_support"] is False
    assert "temp" in cert_ood["scenario_out_of_range_cols"]
    assert cert_ood["scenario_support_fraction"] < 1.0
    assert cert_ood["reliable"] is False

    # Joint multivariate OOD: stay inside marginal [min, max] but violate strong (temp, ws) correlation
    t_hi = float(np.quantile(temp, 0.96))
    w_lo = float(np.quantile(ws, 0.04))
    scen_joint = pd.DataFrame(
        {"temp": np.full(len(df.loc[s:e]), t_hi), "ws": np.full(len(df.loc[s:e]), w_lo)},
        index=df.loc[s:e].index,
    )
    cert_joint = wm.counterfactual_rollout(
        df, start=s, end=e, weather_scenario=scen_joint
    ).separability_certificate
    assert cert_joint["scenario_out_of_range_cols"] == []
    assert cert_joint["scenario_extrapolation_rate"] > 0.20
    assert cert_joint["scenario_in_support"] is False
    assert cert_joint["reliable"] is False

    # Save/load preserves train_range even on episode-only rollout
    save_p = tmp_path / "wm_test.json.gz"
    wm.save(save_p)
    wm2 = SeparableWorldModel.load(save_p)
    ep = df.loc[s:e]
    cert_ep_ood = wm2.counterfactual_rollout(
        ep, start=s, end=e, met_shifts={"temp": +18.0}
    ).separability_certificate
    assert "temp" in cert_ep_ood["scenario_out_of_range_cols"]
    assert cert_ep_ood["reliable"] is False

    # Episode-only rollout swapping in another in-distribution training week stays in support
    other_week = df.iloc[24 * 5 : 24 * 5 + len(ep)][["temp", "ws"]]
    cert_ep_in = wm2.counterfactual_rollout(
        ep, start=s, end=e, weather_scenario=other_week
    ).separability_certificate
    assert cert_ep_in["scenario_out_of_range_cols"] == []
    assert cert_ep_in["scenario_in_support"] is True
