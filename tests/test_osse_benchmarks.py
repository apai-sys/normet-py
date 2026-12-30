"""Paired simulation, measurement and engine boundaries for PR-10."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import normet as nm
from normet.core import engine as registry
from normet.core.exceptions import ConfigError, DataError
from normet.eval.benchmarks import (
    benchmark_interaction_diagnostics,
    evaluate_benchmark,
    make_synthetic_benchmark,
)
from normet.eval.osse import (
    OSSEBundle,
    OSSEMetrics,
    benchmark_engines_matrix,
    evaluate_osse_counterfactual,
)

F7 = "F7_aerosol_feedback"
F8 = "F8_short_shock_1wk"
F9 = "F9_ozone_regime_flip"
F10 = "F10_multisite_advection"

# Re-evaluate the c8743a9 equations with the same local NumPy kernels.
# Raw float hashes of sin/exp and reduction results are CPU-dependent.
LEGACY = (
    "F1_additive",
    "F2_multiplicative",
    "F3_titration",
    "F4_nonstationary",
    "F5_transport",
    "F6_interaction_dial",
)


@pytest.mark.parametrize("family", LEGACY)
def test_legacy_every_value(family: str) -> None:
    """Lock the pre-PR RNG order, event defaults, species and truth with zero tolerance."""
    from normet.eval import benchmarks as legacy

    bm = make_synthetic_benchmark(family, n_days=12, seed=203, missing_frac=0.08)
    rng = np.random.default_rng(203)
    dates = pd.date_range(pd.Timestamp("2023-01-01"), periods=288, freq="h")
    met = legacy._generate_synoptic_meteorology(dates, rng)
    df = pd.DataFrame(
        {
            "date": dates,
            **met,
            "date_unix": dates.astype("int64") // 10**9,
            "day_julian": dates.dayofyear,
            "weekday": dates.dayofweek + 1,
            "hour": dates.hour,
        }
    )
    hours = dates.hour.to_numpy(dtype=float)
    days = dates.dayofyear.to_numpy(dtype=float)
    years = np.arange(288) * 3600.0 / (365.25 * 86400)
    event = (days >= 7) & (days < 9)
    factor = np.where(event, 0.7, 1.0)
    daily = 5 * np.sin(2 * np.pi * (hours - 6) / 24) - 3 * np.cos(4 * np.pi * hours / 24)
    week = np.where(dates.dayofweek < 5, 2.5, -4.5)
    seasonal = 4 * np.cos(2 * np.pi * (days - 15) / 365.25)
    trend = 1 - 0.05 * years
    if family == "F4_nonstationary":
        mid = 6 / 365.25
        trend = np.where(years <= mid, trend, 1 - 0.05 * mid + 0.1 * (years - mid))
        seasonal = (1 + 0.35 * years) * seasonal
    base = (42 + seasonal + daily + week) * trend
    source = base * factor
    add, dilution = legacy._compute_weather_channels(met)
    noise = rng.normal(0.0, 1.5, 288)
    species = {}
    if family == "F3_titration":
        ox = (46 + 10 * np.sin(2 * np.pi * (days - 100) / 365.25) + 0.4 * daily) * (
            1 - 0.0125 * years
        )
        nox = (38 + 0.6 * daily + week) * trend * factor
        radiation, temp = met["ssrd"], met["t2m"]
        clean = legacy._titration_species(ox, nox, dilution, radiation, temp)[0]
        draws = legacy._titration_species(
            ox[:, None], nox[:, None], dilution[None, :], radiation[None, :], temp[None, :]
        )
        o3_ref, no2_ref, no_ref = (x.mean(axis=1) for x in draws)
        ox_obs = ox * (0.75 + 0.25 * dilution) + noise / 48
        nox_obs = nox * dilution + rng.normal(0, 1.5 / 46.0055, 288)
        no2 = np.clip(
            legacy._f_no2(nox_obs, radiation, temp) * ox_obs, 0, np.minimum(ox_obs, nox_obs)
        )
        obs = (ox_obs - no2) * 48
        df["O3"], df["NO2"], df["NO"] = obs, no2 * 46.0055, (nox_obs - no2) * 30.0061
        df["Ox"], df["NOx"] = ox_obs * 48, nox_obs * 46.0055
        source = o3_ref * 48
        species = dict(
            O3_true_deweathered=source,
            NO2_true_deweathered=no2_ref * 46.0055,
            NO_true_deweathered=no_ref * 30.0061,
            Ox_true_deweathered=ox * 48,
            NOx_true_deweathered=nox * 46.0055,
            weather_true=(clean - o3_ref) * 48,
        )
    else:
        extra = {}
        if family == "F5_transport":
            gate = np.maximum(0, np.cos(np.deg2rad(met["wd"] - 240))) ** 2
            fp = np.clip(gate * (0.4 + 0.6 * rng.exponential(0.5, 288)), 0, 2.5)
            df["traj_footprint_upwind"] = fp
            extra["transport_true"] = 14 * (fp - fp.mean())
            add = add + extra["transport_true"]
        lam = {"F2_multiplicative": 1.0, "F6_interaction_dial": 0.5}.get(family, 0.0)
        weather = (1 - lam) * add + lam * source * (dilution - 1)
        obs = np.maximum(0.5, (1 - lam) * (source + add) + lam * (source * dilution) + noise)
        species = dict(baseline_true=base, weather_true=weather, **extra)
    with_gaps, mask = legacy._inject_station_missingness(
        obs, missing_frac=0.08, block_hours=12, seed=203
    )
    df["value"] = with_gaps
    if family == "F3_titration":
        df["O3"] = with_gaps
    truth = pd.DataFrame(
        dict(
            observed=with_gaps,
            emission_true=source,
            **species,
            event_mask=event,
            observed_complete=obs,
            missing_mask=mask,
        ),
        index=dates,
    )
    pd.testing.assert_frame_equal(bm.df, df, check_exact=True)
    pd.testing.assert_frame_equal(bm.truth, truth, check_exact=True)


@pytest.mark.parametrize("family", [F7, F8, F9, F10])
def test_reproducible_paired_mechanisms(family: str) -> None:
    a, b = [make_synthetic_benchmark(family, n_days=21, seed=39, noise_sd=0) for _ in range(2)]
    for left, right in ((a.df, b.df), (a.truth, b.truth)):
        pd.testing.assert_frame_equal(left, right, check_exact=True)
    assert set(a.covariates) <= set(a.df)
    assert not set(a.truth).intersection(a.covariates)
    np.testing.assert_allclose(a.df[a.target], a.truth.emission_true + a.truth.weather_true)
    result = a.truth.rename(columns={"emission_true": "normalised"})
    assert evaluate_benchmark(a, result)["cf_r2"] == 1
    with pytest.raises(ConfigError, match="OSSE"):
        benchmark_interaction_diagnostics(a)
    scores = evaluate_osse_counterfactual(OSSEBundle.from_benchmark(a), result, threshold=33)
    assert scores.cere == scores.exceedance_day_bias == scores.tail_p98_bias == 0
    assert scores.shock_attenuation_bias_pct == pytest.approx(0)


def test_feedback_fixed_point_and_instrument_exclusion() -> None:
    b, null = [make_synthetic_benchmark(F7, n_days=30, null_control=flag) for flag in (False, True)]
    instruments = ["z500", "z850", "u500", "ssrdc"]
    pd.testing.assert_frame_equal(b.df[instruments], null.df[instruments], check_exact=True)
    t = b.truth
    daylight = (t.ssrd_zero_feedback > 1).to_numpy()
    event = t.event_mask.to_numpy()
    assert (b.df.ssrd[daylight].to_numpy() < t.ssrd_zero_feedback[daylight]).all()
    assert (b.df.blh[event] > null.df.blh[event]).all()
    assert (b.df.ssrd[event & daylight] > null.df.ssrd[event & daylight]).all()
    assert (t.feedback_true > 0).all()
    np.testing.assert_allclose(t.factual_true, t.zero_feedback + t.feedback_true)
    np.testing.assert_allclose(
        t.factual_true,
        t.emissions.to_numpy()
        * (1 + 320 / (b.df.blh + 120) - 320 / 670)
        * np.exp((180 - b.df.ssrd) / 1800),
    )
    assert (b.df.ssrd <= b.df.ssrdc).all()


def test_exact_shock_stagnation_and_null_twin() -> None:
    b, null = [make_synthetic_benchmark(F8, n_days=30, null_control=flag) for flag in (False, True)]
    event = b.truth.event_mask.to_numpy()
    assert event.sum() == 7 * 24
    np.testing.assert_allclose(b.truth.emissions / null.truth.emissions, np.where(event, 0.6, 1))
    pd.testing.assert_frame_equal(
        b.df[b.met_covariates], null.df[b.met_covariates], check_exact=True
    )
    assert b.df.ws[event].max() <= 1 and b.df.blh[event].max() <= 200
    assert b.truth.weather_true[event].mean() > b.truth.weather_true[~event].mean()
    assert make_synthetic_benchmark(F8, n_days=7).truth.event_mask.sum() == 168
    with pytest.raises(ConfigError, match="complete"):
        make_synthetic_benchmark(F8, n_days=10, event_start_day=9)
    with pytest.raises(ConfigError, match="seven-day"):
        make_synthetic_benchmark(F8, event_duration_hours=6)


def test_ekma_sign_is_a_paired_response() -> None:
    b = make_synthetic_benchmark(F9, n_days=365)
    t = b.truth
    assert b.target == "O3"
    summer = t[t.index.month.isin([6, 7, 8])]
    assert set(summer.regime) == {"NOx_limited", "VOC_limited"}
    assert (t.loc[t.index.month == 1, "regime"] == "winter_titration").all()
    assert (t.loc[t.regime == "winter_titration", "regime_sign"] == 1).all()
    assert (summer.loc[summer.regime == "NOx_limited", "regime_sign"] == -1).all()
    # Re-run the entire simulation with the probe as the policy.
    base = make_synthetic_benchmark(F9, n_days=365, null_control=True)
    probe = make_synthetic_benchmark(
        F9, n_days=365, event_start_day=0, event_duration_days=365, event_reduction_pct=-10
    )
    np.testing.assert_allclose(
        probe.truth.emission_true - base.truth.emission_true, base.truth.regime_delta
    )
    np.testing.assert_array_equal(t.regime_sign, np.sign(t.regime_delta))


def test_advection_lags_crosswind_diffusion_and_sbl_errors() -> None:
    b, null = [
        make_synthetic_benchmark(F10, n_days=30, null_control=flag) for flag in (False, True)
    ]
    t = b.truth
    assert b.df.site.nunique() == 6 and len(b.df) == 30 * 24 * 6
    assert (b.df.groupby("site")[["x_km", "y_km"]].first().nunique() == [3, 2]).all()
    delta = (t.factual_true - null.truth.factual_true).unstack()
    change = (t.emissions - null.truth.emissions).unstack()
    assert (change.S0 < 0).any() and (change.drop(columns="S0") == 0).all().all()
    ev = delta.loc[b.event_start :]
    assert (ev.iloc[0, 1:] == 0).all()
    assert ev.iloc[1, 1] < ev.iloc[1, 3] < 0
    assert ev.iloc[1, 2] == 0 and ev.iloc[2, 2] < 0
    assert (ev.iloc[3] < 0).all()
    np.testing.assert_allclose(delta.iloc[:, 1:], t.spillover_true.unstack().iloc[:, 1:])
    err = np.log(b.df.blh.to_numpy() / t.blh_true)
    assert err[t.sbl].std() > 7 * err[~t.sbl].std()
    with pytest.raises(ValueError, match="site"):
        evaluate_benchmark(b, b.df.drop(columns="site"), col="value")


def _example() -> OSSEBundle:
    idx = pd.date_range("2026-01-01", periods=4, freq="12h", name="date")

    def table(**columns: Any) -> pd.DataFrame:
        return pd.DataFrame(columns, index=idx)

    return OSSEBundle(
        table(value=[12.0, 14.0, 10.0, 12.0]),
        table(value=[10.0, 10.0, 6.0, 6.0], baseline_true=10.0),
        table(value=[11.0, 12.0, 7.0, 8.0]),
        table(
            emissions=[20.0, 20.0, 12.0, 12.0], event_mask=[0, 0, 1, 1], regime_sign=[1, -1, 0, -1]
        ),
        table(ws=[2.0, 1.0, 2.0, 1.0]),
        table(ws=3.0),
        {"source": "CMAQ", "units": {"value": "ppb"}},
    )


def test_hand_calculated_bias_and_predictive_causal_divergence() -> None:
    b = _example()
    pred = pd.DataFrame(
        {
            "normalised": [9.0, 11.0, 8.0, 8.0],
            "factual": b.obs_factual.value,
            "delta_feedback": [0.0, 1.0, 3.0, 6.0],
            "regime_delta": [2.0, 1.0, 2.0, -1.0],
            "emissions": [22.0, 22.0, 14.0, 14.0],
        }
    )
    s = evaluate_osse_counterfactual(b, pred.iloc[::-1], threshold=7)
    assert isinstance(s, OSSEMetrics) and not s.unavailable
    assert s.n == 4 and s.factual_r2 == 1
    assert s.cere == pytest.approx(np.sqrt(10 / 4))
    assert s.cere_pct == pytest.approx(100 * np.sqrt(2.5) / 8)
    assert s.emissions_rmse == 2
    assert s.shock_attenuation_bias_pct == 50  # -2 predicted vs -4 true
    assert s.feedback_misattribution_error == 1  # (1+1+0+2)/4
    assert s.tail_p98_bias == pytest.approx(0.88)  # 10.88 - 10
    assert s.exceedance_day_bias == 1  # two days vs one
    assert s.regime_flip_sign_accuracy == pytest.approx(2 / 3)
    pred["baseline"] = 11.0
    pred["factual"] += 1
    s = evaluate_osse_counterfactual(b, pred, threshold=8)
    assert s.factual_r2 == pytest.approx(0.5)
    assert s.shock_attenuation_bias_pct == 25
    assert s.exceedance_day_bias == 0


def test_missing_predictions_are_never_filled_with_truth() -> None:
    b = _example()
    pred = b.obs_factual.rename(columns={"value": "observed"}).assign(normalised=8.0)
    s = evaluate_osse_counterfactual(b, pred.iloc[2:])
    assert s.n == 2
    for key in (
        "factual_r2",
        "regime_flip_sign_accuracy",
        "shock_attenuation_bias_pct",
        "feedback_misattribution_error",
        "exceedance_day_bias",
    ):
        assert np.isnan(getattr(s, key)) and key in s.unavailable
    with pytest.raises(DataError, match="finite"):
        evaluate_osse_counterfactual(b, pred.assign(normalised=np.nan))
    with pytest.raises(DataError, match="subset"):
        evaluate_osse_counterfactual(b, pred.shift(freq="1D"))
    with pytest.raises(DataError, match="Duplicate"):
        evaluate_osse_counterfactual(b, pd.concat([pred, pred]))
    with pytest.raises(DataError, match="keys"):
        replace(b, met_true=b.met_true.iloc[:-1])


@pytest.mark.parametrize("family", [F9, F10])
@pytest.mark.parametrize("fmt", ["csv", "parquet", "netcdf"])
def test_paired_disk_roundtrip(tmp_path: Path, family: str, fmt: str) -> None:
    if fmt == "parquet":
        pytest.importorskip("pyarrow")
    if fmt == "netcdf":
        pytest.importorskip("xarray")
    b = OSSEBundle.from_benchmark(make_synthetic_benchmark(family, n_days=15, missing_frac=0.1))
    dest = tmp_path / ("bundle.nc" if fmt == "netcdf" else "bundle")
    b.write(dest, format=fmt)
    after = OSSEBundle.read(dest)
    assert b.metadata == after.metadata
    for name in (
        "obs_factual",
        "truth_fixed_met",
        "truth_zero_feedback",
        "truth_emissions",
        "met_reanalysis",
        "met_true",
    ):
        pd.testing.assert_frame_equal(getattr(b, name), getattr(after, name), check_exact=True)


def test_optional_storage_is_lazy() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import normet as nm
assert nm.eval.OSSEBundle and nm.eval.OSSEMetrics
assert not {"xarray", "netCDF4", "h5py"}.intersection(sys.modules)
""",
        ],
        check=True,
    )


def test_matrix_registry_alias_cutoff_and_no_truth(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(registry, "_factories", registry._factories.copy())
    monkeypatch.setattr(registry, "_names", registry._names.copy())
    calls = []

    class Probe:
        name = "probe"

        def capabilities(self):
            return registry.EngineCapabilities()

        def fit(self, df, target, *, covariates, setting):
            assert set(df) == {"value", "date", "ws"} and covariates == ["ws"]
            assert setting == 3 and df.ws.max() == 2
            calls.append(df.date.max())
            return registry.EngineFit(df, df[target].mean())

        def intervene(self, fit, *, scale):
            assert fit.df.date.min() > calls[-1] and scale == 2
            return registry.CounterfactualResult(
                fit.df.set_index("date").assign(normalised=fit.model * scale, factual=fit.model)
            )

    registry.register_engine("probe", Probe, aliases=("external",))
    scores = nm.eval.benchmark_engines_matrix(
        _example(),
        ["external", "unknown"],
        train_fraction=0.5,
        fit_options={"external": {"setting": 3}},
        intervene_options={"external": {"scale": 2}},
    )
    assert len(calls) == 1
    assert scores.loc["external", "cere"] == 20
    assert scores.loc["external", "factual_r2"] == -4
    assert (
        scores.loc["unknown", "status"] == "unavailable"
        and "Unknown engine" in scores.loc["unknown", "reason"]
    )


def test_builtin_matrix() -> None:
    b = OSSEBundle.from_benchmark(make_synthetic_benchmark(F7, n_days=30, seed=12))
    scores = benchmark_engines_matrix(b, ["world_model", "exogenous_iv"], threshold=45)
    assert (scores.status == "completed").all(), scores.reason
    assert (scores.n == 432).all()
    assert np.isfinite(scores.loc["world_model", "factual_r2"])
    assert np.isfinite(scores.loc["exogenous_iv", "feedback_misattribution_error"])
    with pytest.raises(ConfigError, match="unrequested"):
        benchmark_engines_matrix(b, ["world_model"], fit_options={"xx": {}})


def test_tree_holdout_and_unsupported_options() -> None:
    pytest.importorskip("lightgbm")
    b = OSSEBundle.from_benchmark(make_synthetic_benchmark(F8, n_days=30, seed=12))
    cfg = dict(
        n_trials=1, cv_folds=2, nrounds=12, deterministic=True, cv_strategy="blocked", cv_embargo=2
    )
    scores = benchmark_engines_matrix(
        b,
        ["lightgbm", "world_model"],
        fit_options={"lightgbm": dict(model_config=cfg, n_cores=1), "world_model": {"bogus": True}},
        intervene_options={"lightgbm": dict(n_samples=5, n_cores=1, method="mc")},
    )
    assert np.isfinite(scores.loc["lightgbm", "factual_r2"])
    assert scores.loc["world_model", "status"] == "unavailable"
    assert "bogus" in scores.loc["world_model", "reason"]


def test_station_gaps_are_hours_and_neutral_probe_is_unlabelled() -> None:
    b = make_synthetic_benchmark(F10, n_days=20, missing_frac=0.1, missing_block_hours=12)
    outage = b.truth.missing_mask.unstack()
    assert not outage.iloc[:24].to_numpy().any()
    assert outage.sum().eq(48).all()
    assert outage.rolling(6).sum().max().eq(6).all()
    assert np.isfinite(b.truth.observed_complete).all()
    t = make_synthetic_benchmark(F9, event_reduction_pct=-100).truth
    assert t.loc[t.event_mask, "regime"].eq("neutral").all()
    assert t.loc[t.event_mask, "regime_sign"].eq(0).all()


@pytest.mark.parametrize(
    ("source", "ext", "time", "pollutant"),
    [
        ("WRF-Chem", "csv", "Times", "o3"),
        ("GEOS-Chem", "nc", "time", "SpeciesConcVV_O3"),
        ("CMAQ", "parquet", "TSTEP", "O3"),
    ],
)
def test_ctm_export_map(tmp_path: Path, source: str, ext: str, time: str, pollutant: str) -> None:
    # Co-located exports. Shared files deliberately contain extra fields.
    df = pd.DataFrame(
        {
            time: pd.date_range("2025-10-26", periods=2, freq="h").repeat(2),
            "station": ["001", "NA"] * 2,
            pollutant: [5.0, 6.0, 7.0, 8.0],
            "E_NO": [1.0, 2.0, 3.0, 4.0],
            "PBLH": [100.0, 200.0, 300.0, 400.0],
            "unused": -1.0,
        }
    )
    path = tmp_path / f"run.{ext}"
    if ext == "nc":
        pytest.importorskip("xarray")
        df.set_index([time, "station"]).to_xarray().to_netcdf(path)
    elif ext == "csv":
        df.to_csv(path, index=False, date_format="%Y-%m-%d_%H:%M:%S")
    else:
        pytest.importorskip("pyarrow")
        df.to_parquet(path, index=False)
    keys = {"date": time, "site": "station"}
    columns = {
        **{
            name: {**keys, "O3": pollutant}
            for name in ("obs_factual", "truth_fixed_met", "truth_zero_feedback")
        },
        "truth_emissions": {**keys, "emissions": "E_NO"},
        **{name: {**keys, "blh": "PBLH"} for name in ("met_reanalysis", "met_true")},
    }
    bundle = OSSEBundle.from_ctm_exports(
        dict.fromkeys(columns, path), columns=columns, metadata={"source": source, "target": "O3"}
    )
    assert bundle.obs_factual.index.get_level_values("site").tolist() == ["001", "NA"] * 2
    assert bundle.truth_fixed_met.O3.tolist() == [5.0, 6.0, 7.0, 8.0]
    assert bundle.met_true.columns.tolist() == ["blh"]
    assert bundle.truth_emissions.columns.tolist() == ["emissions"]


def test_dst_and_conflicting_fields_are_checked() -> None:
    b = _example()
    with pytest.raises(DataError, match="Reserved"):
        replace(b, met_reanalysis=b.met_reanalysis.assign(event_mask=0))
    with pytest.raises(DataError, match="regime_sign"):
        replace(b, truth_emissions=b.truth_emissions.assign(regime_sign=-2))
    with pytest.raises(DataError, match="binary"):
        replace(b, truth_emissions=b.truth_emissions.assign(event_mask=np.nan))
    dates = ["2026-10-25T01:00:00+01:00", "2026-10-25T01:00:00+00:00"]
    df = pd.DataFrame({"date": dates, "value": [4.0, 5.0]})
    paired = OSSEBundle(df, df, df, df, df.rename(columns={"value": "ws"}), df)
    assert paired.obs_factual.index.hour.tolist() == [0, 1]
    with pytest.raises(DataError, match="Duplicate"):
        replace(paired, met_true=df.assign(date=[dates[0], "2026-10-25T00:00:00Z"]))


def test_panel_site_days_exclude_incomplete_predictions_and_keep_strict_threshold() -> None:
    b = _example()
    tables = {
        key: pd.concat([frame.assign(site=site) for site in ["A", "B"]])
        for key, frame in vars(b).items()
        if key != "metadata"
    }
    panel = OSSEBundle(**tables)
    pred = panel.truth_fixed_met.rename(columns={"value": "normalised"})
    pred.loc[(slice(None), "A"), "normalised"] = 8.0
    pred.loc[(slice(None), "B"), "normalised"] = 9.0
    pred.iloc[-1, 0] = np.nan
    # At A, no predicted exceedance vs one true. At B, both exceed on
    # the first day and the second day is incomplete.
    scores = evaluate_osse_counterfactual(panel, pred, threshold=8)
    assert scores.n == 7 and scores.exceedance_day_bias == -1


def test_sparse_inverse_registry_split_and_multisite(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(registry, "_factories", registry._factories.copy())
    monkeypatch.setattr(registry, "_names", registry._names.copy())
    calls = []

    class Inverse:
        name = "inverse"

        def capabilities(self):
            return registry.EngineCapabilities(supports_sparse_shocks=True)

        def fit(self, df, target, *, covariates):
            assert set(df) == {"date", "set", target, *covariates}
            assert set(covariates) == set(b.met_reanalysis)
            assert df.set.tolist() == ["training"] * 120 + ["testing"] * 120
            calls.append(df.blh.to_numpy())
            return registry.EngineFit(df, df.value.iloc[:120].mean())

        def intervene(self, fit):
            return registry.CounterfactualResult(
                fit.df.set_index("date").assign(normalised=fit.model, factual=fit.model)
            )

    registry.register_engine("future_sparse", Inverse)
    b = OSSEBundle.from_benchmark(make_synthetic_benchmark(F10, n_days=10))
    matrix = benchmark_engines_matrix(b, ["future_sparse"], train_fraction=0.5)
    assert matrix.loc["future_sparse", "n"] == 6 * 120
    np.testing.assert_array_equal(np.column_stack(calls), b.met_reanalysis.blh.unstack())
    assert not np.allclose(np.column_stack(calls), b.met_true.blh.unstack())


def test_crossfit_scores_only_terminal_folds() -> None:
    pytest.importorskip("lightgbm")
    b = OSSEBundle.from_benchmark(make_synthetic_benchmark(F8, n_days=20))
    cfg = dict(n_trials=1, cv_folds=2, nrounds=6, deterministic=True, cv_embargo=2)
    opts = dict(
        train_fraction=0.5,
        fit_options={"crossfit": dict(model_config=cfg, n_splits=2, embargo=4, n_cores=1)},
        intervene_options={"crossfit": dict(n_samples=3, method="mc")},
    )
    first = benchmark_engines_matrix(b, ["crossfit", "dml"], **opts)
    assert first.loc["crossfit", "n"] == 240
    assert first.loc["dml", "status"] == "unavailable"
    changed = b.obs_factual.copy()
    changed.iloc[240:] += 1000
    second = benchmark_engines_matrix(replace(b, obs_factual=changed), ["crossfit"], **opts)
    assert first.loc["crossfit", "cere"] == second.loc["crossfit", "cere"]
    assert first.loc["crossfit", "factual_r2"] != second.loc["crossfit", "factual_r2"]


def test_unavailable_rows_keep_metric_columns_and_result_status() -> None:
    b = _example()
    scores = benchmark_engines_matrix(b, ["unknown"])
    assert scores.status.iloc[0] == "unavailable" and scores.n.iloc[0] == 0
    assert np.isnan(scores.cere.iloc[0])
    result = registry.CounterfactualResult(
        b.obs_factual.assign(normalised=7.0),
        metadata={"status": "unavailable", "reason": "no support"},
    )
    with pytest.raises(DataError, match="no support"):
        evaluate_osse_counterfactual(b, result)
    with pytest.raises(ConfigError, match="threshold"):
        benchmark_engines_matrix(b, ["unknown"], threshold=np.inf)
