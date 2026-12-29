"""PR-07. Known interventions, finite distribution oracles and chronological holdouts."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import genpareto

import normet as nm
from normet.analysis import ClimatePenaltyResult, DistributionalTailResult
from normet.core.engine import CounterfactualResult, EngineFit, resolve_engine
from normet.core.epistemic import (
    DiagnosticSignals,
    evaluate_epistemic_audit,
    extract_diagnostic_signals,
)
from normet.core.exceptions import ConfigError, DataError
from normet.core.specs import ReferenceClimateSpec, TreeEngineSpec

DUAL = ReferenceClimateSpec(
    mode="dual_climate_penalty",
    static_window=("2000-01-01", "2000-12-31"),
    shifting_window_years=1,
)


class Response:
    """Known concentration response, used through the registered tree adapter."""

    backend = "flaml"
    feature_names_in_ = np.array(["temp", "trend"])
    feature_importances_ = np.ones(2)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (X.trend + 2 * X.temp).to_numpy()


def _fit(slope: float = 0.0, months: int = 60) -> EngineFit:
    t = np.arange(months) / 12
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2000", periods=months, freq="MS"),
            "trend": 30 + t * slope,
            "temp": 5 + 0.75 * t,
            "set": np.where(t < 1, "training", "testing"),
        }
    )
    frame["value"] = Response().predict(frame)
    return EngineFit(frame, Response(), ("NO2",), {"covariates": ["temp", "trend"]})


def _warnings(signals: DiagnosticSignals) -> set[str]:
    return {f.code for f in evaluate_epistemic_audit(signals).findings}


def test_pair_same_fit_and_recover_warming(monkeypatch: pytest.MonkeyPatch) -> None:
    fit = _fit()
    engine = resolve_engine("tree")
    intervene = type(engine).intervene
    calls = []

    def trace(self, block, **options):
        assert block.model is fit.model
        pool = options["resample_df"]
        assert pool.date.max() < block.df.date.min()
        calls.append((options["seed"], block.df.date.min(), pool.date.min()))
        return intervene(self, block, **options)

    monkeypatch.setattr(type(engine), "intervene", trace)
    # A complete balanced cycle integrates the twelve-month pools exactly.
    result = nm.decompose_climate_penalty(
        fit, DUAL, engine=engine, sampling="balanced", n_samples=12, n_boot=60
    )
    assert isinstance(result, ClimatePenaltyResult)
    assert len(calls) == 96
    for moving, static in zip(calls[::2], calls[1::2], strict=True):
        assert moving[:2] == static[:2]
        assert moving[2] == moving[1] - pd.DateOffset(years=1)
        assert static[2] == pd.Timestamp("2000-01-01")
    frame = result.df
    np.testing.assert_allclose(frame.emission_static, 40 + 1.5 * 5.5 / 12)
    np.testing.assert_allclose(frame.climate_penalty, 1.5 * np.arange(48) / 12, atol=1e-12)
    np.testing.assert_array_equal(
        frame.climate_penalty, frame.emission_shifting - frame.emission_static
    )
    for name in ("theil_sen", "hac_slope", "ci_low", "ci_high"):
        np.testing.assert_allclose(result.trends[name], [0, 1.5, 1.5], atol=1e-12)
    assert result.trends.hac_se.max() < 1e-12
    np.testing.assert_allclose(result.bands.climate_penalty_low, frame.climate_penalty, atol=1e-12)
    assert result.climate_offset_ratio is None
    assert "W_CLIMATE_PENALTY_DOMINANT" in _warnings(extract_diagnostic_signals(result))


def test_offset_reproducibility_and_no_future_weather() -> None:
    fit = _fit(slope=-1)
    fit.df.loc[23, "temp"] += 0.5  # nonzero residuals for the paired bootstrap
    opts = dict(n_samples=41, n_boot=90, seed=22, block_length=4)
    result = nm.decompose_climate_penalty(fit, DUAL, **opts)
    repeat = nm.decompose_climate_penalty(fit, DUAL, **opts)
    pd.testing.assert_frame_equal(result.bands, repeat.bands)
    assert result.climate_offset_ratio == pytest.approx(1.5, abs=0.08)
    assert (result.bands.climate_penalty_high > result.bands.climate_penalty_low).all()
    altered = fit.df.copy()
    altered.loc[36:, "temp"] += 100
    changed = nm.decompose_climate_penalty(replace(fit, df=altered), DUAL, **opts)
    np.testing.assert_array_equal(
        changed.df.climate_penalty.iloc[:25], result.df.climate_penalty.iloc[:25]
    )
    assert changed.df.climate_penalty.iloc[-1] > 180
    assert result.df.climate_penalty.iloc[0] == 0  # identical pools and common random numbers


def test_external_pool_strata_and_insufficient_months() -> None:
    fit = _fit(months=14)
    external = fit.df.iloc[:12].copy()
    spec = replace(DUAL, static_window=None, static_pool="history", stratify_by="month")
    with pytest.raises(ConfigError, match="static_pool"):
        nm.decompose_climate_penalty(fit, spec)
    with pytest.raises(ConfigError, match="strata"):
        nm.decompose_climate_penalty(fit, spec, resample_pools={"history": external.iloc[1:]})
    result = nm.decompose_climate_penalty(
        fit, spec, resample_pools={"history": external}, n_samples=2
    )
    assert result.metadata["status"] == "unavailable"
    assert result.climate_penalty_dominant is None
    np.testing.assert_allclose(result.df.climate_penalty, 0)
    with pytest.raises(ConfigError, match="conditional_k"):
        nm.decompose_climate_penalty(fit, replace(DUAL, conditional_k=2))


@pytest.mark.parametrize(
    "options",
    [
        dict(n_samples=0),
        dict(n_boot=True),
        dict(confidence_level=1),
        dict(block_length=8),
        dict(variables_resample=["value"]),
        dict(variables_resample=["trend"]),
        dict(variables_resample=[]),
    ],
)
def test_bad_penalty_design(options) -> None:
    with pytest.raises(ConfigError):
        nm.decompose_climate_penalty(_fit(months=18), DUAL, **options)


def test_incompatible_fit_and_split() -> None:
    fit = _fit()
    fit.df.loc[20, "set"] = "training"
    with pytest.raises(ConfigError, match="testing block"):
        nm.decompose_climate_penalty(fit, DUAL)
    with pytest.raises(ConfigError, match="fitted"):
        nm.decompose_climate_penalty(replace(fit, model=None), DUAL, engine="dml")
    with pytest.raises(ConfigError, match="dual"):
        nm.decompose_climate_penalty(fit, ReferenceClimateSpec())
    with pytest.raises(DataError, match="unique"):
        nm.decompose_climate_penalty(replace(fit, df=fit.df.iloc[::-1]), DUAL)


def test_pipeline_chronological_fit_and_reference_routing() -> None:
    pytest.importorskip("lightgbm")
    df = _fit(months=60).df.drop(columns="set")
    options = dict(
        covariates=["temp", "trend"],
        variables_resample=["temp"],
        n_cores=1,
        train_fraction=0.8,
        embargo=1,
        sampling="balanced",
        engine_spec=TreeEngineSpec(
            backend="lightgbm",
            n_samples=12,
            model_config={"n_trials": 1, "nrounds": 4, "cv_folds": 2, "cv_embargo": 1},
        ),
    )
    dual, model, prepared = nm.do_all(df, "value", climate_spec=DUAL, **options)
    assert prepared.loc[prepared.set == "training", "date"].max() < dual.index.min()
    assert (prepared.set == "embargo").sum() == 1
    assert model is not None
    assert len(dual) == 12 and "paired" in dual
    assert "trends" in dual.attrs["climate_penalty"]
    assert dual.attrs["climate_penalty"]["n_months"] == 12
    signals = extract_diagnostic_signals(dual)
    assert (
        signals.climate_penalty_dominant
        is dual.attrs["climate_penalty"]["climate_penalty_dominant"]
    )
    assert signals == extract_diagnostic_signals(dual.attrs)
    external = replace(DUAL, static_window=None, static_pool="baseline")
    named, _, _ = nm.do_all(
        df, "value", climate_spec=external, resample_pools={"baseline": df.iloc[:12]}, **options
    )
    np.testing.assert_array_equal(dual.emission_static, named.emission_static)
    shifting = ReferenceClimateSpec(mode="shifting_climatology", shifting_window_years=1)
    mov, _, _ = nm.do_all(df, "value", climate_spec=shifting, **options)
    assert "climate_penalty" not in mov
    np.testing.assert_allclose(mov.normalised, dual.emission_shifting)
    np.testing.assert_allclose(dual.climate_penalty, dual.normalised - dual.emission_static)


@pytest.mark.parametrize(
    "options",
    [
        dict(cross_fit=True),
        dict(split_method="random"),
        dict(backend="world_model"),
        dict(aggregate=False),
        dict(impute="time_interp"),
        dict(method="exact"),
        dict(conditional_on={"temp": 3}),
        dict(memory_save=True),
        dict(log_transform=True, back_transform="smearing"),
        dict(back_transform="arithmetic"),
        dict(variables_resample=[]),
        dict(model_config={"cv_strategy": "random"}),
    ],
)
def test_reject_before_training(options) -> None:
    with pytest.raises(ConfigError):
        nm.do_all(_fit().df, "value", climate_spec=DUAL, covariates=["temp"], **options)


def test_multiplicative_spread_detects_rising_tail_despite_falling_mean() -> None:
    days = pd.date_range("2018-01-01", "2022-12-31")
    t = days.year.to_numpy() - 2018
    # Equal-weight lognormal quantile grid. The weather mean falls on every date.
    from scipy.stats import norm

    z = norm.ppf((np.arange(1000) + 0.5) / 1000)[:, None]
    scale = 0.1 + 0.15 * t
    draws = (30 - 2 * t) * np.exp(scale * z - 0.5 * scale**2)
    cf = CounterfactualResult(
        pd.DataFrame({"normalised": draws.mean(axis=0)}, index=days), species=("NO2",), draws=draws
    )
    result = nm.normalise_distributional_tails(cf)
    assert isinstance(result, DistributionalTailResult)
    assert result.df["mean"].is_monotonic_decreasing
    assert result.df.p98.is_monotonic_increasing
    assert result.df.p98.iloc[-1] > 2 * cf.df.normalised.iloc[-1]
    np.testing.assert_allclose(result.df.p98, draws[979, np.unique(t, return_index=True)[1]])
    assert "W_TAIL_MEAN_DIVERGENCE" in _warnings(extract_diagnostic_signals(result))
    assert extract_diagnostic_signals(result.df).tail_mean_divergence
    assert extract_diagnostic_signals(distributional_tails=result.df).tail_mean_divergence
    with pytest.raises(ConfigError, match="raw draws"):
        nm.normalise_distributional_tails(replace(cf, draws=None))


def test_conditional_distributions_mixture_vs_wasserstein() -> None:
    days = pd.date_range("2022-01-01", periods=2)
    # Two weather paths, two conditional replicates and two dates.
    draws = np.array([[[0, 10], [20, 30]], [[90, 80], [70, 60]]])
    mix = nm.normalise_distributional_tails(draws, dates=days, threshold=50)
    w2 = nm.normalise_distributional_tails(
        draws, dates=days, threshold=50, tail_method="wasserstein_barycenter"
    )
    cols = ["p50", "p90", "p95", "p98", "p99", "exceedance_probability", "expected_exceedance_days"]
    np.testing.assert_allclose(mix.df.loc[2022, cols], [30, 90, 90, 90, 90, 0.5, 1])
    # Sorted barycenter support is [30,40,50,60], with a strict exceedance at 60 only.
    np.testing.assert_allclose(w2.df.loc[2022, cols], [40, 60, 60, 60, 60, 0.25, 0.5])
    assert w2.df.loc[2022, "mean"] == mix.df.loc[2022, "mean"] == 45


def test_pot_numerical_oracle_and_temporal_isolation() -> None:
    days = pd.date_range("2018", "2020-12-31")
    data = np.random.default_rng(91).exponential(10, size=(10, len(days)))
    data[:, days == "2020-01-01"] = 1e6  # embargo
    opts = dict(dates=days, threshold=30, calibration_end="2019-12-31", tail_method="pot_gpd")
    res = nm.normalise_distributional_tails(data, **opts)
    training = data[:, days.year < 2020].ravel()
    cutoff = np.sort(training)[6569]
    shape, _, scale = genpareto.fit(training[training > cutoff] - cutoff, floc=0)
    evaluation = data[:, days > "2020-01-01"].ravel()
    mass = (evaluation > cutoff).mean()
    probability = mass * genpareto.sf(30 - cutoff, shape, scale=scale)
    row = res.df.loc[2020]
    assert row.n_days == 365
    assert row.p99 == pytest.approx(cutoff + genpareto.ppf(1 - 0.01 / mass, shape, scale=scale))
    assert row.p50 == pytest.approx(np.sort(evaluation)[len(evaluation) // 2 - 1])
    assert row.exceedance_probability == pytest.approx(probability)
    assert row.expected_exceedance_days == pytest.approx(probability * 365)
    data[:, days.year == 2020] *= 1.5
    changed = nm.normalise_distributional_tails(data, **opts)
    assert changed.metadata["shape"] == res.metadata["shape"]
    assert changed.metadata["scale"] == res.metadata["scale"]
    assert changed.df.loc[2020, "p99"] > row.p99


@pytest.mark.parametrize(
    ("name", "limit"),
    [("PM2.5", 15), ("pm10", 45), ("O3", 100), ("NO2", 25), ("SO2", 40), ("CO", 4)],
)
def test_who_levels_ties_and_seasons(name, limit) -> None:
    days = pd.DatetimeIndex(["2021-12-31", "2022-01-01", "2022-02-01", "2022-03-01"])
    values = np.array([[limit, limit + 1, limit + 1, 0], [0, 0, limit + 1, limit]])
    out = nm.normalise_distributional_tails(values, dates=days, pollutant=name, period="season")
    assert out.threshold == limit
    assert out.df.loc[(2022, "DJF"), "exceedance_probability"] == 0.5
    assert out.df.loc[(2022, "DJF"), "expected_exceedance_days"] == 1.5
    assert out.df.loc[(2022, "MAM"), "expected_exceedance_days"] == 0


def test_hourly_exceedances_count_days_per_path() -> None:
    hours = pd.date_range("2022-01-01", periods=48, freq="h")
    values = np.zeros((2, 48))
    values[0, :12] = 32
    values[1, 24:] = 15
    out = nm.normalise_distributional_tails(values, dates=hours, pollutant="PM25")
    assert out.df.loc[2022, "n_days"] == 2
    assert out.df.loc[2022, "expected_exceedance_days"] == 0.5
    assert out.metadata["n_days_dropped_incomplete"] == 0

    # Default 75% capture (min_hours_per_day=18) retains a 23-hour day and drops a 12-hour day.
    near_full = nm.normalise_distributional_tails(values[:, :-1], dates=hours[:-1], threshold=15)
    assert near_full.df.loc[2022, "n_days"] == 2
    assert near_full.metadata["n_days_dropped_incomplete"] == 0

    half_second = nm.normalise_distributional_tails(values[:, :36], dates=hours[:36], threshold=15)
    assert half_second.df.loc[2022, "n_days"] == 1
    assert half_second.metadata["n_days_dropped_incomplete"] == 1

    # Strict 24-hour completeness drops the 23-hour day, and fails if no valid days remain.
    strict = nm.normalise_distributional_tails(
        values[:, :-1], dates=hours[:-1], threshold=15, min_hours_per_day=24
    )
    assert strict.df.loc[2022, "n_days"] == 1
    assert strict.metadata["n_days_dropped_incomplete"] == 1
    with pytest.raises(DataError, match="min_hours_per_day"):
        nm.normalise_distributional_tails(
            values[:, :23], dates=hours[:23], threshold=15, min_hours_per_day=24
        )
    half_hour = pd.date_range("2022-01-01", periods=48, freq="30min")
    with pytest.raises(DataError, match="whole-hour"):
        nm.normalise_distributional_tails(values, dates=half_hour, threshold=15)
    with pytest.raises(ConfigError, match="min_hours_per_day"):
        nm.normalise_distributional_tails(values, dates=hours, threshold=15, min_hours_per_day=25)
    with pytest.raises(ConfigError, match="8-hour"):
        nm.normalise_distributional_tails(values, dates=hours, pollutant="O3")


def test_real_my1_hourly_with_missing_hours_runs_out_of_the_box() -> None:
    my1 = nm.datasets.load_my1()
    idx = pd.DatetimeIndex(my1["date"])
    obs = my1["NO2"].to_numpy(dtype=float)
    draws = np.stack([obs * 0.9, obs, obs * 1.1], axis=0)
    cf = CounterfactualResult(
        pd.DataFrame({"normalised": draws.mean(axis=0)}, index=idx),
        species=("NO2",),
        draws=draws,
    )
    for method in ("mixture_quantile", "wasserstein_barycenter"):
        res = nm.normalise_distributional_tails(cf, tail_method=method, threshold="WHO2021")
        assert res.threshold == 25.0
        assert res.metadata["n_days_retained"] == 242
        assert res.metadata["n_days_dropped_incomplete"] == 2
        row = res.df.loc[2020]
        assert row["n_days"] == 242
        assert np.isfinite(row["p98"]) and row["p98"] >= row["p50"] > 0
        assert 0.0 <= row["exceedance_probability"] <= 1.0


def test_dst_spring_and_autumn_hourly_days_are_handled_cleanly() -> None:
    spring = pd.date_range("2024-03-30", periods=71, freq="h", tz="Europe/London")
    autumn = pd.date_range("2024-10-26", periods=73, freq="h", tz="Europe/London")
    for hours in (spring, autumn):
        draws = np.full((2, len(hours)), 20.0)
        res = nm.normalise_distributional_tails(draws, dates=hours, pollutant="NO2")
        assert res.metadata["n_days_retained"] == 3
        assert res.metadata["n_days_dropped_incomplete"] == 0
        assert res.df.loc[2024, "mean"] == pytest.approx(20.0)


@pytest.mark.parametrize(
    "options",
    [
        dict(tail_method="other"),
        dict(period="day"),
        dict(pot_quantile=0.7),
        dict(tail_method="pot_gpd"),
        dict(tail_method="pot_gpd", calibration_end="2023"),
        dict(threshold=True),
        dict(threshold="WHO2021", pollutant="unknown"),
    ],
)
def test_tail_options_are_strict(options) -> None:
    with pytest.raises(ConfigError):
        nm.normalise_distributional_tails(
            np.ones((3, 4)), dates=pd.date_range("2021", periods=4), **{"threshold": 5, **options}
        )


def test_diagnostics_round_trip_and_combined_warning() -> None:
    signals = extract_diagnostic_signals(
        climate_penalty={"climate_offset_ratio": 1},
        distributional_tails={"tail_mean_divergence": True},
        test_r2=0.8,
    )
    assert _warnings(DiagnosticSignals.from_dict(signals.to_dict())) == {
        "W_CLIMATE_PENALTY_DOMINANT",
        "W_TAIL_MEAN_DIVERGENCE",
    }
    assert not _warnings(
        DiagnosticSignals(test_r2=0.8, climate_offset_ratio=0.9, tail_mean_divergence=False)
    )


def test_gaps_keep_calendar_hac_lags() -> None:
    fit = _fit(months=45)
    fit.df.loc[20, "temp"] += 2
    fit = replace(fit, df=fit.df.drop(index=[13, 27, 28]))
    out = nm.decompose_climate_penalty(fit, DUAL, n_samples=11, n_boot=40)
    assert out.metadata["missing_months"] == 3
    months = np.asarray(out.df.index.year * 12 + out.df.index.month)
    design = np.column_stack([np.ones(len(months)), (months - months[0]) / 12])
    y = out.df.climate_penalty.to_numpy()
    beta = np.linalg.lstsq(design, y, rcond=None)[0]
    residual = y - design @ beta
    row = out.trends.loc["climate_penalty"]
    lags = np.abs(months[:, None] - months)
    omega = np.outer(residual, residual) * np.maximum(0, 1 - lags / (1 + row.hac_lags))
    inverse = np.linalg.pinv(design)
    variance = inverse @ omega @ inverse.T * len(y) / (len(y) - 2)
    assert row.hac_slope == pytest.approx(beta[1])
    assert row.hac_se == pytest.approx(variance[1, 1] ** 0.5)


def test_unsupported_conditioning_never_broadens_a_pool() -> None:
    fit = _fit(months=18)
    fit.df["control"] = np.arange(18)
    fit = replace(fit, options={"covariates": ["temp", "trend", "control"]})
    spec = replace(DUAL, stratify_by="month", conditional_k=2)
    with pytest.raises(ConfigError, match="support"):
        nm.decompose_climate_penalty(fit, spec, variables_resample=["temp"])
    fit.df.loc[1, "control"] = np.nan
    with pytest.raises(DataError, match="stratify_by"):
        nm.decompose_climate_penalty(
            fit, replace(DUAL, stratify_by="control"), variables_resample=["temp"]
        )


def test_changing_cutoff_or_time_zone_cannot_silently_change_support() -> None:
    fit = _fit(months=18)
    future = replace(DUAL, static_window=("2000-02-01", "2003-01-01"))
    with pytest.raises(ConfigError, match="eligible"):
        nm.decompose_climate_penalty(fit, future)
    aware = fit.df.iloc[:12].copy()
    aware["date"] = aware.date.dt.tz_localize("UTC")
    with pytest.raises(ConfigError, match="time zone"):
        nm.decompose_climate_penalty(
            fit,
            replace(DUAL, static_window=None, static_pool="other"),
            resample_pools={"other": aware},
        )


def test_who_species_guard_and_index_only_draw_bank() -> None:
    days = pd.date_range("2021", periods=10)
    draws = np.full((2, len(days)), 20.0)
    cf = CounterfactualResult(pd.DataFrame(index=days), ("NO2",), draws=draws)
    assert nm.normalise_distributional_tails(cf).threshold == 25
    with pytest.raises(ConfigError, match="conflicts"):
        nm.normalise_distributional_tails(cf, pollutant="PM2.5")
    anonymous = replace(cf, species=("value",))
    assert nm.normalise_distributional_tails(anonymous, pollutant="PM2.5").threshold == 15
    with pytest.raises(DataError, match="finite draws"):
        nm.normalise_distributional_tails(replace(cf, draws=draws.T))
    with pytest.raises(DataError, match="increasing"):
        nm.normalise_distributional_tails(draws, dates=days[::-1], threshold=15)


def test_pot_requires_date_boundary_and_identifiable_excesses() -> None:
    days = pd.date_range("2021", periods=180)
    draws = np.ones((4, len(days)))
    options = dict(dates=days, tail_method="pot_gpd", threshold=6)
    with pytest.raises(ConfigError, match="ISO date"):
        nm.normalise_distributional_tails(draws, calibration_end="2021-04-01T04:00:00", **options)
    with pytest.raises(DataError, match="calibration exceedances"):
        nm.normalise_distributional_tails(draws, calibration_end="2021-04-01", **options)
    draws[:, :90] = np.random.default_rng(7).exponential(10, size=(4, 90))
    with pytest.raises(DataError, match="P99"):
        nm.normalise_distributional_tails(draws, calibration_end="2021-04-01", **options)


def test_exact_ties_and_roundoff_do_not_trigger_warnings() -> None:
    days = pd.date_range("2020", periods=50).append(pd.date_range("2021", periods=50))
    w2 = nm.normalise_distributional_tails(
        np.full((3, 100), 0.1), dates=days, tail_method="wasserstein_barycenter", threshold=0.1
    )
    assert (w2.df.expected_exceedance_days == 0).all()
    # Equal means up to rounding, but larger spread in the second year.
    draws = np.full((1, 100), 0.1)
    draws[0, 50:75] = 0.0
    draws[0, 75:] = 0.2
    result = nm.normalise_distributional_tails(draws, dates=days, threshold=1)
    assert result.df.p98.iloc[1] > result.df.p98.iloc[0]
    assert result.tail_mean_divergence is False
