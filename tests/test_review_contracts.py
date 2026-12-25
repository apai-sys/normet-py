"""Independent oracles for effect inference, weather pools, support and site completeness."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import normet as nm
from normet.analysis.diagnostics import support_audit


def _interval(pre, post, **kwargs):
    effect = np.r_[pre, post]
    dates = pd.date_range("2020-01-01", periods=len(effect), freq="D")
    return nm.conformal_effect_interval(
        pd.DataFrame({"effect": effect}, index=dates), str(dates[len(pre)].date()), **kwargs
    )


def test_noiseless_null_is_never_significant():
    r = _interval(np.zeros(70), np.zeros(30))
    assert r["p_value"] == 1
    assert r["low"] == r["high"] == r["att"] == 0


def test_unestimable_uncertainty_is_not_a_point_mass():
    for before, after in [([1], [2]), ([0], np.ones(50)), ([0, 1], [0, 1, 2])]:
        r = _interval(before, after)
        assert np.isfinite(r["att"])
        assert np.isnan([r["p_value"], r["low"], r["high"]]).all()
    r = _interval(np.arange(40), [2])
    assert r["low"] < r["att"] < r["high"]


def test_invalid_inference_input():
    with pytest.raises(ValueError, match="ci_level"):
        _interval(np.zeros(30), np.zeros(30), ci_level=1.1)
    with pytest.raises(ValueError, match="finite"):
        _interval(np.zeros(30), [np.inf, 1, 2, 3])


@pytest.fixture(scope="module")
def weather():
    rng = np.random.default_rng(11)
    n = 960
    ws = rng.gamma(2, 1.5, n)
    temp = 10 + 5 * np.sin(2 * np.pi * np.arange(n) / 24) + rng.normal(size=n)
    return pd.DataFrame(
        dict(
            date=pd.date_range("2023-01-01", periods=n, freq="h"),
            ws=ws,
            temp=temp,
            NO2=np.exp(3.4 - 0.12 * ws + 0.02 * temp + rng.normal(0, 0.08, n)),
        )
    )


def _run(df, **opts):
    return nm.do_all(df, "NO2", backend="world_model", covariates=["ws", "temp", "hour"], **opts)


@pytest.mark.parametrize("external", [False, True])
def test_world_condition_equals_an_explicit_pool(weather, external):
    pool = weather.iloc[:350][["ws", "temp"]] if external else weather
    out, model, _ = _run(
        weather, resample_df=pool if external else None, conditional_on={"ws": lambda w: w > 4}
    )
    expected = model.normalise(weather, paired=False, pool_df=pool[pool.ws > 4]).to_normet_frame()
    np.testing.assert_allclose(out.normalised, expected.normalised)
    assert not np.allclose(
        out.normalised,
        model.normalise(weather, paired=False, pool_df=pool).to_normet_frame().normalised,
    )
    with pytest.raises(nm.DataError, match="no rows|empty"):
        _run(weather, conditional_on={"ws": -1})


@pytest.mark.parametrize(
    "name,value",
    [
        ("stratify_by", "hour"),
        ("conditional_k", 5),
        ("method", "typo"),
        ("block_hours", 12),
        ("sampling", "balanced"),
        ("return_mc_se", True),
        ("aggregate", False),
        ("log_transform", True),
        ("control_variates", True),
        ("resample_pools", {}),
    ],
)
def test_unsupported_world_options_rejected_on_both_paths(weather, name, value):
    _, model, _ = _run(weather)
    with pytest.raises(nm.ConfigError, match=name):
        _run(weather, **{name: value})
    with pytest.raises(nm.ConfigError, match=name):
        nm.normalise(weather, model, **{name: value})


def test_world_time_split_is_honoured(weather):
    out, model, prep = _run(weather, split_method="ts", train_fraction=0.5, embargo=24)
    assert model.fit_metadata_["n_train"] == 456
    assert prep["set"].value_counts().to_dict() == {"training": 456, "testing": 480, "embargo": 24}
    assert len(out) == len(weather)


def test_world_crossfit_never_trains_on_the_held_block(weather):
    kwargs = dict(cross_fit=True, cv_folds=3, embargo=12, conditional_on={"ws": lambda w: w > 2})
    out, fit, prep = _run(weather, **kwargs)
    assert isinstance(fit, nm.CrossFitNormaliseResult)
    assert fit.n_splits == 3 and fit.embargo == 12
    assert [m.fit_metadata_["n_train"] for m in fit.fold_models] == [628, 616, 628]
    assert set(fit.oof_metrics.fold) == {"0", "1", "2", "all"}
    assert list(prep.fold.unique()) == [0, 1, 2]
    changed = weather.copy()
    changed.loc[308:651, "NO2"] += 100
    other, _, _ = _run(changed, **kwargs)
    pd.testing.assert_frame_equal(
        out.iloc[320:640][["normalised", "factual"]], other.iloc[320:640][["normalised", "factual"]]
    )
    assert out.index.is_unique and len(out) == 960


def test_support_requires_evidence(weather):
    for pool in [weather.iloc[:0], weather[["temp"]], weather.assign(ws=np.nan)]:
        result = support_audit(weather, pool, ["ws"])
        assert np.isnan(result["support_fraction"]) and np.isnan(result["extrapolation_rate"])
        assert result["status"] == "unavailable"
    partial = support_audit(weather, weather[["ws"]], ["ws", "temp"])
    assert partial["status"] == "partial" and partial["missing_cols"] == ["temp"]
    assert np.isnan(partial["support_fraction"]) and partial["per_col"] == {"ws": 1.0}
    incomplete = pd.DataFrame({"ws": [2, 3, np.nan], "temp": [np.nan, 4, 7]})
    sparse = support_audit(weather, incomplete, ["ws", "temp"])
    assert sparse["n_pool_complete"] == 1 and np.isnan(sparse["extrapolation_rate"])


class _Estimator:
    met_covariates = ["ws"]
    device = "cpu"
    context_length = 24

    def _load_pipeline(self):
        pass

    def _check_index(self, index):
        pass

    def deweather(self, x, *args, **kwargs):
        if x.ws.iloc[0] == 2:
            raise RuntimeError("station offline")
        return pd.DataFrame({"normalised": 1.0}, index=x.index)

    def normalise_in_context_multisite(self, sites, *args, **kwargs):
        from normet.foundation import ICNResult

        ones = pd.Series(1.0, index=sites["A"].index)
        spread = pd.DataFrame({"anchor": 0.0, "mc": 0.0}, index=ones.index)
        return {"A": ICNResult(ones, ones, ones * 0.0, spread, ones.astype(int))}


@pytest.mark.parametrize("method", ["deweather", "icn"])
def test_chronos_site_failures_are_accounted_for(weather, method):
    panel = pd.concat([weather.iloc[:96].assign(site=s, ws=i) for i, s in enumerate("AB", 1)])
    kw = dict(
        site_col="site",
        target="NO2",
        covariates=["ws"],
        backend="chronos",
        model_config={"estimator": _Estimator(), "method": method},
    )
    with pytest.raises(RuntimeError, match="station offline|B"):
        nm.do_all_multisite(panel, on_error="raise", **kw)
    out, models = nm.do_all_multisite(panel, return_models=True, **kw)
    assert set(out.site) == set(models) == {"A"}
    assert set(out.attrs["failed_sites"]) == {"B"}
    assert out.attrs["expected_sites"] == ["A", "B"]
    assert out.attrs["successful_sites"] == ["A"]


def test_replaying_a_split_uses_its_training_reference(weather):
    df = weather.sample(frac=1, random_state=67)
    kw = dict(split_method="ts", train_fraction=0.6, embargo=15)
    out, model, prep = _run(df, **kw)
    train = weather.iloc[:561]
    oracle = nm.fit_world_model(train, ["NO2"], ["ws", "temp"])
    expected = oracle.normalise(weather, paired=False, pool_df=train).to_normet_frame()
    np.testing.assert_allclose(out.normalised, expected.normalised, atol=1.0e-10)
    replay = nm.normalise(prep, model)
    np.testing.assert_allclose(replay.normalised, expected.normalised)
    with pytest.raises(nm.ConfigError, match="cross_fit"):
        _run(df, cross_fit=True, **kw)


def test_multispecies_crossfit_matches_independent_refit(weather):
    data = weather.assign(O3=50 - weather.NO2 * 0.35 + np.sin(np.arange(len(weather)))).set_index(
        "date"
    )
    pool = data.iloc[::9][["ws", "temp"]]
    out, fit, prep = nm.do_all(
        data,
        ["NO2", "O3"],
        backend="world_model",
        covariates=["ws", "temp"],
        cross_fit=True,
        cv_folds=4,
        embargo=5,
        resample_df=pool,
    )
    ref = nm.fit_world_model(data.iloc[245:], ["NO2", "O3"], ["ws", "temp"])
    expected = ref.normalise(data.iloc[:240], pool_df=pool, paired=False).to_normet_frame()
    for key in ("NO2", "O3"):
        np.testing.assert_allclose(
            out.iloc[:240][key + "_normalised"], expected[key + "_normalised"]
        )
    assert fit.oof_metrics.groupby("target").size().to_dict() == {"NO2": 5, "O3": 5}
    assert len(prep) == len(data)


def test_partial_support_is_visible_to_diagnostics(weather):
    norm = weather[["date", "NO2"]].rename(columns={"NO2": "observed"})
    norm["normalised"] = norm.observed + weather.ws
    diag = nm.diagnose_normalisation(
        norm,
        weather,
        met_cols=["ws", "temp"],
        resample_df=weather[["ws"]],
        nonlinear_mrf=False,
        audit_mediation=False,
        audit_eiv=False,
    )
    assert np.isnan(diag.support_fraction)
    assert diag.audit_status["support"] == "partial"
    assert any("temp" in warning for warning in diag.warnings)


def test_multisite_empty_is_not_success(weather):
    panel = pd.concat([weather.iloc[:20].assign(site=s) for s in ("A", "B")])

    def subset(df):
        return df.loc[df.site == "A"]

    result = nm.multisite_apply(panel, "site", subset, n_cores=1)
    assert result.attrs["successful_sites"] == ["A"]
    assert result.attrs["empty_sites"] == ["B"]
    with pytest.raises(RuntimeError, match="B"):
        nm.multisite_apply(panel, "site", subset, n_cores=1, on_error="raise")


@pytest.mark.parametrize("backend", ["world_model", "chronos"])
def test_decomposition_honours_error_policy(monkeypatch, weather, backend):
    import importlib

    from normet.pipeline.multisite import decompose_multisite

    def stub(df, **kw):
        if df.ws.iloc[0] == 2:
            raise RuntimeError("failed station")
        return df

    monkeypatch.setattr(importlib.import_module("normet.analysis.decomposition"), "decompose", stub)
    panel = pd.concat([weather.iloc[:20].assign(site=s, ws=i) for i, s in enumerate("AB", 1)])
    model = None
    if backend == "chronos":
        from normet.foundation import ChronosEstimator

        model = ChronosEstimator(device="cpu")
        model._pipeline = object()  # loaded, so that nothing is fetched
    kw = dict(target="NO2", covariates=["ws"], backend=backend, model=model)
    with pytest.raises(RuntimeError, match="failed station"):
        decompose_multisite(panel, "site", on_error="raise", **kw)
    out = decompose_multisite(panel, "site", on_error="warn", **kw)
    assert out.attrs["failed_sites"] == {"B": "failed station"}


def test_direction_support_is_invariant_across_north_and_time_gaps():
    pool = pd.DataFrame({"wd": [357, 359, 1, 3]})
    target = pd.DataFrame({"wd": [0, 180]}, index=pd.to_datetime(["2020-01-01", "2020-03-04"]))
    for angle in [0, 90, 225]:
        result = support_audit((target + angle) % 360, (pool + angle) % 360, ["wd"], k=1)
        assert result["support_fraction"] == 0.5
        assert result["extrapolation_rate"] == 0.5
    calm = pd.DataFrame({"ws": [0.0, 0.0], "wd": [np.nan, np.nan]})
    result = support_audit(calm, calm, ["ws", "wd"])
    assert result["status"] == "partial" and result["per_col"] == {"ws": 1.0}
    assert np.isnan(result["extrapolation_rate"])
