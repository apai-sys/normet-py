"""Blind step recovery, temporal isolation and exact integration for PR-08."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binomtest
from sklearn.ensemble import RandomForestRegressor

import normet as nm
from normet.core.engine import CounterfactualEngine, CounterfactualResult, resolve_engine
from normet.model.engines import engine_for
from normet.world_model.shock_ssm import _admm

MET = ["ws", "temp"]
WEEK = 7 * 24


def _record(seed=0, *, shock=True, n=1800):
    """A log-linear response, autocorrelated errors and a stagnant week even under H0."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    start = n // 2 + 13
    stop = start + WEEK
    date = pd.date_range("2020-02-01", periods=n, freq="h")
    ws = np.maximum(0.15, rng.normal(3, 1, n))
    ws[start:stop] = rng.uniform(0.3, 1, WEEK)
    temp = 10 + 5 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 2, n)
    calendar = 0.1 * np.sin(2 * np.pi * date.hour.to_numpy() / 24) + 0.001 * t / 24
    noise = rng.normal(0, 0.045, n)
    for i in range(1, n):
        noise[i] += 0.4 * noise[i - 1]
    y = np.exp(3.5 - 0.12 * ws + 0.012 * temp + calendar + noise)
    if shock:
        y[start:stop] *= 0.6
    return pd.DataFrame(dict(date=date, ws=ws, temp=temp, NO2=y)), start, stop


def _change(x):
    return x[WEEK:].mean() / x[:WEEK].mean() - 1


def _trees(df, start, stop):
    """Same embargoed training prefix and exact joint pool, with and without residuals."""
    t = np.arange(len(df))
    x = np.column_stack([t, t % 24, t % WEEK, df.ws, df.temp])
    n = 2 * WEEK
    rf = RandomForestRegressor(n_estimators=64, min_samples_leaf=3, random_state=42, n_jobs=1).fit(
        x[:n], df.NO2.iloc[:n]
    )
    test = x[start - WEEK : stop]
    scenarios = np.repeat(test, n, axis=0)
    scenarios[:, 3:] = np.tile(x[:n, 3:], (len(test), 1))
    standard = rf.predict(scenarios).reshape(-1, n).mean(axis=1)
    paired = standard + df.NO2.to_numpy()[start - WEEK : stop] - rf.predict(test)
    return _change(standard), _change(paired)


def test_blind_week_at_stagnation_beats_standard_and_paired_trees():
    errors = []
    covered = 0
    for seed in range(12):
        df, start, stop = _record(seed)
        result = nm.ShockSSMWorldModel().fit(df, "NO2", MET).normalise()
        assert len(result.events) == 1
        event = result.events.iloc[0]
        assert (event.start, event.end) == (df.date[start], df.date[stop - 1])
        assert not event.right_censored and event.as_of == df.date.iloc[-1]
        assert event.relative_low < event.relative_change < event.relative_high < 0
        covered += int(event.relative_low <= -0.40 <= event.relative_high)
        assert np.expm1(event.amplitude) == pytest.approx(event.relative_change)
        assert abs(event.relative_change + 0.40) / 0.40 < 0.10
        estimate = _change(result.df.normalised.to_numpy()[start - WEEK : stop])
        assert abs(estimate + 0.40) / 0.40 < 0.10
        errors.append(np.abs(np.array([estimate, *_trees(df, start, stop)]) + 0.40))

    # Guard against severe undercoverage from freezing the weather head.
    # This small fixture cannot establish nominal 95% coverage.
    assert covered >= 10
    # Each independent simulation contributes one paired comparison.
    ssm, standard, paired = np.array(errors).T
    for other in (standard, paired):
        wins = int(np.sum(ssm < other))
        assert binomtest(wins, len(ssm), alternative="greater").pvalue < 0.05
        assert ssm.mean() < 0.5 * other.mean()


def test_stagnation_without_shock_has_few_false_positives():
    false_positives = 0
    for seed in range(20):
        df, _, _ = _record(seed, shock=False)
        result = nm.ShockSSMWorldModel().fit(df, "NO2", MET).normalise()
        false_positives += int(not result.events.empty)
    assert false_positives <= 1


def test_future_cannot_change_calibration_or_any_prior_forward_estimate():
    df, start, _ = _record(n=960)
    config = nm.ShockSSMConfig(train_size=240, embargo=8)
    model = nm.ShockSSMWorldModel(config).fit(df, "NO2", MET)
    original = model.normalise()
    assert original.metadata["train_end"] == df.date[239]
    assert original.metadata["evaluation_start"] == df.date[248]
    assert original.metadata["penalty_selection"] == "ebic"
    assert original.df.normalised.iloc[:248].isna().all()
    assert original.df.normalised.iloc[248:].notna().all()
    cutoff = start + 75
    changed = df.copy()
    changed.loc[cutoff:, "NO2"] *= 3
    changed.loc[cutoff:, "ws"] += 2
    other = nm.ShockSSMWorldModel(config).fit(changed, "NO2", MET).normalise()
    assert original.metadata == other.metadata
    pd.testing.assert_frame_equal(
        original.df.iloc[:cutoff], other.df.iloc[:cutoff], check_exact=True
    )
    # As-of retrospective inversion can be repeated without the unseen suffix.
    prefix = model.normalise(df.iloc[:cutoff])
    pd.testing.assert_frame_equal(prefix.df, original.df.iloc[:cutoff], atol=1e-12, rtol=0)
    assert prefix.events.iloc[0].right_censored
    assert prefix.events.iloc[0].as_of == df.date[cutoff - 1]
    with pytest.raises(nm.DataError, match="reference"):
        model.normalise(pool_df=df.iloc[200:241])


def test_dual_admm_satisfies_primal_stationarity_and_tv_subgradient():
    n = 77
    r = np.random.default_rng(9).normal(0, 0.03, (n, 2))
    r[21:46, 0] -= 0.8
    d1 = np.diff(np.eye(n), axis=0)
    d2 = np.diff(d1, axis=0)
    trend, shock = _admm(r, 0.1, 100)
    eta = r - trend - shock
    np.testing.assert_allclose(eta, 200 * d2.T @ d2 @ trend, atol=1e-5)
    q = -eta.cumsum(axis=0)[:-1]
    assert np.max(np.abs(q)) <= 0.100001
    assert np.any(shock[:, 0])
    np.testing.assert_allclose(q * (d1 @ shock), 0.1 * np.abs(d1 @ shock), atol=1e-6)
    np.testing.assert_allclose(d1.T @ q, eta, atol=1e-10)


def test_protocol_exact_joint_pool_and_state_closure():
    df, _, _ = _record(n=720)
    engine = resolve_engine("shock_ssm")
    assert isinstance(engine, CounterfactualEngine)
    caps = engine.capabilities()
    assert caps.supports_sparse_shocks and caps.supports_paired and caps.supports_exact_integration
    assert not (caps.supports_multivariate or caps.supports_quantiles)
    fit = engine.fit(df, "NO2", covariates=[*MET, "hour"], model_config={"rounds": 2}, seed=81)
    assert engine_for(model=fit.model).name == "shock_ssm"
    assert isinstance(fit.model, nm.ShockSSMWorldModel)
    pool = df.iloc[[15, 77, 128]]
    result = engine.intervene(fit, method="exact", variables_resample=MET, resample_df=pool)
    assert isinstance(result, CounterfactualResult)
    assert result.species == ("NO2",)
    native = fit.model.normalise(pool_df=pool)
    assert isinstance(native, nm.ShockSSMResult)
    pd.testing.assert_frame_equal(result.to_normet_frame(), native.to_normet_frame())
    pd.testing.assert_frame_equal(result.metadata["events"], native.events)
    s = result.metadata["states"]
    np.testing.assert_allclose(s.trend + s.shock + s.calendar + s.weather + s.eta, np.log(df.NO2))
    phi = result.metadata["phi"]
    assert 0.1 < phi < 0.7
    np.testing.assert_allclose(s.innovation, s.eta - phi * s.eta.shift(1, fill_value=0))
    # Enumerate on the concentration scale, retaining dependence between ws and temp.
    expected = np.mean(np.exp(s.weather.iloc[pool.index]))
    test = result.df.iloc[337:]
    np.testing.assert_allclose(test.paired, test.observed / np.exp(s.weather.iloc[337:]) * expected)
    np.testing.assert_allclose(
        test.normalised, test.factual / np.exp(s.weather.iloc[337:]) * expected
    )
    unpaired = engine.intervene(fit, paired=False, pool_df=pool)
    pd.testing.assert_frame_equal(unpaired.df, result.df.drop(columns="paired"))


def test_identity_scale_labelled_split_and_noiseless_week():
    df, start, stop = _record(n=720)
    df["set"] = np.where(np.arange(len(df)) < 250, "training", "testing")
    df["NO2"] = 14 - 2 * df.ws
    df.loc[start : stop - 1, "NO2"] -= 7
    cfg = nm.ShockSSMConfig(transform="identity", lambda_1=0.5, lambda_2=1e5)
    result = nm.ShockSSMWorldModel(cfg).fit(df.set_index("date"), "NO2", MET).normalise()
    assert result.metadata["penalty_selection"] == "fixed"
    assert result.metadata["train_end"] == df.date[249]
    assert len(result.events) == 1
    assert result.events.iloc[0].amplitude == pytest.approx(-7, abs=1e-6)
    assert "relative_change" not in result.events
    with pytest.raises(nm.ConfigError, match="conflicts"):
        nm.ShockSSMWorldModel(replace(cfg, train_size=251)).fit(df, "NO2", MET)


@pytest.mark.parametrize(
    "kw",
    [
        {"lambda_1": -1},
        {"lambda_2": np.inf},
        {"rounds": 4},
        {"train_size": True},
        {"n_boot": 0},
        {"transform": "auto"},
        {"met_head": "mlp"},
        {"allow_gaps": "yes"},
        {"block_length": 0},
        {"embargo": -1},
    ],
)
def test_invalid_config(kw):
    with pytest.raises(nm.ConfigError):
        nm.ShockSSMConfig(**kw)


def test_no_silent_fallback_or_irregular_input():
    engine = resolve_engine("shock_ssm")
    df, _, _ = _record(n=720)
    cfg = nm.ShockSSMConfig()
    for kw in (
        {"freeze_at": df.date[50]},
        {"model_config": {"unsupported": 1}},
        {"config": cfg, "seed": 0},
        {"variables_resample": ["temp"]},
    ):
        with pytest.raises(nm.ConfigError):
            engine.fit(df, "NO2", covariates=MET, **kw)
    for cols in (["NO2"], [], ["ws", "ws"], ["ws", "missing"]):
        with pytest.raises(nm.ConfigError):
            engine.fit(df, "NO2", covariates=cols)
    with pytest.raises(nm.ConfigError, match="single"):
        engine.fit(df, ["NO2", "NO"], covariates=MET)
    fit = engine.fit(df, "NO2", covariates=MET, config=cfg)
    for kw in (
        {"paired": "additive"},
        {"method": "mc"},
        {"quantiles": [0.95]},
        {"n_samples": 5},
        {"resample_df": df, "pool_df": df},
        {"variables_resample": []},
    ):
        with pytest.raises(nm.ConfigError):
            engine.intervene(fit, **kw)
    irregular = df.copy()
    irregular.loc[25, "date"] = irregular.loc[25, "date"] + pd.Timedelta(minutes=17)
    for bad in (
        df.iloc[::-1],
        irregular,
        df.assign(NO2=0),
        df.assign(temp=np.inf),
        df.assign(date=df.date[0]),
        df.iloc[:100],
    ):
        with pytest.raises(nm.DataError):
            engine.fit(bad, "NO2", covariates=MET)
    # Strict allow_gaps=False rejects regular-grid missing timestamps and NaNs.
    with pytest.raises(nm.DataError, match="regularly spaced"):
        engine.fit(df.drop(25), "NO2", covariates=MET, config=nm.ShockSSMConfig(allow_gaps=False))
    with pytest.raises(nm.DataError, match="finite"):
        engine.fit(
            df.assign(NO2=np.where(np.arange(len(df)) == 25, np.nan, df.NO2)),
            "NO2",
            covariates=MET,
            config=nm.ShockSSMConfig(allow_gaps=False),
        )
    with pytest.raises(nm.ModelError):
        nm.ShockSSMWorldModel().normalise()


def test_small_tv_and_large_curvature_are_stable_and_batch_independent():
    rng = np.random.default_rng(7)
    r = rng.normal(0, 0.04, 336)
    r[21:46] -= 0.8
    # One batch spans dense changes, sparse changes and the unconstrained case.
    batch = np.column_stack([r, r * 0.001, np.zeros_like(r)])
    trend, shock = _admm(batch, 1e-4, 1e6)
    only_trend, only_shock = _admm(r[:, None], 1e-4, 1e6)
    np.testing.assert_allclose(trend[:, 0], only_trend[:, 0], atol=1e-12)
    np.testing.assert_allclose(shock[:, 0], only_shock[:, 0], atol=1e-12)
    eta = batch - trend - shock
    d2 = np.diff(np.eye(len(r)), n=2, axis=0)
    np.testing.assert_allclose(eta, 2e6 * d2.T @ (d2 @ trend), atol=1e-6)
    assert np.max(np.abs(eta.cumsum(axis=0))) < 1.01e-4


def test_linear_drift_cannot_create_a_weather_response():
    df, _, _ = _record(n=720)
    df["NO2"] = 2 + 0.01 * np.arange(len(df))
    cfg = nm.ShockSSMConfig(train_size=247, transform="identity")
    result = nm.ShockSSMWorldModel(cfg).fit(df, "NO2", MET).normalise()
    np.testing.assert_allclose(result.states.weather, 0, atol=1e-10)
    np.testing.assert_allclose(result.states.trend, df.NO2, atol=1e-9)
    assert result.events.empty


def test_weather_identification_when_the_shock_falls_inside_training():
    df, start, stop = _record(7, n=720)
    config = nm.ShockSSMConfig(train_size=600)
    result = nm.ShockSSMWorldModel(config).fit(df, "NO2", MET).normalise()
    assert result.df.normalised.iloc[:601].isna().all()
    assert len(result.events) == 1
    event = result.events.iloc[0]
    assert (event.start, event.end) == (df.date[start], df.date[stop - 1])
    assert event.relative_change == pytest.approx(-0.4, rel=0.1)
    # Compare the weather contrast, offset-invariant on the log scale.
    truth = -0.12 * df.ws + 0.012 * df.temp
    est = result.states.weather.to_numpy()
    assert np.std(est - truth.to_numpy()) < 0.025


def test_reference_time_conflicts_and_invalid_engine_requests_are_rejected():
    df, _, _ = _record(n=720)
    engine = resolve_engine("shock_ssm")
    fit = engine.fit(df, "NO2", covariates=MET)
    hidden = df.iloc[-3:].set_index("date").assign(date=df.date.iloc[:3].to_numpy())
    with pytest.raises(nm.DataError, match="Conflicting"):
        engine.intervene(fit, pool_df=hidden)
    with pytest.raises(nm.DataError, match="training"):
        engine.intervene(fit, pool_df=df[MET].iloc[-3:].assign(set="testing"))
    with pytest.raises(nm.ConfigError, match="species"):
        engine.intervene(replace(fit, species=("O3",)))
    with pytest.raises(nm.ConfigError, match="variables_resample"):
        engine.intervene(fit, variables_resample=True)
    with pytest.raises(nm.DataError, match="distinct"):
        engine.fit(pd.concat([df, df[["NO2"]]], axis=1), "NO2", covariates=MET)
    with pytest.raises(nm.ModelError, match="concentration range"):
        engine.intervene(fit, pool_df=pd.DataFrame({"ws": [1e7], "temp": [12]}))


def test_dst_uses_clock_time_and_wind_is_circular():
    from normet.world_model.shock_ssm import _calendar

    df, _, _ = _record(n=720)
    hours = pd.date_range("2024-10-18", periods=len(df), freq="h", tz="Europe/London")
    repeated = hours.tz_localize(None).duplicated(keep=False)
    first, second = _calendar(hours)[repeated]
    np.testing.assert_array_equal(first, second)
    df = df.assign(date=hours, wd=df.temp * 30)
    model = nm.ShockSSMWorldModel().fit(df, "NO2", ["ws", "wd"])
    signed = model.normalise(pool_df=pd.DataFrame({"ws": [3], "wd": [-90]}))
    wrapped = model.normalise(pool_df=pd.DataFrame({"ws": [3], "wd": [270]}))
    pd.testing.assert_frame_equal(signed.df, wrapped.df)


def test_seasonal_pool_uses_the_evaluation_month_for_every_weather_row():
    rng = np.random.default_rng(344)
    index = pd.date_range("2019-01-01", periods=480, freq="D", tz="UTC")
    ws = rng.uniform(1, 5, len(index))
    slope = -0.1 + 0.03 * np.sin(2 * np.pi * (index.month.to_numpy() - 1) / 12)
    y = np.exp(3 + slope * ws + rng.normal(0, 0.02, len(index)))
    df = pd.DataFrame({"ws": ws, "NO2": y}, index=index)
    model = nm.ShockSSMWorldModel(nm.ShockSSMConfig(train_size=240)).fit(df, "NO2", ["ws"])
    pool = df.iloc[[0, 50, 200]]
    result = model.normalise(pool_df=pool)
    # A single scenario equal to each evaluation date's own weather must
    # preserve its observation, regardless of the date of the source pool.
    scenarios = []
    for value in pool.ws:
        same = df.copy()
        same.iloc[240:, 0] = value
        one = model.normalise(same, pool_df=pd.DataFrame({"ws": [value]}))
        np.testing.assert_allclose(one.df.paired.iloc[241:], y[241:])
        scenarios.append(np.exp(one.states.weather.iloc[241:].to_numpy()))
    expected = y[241:] * np.mean(scenarios, axis=0) / np.exp(result.states.weather.iloc[241:])
    np.testing.assert_allclose(result.df.paired.iloc[241:], expected)
    assert np.ptp(scenarios[0]) > 0.01


def test_masked_gaps_and_nans_preserve_step_recovery_and_kkt_optimality():
    from normet.world_model.shock_ssm import _masked_admm

    # Direct KKT check: unobserved entries have zero data-fidelity residual.
    rng = np.random.default_rng(11)
    n = 160
    r = rng.normal(0, 0.04, n)
    r[60:105] -= 0.7
    mask = np.ones(n, dtype=bool)
    mask[[8, 35, 36, 75, 120]] = False
    r_poisoned = r.copy()
    r_poisoned[~mask] = 999.0
    trend, shock = _masked_admm(r_poisoned, mask, 0.5, 1e5, tol=1e-7)
    eta = np.where(mask, r_poisoned - trend - shock, 0.0)
    d2 = np.diff(np.eye(n), n=2, axis=0)
    np.testing.assert_allclose(eta, 2e5 * d2.T @ (d2 @ trend), atol=1e-4)
    assert shock[80] - shock[20] == pytest.approx(-0.7, abs=0.08)

    # End-to-end with dropped hours and NaN target observations.
    df, start, stop = _record(3, n=960)
    gappy = df.drop(index=[25, 120, 121, 510]).reset_index(drop=True)
    gappy.loc[40, "NO2"] = np.nan
    res = nm.ShockSSMWorldModel().fit(gappy, "NO2", MET).normalise()
    assert res.metadata["n_missing_steps"] == 5
    assert len(res.df) == len(gappy)
    assert len(res.events) == 1
    assert res.events.iloc[0].relative_change == pytest.approx(-0.40, abs=0.06)


def test_real_my1_lockdown_and_my1_pm25_with_nans():
    my1 = nm.datasets.load_my1()
    met_my1 = ["ws", "wd", "temp", "RH", "atmos_pres", "blh", "tcc", "tp", "ssrd"]
    cfg_tree = nm.ShockSSMConfig(train_size=70 * 24, embargo=24, met_head="tree", seed=42)
    res_tree = nm.ShockSSMWorldModel(cfg_tree).fit(my1, "NO2", met_my1).normalise()
    assert res_tree.metadata["n_missing_steps"] == 63
    assert len(res_tree.df) == len(my1)
    f = res_tree.df
    pre = (f.index >= "2020-02-15") & (f.index < "2020-03-16")
    lock = (f.index >= "2020-03-23") & (f.index <= "2020-04-30")
    fwd_chg = f.loc[lock, "normalised"].mean() / f.loc[pre, "normalised"].mean() - 1
    pair_chg = f.loc[lock, "paired"].mean() / f.loc[pre, "paired"].mean() - 1
    # Must recover the sharp UK March 2020 lockdown NO2 reduction without wild explosions.
    assert -0.60 <= fwd_chg <= -0.25
    assert -0.60 <= pair_chg <= -0.25
    assert not res_tree.events.empty
    march_events = res_tree.events[
        (res_tree.events["start"] >= "2020-03-15")
        & (res_tree.events["start"] <= "2020-04-05")
        & (res_tree.events["relative_change"] < -0.15)
    ]
    assert not march_events.empty

    # GAM head also runs cleanly on raw MY1 without interpolation and stays physically bounded.
    cfg_gam = nm.ShockSSMConfig(train_size=70 * 24, embargo=24, met_head="gam", seed=42)
    res_gam = nm.ShockSSMWorldModel(cfg_gam).fit(my1, "NO2", met_my1).normalise()
    fg = res_gam.df
    gam_chg = fg.loc[lock, "normalised"].mean() / fg.loc[pre, "normalised"].mean() - 1
    assert -0.60 <= gam_chg <= -0.25

    # Raw MY1_PM25 has 141 NaNs and negative baseline readings -> identity transform succeeds natively.
    my1_pm = nm.datasets.load_my1_pm25()
    met_pm = ["ws", "wd", "temp", "blh", "ssrd", "tcc", "tp"]
    cfg_pm = nm.ShockSSMConfig(
        train_size=70 * 24, embargo=24, met_head="tree", transform="identity", seed=42
    )
    res_pm = nm.ShockSSMWorldModel(cfg_pm).fit(my1_pm, "pm25", met_pm).normalise()
    assert res_pm.metadata["n_missing_steps"] >= 141
    assert len(res_pm.df) == len(my1_pm)
    assert res_pm.df["normalised"].notna().sum() > 3000


def test_tree_head_small_train_and_multiday_outage_never_poison_recovery():
    df, _, _ = _record(5, n=960)
    # Remove a full 110-hour (>96h trailing window) instrument outage in evaluation.
    outage = df.drop(index=range(480, 590)).reset_index(drop=True)
    cfg = nm.ShockSSMConfig(train_size=45, embargo=1, met_head="tree", seed=17)
    res = nm.ShockSSMWorldModel(cfg).fit(outage, "NO2", MET).normalise()
    assert res.metadata["n_missing_steps"] == 110
    # After the outage ends and enough observations accumulate, forward estimates resume cleanly.
    tail_norm = res.df["normalised"].iloc[-200:]
    assert tail_norm.notna().all() and np.isfinite(tail_norm).all()
    if not res.events.empty:
        assert np.isfinite(res.events[["ci_low", "ci_high"]].to_numpy()).all()
