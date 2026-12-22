"""Regression tests for exact routing, stratified exact pools, CRPS rows, Diebold-Mariano and diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import normet as nm
from normet.core.rust_accel import load_rust

needs_rust = pytest.mark.skipif(load_rust() is None, reason="needs Safe-Rust extension")

MET = ["ws", "temp", "blh"]
COVS = [*MET, "hour", "weekday"]


@pytest.fixture(scope="module")
def fitted():
    pytest.importorskip("lightgbm")
    rng = np.random.default_rng(0)
    n = 1500
    dates = pd.date_range("2020-01-01", periods=n, freq="h")
    df = pd.DataFrame(
        {
            "date": dates,
            "ws": rng.gamma(3, 1.5, n),
            "temp": 10 + 8 * np.sin(np.arange(n) / 200) + rng.normal(0, 2, n),
            "blh": rng.uniform(100, 1500, n),
        }
    )
    df["value"] = 40 - 3 * df.ws - 0.01 * df.blh + 0.4 * df.temp + rng.normal(0, 1, n)
    df = df.assign(hour=dates.hour, weekday=dates.dayofweek)
    prep, mdl = nm.build_model(
        df,
        target="value",
        backend="lightgbm",
        covariates=COVS,
        verbose=False,
        model_config={"n_trials": 2, "cv_folds": 2, "nrounds": 60},
    )
    return prep, mdl


@needs_rust
def test_method_exact_matches_auto(fitted):
    prep, mdl = fitted
    a = nm.normalise(prep, mdl, covariates=COVS, variables_resample=MET, method="exact")
    b = nm.normalise(prep, mdl, covariates=COVS, variables_resample=MET, method="auto")
    assert a.attrs["normalise_integration"]["route"] == "exact"
    np.testing.assert_allclose(a["normalised"], b["normalised"], atol=1e-10)


def test_method_exact_rejects_mc_only_options(fitted):
    prep, mdl = fitted
    with pytest.raises(nm.ConfigError):
        nm.normalise(
            prep, mdl, covariates=COVS, variables_resample=MET, method="exact", block_hours=3
        )


@needs_rust
def test_stratified_exact_matches_per_stratum_pool(fitted):
    prep, mdl = fitted
    strat = nm.normalise(
        prep, mdl, covariates=COVS, variables_resample=MET, method="exact", stratify_by="hour"
    )
    assert strat.attrs["normalise_integration"]["route"] == "exact"
    d = prep.copy()
    d["date"] = pd.to_datetime(d["date"])
    h = 5
    sub = d[d["date"].dt.hour == h]
    ref = nm.normalise(
        sub, mdl, covariates=COVS, variables_resample=MET, resample_df=sub, method="exact"
    )
    np.testing.assert_allclose(
        strat.loc[ref.index, "normalised"].to_numpy(), ref["normalised"].to_numpy(), atol=1e-9
    )


def test_conditional_k_without_match_cols_warns(fitted):
    prep, mdl = fitted
    with pytest.warns(UserWarning, match="conditional_k"):
        nm.normalise(
            prep,
            mdl,
            covariates=COVS,
            variables_resample=MET,
            conditional_k=10,
            method="mc",
            n_samples=5,
        )


@pytest.mark.parametrize("backend", ["python", pytest.param("rust", marks=needs_rust)])
def test_crps_rows_vector_matches_mean(backend):
    rng = np.random.default_rng(1)
    q = np.sort(rng.normal(size=(50, 5)), axis=1)
    y = rng.normal(size=50)
    lev = [0.1, 0.3, 0.5, 0.7, 0.9]
    rows = nm.crps_from_quantiles(q, y, lev, backend=backend, return_rows=True)
    assert rows.shape == (50,)
    assert abs(rows.mean() - nm.crps_from_quantiles(q, y, lev)) < 1e-12
    if backend == "rust":
        np.testing.assert_allclose(
            rows,
            nm.crps_from_quantiles(q, y, lev, backend="python", return_rows=True),
            atol=1e-12,
        )


def test_diebold_mariano_detects_better_model():
    rng = np.random.default_rng(2)
    a = rng.gamma(2, 1, 500) + 0.5
    b = a - 0.3 + rng.normal(0, 0.1, 500)
    for h in (None, 24):
        res = nm.diebold_mariano_test(a, b, horizon=h)
        assert res.statistic > 3 and res.p_value < 0.01
        assert res["pvalue"] == res.p_value


def test_pit_effective_sample_size_and_calibration_envelope():
    rng = np.random.default_rng(3)
    n = 800
    mu = np.cumsum(rng.normal(size=n)) * 0.1
    ens = mu[:, None] + rng.normal(size=(n, 50))
    obs = mu + rng.normal(size=n)
    pit = nm.pit_diagnostics(ens, obs)
    assert 2 <= pit["n_eff"] <= n and "ks_pvalue_eff" in pit and "hist_counts" in pit
    qm = pd.DataFrame({"q100": mu - 1.28, "q500": mu, "q900": mu + 1.28})
    cal = nm.calibration_curve(mu, obs, pred_quantiles=qm)
    assert {"pred_p10", "pred_p90", "obs_p10", "obs_p90"} <= set(cal.columns)


def test_summarize_attribution_shares_sum_to_100():
    idx = pd.date_range("2020-01-01", periods=24 * 20, freq="h")
    rng = np.random.default_rng(4)
    df = pd.DataFrame(
        {"a": rng.normal(size=len(idx)), "b": 3 * rng.normal(size=len(idx))}, index=idx
    )
    for freq in (None, "D", "W"):
        out = nm.summarize_attribution(df, freq=freq, min_coverage=0.5)
        assert abs(out["share_abs_pct"].sum() - 100) < 1e-9
        assert "interpretation_note" in out.attrs


def test_trend_breaks_fits_and_boundary_flag():
    rng = np.random.default_rng(5)
    t = np.arange(240)
    y = np.where(t < 80, 20 + 0.3 * t, np.where(t < 160, 44.0, 44 - 0.3 * (t - 160)))
    s = pd.Series(
        y + rng.normal(0, 1, 240), index=pd.date_range("2020-01-01", periods=240, freq="D")
    )
    tb = nm.detect_trend_breaks(s, max_segments=3, min_segment=25, n_bootstrap=100)
    assert tb.fitted_ols is not None and len(tb.fitted_ols) == 240
    assert "ols_slope" in tb.summary().columns and "at_min_segment" in tb.summary().columns


@needs_rust
def test_xgboost_exact_matches_brute_force():
    xgb = pytest.importorskip("xgboost")
    rng = np.random.default_rng(11)
    n = 80
    dates = pd.date_range("2020-01-01", periods=n, freq="h")
    df = pd.DataFrame(
        {
            "date": dates,
            "ws": rng.gamma(3, 1.5, n),
            "temp": rng.normal(15, 5, n),
            "hour": dates.hour.astype(float),
        }
    )
    df.loc[3, "ws"] = np.nan
    df["value"] = 30.0 - 2.0 * df["ws"].fillna(4.0) + 0.5 * df["temp"] + 0.4 * df["hour"]
    m = xgb.XGBRegressor(n_estimators=15, max_depth=4, learning_rate=0.1, random_state=11).fit(
        df[["ws", "temp", "hour"]], df["value"]
    )
    res = nm.normalise(
        df, m, covariates=["ws", "temp", "hour"], variables_resample=["ws", "temp"], method="exact"
    )
    assert res.attrs["normalise_integration"]["route"] == "exact"
    brute = np.empty(n)
    for i in range(n):
        tmp = df[["ws", "temp", "hour"]].copy()
        tmp["hour"] = df["hour"].iloc[i]
        brute[i] = float(np.mean(m.predict(tmp)))
    np.testing.assert_allclose(res["normalised"].to_numpy(), brute, atol=1e-4)


@needs_rust
def test_method_exact_accepts_weather_only_resample_df(fitted):
    prep, mdl = fitted
    pool_met_only = prep[MET].copy()
    res_full = nm.normalise(
        prep, mdl, covariates=COVS, variables_resample=MET, resample_df=prep, method="exact"
    )
    res_met_only = nm.normalise(
        prep,
        mdl,
        covariates=COVS,
        variables_resample=MET,
        resample_df=pool_met_only,
        method="exact",
    )
    assert res_met_only.attrs["normalise_integration"]["route"] == "exact"
    np.testing.assert_allclose(
        res_met_only["normalised"].to_numpy(), res_full["normalised"].to_numpy(), atol=1e-10
    )


@needs_rust
def test_xgboost_exact_honours_early_stopping_best_iteration():
    xgb = pytest.importorskip("xgboost")
    rng = np.random.default_rng(7)
    n = 120
    dates = pd.date_range("2020-01-01", periods=n, freq="h")
    X = pd.DataFrame({"ws": rng.uniform(1.0, 10.0, n), "temp": rng.normal(15.0, 4.0, n)})
    y = 30.0 - 2.0 * X["ws"].to_numpy() + rng.normal(0.0, 3.0, n)
    m = xgb.XGBRegressor(
        n_estimators=50, early_stopping_rounds=3, learning_rate=0.3, random_state=7
    )
    m.fit(X.iloc[:80], y[:80], eval_set=[(X.iloc[80:], y[80:])], verbose=False)
    assert m.best_iteration < 49
    df = X.assign(date=dates, value=y)
    res = nm.normalise(df, m, covariates=["ws", "temp"], variables_resample=["ws"], method="exact")
    assert res.attrs["normalise_integration"]["route"] == "exact"
    brute = np.array(
        [float(np.mean(m.predict(X.assign(temp=X["temp"].iloc[i])))) for i in range(n)]
    )
    np.testing.assert_allclose(res["normalised"].to_numpy(), brute, atol=1e-4)


@needs_rust
def test_deweathered_scm_exact_pre_cutoff_log_transform_and_missing_post_met():
    pytest.importorskip("lightgbm")
    rng = np.random.default_rng(12)
    dates = pd.date_range("2020-01-01", periods=120, freq="D")
    cutoff = pd.Timestamp("2020-03-01")
    rows = []
    for u in ("A", "B", "C", "D"):
        ws = rng.uniform(1.0, 8.0, len(dates))
        y = 45.0 * np.exp(-0.15 * ws)
        if u == "A":
            y = np.where(dates >= cutoff, y * 0.7, y)
            ws[90] = np.nan  # post-cutoff missing weather covariate
        rows.append(pd.DataFrame({"date": dates, "code": u, "poll": y, "ws": ws}))
    df = pd.concat(rows, ignore_index=True)

    res = nm.deweathered_scm(
        df,
        date_col="date",
        unit_col="code",
        outcome_col="poll",
        treated_unit="A",
        cutoff_date="2020-03-01",
        covariates=["ws"],
        variables_resample=["ws"],
        deweather_method="exact",
        fit_period="pre_cutoff",
        log_transform=True,
        ml_backend="lightgbm",
        model_config={"n_trials": 1, "cv_folds": 2, "nrounds": 15},
    )
    means = res.unit_diagnostics["mean_deweathered"].to_numpy(dtype=float)
    assert np.all(np.isfinite(means))
    assert np.all((means > 10.0) & (means < 100.0))
    assert set(res.unit_diagnostics["uncertainty_basis"]) == {"exact_zero_mc"}
    post_att = float(
        res.synthetic.loc[pd.DatetimeIndex(res.synthetic.index) >= cutoff, "effect"].mean()
    )
    assert np.isfinite(post_att) and post_att < -2.0


def test_compare_scm_estimators_paired_post_pct_change_with_missing_post_obs():
    dates = pd.date_range("2020-01-01", periods=60, freq="D")
    cutoff = pd.Timestamp("2020-02-01")
    # Extreme spike on the first 10 post days (synthetic = 200) where treated is NaN;
    # remaining post days have synthetic = 20 and treated = 16 -> exact -20% effect.
    base = np.where(dates < cutoff, 20.0, np.where(dates < pd.Timestamp("2020-02-11"), 200.0, 20.0))
    rows = []
    for u in ("T", "D1", "D2"):
        vals = base.copy()
        if u == "T":
            vals = np.where(
                dates < cutoff,
                vals,
                np.where(dates < pd.Timestamp("2020-02-11"), np.nan, 16.0),
            )
        rows.append(pd.DataFrame({"date": dates, "code": u, "poll": vals}))
    df = pd.concat(rows, ignore_index=True)

    tbl = nm.compare_scm_estimators(
        df,
        date_col="date",
        unit_col="code",
        outcome_col="poll",
        treated_unit="T",
        cutoff_date="2020-02-01",
        estimators=["did"],
    )
    assert tbl.loc["did", "post_att"] == pytest.approx(-4.0, abs=1e-9)
    assert tbl.loc["did", "post_pct_change"] == pytest.approx(-20.0, abs=1e-9)


@needs_rust
def test_exact_conditional_k_matches_balanced_full_cycle_and_supports_back_transforms(fitted):
    prep, mdl = fitted
    sub = prep.iloc[:240].copy()
    k = 12
    # Resample ws & blh conditioned on held-fixed temp.
    exact_res = nm.normalise(
        sub,
        mdl,
        covariates=COVS,
        variables_resample=["ws", "blh"],
        conditional_k=k,
        method="exact",
        paired=True,
    )
    auto_res = nm.normalise(
        sub,
        mdl,
        covariates=COVS,
        variables_resample=["ws", "blh"],
        conditional_k=k,
        method="auto",
        seed=999,
        paired=True,
    )
    full_cycle = nm.normalise(
        sub,
        mdl,
        covariates=COVS,
        variables_resample=["ws", "blh"],
        conditional_k=k,
        n_samples=k,
        sampling="balanced",
        method="mc",
        paired=True,
    )
    assert exact_res.attrs["normalise_integration"] == {"route": "exact", "conditional_k": k}
    assert auto_res.attrs["normalise_integration"] == {"route": "exact", "conditional_k": k}
    np.testing.assert_allclose(exact_res["normalised"], auto_res["normalised"], atol=1e-12)
    np.testing.assert_allclose(exact_res["normalised"], full_cycle["normalised"], atol=1e-9)
    np.testing.assert_allclose(exact_res["paired"], full_cycle["paired"], atol=1e-9)

    # Stratified + conditional_k exact integration (including heterogeneous small-stratum counts).
    strat_exact = nm.normalise(
        sub,
        mdl,
        covariates=COVS,
        variables_resample=["ws", "blh"],
        conditional_k=15,
        stratify_by="hour",
        method="exact",
    )
    strat_cycle = nm.normalise(
        sub,
        mdl,
        covariates=COVS,
        variables_resample=["ws", "blh"],
        conditional_k=10,
        stratify_by="hour",
        n_samples=10,
        sampling="balanced",
        method="mc",
    )
    strat_exact_10 = nm.normalise(
        sub,
        mdl,
        covariates=COVS,
        variables_resample=["ws", "blh"],
        conditional_k=10,
        stratify_by="hour",
        method="exact",
    )
    assert strat_exact.attrs["normalise_integration"]["route"] == "exact"
    assert strat_exact.attrs["normalise_integration"]["n_strata"] == 24
    np.testing.assert_allclose(strat_exact_10["normalised"], strat_cycle["normalised"], atol=1e-9)

    # Log-scale exact kNN works for geometric, arithmetic, and smearing back-transforms.
    sub_log = sub.assign(value=np.log1p(np.maximum(sub["value"].to_numpy(), 0.0)))
    for bt in ("geometric", "arithmetic", "smearing"):
        ex_bt = nm.normalise(
            sub_log,
            mdl,
            covariates=COVS,
            variables_resample=["ws", "blh"],
            conditional_k=8,
            log_transform=True,
            back_transform=bt,
            smearing_factor=1.05 if bt == "smearing" else None,
            method="exact",
        )
        mc_bt = nm.normalise(
            sub_log,
            mdl,
            covariates=COVS,
            variables_resample=["ws", "blh"],
            conditional_k=8,
            n_samples=8,
            sampling="balanced",
            log_transform=True,
            back_transform=bt,
            smearing_factor=1.05 if bt == "smearing" else None,
            method="mc",
        )
        assert ex_bt.attrs["normalise_integration"]["route"] == "exact"
        np.testing.assert_allclose(ex_bt["normalised"], mc_bt["normalised"], atol=1e-8)


def test_python_exact_knn_handles_non_tree_models_and_quantiles():
    class _QuadStub:
        backend = "flaml"
        feature_names_in_ = np.array(["ws", "temp"])

        def predict(self, X: pd.DataFrame) -> np.ndarray:
            return 10.0 + 1.5 * X["ws"].to_numpy(float) ** 2 - 0.3 * X["temp"].to_numpy(float)

    n = 96
    dates = pd.date_range("2022-01-01", periods=n, freq="h")
    df = pd.DataFrame(
        {
            "date": dates,
            "value": np.linspace(15.0, 30.0, n),
            "ws": np.linspace(1.0, 7.0, n),
            "temp": np.sin(np.arange(n) / 10.0) * 8.0 + 12.0,
        }
    )
    k = 9
    auto_q = nm.normalise(
        df,
        _QuadStub(),
        covariates=["ws", "temp"],
        variables_resample=["ws"],
        conditional_k=k,
        return_quantiles=[0.1, 0.5, 0.9],
        seed=1,
    )
    auto_q_seed2 = nm.normalise(
        df,
        _QuadStub(),
        covariates=["ws", "temp"],
        variables_resample=["ws"],
        conditional_k=k,
        return_quantiles=[0.1, 0.5, 0.9],
        seed=777,
    )
    cycle_ref = nm.normalise(
        df,
        _QuadStub(),
        covariates=["ws", "temp"],
        variables_resample=["ws"],
        conditional_k=k,
        n_samples=k,
        sampling="balanced",
        return_quantiles=[0.1, 0.5, 0.9],
        method="mc",
    )
    assert auto_q.attrs["normalise_integration"] == {"route": "exact", "conditional_k": k}
    pd.testing.assert_frame_equal(auto_q, auto_q_seed2)
    np.testing.assert_allclose(auto_q["normalised"], cycle_ref["normalised"], atol=1e-11)
    np.testing.assert_allclose(auto_q["q500"], cycle_ref["q500"], atol=1e-11)


@needs_rust
def test_exact_rolling_supports_paired_modes_and_matches_per_window_normalise(fitted, monkeypatch):
    import sys

    rolling_mod = sys.modules["normet.analysis.rolling"]
    prep, mdl = fitted
    sub = prep.iloc[: 24 * 25].copy()
    sub["value"] = np.maximum(sub["value"], 1.0)
    orig_norm = rolling_mod.normalise
    for log_tf, paired_opt in (
        (False, True),
        (False, "ratio"),
        (True, "log_ratio"),
        (True, "additive"),
    ):
        fast_roll = nm.rolling(
            sub,
            model=mdl,
            covariates=COVS,
            variables_resample=MET,
            window_days=7,
            rolling_every=5,
            log_transform=log_tf,
            paired=paired_opt,
            include_summary=True,
        )
        # Force Python loop fallback by wrapping normalise so `normalise is _DEFAULT_NORMALISE` is False.
        with monkeypatch.context() as m:
            m.setattr(rolling_mod, "normalise", lambda *a, **kw: orig_norm(*a, **kw))
            ref_roll = nm.rolling(
                sub,
                model=mdl,
                covariates=COVS,
                variables_resample=MET,
                window_days=7,
                rolling_every=5,
                log_transform=log_tf,
                paired=paired_opt,
                include_summary=True,
            )
        pd.testing.assert_frame_equal(fast_roll, ref_roll, rtol=1e-9, atol=1e-9)


@needs_rust
def test_rust_resampled_matrix_matches_python_wide_draws(fitted, monkeypatch):
    import sys

    normalise_mod = sys.modules["normet.analysis.normalise"]
    prep, mdl = fitted
    sub = prep.iloc[:180].copy()
    sub["value"] = np.maximum(sub["value"], 1.0)
    sub_log = sub.assign(value=np.log1p(sub["value"].to_numpy()))

    orig_pred = normalise_mod.ml_predict
    for frame, log_tf, bt in (
        (sub, False, "geometric"),
        (sub_log, True, "geometric"),
        (sub_log, True, "arithmetic"),
        (sub_log, True, "smearing"),
    ):
        kw = dict(
            covariates=COVS,
            variables_resample=MET,
            n_samples=12,
            aggregate=False,
            log_transform=log_tf,
            back_transform=bt,
            smearing_factor=1.04 if bt == "smearing" else None,
            sampling="balanced",
            seed=31,
        )
        rust_wide = nm.normalise(frame, mdl, **kw)
        with monkeypatch.context() as m:
            m.setattr(normalise_mod, "ml_predict", lambda *a, **k: orig_pred(*a, **k))
            py_wide = nm.normalise(frame, mdl, **kw)
        pd.testing.assert_frame_equal(rust_wide, py_wide, rtol=1e-10, atol=1e-10)
