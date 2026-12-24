"""Tests for exact analytical quantile normalisation in SeparableWorldModel."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from normet.world_model import WorldModelConfig, fit_world_model


def _make_synthetic_panel(n: int = 120, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", periods=n, freq="h")
    t = np.arange(n, dtype=float)
    ws = rng.gamma(shape=2.5, scale=1.5, size=n)
    temp = 10.0 + 8.0 * np.sin(2.0 * np.pi * t / 24.0) + rng.normal(0.0, 2.0, size=n)
    blh = np.clip(
        600.0 + 300.0 * np.sin(2.0 * np.pi * (t - 6.0) / 24.0) + rng.normal(0, 80, n), 100.0, 2000.0
    )
    pm25 = np.exp(2.8 - 0.18 * ws - 0.0004 * blh + 0.02 * temp + rng.normal(0, 0.15, n))
    no2 = np.exp(3.1 - 0.22 * ws - 0.0003 * blh + 0.01 * temp + rng.normal(0, 0.12, n))
    return pd.DataFrame({"pm25": pm25, "no2": no2, "ws": ws, "temp": temp, "blh": blh}, index=idx)


def _brute_force_full_pool_quantiles(
    wm, df: pd.DataFrame, qs: list[float], *, paired: bool = True
) -> np.ndarray:
    """Evaluate decode(anchor_t + met_pool_i) for EVERY pool member i and take exact quantiles."""
    from normet.world_model._common import _ensure_datetime_frame

    df_s = _ensure_datetime_frame(df)
    Y_arr = df_s[wm._species].to_numpy(dtype=float)
    X_cal = wm._calendar_basis(pd.DatetimeIndex(df_s.index))
    X_met, X_met_raw = wm._build_met_features(df_s, fit_state=False)
    base_lat, met_fact = wm._predict_latent_components(X_cal, X_met, X_met_raw)
    S_fact = base_lat + met_fact
    S_obs = wm.encode(Y_arr)
    anchor = (base_lat + (S_obs - S_fact)) if paired else base_lat

    n, m_dim = anchor.shape
    n_pool = len(met_fact)
    # shape (n_pool, n, m_dim)
    S_all = anchor[None, :, :] + met_fact[:, None, :]
    Y_all = wm.decode(S_all.reshape(-1, m_dim)).reshape(n_pool, n, m_dim)
    # shape (len(qs), n, m_dim)
    return np.quantile(Y_all, qs, axis=0)


def test_exact_single_species_matches_full_pool_to_machine_precision() -> None:
    df = _make_synthetic_panel(n=96, seed=11)
    qs = [0.01, 0.05, 0.10, 0.50, 0.90, 0.95, 0.99]
    wm = fit_world_model(df, target_cols=["pm25"], met_cols=["ws", "temp", "blh"])

    res_exact = wm.normalise(df, paired=True, quantiles=qs, method="exact", n_quad=64)
    bf_qs = _brute_force_full_pool_quantiles(wm, df, qs, paired=True)
    level_qs = _brute_force_full_pool_quantiles(wm, df, qs, paired=False)

    assert res_exact.metadata["method"] == "exact"
    for qi, q in enumerate(qs):
        col = f"q{int(round(1000 * q)):03d}"
        np.testing.assert_allclose(
            res_exact.df[f"paired_{col}"].to_numpy(), bf_qs[qi, :, 0], rtol=1e-10, atol=1e-10
        )
        np.testing.assert_allclose(
            res_exact.df[col].to_numpy(), level_qs[qi, :, 0], rtol=1e-10, atol=1e-10
        )

    # Determinism regardless of seed
    res_exact2 = wm.normalise(df, paired=True, quantiles=qs, method="exact", seed=999)
    np.testing.assert_array_equal(
        res_exact.df["normalised"].to_numpy(), res_exact2.df["normalised"].to_numpy()
    )
    np.testing.assert_array_equal(res_exact.df["q990"].to_numpy(), res_exact2.df["q990"].to_numpy())


def test_exact_multispecies_warp_then_mix_matches_full_pool() -> None:
    df = _make_synthetic_panel(n=80, seed=22)
    qs = [0.05, 0.50, 0.95]
    cfg = WorldModelConfig(coordinate_order="warp_then_mix")
    wm = fit_world_model(
        df, target_cols=["pm25", "no2"], met_cols=["ws", "temp", "blh"], config=cfg
    )

    res_exact = wm.normalise(df, paired=False, quantiles=qs, method="exact")
    bf_qs = _brute_force_full_pool_quantiles(wm, df, qs, paired=False)

    for j, sp in enumerate(["pm25", "no2"]):
        for qi, q in enumerate(qs):
            col = f"{sp}_q{int(round(1000 * q)):03d}"
            np.testing.assert_allclose(
                res_exact.df[col].to_numpy(), bf_qs[qi, :, j], rtol=1e-10, atol=1e-10
            )


def test_exact_validation_errors() -> None:
    df = _make_synthetic_panel(n=64, seed=33)
    wm = fit_world_model(df, target_cols=["pm25"], met_cols=["ws", "temp"])
    with pytest.raises(ValueError, match="method"):
        wm.normalise(df, method="unknown")

    cfg_mtw = WorldModelConfig(coordinate_order="mix_then_warp")
    wm_multi = fit_world_model(
        df, target_cols=["pm25", "no2"], met_cols=["ws", "temp"], config=cfg_mtw
    )
    # The mean is exact by linearity under mix_then_warp; a quantile needs the joint law.
    assert wm_multi.normalise(df, method="exact").metadata["method"] == "exact"
    with pytest.raises(ValueError, match="joint law"):
        wm_multi.normalise(df, method="exact", quantiles=(0.1, 0.9))


def test_rolling_world_model_exact_fast_track() -> None:
    from normet.analysis.rolling import rolling, window_columns

    df = _make_synthetic_panel(n=24 * 25, seed=44).reset_index(names="date")
    res = rolling(
        df,
        target="pm25",
        backend="world_model",
        covariates=["date_unix", "hour", "ws", "temp", "blh"],
        window_days=10,
        rolling_every=5,
        include_summary=True,
    )
    wcols = window_columns(res)
    assert len(wcols) >= 3
    assert "rolling_mean" in res.columns
    assert np.isfinite(res["rolling_mean"].dropna()).all()


def test_decompose_world_model_exact_fast_track() -> None:
    from normet.analysis.decomposition import decompose

    df = _make_synthetic_panel(n=120, seed=55).reset_index(names="date")
    res_emi = decompose(
        df,
        target="pm25",
        backend="world_model",
        covariates=["ws", "temp", "blh"],
        method="emission",
    )
    assert res_emi.attrs["method"] == "world_model_exact"
    # A five-day record has no annual term, so no day_julian component.
    assert list(res_emi.columns) == [
        "observed",
        "date_unix",
        "weekday",
        "hour",
        "emi_total",
        "emi_noise",
        "emi_base",
    ]

    res_met = decompose(
        df,
        target="pm25",
        backend="world_model",
        covariates=["ws", "temp", "blh"],
        method="meteorology",
    )
    assert res_met.attrs["method"] == "world_model_exact"
    assert list(res_met.columns)[:2] == ["observed", "emi_total"]
    assert list(res_met.columns)[-3:] == ["met_total", "met_base", "met_noise"]
    assert set(res_met.columns[2:-3]) == {"ws", "temp", "blh"}
    np.testing.assert_allclose(
        res_met["emi_total"] + res_met["met_total"], res_met["observed"], rtol=1e-10, atol=1e-10
    )


def _long_panel(n_days: int = 220, seed: int = 91) -> pd.DataFrame:
    """Six-hourly rows past 180 days, so the calendar basis carries every component."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-01", periods=n_days * 4, freq="6h")
    n = len(idx)
    ws = rng.gamma(2.5, 1.5, n)
    temp = (
        10.0 + 8.0 * np.sin(2.0 * np.pi * idx.dayofyear.to_numpy() / 365.25) + rng.normal(0, 2, n)
    )
    blh = rng.uniform(150.0, 1500.0, n)
    weekly = np.where(idx.dayofweek < 5, 0.15, -0.15)
    pm25 = np.exp(2.8 + weekly - 0.18 * ws - 0.0004 * blh + 0.02 * temp + rng.normal(0, 0.1, n))
    pm25[5] = np.nan
    return pd.DataFrame({"date": idx, "pm25": pm25, "ws": ws, "temp": temp, "blh": blh})


@pytest.mark.parametrize("order", ["warp_then_mix", "mix_then_warp"])
def test_world_model_decompositions_close_like_the_tree_ones(order: str) -> None:
    from normet.analysis.decomposition import decompose

    df = _long_panel()
    met = ["ws", "temp", "blh"]
    wm = fit_world_model(df, ["pm25"], met, config=WorldModelConfig(coordinate_order=order))
    paired = wm.normalise(df, paired=True, method="exact").df
    no_residual = wm.normalise(df, paired=False, method="exact").df

    emi = decompose(df, wm, target="pm25", method="emission")
    calendar = ["date_unix", "day_julian", "weekday", "hour"]
    assert list(emi.columns) == ["observed", *calendar, "emi_total", "emi_noise", "emi_base"]
    np.testing.assert_array_equal(paired["normalised"], no_residual["normalised"])
    np.testing.assert_array_equal(emi["emi_total"], paired["paired"])
    np.testing.assert_array_equal(emi["emi_noise"], paired["paired"] - paired["normalised"])
    assert emi["emi_base"].nunique() == 1
    parts = emi["emi_base"] + emi[calendar].sum(axis=1, skipna=False) + emi["emi_noise"]
    np.testing.assert_allclose(parts, emi["emi_total"], rtol=1e-10, atol=1e-10)
    # The weekly step the data carry is attributed to the weekly component.
    weekend = df["date"].dt.dayofweek.to_numpy() >= 5
    assert emi["weekday"][~weekend].mean() > emi["weekday"][weekend].mean()

    dec = decompose(df, wm, target="pm25", method="meteorology")
    np.testing.assert_array_equal(dec["emi_total"], paired["paired"])
    np.testing.assert_array_equal(dec["met_total"], dec["observed"] - paired["paired"])
    ok = np.isfinite(dec["observed"].to_numpy())
    np.testing.assert_allclose(
        dec[met].to_numpy()[ok].sum(axis=1), dec["met_total"][ok], rtol=1e-8, atol=1e-8
    )
    np.testing.assert_allclose(dec["met_noise"][ok], -dec["met_base"][ok], rtol=0, atol=1e-8)
    assert np.isnan(dec[met].to_numpy()[~ok]).all()
    # Wind speed carries the largest effect and is attributed first.
    assert dec.columns[2] == "ws"


@pytest.mark.parametrize("order", ["warp_then_mix", "mix_then_warp"])
def test_world_model_met_split_matches_the_model_evaluated_row_by_row(order: str) -> None:
    """Holding one variable at a row's value and averaging the others over the whole
    pool, through the model's own feature path, gives the decomposition's first step."""
    from normet.analysis.decomposition import decompose

    df = _long_panel()
    met = ["ws", "temp", "blh"]
    wm = fit_world_model(df, ["pm25"], met, config=WorldModelConfig(coordinate_order=order))
    dec = decompose(
        df, wm, target="pm25", method="meteorology", variable_order=["temp", "ws", "blh"]
    )
    frame = df.set_index("date")
    calendar = wm._calendar_basis(pd.DatetimeIndex(frame.index))
    design, raw = wm._build_met_features(frame, fit_state=False)
    base, effect = wm._predict_latent_components(calendar, design, raw)
    latent = wm.encode(frame[["pm25"]].to_numpy())
    anchor = base + (latent - (base + effect))

    for row in (0, 17, 400):
        held = frame.assign(temp=frame["temp"].iloc[row])
        held_design, held_raw = wm._build_met_features(held, fit_state=False)
        pool = wm._predict_latent_components(calendar, held_design, held_raw)[1]
        brute = wm.decode(anchor[row] + pool).mean()
        got = dec["emi_total"].iloc[row] + dec["temp"].iloc[row]
        assert got == pytest.approx(brute, rel=5e-3)


@pytest.mark.parametrize("order", ["warp_then_mix", "mix_then_warp"])
def test_world_model_partial_quadrature_repeats_the_exact_path(order: str) -> None:
    df = _long_panel().set_index("date")
    wm = fit_world_model(
        df, ["pm25"], ["ws", "temp", "blh"], config=WorldModelConfig(coordinate_order=order)
    )
    design, raw = wm._build_met_features(df, fit_state=False)
    base, effect = wm._predict_latent_components(
        wm._calendar_basis(pd.DatetimeIndex(df.index)), design, raw
    )
    expected = wm.normalise(df, paired=False, method="exact").df["normalised"]
    np.testing.assert_allclose(wm._quadrature_mean(base, effect), expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sum(wm._met_terms(df).values()), effect, rtol=0, atol=1e-10)
    calendar = sum(wm._calendar_terms(df).values())
    np.testing.assert_allclose(base - calendar, np.mean(base - calendar), rtol=0, atol=1e-10)


@pytest.mark.parametrize("span_days", [30, 120, 400])
def test_calendar_groups_name_the_basis_columns(span_days: int) -> None:
    from normet.world_model._common import (
        _build_calendar_basis,
        _calendar_basis_groups,
        _calendar_basis_state,
    )

    idx = pd.date_range("2021-01-01", periods=span_days * 24 + 1, freq="h")
    state = _calendar_basis_state(idx)
    design = _build_calendar_basis(idx, state=state)
    groups = _calendar_basis_groups(state)
    assert sorted(c for cols in groups.values() for c in cols) == list(range(design.shape[1]))
    assert ("day_julian" in groups) == (span_days >= 180)
    keys = {"weekday": idx.dayofweek, "hour": idx.hour, "day_julian": idx.dayofyear}
    for name, cols in groups.items():
        if name == "date_unix":
            assert (np.diff(design[:, cols[0]]) > 0).all()
            continue
        spread = pd.DataFrame(design[:, cols]).groupby(np.asarray(keys[name])).std()
        np.testing.assert_allclose(spread.to_numpy(), 0.0, atol=1e-12)


@pytest.mark.parametrize(("n_days", "warned"), [(220, True), (400, False)])
def test_world_model_emission_warns_when_trend_and_season_overlap(
    n_days: int, warned: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from normet.analysis import decomposition

    messages: list[str] = []
    monkeypatch.setattr(decomposition.log, "warning", lambda msg, *a: messages.append(msg % a))
    decomposition.decompose(
        _long_panel(n_days),
        target="pm25",
        backend="world_model",
        covariates=["ws", "temp", "blh"],
        method="emission",
    )
    assert any("cannot be told apart" in m for m in messages) is warned


def test_world_model_met_split_takes_groups_and_shapley() -> None:
    from normet.analysis.decomposition import decompose
    from normet.core.exceptions import ConfigError

    df = _long_panel()
    kw = {"target": "pm25", "backend": "world_model", "covariates": ["ws", "temp", "blh"]}
    shapley = decompose(df, method="meteorology", attribution="shapley", **kw)
    grouped = decompose(
        df, method="meteorology", groups={"wind": ["ws"], "rest": ["temp", "blh"]}, **kw
    )
    assert list(grouped.columns[2:-3]) == ["wind", "rest"]
    ok = np.isfinite(shapley["observed"].to_numpy())
    for got, names in ((shapley, ["ws", "temp", "blh"]), (grouped, ["wind", "rest"])):
        np.testing.assert_allclose(
            got[names].to_numpy()[ok].sum(axis=1), got["met_total"][ok], rtol=1e-8, atol=1e-8
        )
    with pytest.raises(ConfigError, match="meteorological decomposition"):
        decompose(df, method="emission", attribution="shapley", **kw)


def test_world_model_without_separate_met_effects_reports_the_total() -> None:
    from normet.analysis.decomposition import decompose
    from normet.core.exceptions import ConfigError

    df = _long_panel()
    kw = {
        "target": "pm25",
        "backend": "world_model",
        "covariates": ["ws", "temp", "blh"],
        "model_config": {"met_interactions": True},
    }
    dec = decompose(df, method="meteorology", **kw)
    assert list(dec.columns) == ["observed", "emi_total", "met_total", "met_base", "met_noise"]
    with pytest.raises(ConfigError, match="not a sum over single variables"):
        decompose(df, method="meteorology", attribution="shapley", **kw)
    emi = decompose(df, method="emission", **kw)
    assert {"date_unix", "day_julian", "weekday", "hour"} <= set(emi.columns)

    wm = fit_world_model(df, ["pm25", "temp"], ["ws", "blh"])
    with pytest.raises(ConfigError, match="one species"):
        decompose(df, wm, target="pm25", method="meteorology")


def test_uncertainty_member_draws_world_model_exact() -> None:
    from normet.analysis.uncertainty import _met_matrix

    df = _make_synthetic_panel(n=72, seed=66)
    wm = fit_world_model(df, target_cols=["pm25"], met_cols=["ws", "temp"])
    draws = _met_matrix(
        df,
        wm,
        covariates=["ws", "temp"],
        variables_resample=["ws", "temp"],
        resample_df=df,
        n_samples=16,
        seed=1,
        n_cores=1,
    )
    assert draws.shape == (16, 72)
    assert np.isfinite(draws).all()


def test_world_model_met_interactions_with_exact() -> None:
    df = _make_synthetic_panel(n=96, seed=77)
    df["wd"] = (np.arange(len(df)) * 15.0) % 360.0
    df["ssrd"] = np.maximum(0.0, np.sin(2.0 * np.pi * np.arange(len(df)) / 24.0)) * 500.0

    cfg = WorldModelConfig(met_head="gam", met_interactions=True)
    wm = fit_world_model(
        df, target_cols=["pm25"], met_cols=["ws", "wd", "temp", "blh", "ssrd"], config=cfg
    )
    res = wm.normalise(df, paired=True, quantiles=[0.05, 0.95], method="exact")
    assert np.isfinite(res.df["normalised"]).all()
    assert (res.df["q950"] >= res.df["q050"]).all()


def test_do_all_world_model_exact_fast_track() -> None:
    """do_all(backend='world_model') should run exact analytical normalisation end to end."""
    from normet.pipeline.do_all import do_all
    from normet.world_model.latent_wm import SeparableWorldModel

    rng = np.random.default_rng(701)
    n = 120
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    ws = rng.uniform(1.0, 8.0, size=n)
    temp = 15.0 + 8.0 * np.sin(2 * np.pi * np.arange(n) / 365.0) + rng.normal(0, 1.5, size=n)
    y = np.exp(2.6 - 0.12 * ws + 0.03 * temp + rng.normal(0, 0.05, size=n))
    df = pd.DataFrame({"date": dates, "value": y, "ws": ws, "temp": temp})

    out, wm, _ = do_all(
        df,
        target="value",
        covariates=["ws", "temp"],
        backend="world_model",
        return_quantiles=(0.05, 0.5, 0.95),
        model_config={"met_interactions": True},
        seed=42,
    )
    assert isinstance(wm, SeparableWorldModel)
    assert len(out) == n
    assert {"observed", "normalised", "factual"}.issubset(out.columns)
    assert np.isfinite(out["normalised"].to_numpy()).all()


def test_chemistry_deweather_series_world_model_exact() -> None:
    """_deweather_series(method='world_model') should use SeparableWorldModel(method='exact')."""
    from normet.analysis.chemistry import _deweather_series

    rng = np.random.default_rng(702)
    n = 120
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    ws = rng.uniform(1.0, 8.0, size=n)
    temp = 15.0 + 5.0 * np.sin(2 * np.pi * np.arange(n) / 365.0)
    ox = np.exp(3.2 - 0.1 * ws + 0.02 * temp + rng.normal(0, 0.05, size=n))
    df = pd.DataFrame({"date": dates, "Ox": ox, "ws": ws, "temp": temp})

    res_df, est = _deweather_series(
        df,
        target_col="Ox",
        covariates=["ws", "temp"],
        variables_resample=["ws", "temp"],
        method="world_model",
        backend="world_model",
        model_config=None,
        cutoff_days=30.0,
        n_splits=3,
        embargo=0,
        n_samples=10,
        log_transform=False,
        use_paired=True,
        seed=42,
        n_cores=1,
        verbose=False,
    )
    assert len(res_df) == n
    assert len(est) == n
    assert np.isfinite(est.to_numpy()).all()


def test_deweathered_scm_world_model_exact() -> None:
    """deweathered_scm(deweather_method='world_model') should run exact fast track across units."""
    from normet.causal.deweathered import deweathered_scm

    rng = np.random.default_rng(703)
    n = 100
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    frames = []
    for uid, shift in [("T", 0.0), ("D1", 0.2), ("D2", -0.2)]:
        ws = rng.uniform(1.0, 8.0, size=n)
        temp = 15.0 + rng.normal(0, 2.0, size=n)
        treat_eff = np.where(np.arange(n) >= 60, -5.0 if uid == "T" else 0.0, 0.0)
        y = 30.0 + shift - 1.5 * ws + 0.3 * temp + treat_eff + rng.normal(0, 0.5, size=n)
        frames.append(pd.DataFrame({"date": dates, "ID": uid, "value": y, "ws": ws, "temp": temp}))
    panel = pd.concat(frames, ignore_index=True)

    res = deweathered_scm(
        panel,
        treated_unit="T",
        cutoff_date="2023-03-02",
        covariates=["ws", "temp"],
        deweather_method="world_model",
        n_scm_draws=20,
        seed=42,
    )
    assert np.isfinite(res.att)


def test_multisite_world_model_exact_default() -> None:
    """MultisiteWorldModel.fit() should default to method='exact' and produce finite series."""
    from normet.world_model.multisite import MultisiteWorldModel

    rng = np.random.default_rng(704)
    n = 100
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    frames = []
    for uid, bias in [("S1", 0.0), ("S2", 2.0), ("S3", -1.5)]:
        ws = rng.uniform(1.0, 8.0, size=n)
        temp = 12.0 + rng.normal(0, 2.0, size=n)
        y = np.exp(2.8 - 0.1 * ws + 0.02 * temp + rng.normal(0, 0.05, size=n)) + bias
        frames.append(pd.DataFrame({"date": dates, "ID": uid, "value": y, "ws": ws, "temp": temp}))
    panel = pd.concat(frames, ignore_index=True)

    ms = MultisiteWorldModel(config=WorldModelConfig(seed=42)).fit(panel, met_cols=["ws", "temp"])
    assert ms._decomp is not None
    assert len(ms._site_models) == 3
