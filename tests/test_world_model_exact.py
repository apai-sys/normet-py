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

    assert res_exact.metadata["method"] == "exact"
    for qi, q in enumerate(qs):
        col = f"q{int(round(1000 * q)):03d}"
        np.testing.assert_allclose(
            res_exact.df[col].to_numpy(), bf_qs[qi, :, 0], rtol=1e-10, atol=1e-10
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
    with pytest.raises(ValueError, match="warp_then_mix"):
        wm_multi.normalise(df, method="exact")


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
    np.testing.assert_allclose(
        res_emi["base"] + res_emi["emi_base"] + res_emi["emi_noise"] + res_emi["met_total"],
        res_emi["observed"],
        rtol=1e-10,
        atol=1e-10,
    )

    res_met = decompose(
        df,
        target="pm25",
        backend="world_model",
        covariates=["ws", "temp", "blh"],
        method="meteorology",
    )
    assert res_met.attrs["method"] == "world_model_exact"
    np.testing.assert_allclose(
        res_met["normalised"] + res_met["met_total"],
        res_met["observed"],
        rtol=1e-10,
        atol=1e-10,
    )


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
