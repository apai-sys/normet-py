"""World model with a met response that varies with the season.

The boundary-layer effect is stronger in winter. An additive latent model
cannot write that as ``g(W)``. With ``met_season="auto"`` the met design gains
``B cos(tau)`` and ``B sin(tau)`` terms, and the weather pool is integrated at
each row's own phase. The audit's ``mean_rc_season_latent`` flags the
interaction when it is left unmodelled.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from normet.world_model import SeparableWorldModel
from normet.world_model.latent_wm import _SEASON_RC_MAX, _annual_phase


def _frame(strength: float, days: int = 365, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = 24 * days
    idx = pd.date_range("2022-01-01", periods=n, freq="h")
    ann = 2 * np.pi * idx.dayofyear.to_numpy() / 365.25
    hr = idx.hour.to_numpy()

    def ar(phi: float) -> np.ndarray:
        e, x = rng.normal(0, 1, n), np.zeros(n)
        for t in range(1, n):
            x[t] = phi * x[t - 1] + e[t]
        return x / x.std()

    blh = np.exp(
        np.log(600) - 0.4 * np.cos(ann) + 0.5 * np.sin(2 * np.pi * (hr - 9) / 24) + 0.35 * ar(0.98)
    )
    ws = np.clip(3 + 0.8 * np.cos(ann) + 1.2 * ar(0.97), 0.3, None)
    k = 0.8 * (1 + strength * np.cos(ann))  # BLH exponent, larger in winter
    E = 20 * (1 + 0.3 * np.cos(ann))
    r = 0.2 * ar(0.8)
    y = E * (600 / blh) ** k * np.exp(-0.15 * (ws - 3)) * np.exp(r)
    # E_W'[...] at each hour's own response k_t, weather drawn from the whole record
    kk = np.round(k, 3)
    lut = {v: np.mean((600 / blh) ** v * np.exp(-0.15 * (ws - 3))) for v in np.unique(kk)}
    truth = E * np.exp(r) * np.array([lut[v] for v in kk])
    return pd.DataFrame({"pm": y, "blh": blh, "ws": ws}, index=idx), truth


def _fit(df: pd.DataFrame, **kw) -> SeparableWorldModel:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SeparableWorldModel(**kw).fit(df, "pm", ["blh", "ws"])


@pytest.fixture(scope="module")
def seasonal() -> tuple[pd.DataFrame, np.ndarray, SeparableWorldModel, SeparableWorldModel]:
    df, truth = _frame(0.5)
    return df, truth, _fit(df, met_season="off"), _fit(df)


def _monthly_err(df: pd.DataFrame, truth: np.ndarray, dw: np.ndarray) -> float:
    m = pd.DataFrame({"t": truth, "d": dw}, index=df.index).resample("MS").mean()
    return float(np.sqrt(np.mean((m["d"] - m["t"]) ** 2)))


def test_auto_switches_the_seasonal_response_on_only_when_it_is_there(seasonal):
    _, _, off, auto = seasonal
    assert off.fit_metadata_["met_season"] == "off"
    md = auto.fit_metadata_
    assert md["met_season"] == "on"
    assert md["season_fvu_off"] - md["season_fvu_on"] > 0.005
    plain = _fit(_frame(0.0)[0])
    assert plain.fit_metadata_["met_season"] == "off"  # no interaction: unchanged model
    assert plain.fit_metadata_["season_fvu_on"] >= plain.fit_metadata_["season_fvu_off"] - 0.005


def test_the_seasonal_response_removes_the_weather_the_additive_model_left(seasonal):
    df, truth, off, auto = seasonal
    err_off = _monthly_err(df, truth, off.normalise(df, method="exact").df["normalised"].to_numpy())
    err_on = _monthly_err(df, truth, auto.normalise(df, method="exact").df["normalised"].to_numpy())
    assert err_on < 0.6 * err_off


def test_the_audit_flags_an_unmodelled_seasonal_response(seasonal):
    df, _, off, auto = seasonal
    g_off, g_on = off.audit(df)["separability_gain"], auto.audit(df)["separability_gain"]
    # the linear RC is blind to it: the product of met and season is uncorrelated with met
    assert g_off["mean_rc_latent"] < 0.01
    assert g_off["mean_rc_season_latent"] > _SEASON_RC_MAX
    assert g_on["mean_rc_season_latent"] < _SEASON_RC_MAX
    win = (df.index[-24 * 7], df.index[-1])
    cert = off.counterfactual_rollout(df, start=win[0], end=win[1]).separability_certificate
    assert cert["reliable"] is False and cert["latent_rc_season"] > _SEASON_RC_MAX
    assert (
        auto.counterfactual_rollout(df, start=win[0], end=win[1]).separability_certificate[
            "latent_rc_season"
        ]
        < _SEASON_RC_MAX
    )


def test_parts_at_the_rows_own_phase_are_the_fitted_met_effect(seasonal):
    df, _, _, auto = seasonal
    sub = df.iloc[:500].copy()
    sub.iloc[3, sub.columns.get_loc("ws")] = np.nan  # a missing reading contributes nothing
    X, Xr = auto._build_met_features(sub, fit_state=False)
    _, met = auto._predict_latent_components(auto._calendar_basis(sub.index), X, Xr)
    B = auto._build_met_features(sub, fit_state=False, base_only=True)[0]
    parts = auto._met_effect_parts(B)
    np.testing.assert_allclose(auto._at_phase(parts, _annual_phase(sub.index)), met, atol=1e-10)
    terms = auto._met_terms(sub)
    np.testing.assert_allclose(sum(terms.values()), met, atol=1e-10)


def test_exact_and_monte_carlo_agree_under_the_seasonal_response(seasonal):
    df, _, _, auto = seasonal
    sub = df.iloc[: 24 * 60]
    ex = auto.normalise(sub, method="exact", pool_df=df).df["normalised"].to_numpy()
    mc = (
        auto.normalise(sub, method="mc", n_samples=3000, seed=0, pool_df=df)
        .df["normalised"]
        .to_numpy()
    )
    assert abs(ex.mean() / mc.mean() - 1.0) < 0.005
    assert np.median(np.abs(ex / mc - 1.0)) < 0.02


def test_the_seasonal_response_survives_save_and_load(seasonal, tmp_path):
    df, _, _, auto = seasonal
    path = auto.save(tmp_path / "wm.json.gz")
    back = SeparableWorldModel.load(path)
    assert back._season_on
    sub = df.iloc[: 24 * 30]
    np.testing.assert_allclose(
        back.normalise(sub, method="exact").df["normalised"],
        auto.normalise(sub, method="exact").df["normalised"],
    )


def test_a_seasonal_model_decomposes_and_closes(seasonal):
    """Both decompositions integrate the record's weather at each row's own phase and still close."""
    from normet.analysis.decomposition import decompose

    df, _, _, auto = seasonal
    frame = df.iloc[: 24 * 200].reset_index(names="date")
    paired = auto.normalise(frame, paired=True, method="exact").df
    emi = decompose(frame, auto, target="pm", method="emission")
    calendar = [c for c in ("date_unix", "day_julian", "weekday", "hour") if c in emi.columns]
    np.testing.assert_array_equal(emi["emi_total"], paired["normalised"])
    parts = emi["emi_base"] + emi[calendar].sum(axis=1, skipna=False) + emi["emi_noise"]
    np.testing.assert_allclose(parts, emi["emi_total"], rtol=1e-10, atol=1e-10)

    dec = decompose(frame, auto, target="pm", method="meteorology")
    ok = np.isfinite(dec["observed"].to_numpy())
    np.testing.assert_allclose(
        dec[["blh", "ws"]].to_numpy()[ok].sum(axis=1), dec["met_total"][ok], rtol=1e-8, atol=1e-8
    )
    # the boundary layer carries the larger effect
    assert dec["blh"].abs().mean() > dec["ws"].abs().mean()
    with pytest.raises(ValueError, match="DatetimeIndex"):
        auto._build_met_features(df.reset_index(drop=True), fit_state=False)


def test_met_season_on_is_refused_where_it_cannot_be_identified():
    short, _ = _frame(0.5, days=120)
    with pytest.raises(ValueError, match="180 days"):
        _fit(short, met_season="on")
    with pytest.raises(ValueError, match="met_season"):
        SeparableWorldModel(met_season="sometimes")
    with pytest.raises(ValueError, match="separable backend"):
        _fit(short, met_season="on", met_head="tree")


def test_permutation_importance_and_ale_run_on_a_seasonal_model(seasonal):
    """Both stack rows without their timestamps, so they pass each row's phase along."""
    from normet.analysis.pdp import ale
    from normet.utils.features import permutation_importance

    df, _, _, auto = seasonal
    frame = df.iloc[: 24 * 60].reset_index(names="date")
    imp = permutation_importance(
        frame, auto, target="pm", covariates=["blh", "ws"], subset=None, n_repeats=2
    )
    assert len(imp) == 2
    effects = ale(frame, auto, var_list=["blh"], training_only=False)
    assert len(effects) > 0 and np.isfinite(effects.select_dtypes("number").to_numpy()).all()
