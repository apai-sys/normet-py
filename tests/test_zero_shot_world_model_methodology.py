"""Methodology fixes in the zero-shot (Chronos) and world-model estimators.

Each test pins one property the estimator's estimand requires:

* the Monte-Carlo rollout propagates uncertainty across blocks;
* ICN's automatic pairing stays finite near zero;
* the world model's encoding round-trips once the below-background deficit is
  carried;
* rollout bands replace the disturbance rather than add to it;
* emission scaling is exact for any power;
* the mixed-coordinate mean is exact;
* the regional what-if is told the regional level;
* the JEPA synthetic control fits its weights to the outcome.

Every test here runs without model weights.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from normet.foundation import Chronos2Estimator, ICNDesign
from normet.foundation._quantile_math import (
    eval_quantile_function,
    mixture_quantiles,
    quantile_grid_mean,
)
from normet.foundation.in_context import _compute_anchor_paired
from normet.world_model import SeparableWorldModel, fit_multisite_world_model, jepa_scm

# ---------------------------------------------------------------- quantile math


def test_quantile_grid_mean_adds_the_tails_a_truncated_integral_drops():
    from scipy import stats

    ql = np.array([0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95])
    d = stats.lognorm(0.8, scale=20.0)
    q = d.ppf(ql)[:, None]
    truncated = quantile_grid_mean(q, ql, tails=False)[0]
    full = quantile_grid_mean(q, ql)[0]
    assert truncated / d.mean() - 1.0 < -0.09  # about -10%
    assert abs(full / d.mean() - 1.0) < 0.025
    # exact for an exponential upper tail
    e = stats.expon(scale=10.0)
    assert quantile_grid_mean(e.ppf(ql)[:, None], ql)[0] == pytest.approx(10.0, rel=0.005)


def test_mixture_quantiles_are_the_mixture_not_the_average_of_quantiles():
    from scipy import optimize, stats

    ql = np.array([0.01, 0.05] + [round(0.05 * k, 2) for k in range(2, 19)] + [0.95, 0.99])
    draws = np.stack([stats.norm(0, 1).ppf(ql), stats.norm(4, 1).ppf(ql)])[:, :, None]
    got = mixture_quantiles(draws, ql, np.array([0.1, 0.5, 0.9]))[:, 0]

    def cdf(y: float) -> float:
        return 0.5 * (stats.norm.cdf(y) + stats.norm.cdf(y - 4.0))

    truth = [optimize.brentq(lambda y, a=a: cdf(y) - a, -10, 15) for a in (0.1, 0.5, 0.9)]
    np.testing.assert_allclose(got, truth, atol=0.02)
    # one draw: its own quantiles back, knots exact
    one = eval_quantile_function(draws[0], ql, np.array([0.1, 0.5, 0.9]))[:, 0]
    np.testing.assert_allclose(one, stats.norm.ppf([0.1, 0.5, 0.9]), atol=1e-12)


# ---------------------------------------------------------------- Z5 rollout


def _random_walk_stub() -> Chronos2Estimator:
    """Each block is forecast at the context's last value, +/-1 at the 10th/90th percentiles."""
    est = Chronos2Estimator(context_length=48, prediction_length=24, device="cpu")
    est._pipeline = object()
    est._quantiles = np.array([0.1, 0.5, 0.9])

    def forecast(items, cols, horizon):
        return np.stack(
            [np.stack([np.full(horizon, h[-1] + d) for d in (-1.0, 0.0, 1.0)]) for h, _, _ in items]
        )

    est._forecast_blocks = forecast  # type: ignore[method-assign]
    return est


def _cf_frame() -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=200 + 144, freq="h")
    return pd.DataFrame({"value": 20.0 + np.sin(np.arange(len(idx))), "ws": 1.0}, index=idx)


def test_path_rollout_propagates_uncertainty_the_median_rollout_drops():
    """Feeding back the median keeps every later block's band at one block's width."""
    df = _cf_frame()
    kw = {"intervention_date": df.index[200], "validation_hours": 48, "max_horizon": 144}
    med = _random_walk_stub().counterfactual(df, "value", **kw)
    paths = _random_walk_stub().counterfactual(df, "value", rollout="paths", n_paths=64, **kw)
    w_med = (med.counterfactual_p90 - med.counterfactual_p10).to_numpy()
    w_path = (paths.counterfactual_p90 - paths.counterfactual_p10).to_numpy()
    np.testing.assert_allclose(w_med, 2.0, atol=1e-9)
    assert w_path[:24].mean() == pytest.approx(2.0, abs=0.05)  # first block: one law
    assert w_path[-24:].mean() > 1.8 * w_path[:24].mean()  # sixth block: six steps of drift
    assert paths.summary["rollout"] == "paths" and paths.summary["n_paths"] == 64
    with pytest.raises(ValueError, match="n_paths"):
        _random_walk_stub().counterfactual(df, "value", rollout="paths", n_paths=1, **kw)


# ---------------------------------------------------------------- Z7 pairing


def test_auto_pairing_stays_finite_where_the_factual_forecast_nears_zero():
    design = ICNDesign()
    obs = np.array([5.0, 0.4, 12.0, 3.0])
    fact = np.array([5.0, 1e-4, 12.0, 3.0])  # the 2nd hour forecast ~0
    cf = np.array([[6.0, 0.5, 11.0, 3.5], [6.2, 0.7, 11.4, 3.3]])
    mode, *_, paired = _compute_anchor_paired(obs, obs, fact, cf, design, True)
    assert mode == "log_ratio"
    assert np.all(np.isfinite(paired)) and paired.max() < 20.0
    ratio_design = ICNDesign(paired_mode="ratio")
    *_, ratio = _compute_anchor_paired(obs, obs, fact, cf, ratio_design, True)
    assert ratio[1] > 1000.0  # what auto used to give: 0.4 * 0.6 / 1e-4
    neg = obs - 4.0
    mode_neg, *_ = _compute_anchor_paired(neg, neg, fact, cf, design, True)
    assert mode_neg == "additive"


# ---------------------------------------------------------------- world model


def _wm_frame(n: int = 24 * 60, seed: int = 0, background: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="h")
    hr = idx.hour.to_numpy()
    blh = np.exp(
        np.log(600)
        + 0.5 * np.sin(2 * np.pi * (hr - 9) / 24)
        + np.convolve(rng.normal(0, 0.3, n), np.ones(12) / 12, "same")
    )
    r = np.zeros(n)
    u = rng.normal(0, 0.25, n)
    for t in range(1, n):
        r[t] = 0.8 * r[t - 1] + u[t]
    y = background + 40.0 * (600 / blh) * np.exp(r)
    return pd.DataFrame({"pm": y, "blh": blh}, index=idx)


@pytest.fixture(scope="module")
def bg_model() -> tuple[SeparableWorldModel, pd.DataFrame]:
    df = _wm_frame(background=8.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wm = SeparableWorldModel(background="quantile", bg_quantile=0.05).fit(df, "pm", ["blh"])
    return wm, df


def test_the_below_background_deficit_is_carried_not_raised_to_background(bg_model):
    wm, df = bg_model
    y = df[["pm"]].to_numpy()
    bg = float(wm._bg_offset[0])
    short = wm.shortfall(y)
    below = y[:, 0] < bg
    assert 0.02 < below.mean() < 0.1
    np.testing.assert_allclose(short[~below], 0.0)
    np.testing.assert_allclose(short[below, 0], y[below, 0] - bg)
    np.testing.assert_allclose(wm.decode(wm.encode(y)) + short, y, atol=1e-9)

    # The no-change scenario returns the record itself, the hours below background included.
    ro = wm.counterfactual_rollout(df, start=df.index[-24 * 7], end=df.index[-1])
    np.testing.assert_allclose(ro.counterfactual["pm"], ro.actual["pm"], atol=1e-8)
    meta = wm.normalise(df, method="exact").metadata
    assert meta["below_background_fraction"] == pytest.approx(below.mean())


@pytest.fixture(scope="module")
def plain_model() -> tuple[SeparableWorldModel, pd.DataFrame]:
    df = _wm_frame(seed=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wm = SeparableWorldModel().fit(df, "pm", ["blh"])
    return wm, df


def test_rollout_bands_replace_the_disturbance_rather_than_add_it(plain_model):
    """Unchanged weather: the paired counterfactual is the record, and an 80% band covers ~80%.

    Adding fresh residuals to a state that already holds the realised one
    covered 100%.
    """
    wm, df = plain_model
    ro = wm.counterfactual_rollout(
        df, start=df.index[-24 * 14], end=df.index[-1], met_shifts={"blh": ("*", 1.0)}, n_boot=200
    )
    act = ro.actual["pm"].to_numpy()
    lo, hi = ro.counterfactual_p10["pm"].to_numpy(), ro.counterfactual_p90["pm"].to_numpy()
    np.testing.assert_allclose(ro.counterfactual["pm"], act, atol=1e-8)
    assert 0.6 < np.mean((act >= lo) & (act <= hi)) < 0.95


@pytest.mark.parametrize("gamma", [1.0, 0.5, 0.0])
def test_emission_scaling_is_exact_for_any_power(gamma):
    """Halving the emission of a multiplicative series halves it, whatever the warp."""
    df = _wm_frame(seed=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wm = SeparableWorldModel(fixed_gamma=gamma).fit(df, "pm", ["blh"])
    win = (df.index[-24 * 7], df.index[-1])
    cf = wm.counterfactual_rollout(df, start=win[0], end=win[1], species_scale={"pm": 0.5})
    truth = 0.5 * df.loc[win[0] : win[1], "pm"].to_numpy()
    np.testing.assert_allclose(cf.counterfactual["pm"].to_numpy(), truth, rtol=1e-9)


def test_emission_scaling_scales_the_excess_over_background(bg_model):
    wm, df = bg_model
    win = (df.index[-24 * 7], df.index[-1])
    cf = wm.counterfactual_rollout(df, start=win[0], end=win[1], species_scale={"pm": 0.5})
    y = df.loc[win[0] : win[1], "pm"].to_numpy()
    bg = float(wm._bg_offset[0])
    expect = np.where(y >= bg, bg + 0.5 * (y - bg), y)  # a deficit is carried, not scaled
    np.testing.assert_allclose(cf.counterfactual["pm"].to_numpy(), expect, rtol=1e-9)


def test_mix_then_warp_mean_is_exact_for_several_species():
    """Decoding is linear in the warped coordinates, so each mean needs only marginals."""
    rng = np.random.default_rng(5)
    df = _wm_frame(n=24 * 40, seed=5)
    e = np.exp(rng.normal(0, 0.3, len(df)))
    df["no2"] = 0.4 * df["pm"] * e
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wm = SeparableWorldModel(coordinate_order="mix_then_warp").fit(df, ["no2", "pm"], ["blh"])
    if wm._coord_order != "mix_then_warp":
        pytest.skip("the fit did not keep mix_then_warp")
    wm._W = np.array([[1.0, 0.0], [0.5, 1.0]])  # det 1, non-negative: a real mixing
    wm._W_inv = np.linalg.inv(wm._W)
    exact = wm.normalise(df, method="exact")
    mc = wm.normalise(df, method="mc", n_samples=3000, seed=0)
    assert exact.metadata["method"] == "exact"
    for col in ("no2_normalised", "pm_normalised"):
        a, b = exact.df[col].to_numpy(), mc.df[col].to_numpy()
        assert abs(a.mean() / b.mean() - 1.0) < 0.003
        assert np.median(np.abs(a / b - 1.0)) < 0.01
    with pytest.raises(ValueError, match="joint law"):
        wm.normalise(df, method="exact", quantiles=(0.1, 0.9))
    assert wm.normalise(df, quantiles=(0.1, 0.9), n_samples=20).metadata["method"] == "mc"


# ---------------------------------------------------------------- W4 multisite


def test_regional_what_if_removes_the_level_only_when_told_it():
    rng = np.random.default_rng(0)
    n = 24 * 60
    idx = pd.date_range("2024-01-01", periods=n, freq="h")
    blh = np.exp(np.log(600) + 0.5 * np.sin(2 * np.pi * (idx.hour.to_numpy() - 9) / 24))
    reg = np.convolve(rng.normal(0, 1, n), np.ones(48) / 48, "same") * 6 + 15
    rows = [
        pd.DataFrame(
            {
                "date": idx,
                "ID": f"S{s}",
                "value": loc + lam * reg + 0.5 * rng.normal(0, 1, n) + 10 * (600 / blh - 1),
                "blh": blh,
            }
        )
        for s, (loc, lam) in enumerate([(5, 1.0), (10, 0.8), (3, 1.2)])
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ms = fit_multisite_world_model(pd.concat(rows), met_cols=["blh"])
    anomaly = ms.regional_what_if("S0")
    assert abs(anomaly["difference"].mean()) < 0.5
    assert anomaly.attrs["removes"] == "fluctuation"
    level = ms.regional_what_if("S0", regional_level=15.0)
    assert level["difference"].mean() == pytest.approx(15.0, abs=0.5)
    assert level.attrs["removes"] == "level_and_fluctuation"
    series = ms.regional_what_if("S0", regional_level=pd.Series(15.0, index=idx))
    np.testing.assert_allclose(series["counterfactual"], level["counterfactual"])
    floor = ms.regional_what_if("S0", regional_level="network_floor")
    assert floor["regional_level"].iloc[0] > 15.0  # the floor site has local sources too
    with pytest.raises(ValueError, match="network_floor"):
        ms.regional_what_if("S0", regional_level="floor")


# ---------------------------------------------------------------- J1/J2 JEPA SCM


def _scm_panel(missing_post: bool = True) -> tuple[pd.DataFrame, pd.Timestamp]:
    rng = np.random.default_rng(9)
    n = 24 * 60
    n_pre = 24 * 40
    idx = pd.date_range("2024-01-01", periods=n, freq="h")
    t = np.arange(n, dtype=float)
    ws = {
        u: np.clip(4 + 2 * np.sin(2 * np.pi * t / (60 + 7 * i)) + rng.normal(0, 0.3, n), 0.5, 12)
        for i, u in enumerate(("T", "A", "B", "C"))
    }
    met = {u: 20.0 * np.exp(-ws[u] / 2.5) for u in ws}
    a = 30 + 8 * np.sin(2 * np.pi * t / 168)
    b = 50 + 6 * np.cos(2 * np.pi * t / 100)
    c = 40 + 5 * np.sin(2 * np.pi * t / 37)
    y = {
        "T": 5.0 + 0.5 * a + 0.5 * b + met["T"] + rng.normal(0, 0.3, n),
        "A": a + met["A"] + rng.normal(0, 0.3, n),
        "B": b + met["B"] + rng.normal(0, 0.3, n),
        "C": c + met["C"] + rng.normal(0, 0.3, n),
    }
    y["T"][n_pre:] -= 10.0
    if missing_post:
        y["T"][n_pre + 100 : n_pre + 160] = np.nan
    panel = pd.concat(
        [pd.DataFrame({"date": idx, "ID": u, "value": y[u], "ws": ws[u]}) for u in y],
        ignore_index=True,
    )
    return panel, idx[n_pre]


def test_jepa_scm_fits_its_weights_to_the_deweathered_outcome():
    panel, cutoff = _scm_panel()
    kw = {"met_cols": ["ws"], "treated_unit": "T", "cutoff_date": cutoff, "met_head": "gam"}
    res = jepa_scm(panel, **kw)
    latent = jepa_scm(panel, weights="latent", **kw)
    assert res.weights.sum() == pytest.approx(1.0)
    assert res.weights.get("A", 0) == pytest.approx(0.5, abs=0.1)
    assert res.weights.get("B", 0) == pytest.approx(0.5, abs=0.1)
    assert res.pre_rmspe < 1.0
    assert res.pre_rmspe <= latent.pre_rmspe + 1e-9
    assert res.att == pytest.approx(-10.0, abs=1.0)
    assert "latent_weight" in res.donor_table.columns
    assert res.diagnostics["weights"] == "outcome"
    with pytest.raises(ValueError, match="weights"):
        jepa_scm(panel, weights="pca", **kw)


def test_jepa_scm_leaves_missing_hours_out_and_reports_a_placebo_p_value():
    panel, cutoff = _scm_panel()
    res = jepa_scm(panel, met_cols=["ws"], treated_unit="T", cutoff_date=cutoff)
    gap = res.synthetic.index[(res.synthetic.index >= cutoff)][100:160]
    assert res.synthetic.loc[gap, "effect"].isna().all()  # not a filled constant run
    assert res.diagnostics["n_post_missing"] == 60
    assert np.isfinite(res.att_hac_se)
    tbl = res.diagnostics["placebo"]
    assert set(tbl["unit"]) == {"A", "B", "C"}
    # the treated unit's -10 dominates every placebo: the smallest p a 3-donor pool allows
    assert res.placebo_p_value == pytest.approx(0.25)


def test_jepa_scm_reports_a_conformal_interval_and_a_wider_hac_error():
    """The ATT is a post-minus-pre mean, so its HAC error includes the pre-cutoff shift.

    The refitting conformal interval re-estimates everything under each null.
    """
    from normet.core.hac import newey_west_se_mean

    panel, cutoff = _scm_panel(missing_post=False)
    res = jepa_scm(panel, met_cols=["ws"], treated_unit="T", cutoff_date=cutoff, placebo=False)
    assert res.att_ci_high < 0.0  # the -10 effect is excluded from zero
    assert res.att_ci_low < res.att < res.att_ci_high
    assert res.att_p_value < 0.05
    assert res.diagnostics["inference"] == "conformal"
    post = res.synthetic.loc[res.synthetic.index >= cutoff, "effect"].to_numpy()
    assert res.att_hac_se >= newey_west_se_mean(post, bandwidth="andrews")[0]

    fast = jepa_scm(
        panel, met_cols=["ws"], treated_unit="T", cutoff_date=cutoff, placebo=False, inference="hac"
    )
    assert np.isnan(fast.att_ci_low) and np.isnan(fast.att_p_value)
    assert fast.att == pytest.approx(res.att)
    with pytest.raises(ValueError, match="inference"):
        jepa_scm(
            panel, met_cols=["ws"], treated_unit="T", cutoff_date=cutoff, inference="bootstrap"
        )


def test_conformal_inference_keeps_an_intraday_cutoff():
    from normet.causal.inference import conformal_inference

    panel, cutoff = _scm_panel(missing_post=False)
    intraday = cutoff + pd.Timedelta(hours=13)
    res = conformal_inference(
        panel,
        date_col="date",
        unit_col="ID",
        outcome_col="value",
        treated_unit="T",
        cutoff_date=str(intraday),
        scm_backend="jepa",
        met_cols=["ws"],
        placebo=False,
        inference="hac",
        grid_points=5,
    )
    n_pre_expected = int((pd.DatetimeIndex(panel.loc[panel["ID"] == "T", "date"]) < intraday).sum())
    assert res["n_pre"] == n_pre_expected
