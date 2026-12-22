"""Functional tests for synthetic-control uncertainty / effect bands."""

import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from normet.causal.bands import effect_bands_space, plot_event_study, uncertainty_bands

DONORS = ["D1", "D2", "D3", "D4", "D5", "D6"]


def _common(**kw):
    return dict(
        date_col="date",
        unit_col="ID",
        outcome_col="value",
        treated_unit="T",
        cutoff_date="2023-05-01",
        donors=DONORS,
        scm_backend="scm",
        **kw,
    )


def test_uncertainty_bands_jackknife(scm_panel):
    out = uncertainty_bands(scm_panel, **_common(method="jackknife", n_cores=1))
    assert {"treated", "low", "high", "jackknife_effects"} <= set(out)
    assert (out["low"] <= out["high"] + 1e-9).all()
    # One leave-one-donor-out effect path per donor.
    assert out["jackknife_effects"].shape[1] == len(DONORS)


def test_jackknife_variance_uses_the_fits_that_succeeded(scm_panel, monkeypatch):
    """A failed leave-one-out fit must not be counted in the (n-1)/n factor.

    ``n`` was the donor-pool size even when a fit had failed, so the band was
    inflated for a replication that never entered the variance.
    """
    bands_mod = sys.modules["normet.causal.bands"]
    real = bands_mod.run_scm

    def flaky(*, donors, **kwargs):
        # Fail exactly the fit that drops D3 (the others still include it).
        if "D3" not in donors:
            raise RuntimeError("fit failed")
        return real(donors=donors, **kwargs)

    monkeypatch.setattr(bands_mod, "run_scm", flaky)
    # the in-sample part alone: the out-of-sample term does not depend on the refits
    out = uncertainty_bands(
        scm_panel, **_common(method="jackknife", n_cores=1), out_of_sample=False
    )

    jack = out["jackknife_effects"]
    assert jack.shape[1] == len(DONORS) - 1
    m = jack.shape[1]
    se = np.sqrt(((m - 1) / m) * ((jack.sub(jack.mean(axis=1), axis=0) ** 2).sum(axis=1)))
    z = float(norm.ppf(0.5 + 0.95 / 2.0))
    np.testing.assert_allclose(out["high"], out["treated"]["effect"] + z * se)
    np.testing.assert_allclose(out["low"], out["treated"]["effect"] - z * se)


def test_uncertainty_bands_bootstrap_reproducible(scm_panel):
    # Same random_state must give identical bands (per-replicate seeding).
    o1 = uncertainty_bands(
        scm_panel, **_common(method="bootstrap", B=12, random_state=0, n_cores=1)
    )
    o2 = uncertainty_bands(
        scm_panel, **_common(method="bootstrap", B=12, random_state=0, n_cores=1)
    )
    assert (o1["low"] <= o1["high"] + 1e-9).all()
    pd.testing.assert_series_equal(o1["low"], o2["low"])
    pd.testing.assert_series_equal(o1["high"], o2["high"])


def test_effect_bands_space_quantile():
    idx = pd.date_range("2023-01-01", periods=5, freq="D")
    treated = pd.DataFrame({"effect": [0.0, 1.0, 2.0, 3.0, 4.0]}, index=idx)
    placebos = {
        f"D{i}": pd.DataFrame({"effect": np.linspace(-1.0, 1.0, 5) * i}, index=idx)
        for i in range(1, 5)
    }
    out = effect_bands_space({"treated": treated, "placebos": placebos}, level=0.9)
    assert {"effect", "lower", "upper"} <= set(out.columns)
    assert (out["lower"] <= out["upper"] + 1e-9).all()


def test_effect_bands_space_no_placebos_returns_nan():
    idx = pd.date_range("2023-01-01", periods=3, freq="D")
    treated = pd.DataFrame({"effect": [1.0, 2.0, 3.0]}, index=idx)
    out = effect_bands_space({"treated": treated, "placebos": {}})
    assert out["lower"].isna().all()
    assert out["upper"].isna().all()


def _event_study_frame() -> pd.DataFrame:
    """20 daily points before the cutoff, 10 after, with a +3 level shift."""
    idx = pd.date_range("2023-01-01", periods=30, freq="D")
    effect = np.r_[np.zeros(20), np.full(10, 3.0)]
    effect[:20:3] = 0.5  # a little pre-period scatter, well clear of the jump
    return pd.DataFrame({"effect": effect}, index=idx)


def test_plot_event_study_structure():
    df = _event_study_frame()
    ax = plot_event_study(df, cutoff_date="2023-01-21")
    plt.close(ax.figure)

    # The two series are named by period, and nothing else carries a label.
    labels = {ln.get_label() for ln in ax.lines if not ln.get_label().startswith("_")}
    assert labels == {"pre-period", "post-period"}

    pre, post = (ln for ln in ax.lines if ln.get_label() in {"pre-period", "post-period"})
    assert len(pre.get_xdata()) == 20
    assert len(post.get_xdata()) == 10
    # Event time is a period count: pre runs -20..-1, post starts at 0.
    assert pre.get_xdata()[0] == -20 and pre.get_xdata()[-1] == -1
    assert post.get_xdata()[0] == 0 and post.get_xdata()[-1] == 9
    # The shift shows up where it was injected.
    assert np.allclose(post.get_ydata(), 3.0)
    assert np.allclose(pre.get_ydata()[:3], [0.5, 0.0, 0.0])


def test_plot_event_study_band_starts_at_cutoff():
    df = _event_study_frame()
    band = pd.DataFrame(
        {
            "p10": np.full(10, 1.0),
            "p90": np.full(10, 5.0),
            "ci_lo": np.full(10, 0.5),
            "ci_hi": np.full(10, 5.5),
        }
    )
    ax = plot_event_study({"treated": df}, cutoff_date="2023-01-21", band=band)
    plt.close(ax.figure)

    (fill,) = ax.collections
    assert fill.get_label() == "placebo band"
    xs = fill.get_paths()[0].vertices[:, 0]
    # ci_lo/ci_hi win over p10/p90 when both are present, and the band covers
    # only the post-period: x runs from event time 0 to 9.
    assert xs.min() == 0 and xs.max() == 9
    assert np.allclose(fill.get_paths()[0].vertices[:, 1].min(), 0.5)


def test_plot_event_study_aligns_date_indexed_band():
    df = _event_study_frame()
    band = pd.DataFrame({"lower": 1.0, "upper": 2.0}, index=df.index)
    ax = plot_event_study(df, cutoff_date="2023-01-21", band=band)
    plt.close(ax.figure)

    # A date-indexed band spans the whole window; only its post rows are drawn.
    (fill,) = ax.collections
    xs = fill.get_paths()[0].vertices[:, 0]
    assert xs.min() == 0 and xs.max() == 9


def test_plot_event_study_rejects_bad_input():
    with pytest.raises(ValueError, match="effect"):
        plot_event_study(pd.DataFrame({"observed": [1.0]}), cutoff_date="2023-01-01")
    with pytest.raises(ValueError, match="indexed by dates"):
        plot_event_study(pd.DataFrame({"effect": [1.0, 2.0]}), cutoff_date="2023-01-01")
    with pytest.raises(ValueError, match="ci_lo"):
        plot_event_study(
            _event_study_frame(),
            cutoff_date="2023-01-21",
            band=pd.DataFrame({"low": [1.0]}),
        )
    with pytest.raises(ValueError, match="cover the post-period"):
        plot_event_study(
            _event_study_frame(),
            cutoff_date="2023-01-21",
            band=pd.DataFrame(
                {"low": [1.0], "high": [2.0]}, index=pd.date_range("2020-01-01", periods=1)
            ),
        )


def _null_factor_panel(seed: int, n: int = 160, n_pre: int = 110, n_donors: int = 8):
    """A factor-model panel with AR(1) noise and no treatment effect."""
    rng = np.random.default_rng(seed)

    def ar(phi: float) -> np.ndarray:
        e, x = rng.normal(0.0, 1.0, n), np.zeros(n)
        for t in range(1, n):
            x[t] = phi * x[t - 1] + e[t]
        return x * np.sqrt(1.0 - phi * phi)

    f = np.column_stack([2.0 * np.sin(2 * np.pi * np.arange(n) / 60.0), 2.0 * ar(0.95)])
    lam = rng.uniform(0.5, 1.5, (n_donors, 2))
    mu = rng.normal(10.0, 2.0, n_donors)
    y = {f"D{j}": mu[j] + f @ lam[j] + ar(0.6) for j in range(n_donors)}
    # inside the donors' hull, so the weights can match the level
    w = np.array([0.5, 0.3, 0.2])
    y["T"] = w @ mu[:3] + f @ (w @ lam[:3]) + ar(0.6)
    dates = pd.date_range("2022-01-01", periods=n, freq="D")
    frame = pd.concat(
        [pd.DataFrame({"date": dates, "ID": u, "value": v}) for u, v in y.items()],
        ignore_index=True,
    )
    return frame, dates[n_pre].strftime("%Y-%m-%d")


def test_bands_cover_the_effect_once_the_out_of_sample_shock_is_counted():
    """Pointwise bands and the ATT interval must cover a zero effect at about the nominal rate.

    Refitting on resampled donors measures only the error of the weights. The
    treated unit's own shock at each post-period time is a second error that
    no refit can see (Cattaneo, Feng & Titiunik 2021). Without it, the 95 %
    bands covered about half the post-period points of a null panel.
    """
    point_new, point_old, att_cover = [], [], []
    for seed in range(60):
        df, cutoff = _null_factor_panel(seed)
        kw = dict(
            date_col="date",
            unit_col="ID",
            outcome_col="value",
            treated_unit="T",
            cutoff_date=cutoff,
            scm_backend="ascm",
            method="jackknife",
            n_cores=1,
        )
        new = uncertainty_bands(df, **kw)
        old = uncertainty_bands(df, **kw, out_of_sample=False)
        post = new["treated"].index >= pd.Timestamp(cutoff)
        for out, sink in ((new, point_new), (old, point_old)):
            lo, hi = out["low"].to_numpy()[post], out["high"].to_numpy()[post]
            sink.append(float(np.mean((lo <= 0.0) & (hi >= 0.0))))
        att_cover.append(new["att_low"] <= 0.0 <= new["att_high"])
    assert 0.90 <= np.mean(point_new) <= 0.99, np.mean(point_new)
    assert np.mean(point_old) < 0.85, np.mean(point_old)
    assert 0.88 <= np.mean(att_cover) <= 1.0, np.mean(att_cover)


def test_out_of_sample_term_is_the_pre_period_residual_spread(scm_panel):
    """The added half-width is the pre-period residual spread, combined in quadrature."""
    new = uncertainty_bands(scm_panel, **_common(method="jackknife", n_cores=1))
    old = uncertainty_bands(
        scm_panel, **_common(method="jackknife", n_cores=1), out_of_sample=False
    )
    z = float(norm.ppf(0.975))
    half_new = (new["high"] - new["treated"]["effect"]) / z
    half_old = (old["high"] - old["treated"]["effect"]) / z
    oos = np.sqrt(half_new**2 - half_old**2)
    np.testing.assert_allclose(oos.to_numpy(), new["out_of_sample_sd"], rtol=1e-9)
    eff = new["treated"]["effect"]
    pre = eff[eff.index < pd.Timestamp("2023-05-01")].to_numpy()
    # at least the residual mean square of the pre-period fit
    assert new["out_of_sample_sd"] >= np.sqrt(np.mean(pre**2))
    assert new["att_low"] <= new["att"] <= new["att_high"]
    assert 0.0 <= new["att_p_value"] <= 1.0


def test_bootstrap_bands_add_the_out_of_sample_half_width(scm_panel):
    kw = _common(method="bootstrap", B=20, random_state=3, n_cores=1)
    new = uncertainty_bands(scm_panel, **kw)
    old = uncertainty_bands(scm_panel, **kw, out_of_sample=False)
    eff = new["treated"]["effect"]
    h = float(norm.ppf(0.975)) * new["out_of_sample_sd"]
    np.testing.assert_allclose(
        new["high"] - eff, np.hypot(np.maximum(old["high"] - eff, 0.0), h), rtol=1e-9
    )
    np.testing.assert_allclose(
        eff - new["low"], np.hypot(np.maximum(eff - old["low"], 0.0), h), rtol=1e-9
    )


def _overfit_panel() -> tuple[pd.DataFrame, str]:
    # A factor panel on which MC-NNM's CV lambda lets the low-rank term, and mlscm's
    # learner, pass close to the treated unit's observed pre-period cells.
    rng = np.random.default_rng(6)
    T, J = 320, 12
    t = np.arange(T)

    def ar(p: float) -> np.ndarray:
        x, e = np.zeros(T), rng.normal(0, 1, T)
        for k in range(1, T):
            x[k] = p * x[k - 1] + e[k]
        return x * np.sqrt(1 - p * p)

    f = np.column_stack([2 * np.sin(2 * np.pi * t / 120), 2 * ar(0.95)])
    Y = 20 + rng.normal(0, 3, J + 1) + f @ rng.uniform(0.5, 1.5, (J + 1, 2)).T
    Y = Y + np.column_stack([ar(0.5) for _ in range(J + 1)])
    dates = pd.date_range("2023-01-01", periods=T, freq="D")
    paths = {f"D{j}": Y[:, j] for j in range(J)} | {"T": Y[:, J]}
    df = pd.concat(
        [pd.DataFrame({"date": dates, "ID": k, "value": v}) for k, v in paths.items()],
        ignore_index=True,
    )
    return df, str(dates[240].date())


def test_mcnnm_pre_holdout_measures_the_post_period_error():
    from normet.causal.variants import scm_mcnnm

    df, cut = _overfit_panel()
    syn = scm_mcnnm(
        df,
        date_col="date",
        unit_col="ID",
        outcome_col="value",
        treated_unit="T",
        cutoff_date=cut,
        pre_holdout=True,
    )["synthetic"]
    pre = syn.index < pd.Timestamp(cut)
    rms = lambda v: float(np.sqrt(np.mean(np.square(v))))  # noqa: E731
    in_sample, held, post = (
        rms(syn.loc[pre, "effect"]),
        rms(syn.loc[pre, "effect_holdout"]),
        rms(syn.loc[~pre, "effect"]),
    )
    assert syn.loc[~pre, "effect_holdout"].isna().all()
    # With properly converged two-way fixed effects (L no longer carries oscillating time_fe),
    # CV selects a stronger nuclear-norm penalty (lam ~ 14.1), reducing in-sample overfitting
    # (~0.83 vs ~1.02 held-out and ~1.07 post), while held-out still strictly exceeds in-sample.
    assert held > 1.15 * in_sample
    assert abs(held / post - 1.0) < 0.25  # the held-out error is the post-period one


def test_mcnnm_bands_take_the_out_of_sample_term_from_the_holdout():
    from normet.causal.bands import _out_of_sample_error

    df, cut = _overfit_panel()
    kw = dict(date_col="date", unit_col="ID", outcome_col="value", treated_unit="T")
    out = uncertainty_bands(df, cutoff_date=cut, scm_backend="mcnnm", method="jackknife", **kw)
    from normet.causal import run_scm

    base = run_scm(df=df, cutoff_date=cut, donors=None, scm_backend="mcnnm", **kw)
    eff = base["effect"].to_numpy(dtype=float)
    pre_rows = np.asarray(base.index < pd.Timestamp(cut))
    in_sample = _out_of_sample_error(eff, pre_rows, 12)
    assert in_sample is not None
    assert out["out_of_sample_sd"] > 1.15 * np.sqrt(in_sample[0])


def test_mlscm_pre_holdout_measures_the_post_period_error():
    pytest.importorskip("flaml.automl")
    from normet.causal.mlscm import mlscm

    df, cut = _overfit_panel()
    with pytest.warns(Warning):
        syn = mlscm(
            df,
            date_col="date",
            unit_col="ID",
            outcome_col="value",
            treated_unit="T",
            donors=[f"D{j}" for j in range(12)],
            cutoff_date=cut,
            model_config={"max_iter": 4},
            pre_holdout=True,
            base=None,  # the learner alone, which fits the pre period closely
        )
    pre = syn.index < pd.Timestamp(cut)
    rms = lambda v: float(np.sqrt(np.mean(np.square(v))))  # noqa: E731
    in_sample, held, post = (
        rms(syn.loc[pre, "effect"]),
        rms(syn.loc[pre, "effect_holdout"]),
        rms(syn.loc[~pre, "effect"]),
    )
    assert syn.loc[~pre, "effect_holdout"].isna().all()
    assert syn.loc[pre, "effect_holdout"].notna().all()
    assert held > 1.5 * in_sample  # the learner fits the pre-period outcomes it trains on
    # out of sample, as the post period is; a third of the training data is left out
    # per block, so it errs on the high side
    assert 0.8 < held / post < 1.5


def test_mlscm_bands_take_the_out_of_sample_term_from_the_holdout():
    pytest.importorskip("flaml.automl")
    from normet.causal import run_scm
    from normet.causal.bands import _out_of_sample_error

    df, cut = _overfit_panel()
    kw = dict(
        date_col="date",
        unit_col="ID",
        outcome_col="value",
        treated_unit="T",
        model_config={"max_iter": 4},
        base=None,  # the learner alone, which fits the pre period closely
    )
    out = uncertainty_bands(
        df, cutoff_date=cut, scm_backend="mlscm", method="jackknife", n_cores=1, **kw
    )
    base = run_scm(df=df, cutoff_date=cut, donors=None, scm_backend="mlscm", **kw)
    eff = base["effect"].to_numpy(dtype=float)
    in_sample = _out_of_sample_error(eff, np.asarray(base.index < pd.Timestamp(cut)), 12)
    assert in_sample is not None
    assert out["out_of_sample_sd"] > 1.5 * np.sqrt(in_sample[0])


def test_bands_compute_the_holdout_for_the_base_fit_only(monkeypatch):
    import normet.causal.bands as bands_mod

    df, cut = _overfit_panel()
    seen: list[object] = []
    real = bands_mod.run_scm

    def spy(**kw):
        seen.append(kw.get("pre_holdout"))
        return real(**kw)

    monkeypatch.setattr(bands_mod, "run_scm", spy)
    kw = dict(date_col="date", unit_col="ID", outcome_col="value", treated_unit="T")
    uncertainty_bands(
        df,
        cutoff_date=cut,
        scm_backend="mcnnm",
        method="jackknife",
        n_cores=1,
        pre_holdout=True,
        **kw,
    )
    # the base fit, then one refit per donor, none of which needs held-out effects
    assert seen[0] is True
    assert len(seen) == 13 and not any(seen[1:])


@pytest.mark.parametrize("method", ["jackknife", "bootstrap"])
def test_pointwise_bands_from_held_out_effects_add_no_refit_spread(method):
    # Held-out effects already hold the fit's own error at a new time; the refits'
    # spread is part of it and is not added again.
    df, cut = _overfit_panel()
    kw = dict(date_col="date", unit_col="ID", outcome_col="value", treated_unit="T")
    extra = {"B": 20} if method == "bootstrap" else {}
    out = uncertainty_bands(
        df, cutoff_date=cut, scm_backend="mcnnm", method=method, n_cores=1, **extra, **kw
    )
    half = ((out["high"] - out["low"]) / 2.0).to_numpy(dtype=float)
    np.testing.assert_allclose(half, norm.ppf(0.975) * out["out_of_sample_sd"], rtol=1e-9)


def test_holdout_blocks_are_near_equal_with_no_short_tail():
    from normet.causal._common import _holdout_blocks

    blocks = _holdout_blocks(np.arange(548), 182)
    assert [b.size for b in blocks] == [183, 183, 182]  # not 182, 182, 182 and a tail of 2
    assert np.array_equal(np.concatenate(blocks), np.arange(548))
    assert len(_holdout_blocks(np.arange(10), 100)) == 2  # one block would leave nothing to fit
    assert _holdout_blocks(np.arange(0), 5) == []


def test_bands_hold_out_pre_period_blocks_on_the_standard_backends():
    from normet.causal import run_scm

    df, cut = _overfit_panel()
    donors = sorted(set(df["ID"]) - {"T"})
    kw = dict(date_col="date", unit_col="ID", outcome_col="value", treated_unit="T")
    out = uncertainty_bands(
        df, cutoff_date=cut, donors=donors, scm_backend="ascm", method="jackknife", **kw
    )
    tr = out["treated"]
    pre = tr.index < pd.Timestamp(cut)
    assert tr.loc[pre, "effect_holdout"].notna().all()
    assert tr.loc[~pre, "effect_holdout"].isna().all()
    # the first block's effects come from a refit that never saw the treated unit there
    first = tr.index[pre][:80]
    hidden = df[~((df["ID"] == "T") & df["date"].isin(first))]
    syn = run_scm(df=hidden, cutoff_date=cut, donors=donors, scm_backend="ascm", **kw)
    np.testing.assert_allclose(
        tr.loc[first, "effect_holdout"].to_numpy(),
        (tr.loc[first, "observed"] - syn["synthetic"].reindex(first)).to_numpy(),
        rtol=1e-9,
        atol=1e-9,
    )
    off = uncertainty_bands(
        df,
        cutoff_date=cut,
        donors=donors,
        scm_backend="ascm",
        method="jackknife",
        pre_holdout=False,
        **kw,
    )
    assert "effect_holdout" not in off["treated"]
    # the pointwise bands keep the in-sample term and the refits' spread over time;
    # the held-out effects set the ATT's level term, where the in-sample fit had
    # absorbed the persistent part of the error
    pd.testing.assert_series_equal(out["low"], off["low"])
    assert out["att_se"] > off["att_se"]


def test_out_of_sample_error_uses_holdout_without_a_dof_correction():
    from normet.causal.bands import _out_of_sample_error

    rng = np.random.default_rng(0)
    eff = rng.normal(0, 1, 300)
    pre_rows = np.arange(300) < 200
    held = np.where(pre_rows, 2.0 * eff, np.nan)
    with_h = _out_of_sample_error(eff, pre_rows, 20, held)
    without = _out_of_sample_error(eff, pre_rows, 20)
    assert with_h is not None and without is not None
    # point variance = mean(held^2) * 1 + level term, against mean(eff^2) * n/(n-21) + level
    level = with_h[0] - float(np.mean(held[pre_rows] ** 2))
    assert level >= 0.0
    assert with_h[0] > 3.0 * without[0]


def test_jackknife_att_se_survives_a_missing_post_day(scm_panel):
    """One unobserved post day used to blank every refit's mean and drop the donor term."""
    kw = _common(method="jackknife", n_cores=1, out_of_sample=False)
    full = uncertainty_bands(scm_panel, **kw)
    dates = pd.to_datetime(scm_panel["date"])
    day = dates[dates >= pd.Timestamp("2023-05-01")].sort_values().unique()[3]
    gappy = scm_panel.copy()
    gappy.loc[(gappy["ID"] == "T") & (dates == day), "value"] = np.nan
    out = uncertainty_bands(gappy, **kw)
    assert out["att_se"] == pytest.approx(full["att_se"], rel=0.25)
    assert out["att_low"] < out["att"] < out["att_high"]


def test_att_interval_is_undefined_without_a_spread_estimate(scm_panel, monkeypatch):
    """A single usable refit gives no variance: the interval is unknown, not zero-width."""
    bands_mod = sys.modules["normet.causal.bands"]
    real = bands_mod.run_scm

    def only_one(*, donors, **kwargs):
        if len(donors) < len(DONORS) and "D1" in donors:
            raise RuntimeError("fit failed")
        return real(donors=donors, **kwargs)

    monkeypatch.setattr(bands_mod, "run_scm", only_one)
    out = uncertainty_bands(
        scm_panel, **_common(method="jackknife", n_cores=1), out_of_sample=False
    )
    assert np.isfinite(out["att"])
    assert np.isnan(out["att_low"]) and np.isnan(out["att_high"])
