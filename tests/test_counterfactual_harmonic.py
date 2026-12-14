"""Tests for the harmonic / calendar counterfactual.

``test_predict_is_invariant_to_horizon_length`` is the one that matters.
``_build_feature_matrix`` used to let ``pd.get_dummies(..., drop_first=True)``
pick the reference level from whatever data it was handed, so a short prediction
window dropped a different day-of-week x hour column than ``fit`` had. The
``reindex`` in ``predict`` then filled that column with zeros, quietly putting
every row of that cell on the reference level: predicting the same timestamp
gave a different answer depending on how long the surrounding window was
(0.95 ug/m3 apart on a 34 ug/m3 mean, measured before the fix).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from normet.counterfactual import HarmonicCounterfactual, HarmonicCounterfactualResult


@pytest.fixture(scope="module")
def baseline() -> pd.Series:
    """Hourly series with a diurnal cycle, a weekday step and an annual harmonic."""
    idx = pd.date_range("2019-01-01", periods=24 * 400, freq="h")
    rng = np.random.default_rng(0)
    y = (
        30.0
        + 10.0 * np.sin(2 * np.pi * idx.hour / 24.0)
        + 5.0 * (idx.dayofweek < 5)
        + 8.0 * np.sin(2 * np.pi * idx.dayofyear / 365.25)
        + rng.normal(0, 1.0, len(idx))
    )
    return pd.Series(y, index=idx)


@pytest.fixture(scope="module")
def fitted(baseline) -> HarmonicCounterfactual:
    return HarmonicCounterfactual().fit(baseline)


def test_predict_is_invariant_to_horizon_length(fitted, baseline):
    """The same timestamp must get the same prediction in any window."""
    t0 = baseline.index[0]
    long_idx = pd.date_range("2020-02-05", periods=24 * 30, freq="h")
    short_idx = pd.date_range("2020-02-05", periods=24 * 3, freq="h")

    from_long = fitted.predict(long_idx, t0_timestamp=t0).loc[short_idx]
    from_short = fitted.predict(short_idx, t0_timestamp=t0)

    pd.testing.assert_series_equal(from_long, from_short)


def test_predict_is_invariant_for_a_single_hour(fitted, baseline):
    """The degenerate horizon: one row covers one dow x hour cell."""
    t0 = baseline.index[0]
    long_idx = pd.date_range("2020-02-05", periods=24 * 30, freq="h")
    one = pd.date_range("2020-02-05 00:00", periods=1, freq="h")

    np.testing.assert_allclose(
        fitted.predict(long_idx, t0_timestamp=t0).loc[one].to_numpy(),
        fitted.predict(one, t0_timestamp=t0).to_numpy(),
    )


def test_design_matrix_columns_do_not_depend_on_the_window(fitted, baseline):
    """168 dow x hour cells minus the one dropped reference, in every window."""
    t0 = baseline.index[0]
    dh_fit = [c for c in fitted.feature_names if c.startswith("dh_")]
    assert len(dh_fit) == 167

    short = fitted._build_feature_matrix(
        pd.date_range("2020-02-05", periods=24 * 3, freq="h"), t0_timestamp=t0
    )
    assert [c for c in short.columns if c.startswith("dh_")] == dh_fit


def test_fit_requires_a_datetime_index():
    with pytest.raises(ValueError, match="pd.DatetimeIndex"):
        HarmonicCounterfactual().fit(pd.Series([1.0, 2.0, 3.0], index=[0, 1, 2]))


def test_evaluate_intervention_requires_a_datetime_index():
    with pytest.raises(ValueError, match="pd.DatetimeIndex"):
        HarmonicCounterfactual().evaluate_intervention(
            pd.Series([1.0, 2.0, 3.0], index=[0, 1, 2]),
            train_end_date="2019-12-31",
            intervention_start_date="2020-03-23",
        )


def test_predict_before_fit_is_refused():
    with pytest.raises(RuntimeError, match="not fitted"):
        HarmonicCounterfactual().predict(
            pd.date_range("2020-01-01", periods=24, freq="h"),
            t0_timestamp=pd.Timestamp("2020-01-01"),
        )


def test_evaluate_intervention_recovers_an_injected_step():
    """A 40% cut must come back as roughly -40%, with near-zero validation bias."""
    idx = pd.date_range("2019-01-01", periods=24 * 500, freq="h")
    rng = np.random.default_rng(1)
    base = (
        30.0
        + 10.0 * np.sin(2 * np.pi * idx.hour / 24.0)
        + 5.0 * (idx.dayofweek < 5)
        + 8.0 * np.sin(2 * np.pi * idx.dayofyear / 365.25)
        + rng.normal(0, 2.0, len(idx))
    )
    observed = base * np.where(idx >= pd.Timestamp("2020-03-23"), 0.6, 1.0)

    res = HarmonicCounterfactual().evaluate_intervention(
        pd.Series(observed, index=idx),
        train_end_date="2019-12-31",
        intervention_start_date="2020-03-23",
        val_start_date="2020-01-01",
    )

    assert isinstance(res, HarmonicCounterfactualResult)
    assert res.summary_metrics["net_impact_pct"] == pytest.approx(-40.0, abs=3.0)
    # The validation window is pre-intervention, so the counterfactual should
    # track the observations there; a large bias means the fit is extrapolating
    # badly and the headline impact cannot be trusted either.
    assert abs(res.summary_metrics["validation_bias_pct"]) < 5.0


def test_confidence_band_brackets_the_counterfactual():
    idx = pd.date_range("2019-01-01", periods=24 * 200, freq="h")
    rng = np.random.default_rng(2)
    s = pd.Series(30.0 + rng.normal(0, 3.0, len(idx)), index=idx)

    res = HarmonicCounterfactual().evaluate_intervention(
        s, train_end_date="2019-04-30", intervention_start_date="2019-06-01"
    )

    assert (res.counterfactual_p10 <= res.counterfactual_bau).all()
    assert (res.counterfactual_bau <= res.counterfactual_p90).all()
    assert (res.counterfactual_p10 >= 0.0).all()

    df = res.to_dataframe()
    assert list(df.columns) == [
        "observed",
        "counterfactual_bau",
        "counterfactual_p10",
        "counterfactual_p90",
        "impact",
        "impact_pct",
    ]
    assert np.isfinite(df.to_numpy()).all()


def test_the_band_is_the_tenth_to_ninetieth_percentile():
    """±1.645 is the 5th/95th percentile: the fields named p10/p90 carried a
    90 % band. They must be ±1.2816 residual standard deviations."""
    idx = pd.date_range("2019-01-01", periods=24 * 200, freq="h")
    rng = np.random.default_rng(3)
    s = pd.Series(30.0 + rng.normal(0, 3.0, len(idx)), index=idx)
    res = HarmonicCounterfactual().evaluate_intervention(
        s, train_end_date="2019-04-30", intervention_start_date="2019-06-01"
    )
    model = res.counterfactual_bau
    # p90 = bau + 1.2816 * sigma; sigma is the fit's residual std.
    fitted = HarmonicCounterfactual().fit(s[s.index <= pd.Timestamp("2019-04-30")])
    np.testing.assert_allclose(
        (res.counterfactual_p90.to_numpy() - model.to_numpy()) / fitted.res_std,
        1.2815515655446004,
        rtol=1e-12,
    )


def test_evaluate_intervention_accepts_a_tz_aware_index():
    """The documented string dates parse naive; comparing them with a UTC
    index raised ``Invalid comparison between dtype=datetime64[ns, UTC] and
    Timestamp``."""
    idx = pd.date_range("2019-01-01", periods=24 * 250, freq="h", tz="UTC")
    rng = np.random.default_rng(4)
    s = pd.Series(30.0 + rng.normal(0, 2.0, len(idx)), index=idx)
    res = HarmonicCounterfactual().evaluate_intervention(
        s, train_end_date="2019-04-30", intervention_start_date="2019-06-01"
    )
    assert isinstance(res, HarmonicCounterfactualResult)
    assert np.isfinite(res.summary_metrics["net_impact_pct"])


def test_subunit_series_relative_impact_pct_matches_net_impact_pct():
    """F4: sub-unit BAU (< 1.0) must not dilute relative_impact_pct with a 1.0 floor."""
    idx = pd.date_range("2019-01-01", periods=24 * 500, freq="h")
    rng = np.random.default_rng(1)
    base = (
        0.30
        + 0.10 * np.sin(2.0 * np.pi * idx.hour / 24.0)
        + 0.05 * (idx.dayofweek < 5)
        + 0.08 * np.sin(2.0 * np.pi * idx.dayofyear / 365.25)
        + rng.normal(0.0, 0.02, len(idx))
    )
    observed = pd.Series(base * np.where(idx >= pd.Timestamp("2020-03-23"), 0.6, 1.0), index=idx)

    res = HarmonicCounterfactual().evaluate_intervention(
        observed,
        train_end_date="2019-12-31",
        intervention_start_date="2020-03-23",
        val_start_date="2020-01-01",
    )
    post = idx >= pd.Timestamp("2020-03-23")
    mean_rel_pct = float(res.relative_impact_pct[post].mean())
    assert res.summary_metrics["net_impact_pct"] == pytest.approx(-40.0, abs=3.0)
    assert mean_rel_pct == pytest.approx(-40.0, abs=3.0)
    assert abs(mean_rel_pct - res.summary_metrics["net_impact_pct"]) < 1.0
    np.testing.assert_allclose(
        res.to_dataframe()["impact_pct"].to_numpy(),
        res.relative_impact_pct.to_numpy(),
    )


def test_evaluate_intervention_rejects_empty_or_overlapping_windows(baseline):
    """F5: empty baseline, overlapping boundary, empty post window, or empty series raise ValueError."""
    with pytest.raises(ValueError, match="Empty baseline window"):
        HarmonicCounterfactual().evaluate_intervention(
            baseline,
            train_end_date="2018-06-01",
            intervention_start_date="2019-06-01",
        )

    boundary = baseline.index[24 * 100]
    with pytest.raises(ValueError, match="strictly after"):
        HarmonicCounterfactual().evaluate_intervention(
            baseline,
            train_end_date=boundary,
            intervention_start_date=boundary,
        )

    with pytest.raises(ValueError, match="Empty post-intervention window"):
        HarmonicCounterfactual().evaluate_intervention(
            baseline,
            train_end_date=baseline.index[24 * 100],
            intervention_start_date="2025-01-01",
        )

    empty = baseline.iloc[0:0]
    with pytest.raises(ValueError, match="empty"):
        HarmonicCounterfactual().evaluate_intervention(
            empty,
            train_end_date="2019-06-01",
            intervention_start_date="2019-07-01",
        )


def test_gaps_in_the_target_are_left_out_of_the_fit_not_interpolated():
    """A week-long gap filled with a straight line is not data.

    Fitted on the interpolated record the diurnal profile came out ~6% flatter
    and res_std 25% wider (so the parametric band too); fitted on the observed
    hours the model matches the gap-free one.
    """
    rng = np.random.default_rng(0)
    idx = pd.date_range("2022-01-01", periods=24 * 365, freq="h")
    profile = 15.0 * np.sin(2 * np.pi * (idx.hour.to_numpy() - 8) / 24)
    full = pd.Series(40.0 + profile + rng.normal(0.0, 4.0, idx.size), index=idx)
    gappy = full.copy()
    for start in (24 * 60, 24 * 150, 24 * 250):
        gappy.iloc[start : start + 24 * 7] = np.nan
    gappy[rng.random(idx.size) < 0.10] = np.nan

    week = pd.date_range("2023-01-02", periods=24 * 7, freq="h")

    def half_range(model: HarmonicCounterfactual) -> float:
        p = model.predict(week, t0_timestamp=idx[0]).to_numpy().reshape(7, 24).mean(axis=0)
        return float(p.max() - p.min()) / 2.0

    m_full = HarmonicCounterfactual(n_harmonics=2).fit(full)
    m_gap = HarmonicCounterfactual(n_harmonics=2).fit(gappy)
    assert half_range(m_gap) == pytest.approx(half_range(m_full), rel=0.02)
    assert m_gap.res_std == pytest.approx(m_full.res_std, rel=0.03)


def test_a_target_with_no_observed_value_is_refused():
    idx = pd.date_range("2022-01-01", periods=48, freq="h")
    with pytest.raises(ValueError, match="no observed value"):
        HarmonicCounterfactual().fit(pd.Series(np.nan, index=idx))
