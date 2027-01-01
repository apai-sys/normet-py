"""Tests for the in-context normalisation (ICN) module.

These run without torch/checkpoints: the heavy forward pass is behind
:class:`normet.foundation.in_context.ICLPipeline`, and the test injects
:class:`FakeICLPipeline`, a torch-free stand-in that fits a ridge regression of
the past target on the past meteorology and applies it to the future.

The headline assertion (research plan WP3.1) is the one that separates ICN from
the baseline ``deweather`` configuration: *future-only intervention recovers the
truth, past+future intervention does not.* ``FakeICLPipeline`` makes that
concrete -- with the observed past it learns the true weather response and the
counterfactual forecast tracks the (weather-driven) truth; with the past
meteorology swapped for random pool draws it cannot, and the forecast collapses
to a constant.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from normet.foundation import (
    ChronosEstimator,
    ChronosICLPipeline,
    ChronosMultivariateICLPipeline,
    ICNDesign,
    MetPool,
    build_icn_draw_bank,
    decompose_icn_uncertainty,
    normalise_in_context,
    normalise_in_context_multisite,
    normalise_in_context_multivariate,
)


class FakeICLPipeline:
    """Torch-free stand-in satisfying :class:`ICLPipeline`.

    Fits a ridge regression of the past target on the past meteorology and
    extrapolates to the future meteorology. Future-only intervention keeps the
    observed past, so the fit recovers the true weather response; past+future
    intervention swaps the past meteorology for random pool draws, destroying it.
    """

    def forecast(
        self,
        target_history: np.ndarray,
        past: pd.DataFrame,
        future_met: pd.DataFrame,
        cols: list[str],
        target: str,
    ) -> np.ndarray:
        met = [c for c in cols if c in past.columns]
        Xp = past[met].to_numpy(dtype=float)
        yp = past[target].to_numpy(dtype=float)
        good = np.isfinite(yp) & np.all(np.isfinite(Xp), axis=1)
        Xp, yp = Xp[good], yp[good]
        if Xp.shape[0] == 0 or Xp.shape[1] == 0:
            return np.full(len(future_met), float(np.nanmean(yp)) if yp.size else np.nan)
        XtX = Xp.T @ Xp + 1e-6 * np.eye(Xp.shape[1])
        w = np.linalg.solve(XtX, Xp.T @ yp)
        intercept = yp.mean() - w @ Xp.mean(0)
        Xf = future_met[met].to_numpy(dtype=float)
        return (intercept + Xf @ w).astype(np.float64)


def _synthetic(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    """y = 10 + 5*w + noise, with a +5 step event in the future of the first anchor.

    ``w`` is the (only) weather driver, so the counterfactual truth is exactly a
    function of ``w``. The ICN level estimate averages the forecast over the
    counterfactual weather (like ``deweather``), so it is a *weather-removed*
    baseline -- its variance comes only from how strongly the fitted weather
    response survives. A future-only intervention keeps the observed past and
    recovers that response (level carries weather amplitude); a past+future
    intervention swaps the past meteorology for random pool draws and kills the
    response (level collapses to a constant).
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2019-01-01", periods=n, freq="h")
    # White-noise weather: independent of position, so a random pool draw carries no
    # relationship to the observed target, while the observed past (same series)
    # lets the pipeline learn the true 5*w response. This is what makes the
    # past+future intervention collapse: swapped past weather is uninformative.
    w = rng.standard_normal(n)
    y = 10.0 + 5.0 * w + 0.1 * rng.standard_normal(n)
    df = pd.DataFrame({"y": y, "w": w}, index=idx)
    # event: +10 for 24 h starting at hour 1100 (inside the first anchor's future)
    df.loc[df.index[1100:1124], "y"] += 10.0
    return df


def _estimator() -> ChronosEstimator:
    est = ChronosEstimator()
    est.fit(_synthetic()[["w"]], _synthetic()["y"])
    return est


def test_icn_design_validation() -> None:
    with pytest.raises(ValueError):
        ICNDesign(pool="bogus")
    with pytest.raises(ValueError):
        ICNDesign(direction="bogus")
    with pytest.raises(ValueError):
        ICNDesign(aggregate="bogus")


def test_metpool_draws() -> None:
    df = _synthetic()
    pool = MetPool(df[["w"]], ["w"])
    rng = np.random.default_rng(1)
    pt = pool.sample_pointwise(50, rng)
    tr = pool.sample_trajectory(50, rng)
    cl = pool.sample_climatology(df.index[2000], 50, rng)
    assert len(pt) == 50 and len(tr) == 50 and len(cl) == 50
    frac, per = pool.support_check(df.iloc[1000:1050])
    assert 0.0 <= frac <= 1.0
    assert set(per) == {"w"}


class _NumericFakeICLPipeline(FakeICLPipeline):
    """The fake over numeric covariates only, holding a categorical column at
    its factual values, as the Chronos adapter does."""

    def forecast(
        self,
        target_history: np.ndarray,
        past: pd.DataFrame,
        future_met: pd.DataFrame,
        cols: list[str],
        target: str,
    ) -> np.ndarray:
        numeric = [c for c in cols if pd.api.types.is_numeric_dtype(past[c])]
        return super().forecast(target_history, past, future_met, numeric, target)


def test_a_categorical_covariate_is_not_resampled_as_weather() -> None:
    """A site or season label Chronos accepts is not weather with a range.

    Inferred meteorological columns used to be every non-calendar covariate,
    categoricals included; the A2 support check then read the label with
    ``dtype=float`` and raised. The label must stay a factual covariate and
    the counterfactual pool must hold the numeric columns alone.
    """
    df = _synthetic(n=1500)
    df["site"] = np.where(np.arange(len(df)) % 2, "A", "B")
    est = ChronosEstimator()
    est.fit(df[["w", "site"]], df["y"])
    design = ICNDesign(
        pool="record_trajectory",
        block_h=96,
        stride=96,
        context_length=400,
        n_resamples=2,
        seed=1,
    )
    res = normalise_in_context(est, df, "y", design=design, pipeline=_NumericFakeICLPipeline())
    assert np.isfinite(res.level.to_numpy()).any()


def test_future_only_recovers_truth() -> None:
    df = _synthetic()
    est = _estimator()
    design = ICNDesign(
        pool="record_trajectory",
        block_h=168,
        stride=168,
        context_length=1000,
        n_resamples=5,
        seed=3,
    )
    res = normalise_in_context(est, df, "y", design=design, pipeline=FakeICLPipeline())
    level = res.level.to_numpy()
    covered = np.isfinite(level)
    # The counterfactual truth is 10 + 2*w (std ~ 1.5). A future-only intervention
    # keeps the observed past, so the fitted weather response is recovered and the
    # level carries the full weather amplitude instead of collapsing to a constant.
    assert np.std(level[covered]) > 0.6, "future-only level must keep the weather amplitude"
    # the event is preserved: observed - level shows the +10 bump
    weather_effect = res.weather_effect.to_numpy()
    assert weather_effect[1110] > 5.0, "event must survive future-only intervention"


def test_result_shapes_and_uncovered() -> None:
    df = _synthetic()
    est = _estimator()
    design = ICNDesign(context_length=2500, block_h=168, stride=168, n_resamples=3, seed=2)
    res = normalise_in_context(est, df, "y", design=design, pipeline=FakeICLPipeline())
    assert len(res.level) == len(df)
    assert len(res.paired) == len(df)
    assert res.spread_by_source.shape[0] == len(df)
    assert res.hour_contrib.shape[0] == len(df)
    # a single forward pass leaves the first context_length hours uncovered
    assert int((res.hour_contrib.to_numpy() == 0).sum()) >= design.context_length


def test_schema_normet_renames_level() -> None:
    df = _synthetic()
    est = _estimator()
    design = ICNDesign(context_length=1000, n_resamples=3, seed=4)
    res = normalise_in_context(
        est, df, "y", design=design, pipeline=FakeICLPipeline(), schema="normet"
    )
    assert res.level.name == "normalised"


def test_deweather_untouched() -> None:
    # the new method is additive; the existing de-weathering entry point remains
    assert hasattr(ChronosEstimator, "deweather")
    assert hasattr(ChronosEstimator, "normalise_in_context")


def test_d4_multi_anchor_overlap() -> None:
    df = _synthetic()
    est = _estimator()
    # stride < block_h -> anchors overlap, so interior hours are covered by >1 anchor
    design = ICNDesign(context_length=1000, block_h=168, stride=84, n_resamples=3, seed=5)
    res = normalise_in_context(est, df, "y", design=design, pipeline=FakeICLPipeline())
    assert int(res.hour_contrib.max()) > 1, "overlapping anchors must cover hours >1 times"
    assert res.diagnostics["n_anchors"] > (3000 - 168) // 168


def test_d5_bidirectional_fills_hole() -> None:
    df = _synthetic()
    est = _estimator()
    # a single forward pass leaves the first context_length hours uncovered; the
    # reverse orientation covers them, so bidirectional should leave almost none.
    fwd = normalise_in_context(
        est,
        df,
        "y",
        design=ICNDesign(context_length=1000, direction="forward", n_resamples=3, seed=6),
        pipeline=FakeICLPipeline(),
    )
    bid = normalise_in_context(
        est,
        df,
        "y",
        design=ICNDesign(context_length=1000, direction="bidirectional", n_resamples=3, seed=6),
        pipeline=FakeICLPipeline(),
    )
    assert fwd.diagnostics["uncovered_hours"] >= 1000
    # bidirectional fills the middle of the record: the uncovered count drops to a
    # fraction of the forward-only hole (the first ~context hours stay uncovered on
    # both ends, which is expected -- both orientations still need a conditioning
    # window). It must not leave the forward-size hole behind.
    assert bid.diagnostics["uncovered_hours"] < fwd.diagnostics["uncovered_hours"] * 0.6


def test_lead_time_weighting_runs() -> None:
    df = _synthetic()
    est = _estimator()
    design = ICNDesign(
        context_length=1000, block_h=168, stride=84, lead_tau=24.0, n_resamples=3, seed=7
    )
    res = normalise_in_context(est, df, "y", design=design, pipeline=FakeICLPipeline())
    assert np.isfinite(res.level.to_numpy()).any()
    # weighting must not change the shape contract
    assert len(res.level) == len(df)
    assert int(res.hour_contrib.max()) > 1


# --------------------------------------------------------------------------- #
# 2026-11-11: short records, honest aggregation, separated spread
# --------------------------------------------------------------------------- #
def test_min_context_gives_a_short_record_an_estimate() -> None:
    """A record shorter than the context produced no output at all."""
    df = _synthetic(n=1900)  # ~79 days, C = 2048
    est = _estimator()
    base = dict(context_length=2048, block_h=168, stride=168, n_resamples=3, seed=8)
    none = normalise_in_context(est, df, "y", design=ICNDesign(**base), pipeline=FakeICLPipeline())
    assert np.isfinite(none.level.to_numpy()).sum() == 0
    short = normalise_in_context(
        est, df, "y", design=ICNDesign(**base, min_context=400), pipeline=FakeICLPipeline()
    )
    # anchors now start at 400 h, so the rest of the record is estimated
    assert np.isfinite(short.level.to_numpy()).sum() > 1000
    assert short.diagnostics["min_context"] == 400


def test_without_min_context_a_three_month_record_keeps_one_block() -> None:
    """3 months at C=2048: one partial anchor over the last block, 6 % of hours."""
    df = _synthetic(n=91 * 24)
    est = _estimator()
    design = ICNDesign(context_length=2048, block_h=168, stride=168, n_resamples=2, seed=11)
    res = normalise_in_context(est, df, "y", design=design, pipeline=FakeICLPipeline())
    assert np.isfinite(res.level.to_numpy()).sum() == 91 * 24 - 2048


def test_aggregate_names_are_three_estimators() -> None:
    """mean, median and trimmed must differ on a skewed draw set."""
    from normet.foundation.in_context import _aggregate

    items = [(1.0, 0), (2.0, 1), (2.0, 2), (3.0, 3), (100.0, 30)]  # one heavy tail
    mean = _aggregate(items, "mean", 0.0)
    median = _aggregate(items, "median", 0.0)
    trimmed = _aggregate(items, "trimmed", 0.0)
    assert mean == pytest.approx(21.6)
    assert median == pytest.approx(2.0)
    assert trimmed < mean
    # lead weighting moves the mean towards the early draw
    assert _aggregate(items, "mean", 1.0) < mean


def test_anchor_spread_is_not_the_resample_spread() -> None:
    """With one draw per anchor, mc spread is 0 while the anchors still disagree."""
    df = _synthetic()
    est = _estimator()
    design = ICNDesign(context_length=1000, block_h=168, stride=84, n_resamples=1, seed=9)
    res = normalise_in_context(est, df, "y", design=design, pipeline=FakeICLPipeline())
    both = (res.hour_contrib.to_numpy() >= 2) & np.isfinite(res.level.to_numpy())
    assert both.any()
    assert np.nanmax(res.spread_by_source["mc"].to_numpy()[both]) < 1e-12
    assert np.nanmax(res.spread_by_source["anchor"].to_numpy()[both]) > 0.0


def test_support_gate_is_recorded() -> None:
    """The A2 gate reports what it dropped; a record pool is inside its own range."""
    df = _synthetic()
    est = _estimator()
    design = ICNDesign(context_length=1000, n_resamples=2, seed=10, support_min_frac=0.5)
    res = normalise_in_context(est, df, "y", design=design, pipeline=FakeICLPipeline())
    assert res.diagnostics["low_support"] == []
    assert res.diagnostics["design"]["support_min_frac"] == 0.5


class BatchFakeICLPipeline(FakeICLPipeline):
    """Torch-free batched pipeline emitting deterministic quantiles around the ridge median."""

    def __init__(self, spread: float = 2.0) -> None:
        self.spread = float(spread)
        self.batch_calls = 0
        self.quantile_calls = 0

    def forecast_batch(
        self,
        items: list[tuple[np.ndarray, pd.DataFrame, pd.DataFrame]],
        cols: list[str],
        target: str,
    ) -> np.ndarray:
        self.batch_calls += 1
        return np.stack([self.forecast(h, p, f, cols, target) for h, p, f in items])

    def forecast_quantiles_batch(
        self,
        items: list[tuple[np.ndarray, pd.DataFrame, pd.DataFrame]],
        cols: list[str],
        target: str,
        quantiles: list[float],
    ) -> np.ndarray:
        self.quantile_calls += 1
        med = np.stack([self.forecast(h, p, f, cols, target) for h, p, f in items])
        return np.stack([med + self.spread * (float(q) - 0.5) for q in quantiles], axis=1)


def test_batched_pipeline_matches_scalar_bit_for_bit() -> None:
    df = _synthetic()
    est = _estimator()
    design = ICNDesign(
        context_length=1000,
        block_h=168,
        stride=84,
        direction="bidirectional",
        n_resamples=4,
        seed=12,
    )
    scalar = normalise_in_context(est, df, "y", design=design, pipeline=FakeICLPipeline())
    bpipe = BatchFakeICLPipeline()
    batched = normalise_in_context(est, df, "y", design=design, pipeline=bpipe)

    np.testing.assert_allclose(batched.level.to_numpy(), scalar.level.to_numpy(), equal_nan=True)
    np.testing.assert_allclose(batched.paired.to_numpy(), scalar.paired.to_numpy(), equal_nan=True)
    np.testing.assert_allclose(
        batched.spread_by_source.to_numpy(),
        scalar.spread_by_source.to_numpy(),
        equal_nan=True,
    )
    assert bpipe.batch_calls < batched.diagnostics["n_anchors"]


def test_icn_design_v1_preset_and_overrides() -> None:
    v1 = ICNDesign.v1()
    assert v1.pool == "record_trajectory"
    assert v1.gap_h == 0
    assert v1.block_h == 336
    assert v1.stride == 168
    assert v1.direction == "bidirectional"
    assert v1.context_length == 2048
    assert v1.aggregate == "trimmed"
    assert v1.n_resamples == 5
    short = ICNDesign.v1(min_context=336, n_resamples=3)
    assert short.min_context == 336
    assert short.n_resamples == 3


def test_external_met_pool_reversed_and_support_gate() -> None:
    df = _synthetic(n=1800)
    est = _estimator()
    # Narrow external pool triggers the A2 support gate on extreme factual windows
    pool_df = df[["w"]].copy()
    pool_df["w"] = np.clip(pool_df["w"], -0.5, 0.5)
    pool_with_date = pool_df.reset_index().rename(columns={"index": "date"})
    pool = MetPool.from_frame(pool_with_date, ["w"])

    rev_pool = pool.reversed()
    assert list(rev_pool.df.index) == list(pool.df.index[::-1])
    np.testing.assert_allclose(rev_pool.df["w"].to_numpy(), pool.df["w"].to_numpy()[::-1])

    design = ICNDesign(
        context_length=800,
        block_h=96,
        stride=96,
        direction="bidirectional",
        n_resamples=3,
        support_min_frac=0.95,
        seed=5,
    )
    res = normalise_in_context(
        est, df, "y", design=design, pipeline=BatchFakeICLPipeline(), pool=pool_with_date
    )
    assert res.diagnostics["external_pool"] is True
    assert len(res.diagnostics["low_support"]) > 0


def test_icn_quantiles_and_to_normet_frame() -> None:
    df = _synthetic()
    est = _estimator()
    design = ICNDesign(context_length=1000, block_h=168, stride=168, n_resamples=3, seed=14)
    bpipe = BatchFakeICLPipeline(spread=4.0)
    res = normalise_in_context(
        est,
        df,
        "y",
        design=design,
        pipeline=bpipe,
        quantiles=(0.1, 0.5, 0.9),
    )
    assert bpipe.quantile_calls > 0
    assert res.quantiles is not None
    assert list(res.quantiles.columns) == ["q100", "q500", "q900"]
    valid = res.quantiles.dropna()
    assert (valid["q100"] < valid["q500"]).all()
    assert (valid["q500"] < valid["q900"]).all()
    assert res.conditional_quantiles is not None
    valid_cond = res.conditional_quantiles.dropna()
    np.testing.assert_allclose(
        valid_cond["q500"].to_numpy(), res.level.loc[valid_cond.index].to_numpy()
    )
    # Predictive mixture intervals include between-scenario weather variance, so they are at least as wide
    # as the conditional-quantile summary.
    mix_width = (valid["q900"] - valid["q100"]).to_numpy()
    cond_width = (valid_cond["q900"] - valid_cond["q100"]).to_numpy()
    assert float(np.median(mix_width)) >= float(np.median(cond_width))

    frame = res.to_normet_frame()
    names = ["q100", "q500", "q900"]
    assert list(frame.columns) == [
        "observed",
        "normalised",
        *names,
        "paired",
        *(f"paired_{q}" for q in names),
    ]
    assert frame.index.name == "date"
    for column, series in (("normalised", res.level), ("paired", res.paired)):
        np.testing.assert_allclose(frame[column], series.to_numpy(), equal_nan=True)

    assert res.paired_quantiles is not None
    assert list(res.paired_quantiles.columns) == ["q100", "q500", "q900"]
    valid_pq = res.paired_quantiles.dropna()
    assert (valid_pq["q100"] < valid_pq["q500"]).all()
    assert (valid_pq["q500"] < valid_pq["q900"]).all()

    np.testing.assert_allclose(frame[names], res.quantiles, equal_nan=True)
    np.testing.assert_allclose(
        frame[[f"paired_{q}" for q in names]], res.paired_quantiles, equal_nan=True
    )

    # Without quantiles only the two estimates are left
    res_no_q = normalise_in_context(est, df, "y", design=design, pipeline=bpipe)
    assert res_no_q.paired_quantiles is None
    assert list(res_no_q.to_normet_frame().columns) == ["observed", "normalised", "paired"]

    with pytest.raises(TypeError, match="forecast_quantiles_batch"):
        normalise_in_context(
            est, df, "y", design=design, pipeline=FakeICLPipeline(), quantiles=(0.1, 0.5, 0.9)
        )


def test_log_transform_icn_additive_pairing_and_guards() -> None:
    df = _synthetic(n=1800, seed=19)
    # Shift values near zero so linear paired would explode or cross zero, keeping >= 0
    df["y"] = np.maximum(df["y"] - 8.5, 0.0)
    est = ChronosEstimator()
    est.fit(df[["w"]], df["y"])
    design = ICNDesign(
        context_length=600,
        block_h=96,
        stride=96,
        direction="bidirectional",
        n_resamples=4,
        log_transform=True,
        seed=21,
    )
    bpipe = BatchFakeICLPipeline(spread=0.4)
    res = normalise_in_context(
        est, df, "y", design=design, pipeline=bpipe, quantiles=(0.1, 0.5, 0.9)
    )
    assert (res.level.dropna() >= 0.0).all()
    assert (res.paired.dropna() >= 0.0).all()
    assert res.quantiles is not None and (res.quantiles.dropna().to_numpy() >= 0.0).all()
    assert (
        res.paired_quantiles is not None and (res.paired_quantiles.dropna().to_numpy() >= 0.0).all()
    )

    bad_df = df.copy()
    bad_df.iloc[10, bad_df.columns.get_loc("y")] = -2.0
    with pytest.raises(ValueError, match="non-negative"):
        normalise_in_context(est, bad_df, "y", design=design, pipeline=bpipe)


def test_icn_draw_bank_matches_direct_across_aggregations() -> None:
    df = _synthetic(n=1800, seed=23)
    est = ChronosEstimator()
    est.fit(df[["w"]], df["y"])
    design = ICNDesign(
        context_length=600,
        block_h=96,
        stride=48,
        direction="bidirectional",
        aggregate="trimmed",
        lead_tau=0.0,
        n_resamples=3,
        seed=9,
    )
    bpipe = BatchFakeICLPipeline(spread=2.0)
    bank = build_icn_draw_bank(
        est, df, "y", design=design, pipeline=bpipe, quantiles=(0.1, 0.5, 0.9)
    )
    calls_after_build = bpipe.quantile_calls
    assert calls_after_build > 0

    # Zero extra model calls across all re-aggregation modes and orientations
    for direction, agg, tau in (
        ("forward", "mean", 0.0),
        ("reverse", "median", 0.0),
        ("bidirectional", "trimmed", 24.0),
    ):
        from_bank = bank.aggregate(direction=direction, aggregate=agg, lead_tau=tau)
        assert bpipe.quantile_calls == calls_after_build
        direct = normalise_in_context(
            est,
            df,
            "y",
            design=ICNDesign(
                context_length=600,
                block_h=96,
                stride=48,
                direction=direction,
                aggregate=agg,
                lead_tau=tau,
                n_resamples=3,
                seed=9,
            ),
            pipeline=BatchFakeICLPipeline(spread=2.0),
            quantiles=(0.1, 0.5, 0.9),
        )
        np.testing.assert_allclose(
            from_bank.level.to_numpy(), direct.level.to_numpy(), equal_nan=True
        )
        np.testing.assert_allclose(
            from_bank.paired.to_numpy(), direct.paired.to_numpy(), equal_nan=True
        )
        assert from_bank.paired_quantiles is not None and direct.paired_quantiles is not None
        np.testing.assert_allclose(
            from_bank.paired_quantiles.to_numpy(),
            direct.paired_quantiles.to_numpy(),
            equal_nan=True,
        )

    fwd_only = build_icn_draw_bank(
        est,
        df,
        "y",
        design=ICNDesign(
            context_length=600, block_h=96, stride=96, direction="forward", n_resamples=2
        ),
        pipeline=bpipe,
    )
    with pytest.raises(ValueError, match="no cached 'reverse'"):
        fwd_only.aggregate(direction="reverse")


def test_empty_met_cols_fast_path() -> None:
    df = _synthetic(n=1500, seed=31)
    est = _estimator()
    bpipe = BatchFakeICLPipeline()
    design = ICNDesign(
        context_length=500, block_h=100, stride=100, direction="forward", n_resamples=5, seed=1
    )
    res = normalise_in_context(est, df, "y", design=design, pipeline=bpipe, met_features=[])
    covered = np.isfinite(res.paired.to_numpy())
    assert covered.any()
    np.testing.assert_allclose(
        res.paired.to_numpy()[covered], df["y"].to_numpy()[covered], atol=1e-12
    )
    # 10 anchors * 1 factual item (not 1 + 5) fits cleanly into a single batch
    assert bpipe.batch_calls == 1


def test_normalise_in_context_multivariate() -> None:
    rng = np.random.default_rng(7)
    n = 1556
    idx = pd.date_range("2022-01-01", periods=n, freq="h")
    w = rng.standard_normal(n)
    y1 = 30.0 + 4.0 * w + 0.1 * rng.standard_normal(n)
    y2 = 50.0 - 3.0 * w + 0.1 * rng.standard_normal(n)
    df = pd.DataFrame({"y1": y1, "y2": y2, "w": w}, index=idx)

    est = ChronosEstimator()
    seen_cols: list[list[str]] = []

    class _FakeMultiVarPipe:
        def forecast_multivariate_batch(
            self,
            items: list[tuple[np.ndarray, pd.DataFrame, pd.DataFrame]],
            cols: list[str],
            targets: list[str],
            quantiles: list[float] | None = None,
        ) -> np.ndarray:
            seen_cols.append(list(cols))
            batches: list[np.ndarray] = []
            for hist, past, fut in items:
                xp = past[cols].to_numpy(dtype=float)
                xf = fut[cols].to_numpy(dtype=float)
                per_var: list[np.ndarray] = []
                for vi in range(len(targets)):
                    yp = hist[vi].astype(float)
                    good = np.isfinite(yp) & np.all(np.isfinite(xp), axis=1)
                    beta = np.linalg.lstsq(
                        np.column_stack([np.ones(good.sum()), xp[good]]), yp[good], rcond=None
                    )[0]
                    med = beta[0] + xf @ beta[1:]
                    if quantiles is None:
                        per_var.append(med)
                    else:
                        per_var.append(np.stack([med + 2.0 * (float(q) - 0.5) for q in quantiles]))
                batches.append(np.stack(per_var, axis=0))
            return np.stack(batches, axis=0)

    design = ICNDesign(
        context_length=500, block_h=96, stride=96, direction="bidirectional", n_resamples=3, seed=4
    )
    out = normalise_in_context_multivariate(
        est,
        df,
        ["y1", "y2"],
        design=design,
        pipeline=_FakeMultiVarPipe(),
        quantiles=(0.1, 0.5, 0.9),
    )
    assert set(out) == {"y1", "y2"}
    assert all("y1" not in c and "y2" not in c and c == ["w"] for c in seen_cols)
    for key in ("y1", "y2"):
        res = out[key]
        assert np.isfinite(res.level.to_numpy()).all()
        assert res.quantiles is not None and res.paired_quantiles is not None
        assert list(res.quantiles.columns) == ["q100", "q500", "q900"]


def test_normalise_in_context_multisite_cross_learning_slot_batching() -> None:
    df_long = _synthetic(n=1800, seed=41)
    # 1800 - 1224 = 576 = 6 * 96 so SHORT anchors align on exact LONG anchor timestamps
    df_short = _synthetic(n=1224, seed=42).copy()
    df_short.index = df_long.index[-1224:]
    frames = {"LONG": df_long, "SHORT": df_short}
    est = ChronosEstimator(met_covariates=["w"])

    recorded_batches: list[list[tuple[np.ndarray, pd.DataFrame, pd.DataFrame]]] = []

    class _RecordingSlotBatchPipe(BatchFakeICLPipeline):
        def forecast_batch(self, items, cols, target):
            recorded_batches.append(items)
            # In slot batching, items within a single batch come from distinct
            # sites in the same slot (each site's factual future is distinct or matched
            # separately from counterfactual slots).
            return np.stack([self.forecast(h, p, f, cols, target) for h, p, f in items])

    design = ICNDesign(
        context_length=800,
        min_context=400,
        block_h=96,
        stride=96,
        direction="forward",
        n_resamples=2,
        seed=8,
    )
    bpipe = _RecordingSlotBatchPipe()
    res_cl = normalise_in_context_multisite(
        est, frames, "y", design=design, pipeline=bpipe, cross_learning=True
    )
    assert set(res_cl) == {"LONG", "SHORT"}
    assert np.isfinite(res_cl["LONG"].level.to_numpy()).any()
    assert np.isfinite(res_cl["SHORT"].level.to_numpy()).any()

    # Co-occurring anchor timestamps have batch size == 2 (one call per slot: 1 factual + 2 cf)
    assert any(len(b) == 2 for b in recorded_batches)
    # Within a batch of 2, both entries share the exact same future horizon and belong to
    # distinct site histories rather than mixing factual + counterfactual for a single site.
    for batch in recorded_batches:
        if len(batch) == 2:
            assert batch[0][1].index[0] != batch[1][1].index[0] or not np.allclose(
                batch[0][0], batch[1][0], equal_nan=True
            )

    res_apart = normalise_in_context_multisite(
        est, frames, "y", design=design, pipeline=FakeICLPipeline(), cross_learning=False
    )
    assert set(res_apart) == {"LONG", "SHORT"}
    assert np.isfinite(res_apart["SHORT"].level.to_numpy()).any()


def test_icn_draw_bank_decompose_uncertainty_exact_identity():
    """Zero-inference Law of Total Variance splits weather vs anchor spread exactly."""
    from normet.analysis.uncertainty import UncDecomposition

    df = _synthetic(n=1200, seed=41)
    est = _estimator()
    design = ICNDesign(
        context_length=256,
        block_h=48,
        stride=24,
        direction="bidirectional",
        n_resamples=4,
        seed=9,
    )
    bank = build_icn_draw_bank(est, df, "y", design=design, pipeline=FakeICLPipeline())
    unc = bank.decompose_uncertainty()
    assert isinstance(unc, UncDecomposition)
    assert len(unc.frame()) == len(df)
    summary = unc.summary()
    assert list(summary["source"]) == ["weather", "model", "interaction", "total"]

    unc_fn = decompose_icn_uncertainty(bank)
    np.testing.assert_allclose(unc.var_total, unc_fn.var_total, equal_nan=True)

    # Exact identity: var_weather + var_model + var_interaction == var_total == total pooled variance
    _, merged = bank._merged_dir(None)
    finite = np.isfinite(unc.var_total)
    assert finite.any()
    np.testing.assert_allclose(
        unc.var_weather[finite] + unc.var_model[finite] + unc.var_interaction[finite],
        unc.var_total[finite],
        rtol=1e-12,
        atol=1e-12,
    )
    assert (unc.var_interaction[finite] == 0.0).all()
    assert np.nanmedian(unc.var_weather[finite]) > 0.0
    assert np.nanmedian(unc.var_model[finite]) > 0.0
    for h in np.flatnonzero(finite):
        pooled = np.asarray([v for v, _ in merged.level_draws[int(h)]], dtype=float)
        assert unc.var_total[int(h)] == pytest.approx(float(np.var(pooled)), rel=1e-12, abs=1e-12)


def test_trajectory_draws_do_not_cross_a_gap_in_the_pool() -> None:
    """A summers-only pool puts 31 August next to 1 June of the following year."""
    idx = pd.date_range("2020-01-01", "2022-12-31 23:00", freq="h")
    idx = idx[idx.month.isin([6, 7, 8])]
    pool = MetPool.from_frame(pd.DataFrame({"w": np.arange(len(idx), dtype=float)}, index=idx))
    rng, length = np.random.default_rng(0), 720
    span = pd.Timedelta(hours=length - 1)
    for _ in range(200):
        for block in (
            pool.sample_trajectory(length, rng),
            pool.sample_climatology(pd.Timestamp("2024-07-20"), length, rng),
        ):
            assert block.index[-1] - block.index[0] == span
    # no block starting near 20 August can stay inside the pool
    late = pd.Timestamp("2024-08-20")
    assert pool.sample_climatology(late, length, rng, on_empty="skip") is None
    with pytest.warns(UserWarning, match="no gap-free run"):
        pool.sample_trajectory(24 * 100, rng)

    whole = pd.date_range("2020-01-01", periods=500, freq="h")
    regular = MetPool.from_frame(pd.DataFrame({"w": np.arange(500.0)}, index=whole))
    for p in (regular, regular.reversed()):
        want = int(np.random.default_rng(3).integers(0, 500 - 48 + 1))
        got = p.sample_trajectory(48, np.random.default_rng(3))
        assert got["w"].iloc[0] == p.df["w"].iloc[want]


def test_debias_needs_enough_rows_to_test_the_correction() -> None:
    """Twelve rows were fitted and scored in sample, so noise always looked like a weather signal."""
    from normet.foundation import debias_icn_residuals
    from normet.foundation.in_context import ICNResult

    idx = pd.date_range("2024-01-01", periods=12, freq="h")
    rng = np.random.default_rng(0)
    met = pd.DataFrame(rng.normal(size=(12, 4)), index=idx, columns=list("abcd"))
    flat = pd.Series(40.0, index=idx)
    noise = pd.Series(rng.normal(size=12), index=idx)
    res = ICNResult(
        level=flat,
        paired=flat + noise,
        weather_effect=flat * 0.0,
        spread_by_source=pd.DataFrame(index=idx),
        hour_contrib=flat * 0.0,
        observed=flat + noise,
        factual=flat,
    )
    out = debias_icn_residuals(res, met)
    assert out.diagnostics["residual_debias"]["applied"] is False
    pd.testing.assert_series_equal(out.paired, res.paired)
    pd.testing.assert_series_equal(out.level, res.level)


def _residual_record(days: int, slope: float, offset: float = 0.0, seed: int = 0):
    """A result whose residual is an AR(1) (24 h) plus *slope* times one of four weather series."""
    from normet.foundation.in_context import ICNResult

    n, rng, keep = 24 * days, np.random.default_rng(seed), np.exp(-1 / 24)
    path = rng.normal(size=(n, 5)) * np.sqrt(1 - keep**2)
    for i in range(1, n):
        path[i] += keep * path[i - 1]
    idx = pd.date_range("2024-01-01", periods=n, freq="h")
    met = pd.DataFrame(path[:, :4], index=idx, columns=list("abcd"))
    level = pd.Series(40.0, index=idx)
    noise = pd.Series(path[:, 4] + offset, index=idx)
    res = ICNResult(
        level=level,
        paired=level + noise + slope * met["a"],
        weather_effect=level * 0.0,
        spread_by_source=pd.DataFrame(index=idx),
        hour_contrib=level * 0.0,
        observed=level + noise + slope * met["a"],
        factual=level,
    )
    return res, met, level + noise


def test_debias_leaves_a_record_of_a_few_weeks_alone() -> None:
    """Real Chronos residuals: under about 45 days the correction did not carry to nearby days."""
    from normet.foundation import debias_icn_residuals

    res, met, truth = _residual_record(days=30, slope=2.0)
    with pytest.warns(UserWarning, match="min_days is 45"):
        short = debias_icn_residuals(res, met)
    assert short.diagnostics["residual_debias"]["applied"] is False
    pd.testing.assert_series_equal(short.paired, res.paired)
    res, met, truth = _residual_record(days=90, slope=2.0)
    out = debias_icn_residuals(res, met)
    assert out.diagnostics["residual_debias"]["applied"] is True
    before, after = (float(((r.paired - truth) ** 2).mean()) for r in (res, out))
    assert after < 0.2 * before


def test_debias_is_not_let_in_by_a_constant_offset() -> None:
    """The gate asks what weather explains: an offset alone used to pass any slopes along with it."""
    from normet.foundation import debias_icn_residuals

    applied = 0
    for seed in range(8):
        res, met, _ = _residual_record(days=60, slope=0.0, offset=5.0, seed=seed)
        info = debias_icn_residuals(res, met).diagnostics["residual_debias"]
        applied += info["applied"]
        assert info["rc_score_before"] < 0.2
    assert applied <= 2


def test_gridded_seasonal_pool_draws_only_hours_with_weather() -> None:
    """Winters put on one hourly grid leave empty summers, which are not weather to draw."""
    from normet.foundation import to_indexed_frame

    idx = pd.date_range("2020-01-01", "2021-12-31 23:00", freq="h")
    rng = np.random.default_rng(0)
    full = pd.DataFrame({"ws": rng.gamma(2.0, 2.0, len(idx))}, index=idx)
    winter = full[full.index.month.isin([1, 2])]
    pool = MetPool.from_frame(to_indexed_frame(winter), ["ws"])
    assert pool.df["ws"].isna().mean() > 0.6
    for _ in range(50):
        assert pool.sample_pointwise(24, rng)["ws"].notna().all()
        block = pool.sample_trajectory(48, rng)
        assert block["ws"].isna().mean() <= 0.1
        clim = pool.sample_climatology(pd.Timestamp("2021-02-10"), 24, rng)
        assert clim is not None and clim["ws"].isna().mean() <= 0.1


def test_complete_pool_draws_are_unchanged_by_the_missing_row_filter() -> None:
    idx = pd.date_range("2020-01-01", periods=500, freq="h")
    df = pd.DataFrame({"ws": np.arange(500.0), "blank": np.nan}, index=idx)
    pool = MetPool.from_frame(df, ["ws", "blank"])
    want = np.random.default_rng(3).integers(0, 500, size=24)
    got = pool.sample_pointwise(24, np.random.default_rng(3))["ws"].to_numpy()
    np.testing.assert_array_equal(got, want)
    assert pool._contiguous_starts(24) is None


def test_pool_without_a_mostly_observed_block_is_announced() -> None:
    idx = pd.date_range("2020-01-01", periods=400, freq="h")
    ws = np.arange(400.0)
    ws[::3] = np.nan
    pool = MetPool.from_frame(pd.DataFrame({"ws": ws}, index=idx), ["ws"])
    with pytest.warns(UserWarning, match="lacks weather"):
        pool.sample_trajectory(48, np.random.default_rng(0))


def test_options_without_effect_are_announced() -> None:
    from normet.foundation.run_spec import resolve_chronos_run_spec

    with pytest.warns(UserWarning, match="freeze_at.*no effect"):
        ICNDesign(freeze_at="2021-01-01")
    with pytest.warns(UserWarning, match="n_samples=7 is ignored"):
        resolve_chronos_run_spec(
            default_method="icn",
            model_config={"icn_design": ICNDesign(n_resamples=3)},
            covariates=["ws"],
            n_samples=7,
        )
    with pytest.warns(UserWarning, match="no effect with method='deweather'"):
        resolve_chronos_run_spec(
            default_method="deweather",
            model_config={"freeze_at": "2021-01-01"},
            covariates=["ws"],
        )


class _SkewedPipeline(FakeICLPipeline):
    """Quantiles of a right-skewed law around the ridge forecast, for one or several targets."""

    def forecast_quantiles_batch(self, items, cols, target, quantiles):
        med = np.stack([self.forecast(h, p, f, cols, target) for h, p, f in items])
        skew = np.array([np.expm1(1.5 * float(q)) - np.expm1(0.75) for q in quantiles])
        return med[:, None, :] + 4.0 * skew[None, :, None]

    def forecast_multivariate_batch(self, items, cols, targets, quantiles=None):
        qs = [0.5] if quantiles is None else quantiles
        out = np.stack([self.forecast_quantiles_batch(items, cols, t, qs) for t in targets], axis=1)
        return out[:, :, 0] if quantiles is None else out


_SKEW_DESIGN = ICNDesign(
    context_length=100, block_h=24, stride=12, n_resamples=4, min_context=100, support_min_frac=0.0
)


@pytest.mark.parametrize("runner", ["one site", "several targets", "several sites"])
def test_a_quantile_does_not_depend_on_the_others_requested(runner: str) -> None:
    df = _synthetic(n=260)

    def run(quantiles):
        kw = {"design": _SKEW_DESIGN, "pipeline": _SkewedPipeline(), "quantiles": quantiles}
        if runner == "one site":
            return normalise_in_context(_estimator(), df, "y", **kw)
        if runner == "several targets":
            two = df.assign(z=df["y"] + 1.0)
            return normalise_in_context_multivariate(_estimator(), two, ["y", "z"], **kw)["y"]
        sites = {"a": df, "b": df + 1.0}
        return normalise_in_context_multisite(_estimator(), sites, "y", **kw)["a"]

    wide, narrow, single = run((0.025, 0.1, 0.5, 0.9, 0.975)), run((0.9, 0.5)), run((0.5,))
    for name in ("quantiles", "paired_quantiles", "conditional_quantiles"):
        full = getattr(wide, name)
        assert full["q900"].notna().any()
        pd.testing.assert_frame_equal(getattr(narrow, name), full[["q900", "q500"]])
        pd.testing.assert_frame_equal(getattr(single, name), full[["q500"]])
    model_sd = wide.spread_by_source["model"]
    assert float(model_sd.max()) > 0.0
    pd.testing.assert_series_equal(single.spread_by_source["model"], model_sd)


def test_the_fan_is_the_models_own_levels_thinned_where_it_has_many() -> None:
    from types import SimpleNamespace

    from normet.foundation.in_context import _FAN_QUANTILES, _resolve_fan_levels

    chronos_2 = (0.01, *(round(0.05 * k, 2) for k in range(1, 20)), 0.99)
    chronos_3 = (0.001, 0.005, *(round(0.01 * k, 2) for k in range(1, 100)), 0.995, 0.999)
    assert _resolve_fan_levels(SimpleNamespace(quantile_levels=chronos_2)) == chronos_2
    assert _resolve_fan_levels(SimpleNamespace(quantile_levels=chronos_3)) == _FAN_QUANTILES
    assert _resolve_fan_levels(SimpleNamespace()) == _FAN_QUANTILES


def test_a_level_the_model_lacks_is_interpolated_not_replaced_by_its_neighbour() -> None:
    pipe = _SkewedPipeline()
    pipe.quantile_levels = (0.1, 0.3, 0.5, 0.7, 0.9)
    res = normalise_in_context(
        _estimator(), _synthetic(n=260), "y", _SKEW_DESIGN, pipe, quantiles=(0.5, 0.6, 0.7)
    )
    q = res.conditional_quantiles.dropna()
    np.testing.assert_allclose(q["q600"], (q["q500"] + q["q700"]) / 2)


def test_a_version_2_draw_bank_reads_as_it_did(tmp_path) -> None:
    """Version 2 kept ``[value, lead]`` pairs per requested level, and nothing at other levels."""
    import gzip
    import json

    from normet.foundation import ICNDrawBank

    pipe, levels = _SkewedPipeline(), (0.1, 0.5, 0.9)
    pipe.quantile_levels = levels
    bank = build_icn_draw_bank(
        _estimator(), _synthetic(n=260), "y", _SKEW_DESIGN, pipe, quantiles=levels
    )
    path = bank.save(tmp_path / "bank.json.gz")
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        payload = json.load(fh)
    payload["version"], forward = 2, payload["forward"]
    del forward["fan_levels"]
    for name in ("quantile_draws", "paired_quantile_draws"):
        forward[name] = {
            str(q): {
                str(h): [
                    [None if np.isnan(v) else float(v), lead]
                    for v, (_, lead) in zip(
                        np.concatenate(blocks)[:, i], bank.forward.level_draws[h], strict=True
                    )
                ]
                for h, blocks in getattr(bank.forward, name).items()
            }
            for i, q in enumerate(levels)
        }
    old = tmp_path / "old.json.gz"
    with gzip.open(old, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh)

    now, then = bank.aggregate(), ICNDrawBank.load(old).aggregate()
    pd.testing.assert_frame_equal(then.to_normet_frame(), now.to_normet_frame())
    pd.testing.assert_frame_equal(ICNDrawBank.load(path).aggregate().quantiles, now.quantiles)


def test_stratified_and_lhs_pool_sampling_exact_marginals_and_variance_reduction() -> None:
    """1-D stratified trajectory/climatology draws and per-step LHS keep exact uniform marginals while reducing MC variance."""
    from normet.foundation._icn_pool import _lhs_index_matrix, _stratified_choice

    rng = np.random.default_rng(123)
    for bad_fn in (
        lambda: _stratified_choice(True, 4, rng),
        lambda: _stratified_choice(10, True, rng),
        lambda: _stratified_choice(10, 0, rng),
        lambda: _lhs_index_matrix(True, 4, 5, rng),
        lambda: _lhs_index_matrix(10, True, 5, rng),
        lambda: _lhs_index_matrix(10, 4, True, rng),
    ):
        with pytest.raises((TypeError, ValueError)):
            bad_fn()

    # Exact discrete marginal 1/M even when K does not divide M or M < K.
    for m_pool, k_draws in ((11, 4), (5, 12)):
        counts = np.zeros(m_pool, dtype=np.int64)
        for _ in range(8000):
            np.add.at(counts, _stratified_choice(m_pool, k_draws, rng), 1)
        probs = counts / counts.sum()
        np.testing.assert_allclose(probs, np.full(m_pool, 1.0 / m_pool), atol=0.01)

    # LHS matrix has zero artificial lock-step correlation between columns and covers strata.
    lhs = _lhs_index_matrix(100, 20, 8, rng)
    assert lhs.shape == (20, 8)
    for col in range(8):
        # Every 5-element stratum [5*k, 5*(k+1)) receives exactly one draw.
        bins = np.sort(lhs[:, col] // 5)
        np.testing.assert_array_equal(bins, np.arange(20))

    # Multi-year autocorrelated climatology pool: batch stratified draws strictly reduce MC variance.
    idx = pd.date_range("2019-01-01", "2023-12-31 23:00", freq="h")
    n = len(idx)
    r_w = np.random.default_rng(7)
    syn = np.zeros(n)
    alpha = np.exp(-1.0 / 72.0)
    eps = r_w.standard_normal(n) * np.sqrt(1.0 - alpha**2)
    for t in range(1, n):
        syn[t] = alpha * syn[t - 1] + eps[t]
    w = 10.0 + 0.9 * (idx.year.to_numpy() - 2021.0) + 3.0 * syn
    pool = MetPool.from_frame(pd.DataFrame({"w": w}, index=idx), ["w"])
    around = pd.Timestamp("2021-07-15")

    strat_est = [
        np.mean(
            [
                b["w"].to_numpy().mean()
                for b in pool.sample_climatologies(around, 96, 16, np.random.default_rng(500 + s))
            ]
        )  # type: ignore[union-attr]
        for s in range(150)
    ]
    iid_est = [
        np.mean(
            [
                pool.sample_climatology(around, 96, np.random.default_rng(500 + s * 31 + k))["w"]
                .to_numpy()
                .mean()
                for k in range(16)
            ]
        )  # type: ignore[index]
        for s in range(150)
    ]
    assert abs(float(np.mean(strat_est)) - float(np.mean(iid_est))) < 0.15
    assert float(np.var(strat_est)) < 0.75 * float(np.var(iid_est))
