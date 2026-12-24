"""Weightless CI contract tests for Chronos PR 1:
unified ChronosRunSpec, temporal boundaries, gap alignment, honest anchor
diagnostics, joint support gating, mixture quantiles, and verified manifests.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import normet as nm
from normet.core.exceptions import ConfigError, DataError
from normet.foundation import (
    ChronosEstimator,
    ICNDesign,
    ICNDrawBank,
    MetPool,
    build_icn_draw_bank,
    icn_decompose,
    normalise_in_context,
    normalise_in_context_multisite,
    normalise_in_context_multivariate,
    resolve_chronos_run_spec,
)
from normet.foundation._quantile_math import mixture_quantiles


class _EchoWeather:
    """Deterministic stub returning future['ws'] (and matching constant quantiles)."""

    def forecast(self, hist, past, future, cols, target):
        return future["ws"].to_numpy(dtype=float)

    def forecast_batch(self, items, cols, target):
        return np.stack([future["ws"].to_numpy(dtype=float) for _, _, future in items])

    def forecast_quantiles_batch(self, items, cols, target, quantiles):
        med = self.forecast_batch(items, cols, target)
        return np.repeat(med[:, None, :], len(quantiles), axis=1)


class _SpreadEchoWeather(_EchoWeather):
    """Deterministic stub with known conditional spread around future['ws']."""

    def __init__(self, spread: float = 4.0) -> None:
        self.spread = float(spread)

    def forecast_quantiles_batch(self, items, cols, target, quantiles):
        med = self.forecast_batch(items, cols, target)
        return np.stack([med + self.spread * (float(q) - 0.5) for q in quantiles], axis=1)


class _UnitTrend:
    """Deterministic stub predicting hist[-1] + 1..H along the forecast axis."""

    def forecast(self, hist, past, future, cols, target):
        return float(hist[-1]) + np.arange(1, len(future) + 1, dtype=float)

    def forecast_batch(self, items, cols, target):
        return np.stack(
            [
                float(hist[-1]) + np.arange(1, len(future) + 1, dtype=float)
                for hist, _, future in items
            ]
        )

    def forecast_multivariate_batch(self, items, cols, targets, quantiles=None):
        out = []
        for hist, _, future in items:
            per_v = [
                float(hist[i, -1]) + np.arange(1, len(future) + 1, dtype=float)
                for i in range(len(targets))
            ]
            out.append(np.stack(per_v, axis=0))
        return np.stack(out, axis=0)


class _CapturePredictPipe:
    quantiles = np.array([0.1, 0.5, 0.9])

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def predict(self, inputs, **kwargs):
        self.calls.extend(inputs)
        h = int(kwargs["prediction_length"])
        out = []
        for item in inputs:
            hist = np.asarray(item["target"], dtype=float)
            base = float(np.nanmean(hist)) if np.isfinite(hist).any() else 0.0
            if "ws" in item["future_covariates"]:
                fut_ws = np.asarray(item["future_covariates"]["ws"], dtype=float)
            else:
                fut_ws = np.zeros(h, dtype=float)
            med = base + fut_ws
            if hist.ndim == 2:
                arr = np.stack(
                    [np.stack([med - 1.0, med, med + 1.0]) for _ in range(hist.shape[0])]
                )
            else:
                arr = np.stack([med - 1.0, med, med + 1.0])[None, ...]
            out.append(arr)
        return out


# ------------------------------------------------------------------ Issue 01


def test_do_all_entrypoints_agree_on_external_pool_and_estimate() -> None:
    """chronos_mode='icn' and model_config={'method': 'icn'} must be bit-identical."""
    idx = pd.date_range("2020-01-01", periods=120, freq="h")
    df = pd.DataFrame(
        {"date": idx, "value": np.arange(len(idx), dtype=float), "ws": np.full(len(idx), 2.0)}
    )
    other = pd.DataFrame({"date": idx, "ws": np.full(len(idx), 8.0)})
    design = ICNDesign(
        context_length=48,
        block_h=12,
        stride=12,
        n_resamples=2,
        aggregate="mean",
        support_min_frac=0.0,
        paired_mode="additive",
    )
    est = ChronosEstimator(met_covariates=["ws"], context_length=48, device="cpu")

    frames: dict[tuple[str, str], pd.DataFrame] = {}
    for mode in ("chronos_mode", "model_config"):
        for estimate in ("level", "paired"):
            cfg: dict[str, Any] = {
                "estimator": est,
                "pipeline": _EchoWeather(),
                "icn_design": design,
                "estimate": estimate,
            }
            if mode == "model_config":
                cfg["method"] = "icn"
            out, _, _ = nm.do_all(
                df,
                "value",
                backend="chronos",
                covariates=["ws"],
                n_samples=2,
                chronos_mode="icn" if mode == "chronos_mode" else None,
                model_config=cfg,
                resample_df=other,
                verbose=False,
            )
            frames[(mode, estimate)] = out

    for estimate, exp_first, exp_mean in (("level", 8.0, 8.0), ("paired", 54.0, 89.5)):
        a = frames[("chronos_mode", estimate)]
        b = frames[("model_config", estimate)]
        pd.testing.assert_frame_equal(a, b)
        assert float(a["normalised"].dropna().iloc[0]) == pytest.approx(exp_first)
        assert float(a["normalised"].mean()) == pytest.approx(exp_mean)
        assert int(a["normalised"].count()) == 72
        assert "factual" in a.columns
        assert float(a["factual"].dropna().iloc[0]) == pytest.approx(2.0)
        spec = a.attrs["chronos_run_spec"]
        assert spec["method"] == "icn"
        assert spec["estimate"] == estimate
        assert spec["pool"]["source"] == "external_frame"
        assert spec["diagnostics"]["n_anchors"] == 6
        assert spec["diagnostics"]["covered_hours"] == 72


def test_do_all_and_do_all_multisite_agree_via_chronos_run_spec() -> None:
    """Single-site do_all and do_all_multisite must produce identical ICN values."""
    idx = pd.date_range("2020-01-01", periods=120, freq="h")
    df_one = pd.DataFrame(
        {"date": idx, "value": np.arange(len(idx), dtype=float), "ws": np.full(len(idx), 2.0)}
    )
    other = pd.DataFrame({"date": idx, "ws": np.full(len(idx), 8.0)})
    design = ICNDesign(
        context_length=48,
        block_h=12,
        stride=12,
        n_resamples=2,
        aggregate="mean",
        support_min_frac=0.0,
        paired_mode="additive",
    )
    est = ChronosEstimator(met_covariates=["ws"], context_length=48, device="cpu")

    out_single, _, _ = nm.do_all(
        df_one,
        "value",
        backend="chronos",
        chronos_mode="icn",
        covariates=["ws"],
        n_samples=2,
        resample_df=other,
        model_config={
            "estimator": est,
            "pipeline": _EchoWeather(),
            "icn_design": design,
            "estimate": "paired",
        },
        verbose=False,
    )
    df_multi = df_one.assign(site="S1")
    out_multi = nm.do_all_multisite(
        df_multi,
        site_col="site",
        target="value",
        backend="chronos",
        chronos_mode="icn",
        covariates=["ws"],
        n_samples=2,
        resample_df=other,
        model_config={
            "estimator": est,
            "pipeline": _EchoWeather(),
            "icn_design": design,
            "estimate": "paired",
            "cross_learning": False,
        },
    )
    sub = out_multi[out_multi["site"] == "S1"].drop(columns=["site"]).set_index("date")
    sub.index = pd.DatetimeIndex(sub.index, freq=out_single.index.freq, name="date")
    pd.testing.assert_frame_equal(sub, out_single)
    assert out_multi.attrs["chronos_run_spec"]["pool"]["source"] == "external_frame"


def test_run_spec_rejects_conflicting_options_and_enforces_task_modes() -> None:
    """Conflicting options and causally invalid task_modes must raise ConfigError."""
    idx = pd.date_range("2020-01-01", periods=24, freq="h")
    pool_df = pd.DataFrame({"date": idx, "ws": np.ones(24)})

    with pytest.raises(ConfigError, match="Conflicting Chronos methods"):
        resolve_chronos_run_spec(
            chronos_mode="icn",
            model_config={"method": "deweather"},
            covariates=["ws"],
        )

    with pytest.raises(ConfigError, match="Conflicting external reference pools"):
        resolve_chronos_run_spec(
            chronos_mode="icn",
            covariates=["ws"],
            resample_df=pool_df,
            model_config={"pool": pool_df},
        )

    with pytest.raises(ConfigError, match="Conflicting Chronos estimate"):
        resolve_chronos_run_spec(
            method="icn",
            estimate="level",
            model_config={"estimate": "paired"},
            covariates=["ws"],
        )

    with pytest.raises(ConfigError, match="requires method='icn'"):
        resolve_chronos_run_spec(
            method="deweather",
            estimate="paired",
            covariates=["ws"],
        )

    with pytest.raises(ConfigError, match="Conflicting log_transform"):
        resolve_chronos_run_spec(
            method="icn",
            log_transform=True,
            model_config={"icn_design": ICNDesign(log_transform=False)},
            covariates=["ws"],
        )

    with pytest.raises(ConfigError, match="origin_forecast"):
        resolve_chronos_run_spec(
            method="icn",
            task_mode="origin_forecast",
            model_config={"direction": "bidirectional"},
            covariates=["ws"],
        )

    with pytest.raises(ConfigError, match="requires `freeze_at`"):
        resolve_chronos_run_spec(
            method="icn",
            task_mode="pre_intervention_frozen",
            covariates=["ws"],
        )

    with pytest.raises(ConfigError, match="forbids head='backcast'"):
        resolve_chronos_run_spec(
            method="deweather",
            task_mode="origin_forecast",
            model_config={"head": "backcast"},
            covariates=["ws"],
        )


def test_pre_intervention_frozen_is_invariant_to_post_freeze_target_mutation() -> None:
    """Mutating targets at/after freeze_at must leave frozen baseline forecasts bit-identical."""
    idx = pd.date_range("2020-01-01", periods=120, freq="h")
    rng = np.random.default_rng(7)
    ws = rng.normal(3.0, 0.5, len(idx))
    val = 20.0 + 2.0 * ws + np.arange(len(idx)) * 0.1
    df_a = pd.DataFrame({"value": val, "ws": ws}, index=idx)
    df_b = df_a.copy()
    freeze_ts = idx[72]
    df_b.loc[df_b.index >= freeze_ts, "value"] += 1_000_000.0

    est = ChronosEstimator(met_covariates=["ws"], context_length=48, device="cpu")
    design = ICNDesign(
        context_length=48,
        block_h=12,
        stride=12,
        direction="forward",
        n_resamples=3,
        seed=5,
        support_min_frac=0.0,
        task_mode="pre_intervention_frozen",
        freeze_at=freeze_ts.isoformat(),
    )
    res_a = normalise_in_context(
        est, df_a, "value", design=design, pipeline=_UnitTrend(), met_features=["ws"]
    )
    res_b = normalise_in_context(
        est, df_b, "value", design=design, pipeline=_UnitTrend(), met_features=["ws"]
    )
    np.testing.assert_array_equal(res_a.level.to_numpy(), res_b.level.to_numpy())
    np.testing.assert_array_equal(res_a.factual.to_numpy(), res_b.factual.to_numpy())
    assert res_a.diagnostics["task_mode"] == "pre_intervention_frozen"
    assert res_a.diagnostics["freeze_at"] == freeze_ts.isoformat()


def test_a_window_starts_exactly_at_an_off_grid_freeze() -> None:
    """Off the stride grid, the hours after the freeze lost up to a stride of known history."""
    from normet.foundation.in_context import _iter_anchor_windows

    idx = pd.date_range("2020-01-01", periods=400, freq="h")
    df = pd.DataFrame({"value": np.arange(400.0)}, index=idx)
    design = ICNDesign(context_length=48, block_h=24, stride=24, direction="forward")

    def windows(freeze_idx):
        rows = _iter_anchor_windows(df, df["value"].to_numpy(), design, freeze_idx=freeze_idx)
        return [(s, e, len(past), gap) for s, e, _, gap, past, *_ in rows]

    after = [w for w in windows(202) if w[1] > 202]
    assert after[0] == (202, 226, 48, 0)
    assert [w[3] for w in after] == [24 * i for i in range(len(after))]
    # on the grid, without a freeze, or with no room for a block after it: the usual grid
    assert windows(192)[0][0] == windows(None)[0][0] == windows(390)[0][0] == 48


# ------------------------------------------------------------------ Issue 02


def test_target_rejected_from_explicit_future_covariates_and_met_features() -> None:
    """Explicit covariates or met_features overlapping target(s) must raise ValueError."""
    idx = pd.date_range("2020-01-01", periods=96, freq="h")
    df = pd.DataFrame(
        {
            "value": np.arange(96, dtype=float),
            "other": np.arange(96, dtype=float) * 2.0,
            "ws": np.full(96, 3.0),
        },
        index=idx,
    )
    pipe = _CapturePredictPipe()
    est = ChronosEstimator(
        met_covariates=["ws"], context_length=24, prediction_length=12, device="cpu"
    )
    est._pipeline = pipe
    est._quantiles = pipe.quantiles

    with pytest.raises(ValueError, match="known-future covariates"):
        est.predict_quantiles(
            df, "value", anchor=idx[48], horizon=12, quantiles=[0.5], covariates=["value"]
        )

    with pytest.raises(ValueError, match="known-future covariates"):
        est.predict_quantiles_multivariate(
            df,
            ["value", "other"],
            anchor=idx[48],
            horizon=12,
            quantiles=[0.5],
            covariates=["other", "ws"],
        )

    with pytest.raises(ValueError, match="known-future covariates"):
        ChronosEstimator(met_covariates=["value", "ws"], device="cpu")._resolve_covariates(
            df, "value"
        )

    with pytest.raises(ValueError, match="known-future covariates"):
        est.counterfactual(
            df, "value", intervention_date=idx[72], features=["value", "ws"], validation_hours=12
        )

    with pytest.raises(ValueError, match="met_features"):
        normalise_in_context(
            est,
            df,
            "value",
            design=ICNDesign(context_length=24, block_h=12, stride=12, n_resamples=2),
            pipeline=_EchoWeather(),
            met_features=["value"],
        )

    assert pipe.calls == []


def test_forward_forecast_and_counterfactual_invariant_to_post_anchor_target_mutation() -> None:
    """Changing post-anchor targets must not alter forward quantile forecasts or counterfactual BAU."""
    idx = pd.date_range("2020-01-01", periods=120, freq="h")
    df_a = pd.DataFrame(
        {"value": np.linspace(10.0, 30.0, 120), "ws": np.linspace(1.0, 5.0, 120)}, index=idx
    )
    df_b = df_a.copy()
    anchor = idx[72]
    df_b.loc[df_b.index >= anchor, "value"] = -9999.0

    est = ChronosEstimator(
        met_covariates=["ws"], context_length=24, prediction_length=12, device="cpu"
    )
    est._pipeline = _CapturePredictPipe()
    est._quantiles = _CapturePredictPipe.quantiles

    q_a = est.predict_quantiles(df_a, "value", anchor=anchor, horizon=12, covariates=["ws"])
    q_b = est.predict_quantiles(df_b, "value", anchor=anchor, horizon=12, covariates=["ws"])
    pd.testing.assert_frame_equal(q_a, q_b)

    cf_a = est.counterfactual(
        df_a, "value", intervention_date=anchor, features=["ws"], validation_hours=12
    )
    cf_b = est.counterfactual(
        df_b, "value", intervention_date=anchor, features=["ws"], validation_hours=12
    )
    np.testing.assert_array_equal(
        cf_a.counterfactual_p50.to_numpy(), cf_b.counterfactual_p50.to_numpy()
    )
    np.testing.assert_array_equal(
        cf_a.counterfactual_p10.to_numpy(), cf_b.counterfactual_p10.to_numpy()
    )
    np.testing.assert_array_equal(
        cf_a.counterfactual_p90.to_numpy(), cf_b.counterfactual_p90.to_numpy()
    )


# ------------------------------------------------------------------ Issue 03


@pytest.mark.parametrize("direction", ["forward", "reverse", "bidirectional"])
@pytest.mark.parametrize("gap_h", [0, 6, 12])
def test_gap_h_forecasts_over_continuous_horizon_with_zero_trend_bias(
    direction: str, gap_h: int
) -> None:
    """gap_h must forecast gap_h + block_h steps and slice off the gap, yielding zero bias."""
    idx = pd.date_range("2020-01-01", periods=120, freq="h")
    # For reverse pass on a linear series, y[::-1] has slope -1, so test reverse with slope-preserving stub.
    df = pd.DataFrame({"value": np.arange(120, dtype=float), "ws": np.full(120, 2.0)}, index=idx)

    class _LinearExtrapolator:
        def forecast_batch(self, items, cols, target):
            rows = []
            for hist, _, future in items:
                slope = float(hist[-1] - hist[-2])
                rows.append(float(hist[-1]) + slope * np.arange(1, len(future) + 1, dtype=float))
            return np.stack(rows)

    est = ChronosEstimator(met_covariates=["ws"], context_length=48, device="cpu")
    design = ICNDesign(
        context_length=48,
        block_h=12,
        stride=12,
        gap_h=gap_h,
        direction=direction,
        n_resamples=2,
        aggregate="mean",
        support_min_frac=0.0,
    )
    res = normalise_in_context(
        est, df, "value", design=design, pipeline=_LinearExtrapolator(), met_features=["ws"]
    )
    valid = np.isfinite(res.factual.to_numpy())
    assert valid.any()
    bias = float(np.mean(res.factual.to_numpy()[valid] - res.observed.to_numpy()[valid]))
    assert bias == pytest.approx(0.0, abs=1e-12)


def test_gap_h_works_in_multivariate_multisite_and_decompose() -> None:
    idx = pd.date_range("2020-01-01", periods=120, freq="h")
    df = pd.DataFrame(
        {
            "y1": np.arange(120, dtype=float),
            "y2": 100.0 + np.arange(120, dtype=float),
            "ws": np.full(120, 2.0),
        },
        index=idx,
    )
    est = ChronosEstimator(met_covariates=["ws"], context_length=48, device="cpu")
    design = ICNDesign(
        context_length=48,
        block_h=12,
        stride=12,
        gap_h=6,
        direction="forward",
        n_resamples=2,
        aggregate="mean",
        support_min_frac=0.0,
    )
    mv = normalise_in_context_multivariate(
        est, df, ["y1", "y2"], design=design, pipeline=_UnitTrend(), met_features=["ws"]
    )
    for k in ("y1", "y2"):
        assert float((mv[k].factual - mv[k].observed).dropna().abs().max()) == pytest.approx(0.0)

    ms = normalise_in_context_multisite(
        est,
        {"A": df[["y1", "ws"]], "B": df[["y1", "ws"]]},
        "y1",
        design=design,
        pipeline=_UnitTrend(),
        met_features=["ws"],
    )
    for st in ("A", "B"):
        assert float((ms[st].factual - ms[st].observed).dropna().abs().max()) == pytest.approx(0.0)

    dec = icn_decompose(
        est, df[["y1", "ws"]], "y1", design=design, pipeline=_UnitTrend(), met_features=["ws"]
    )
    assert np.isfinite(dec["emi_total"].dropna().to_numpy()).all()


def test_gap_covariates_missing_raises_or_imputes_explicitly() -> None:
    idx = pd.date_range("2020-01-01", periods=120, freq="h")
    df = pd.DataFrame({"value": np.arange(120, dtype=float), "ws": np.full(120, 2.0)}, index=idx)
    df.loc[idx[44:46], "ws"] = np.nan
    est = ChronosEstimator(met_covariates=["ws"], context_length=48, device="cpu")

    with pytest.raises(ValueError, match="Gap interval"):
        normalise_in_context(
            est,
            df,
            "value",
            design=ICNDesign(
                context_length=48,
                block_h=12,
                stride=12,
                gap_h=6,
                n_resamples=2,
                support_min_frac=0.0,
            ),
            pipeline=_UnitTrend(),
            met_features=["ws"],
        )

    res = normalise_in_context(
        est,
        df,
        "value",
        design=ICNDesign(
            context_length=48,
            block_h=12,
            stride=12,
            gap_h=6,
            n_resamples=2,
            support_min_frac=0.0,
            gap_covariates="impute_past_mean",
        ),
        pipeline=_UnitTrend(),
        met_features=["ws"],
    )
    assert res.diagnostics["gap_imputations"] == 2
    assert float((res.factual - res.observed).dropna().abs().max()) == pytest.approx(0.0)

    with pytest.raises(ValueError, match="gap_h"):
        ICNDesign(gap_h=-1)


# ------------------------------------------------------------------ Issue 04


def test_n_anchors_diagnostics_separate_anchor_origins_from_covered_hours() -> None:
    idx = pd.date_range("2020-01-01", periods=120, freq="h")
    df = pd.DataFrame({"value": np.arange(120, dtype=float), "ws": np.full(120, 2.0)}, index=idx)
    est = ChronosEstimator(met_covariates=["ws"], context_length=48, device="cpu")

    res = normalise_in_context(
        est,
        df,
        "value",
        design=ICNDesign(
            context_length=48, block_h=12, stride=12, n_resamples=2, support_min_frac=0.0
        ),
        pipeline=_UnitTrend(),
        met_features=["ws"],
    )
    d = res.diagnostics
    assert d["n_anchors"] == 6
    assert d["n_anchors_candidate"] == 6
    assert d["n_anchors_used"] == 6
    assert d["n_anchors_skipped"] == 0
    assert d["anchor_skip_reasons"] == {}
    assert d["covered_hours"] == 72
    assert d["uncovered_hours"] == 48
    assert d["overlap_summary"] == {
        "mean_contrib_covered": 1.0,
        "max_contrib": 1,
        "multi_anchor_hours": 0,
    }

    # Overlapping anchors + skipped anchor due to gap_h >= min_context
    res_ov = normalise_in_context(
        est,
        df,
        "value",
        design=ICNDesign(
            context_length=48,
            min_context=4,
            block_h=12,
            stride=6,
            gap_h=6,
            n_resamples=2,
            support_min_frac=0.0,
        ),
        pipeline=_UnitTrend(),
        met_features=["ws"],
    )
    dov = res_ov.diagnostics
    assert dov["n_anchors_candidate"] == dov["n_anchors_used"] + dov["n_anchors_skipped"]
    assert dov["n_anchors"] == dov["n_anchors_used"]
    assert dov["anchor_skip_reasons"]["insufficient_context_after_gap"] >= 1
    assert dov["overlap_summary"]["max_contrib"] > 1


# ------------------------------------------------------------------ Issue 05


def test_metpool_joint_support_rejects_off_manifold_empty_and_handles_circular_wind() -> None:
    idx = pd.date_range("2020-01-01", periods=60, freq="h")
    met = pd.DataFrame({"a": np.tile([0.0, 1.0], 24), "b": np.tile([0.0, 1.0], 24)}, index=idx[:48])
    anti = pd.DataFrame({"a": np.ones(12), "b": np.zeros(12)}, index=idx[48:60])

    pool = MetPool.from_frame(met)
    score, per_col = pool.support_check(anti)
    assert score == pytest.approx(0.0)
    assert per_col == {"a": 1.0, "b": 1.0}
    audit = pool.support_audit(anti)
    assert audit["marginal_support"] == pytest.approx(1.0)
    assert audit["joint_support"] == pytest.approx(0.0)

    # Empty pool never claims 100% support
    empty_pool = MetPool.from_frame(met.iloc[:0], ["a", "b"])
    assert empty_pool.support_check(anti)[0] == pytest.approx(0.0)
    assert empty_pool.support_audit(anti)["status"] == "unavailable"

    # Circular wind direction across north (359 deg and 1 deg inside [350..10] arc)
    wd_pool = MetPool.from_frame(
        pd.DataFrame({"wd": np.tile([350.0, 355.0, 5.0, 10.0], 12)}, index=idx[:48])
    )
    near_north = pd.DataFrame({"wd": [359.0, 1.0, 358.0, 2.0]}, index=idx[48:52])
    opposite = pd.DataFrame({"wd": [180.0, 175.0, 185.0, 180.0]}, index=idx[48:52])
    assert wd_pool.support_check(near_north)[0] == pytest.approx(1.0)
    assert wd_pool.support_check(opposite)[0] == pytest.approx(0.0)


def test_climatology_empty_policy_and_sampled_draw_support_diagnostics() -> None:
    # Pool only covers January; target frame covers July -> empty climatology window
    jan = pd.date_range("2020-01-01", periods=72, freq="h")
    jul = pd.date_range("2020-07-01", periods=72, freq="h")
    pool_df = pd.DataFrame({"ws": np.linspace(1.0, 3.0, 72)}, index=jan)
    df = pd.DataFrame(
        {"value": np.linspace(10.0, 20.0, 72), "ws": np.linspace(1.5, 2.5, 72)}, index=jul
    )
    est = ChronosEstimator(met_covariates=["ws"], context_length=24, device="cpu")

    # Fallback records explicit fallback reason and source_dates
    res_fb = normalise_in_context(
        est,
        df,
        "value",
        design=ICNDesign(
            context_length=24,
            block_h=12,
            stride=12,
            pool="climatology",
            climatology_empty_policy="fallback",
            n_resamples=2,
            seed=1,
            support_min_frac=0.0,
        ),
        pipeline=_EchoWeather(),
        met_features=["ws"],
        pool=pool_df,
    )
    sup = res_fb.diagnostics["support"]
    assert sup["observed_in_pool"]["n_checked"] == 4
    assert sup["sampled_draws"]["climatology_fallbacks"] == 8
    assert sup["sampled_draws"]["fallback_reasons"]["no_candidates_in_doy_window"] == 8
    assert len(sup["sampled_draws"]["source_dates"]) == 4

    # Skip policy skips every anchor cleanly
    res_sk = normalise_in_context(
        est,
        df,
        "value",
        design=ICNDesign(
            context_length=24,
            block_h=12,
            stride=12,
            pool="climatology",
            climatology_empty_policy="skip",
            n_resamples=2,
            seed=1,
            support_min_frac=0.0,
        ),
        pipeline=_EchoWeather(),
        met_features=["ws"],
        pool=pool_df,
    )
    assert res_sk.diagnostics["n_anchors"] == 0
    assert res_sk.diagnostics["anchor_skip_reasons"]["empty_climatology_window"] == 4

    # Raise policy raises ValueError
    with pytest.raises(ValueError, match="No climatology candidates"):
        normalise_in_context(
            est,
            df,
            "value",
            design=ICNDesign(
                context_length=24,
                block_h=12,
                stride=12,
                pool="climatology",
                climatology_empty_policy="raise",
                n_resamples=2,
                seed=1,
                support_min_frac=0.0,
            ),
            pipeline=_EchoWeather(),
            met_features=["ws"],
            pool=pool_df,
        )


# ------------------------------------------------------------------ Issue 06


def test_icn_quantiles_preserve_mixture_spread_and_expose_conditional_summary() -> None:
    """Two deterministic weather scenarios (10 and 90) must yield mixture [10, 50, 90], not [50, 50, 50]."""
    idx = pd.date_range("2020-01-01", periods=5, freq="h")
    df = pd.DataFrame({"value": np.arange(5, dtype=float), "ws": np.full(5, 2.0)}, index=idx)
    two = pd.DataFrame({"ws": [10.0, 90.0]}, index=idx[:2])
    est = ChronosEstimator(met_covariates=["ws"], context_length=4, device="cpu")
    qd = ICNDesign(
        block_h=1,
        stride=1,
        context_length=4,
        n_resamples=2,
        seed=1,
        pool="record_pointwise",
        aggregate="mean",
        support_min_frac=0.0,
    )
    res = normalise_in_context(
        est,
        df,
        "value",
        design=qd,
        pipeline=_EchoWeather(),
        met_features=["ws"],
        pool=two,
        quantiles=(0.1, 0.5, 0.9),
    )
    assert res.quantiles is not None and res.conditional_quantiles is not None
    mix_last = res.quantiles.iloc[-1].to_numpy(dtype=float)
    cond_last = res.conditional_quantiles.iloc[-1].to_numpy(dtype=float)
    np.testing.assert_allclose(mix_last, [10.0, 50.0, 90.0], atol=1e-9)
    np.testing.assert_allclose(cond_last, [50.0, 50.0, 50.0], atol=1e-9)
    # Deterministic point-mass scenarios -> zero model SD, nonzero weather SD & mc_se
    assert float(res.spread_by_source["model"].iloc[-1]) == pytest.approx(0.0, abs=1e-12)
    assert float(res.spread_by_source["weather"].iloc[-1]) == pytest.approx(40.0, abs=1e-12)
    # Unbiased Bessel-corrected MC SE of 2 draws [10, 90] is |90 - 10| / 2 = 40.0.
    assert float(res.spread_by_source["mc_se"].iloc[-1]) == pytest.approx(40.0, abs=1e-9)

    # Single weather draw cannot estimate finite-resample MC SE -> NaN (never 0.0)
    res_one = normalise_in_context(
        est,
        df,
        "value",
        design=ICNDesign(
            block_h=1,
            stride=1,
            context_length=4,
            n_resamples=1,
            seed=1,
            pool="record_pointwise",
            aggregate="mean",
            support_min_frac=0.0,
        ),
        pipeline=_EchoWeather(),
        met_features=["ws"],
        pool=two,
    )
    assert np.isnan(float(res_one.spread_by_source["mc_se"].iloc[-1]))


def test_weighted_mixture_quantiles_match_unequal_weights_and_draw_bank_roundtrip() -> None:
    """Weighted mixture_quantiles must handle unequal weights accurately and survive draw-bank save/load."""
    q_levels = np.array([0.1, 0.5, 0.9])
    draws = np.array([[[10.0], [10.0], [10.0]], [[90.0], [90.0], [90.0]]])
    # 90% weight on 10, 10% weight on 90 -> q10=10, q50=10, q95=90
    got = mixture_quantiles(
        draws, q_levels, np.array([0.1, 0.5, 0.95]), weights=np.array([0.9, 0.1])
    )[:, 0]
    np.testing.assert_allclose(got, [10.0, 10.0, 90.0], atol=1e-9)

    idx = pd.date_range("2020-01-01", periods=96, freq="h")
    rng = np.random.default_rng(11)
    df = pd.DataFrame(
        {"value": 20.0 + rng.normal(0.0, 2.0, 96), "ws": rng.normal(5.0, 2.0, 96)}, index=idx
    )
    est = ChronosEstimator(met_covariates=["ws"], context_length=24, device="cpu")
    design = ICNDesign(
        context_length=24,
        block_h=12,
        stride=6,
        lead_tau=8.0,
        n_resamples=4,
        seed=3,
        support_min_frac=0.0,
    )
    bank = build_icn_draw_bank(
        est,
        df,
        "value",
        design=design,
        pipeline=_SpreadEchoWeather(spread=4.0),
        quantiles=(0.1, 0.5, 0.9),
    )
    direct = normalise_in_context(
        est,
        df,
        "value",
        design=design,
        pipeline=_SpreadEchoWeather(spread=4.0),
        quantiles=(0.1, 0.5, 0.9),
    )
    agg = bank.aggregate()
    assert agg.quantiles is not None and direct.quantiles is not None
    assert agg.conditional_quantiles is not None and direct.conditional_quantiles is not None
    pd.testing.assert_frame_equal(agg.quantiles, direct.quantiles)
    pd.testing.assert_frame_equal(agg.conditional_quantiles, direct.conditional_quantiles)
    assert float(agg.spread_by_source["model"].dropna().median()) > 0.5


# ------------------------------------------------------------------ Manifests


def test_draw_bank_and_cli_deweather_write_verifiable_manifests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ICNDrawBank.save and CLI deweather must publish checksummed manifests verifiable via inspect_run."""
    from click.testing import CliRunner

    from normet.app.cli import _build_cli

    idx = pd.date_range("2020-01-01", periods=96, freq="h")
    df = pd.DataFrame(
        {"date": idx, "value": np.linspace(10.0, 20.0, 96), "ws": np.linspace(1.0, 5.0, 96)}
    )
    est = ChronosEstimator(met_covariates=["ws"], context_length=24, device="cpu")
    design = ICNDesign(
        context_length=24, block_h=12, stride=12, n_resamples=2, seed=4, support_min_frac=0.0
    )

    # 1. Draw bank manifest + tamper detection
    bank_path = tmp_path / "draws.json.gz"
    bank = build_icn_draw_bank(
        est,
        df.set_index("date"),
        "value",
        design=design,
        pipeline=_EchoWeather(),
        quantiles=(0.1, 0.5, 0.9),
    )
    bank.save(bank_path)
    meta = nm.inspect_run(bank_path)
    assert meta["integrity_verified"] is True
    assert meta["kind"] == "icn_draw_bank"
    assert meta["design_hash"] == bank.aggregate().diagnostics["design_hash"]
    reloaded = ICNDrawBank.load(bank_path)
    pd.testing.assert_frame_equal(reloaded.aggregate().quantiles, bank.aggregate().quantiles)

    # Corrupt draw bank -> load and inspect_run reject it
    raw = bytearray(bank_path.read_bytes())
    raw[-1] ^= 0xFF
    bank_path.write_bytes(bytes(raw))
    with pytest.raises(DataError, match="integrity check failed"):
        nm.inspect_run(bank_path)
    with pytest.raises(DataError, match="integrity check failed"):
        ICNDrawBank.load(bank_path)

    # 2. CLI deweather writes verifiable manifest with chronos_run_spec
    src_csv = tmp_path / "input.csv"
    pool_csv = tmp_path / "pool.csv"
    oos_pool_csv = tmp_path / "oos_pool.csv"
    out_csv = tmp_path / "out.csv"
    out_oos_csv = tmp_path / "out_oos.csv"
    df.to_csv(src_csv, index=False)
    df.assign(ws=np.linspace(0.5, 5.5, 96)).to_csv(pool_csv, index=False)
    df.assign(ws=8.0).to_csv(oos_pool_csv, index=False)

    pipe = _CapturePredictPipe()
    monkeypatch.setattr(
        ChronosEstimator,
        "_load_pipeline",
        lambda self: (
            setattr(self, "_pipeline", pipe),
            setattr(self, "_quantiles", pipe.quantiles),
            pipe,
        )[-1],
    )
    cli_base = [
        "deweather",
        str(src_csv),
        "--target",
        "value",
        "--met-vars",
        "ws",
        "--context-length",
        "24",
        "--prediction-length",
        "12",
        "--n-samples",
        "2",
        "--method",
        "icn",
        "--estimate",
        "paired",
        "--direction",
        "forward",
        "--gap-h",
        "2",
        "--include-factual",
    ]
    res = CliRunner().invoke(
        _build_cli(),
        [*cli_base, "--resample-data", str(pool_csv), "--out", str(out_csv)],
    )
    assert res.exit_code == 0, res.output
    saved = pd.read_csv(out_csv)
    assert "factual" in saved.columns
    table_meta = nm.inspect_run(out_csv)
    assert table_meta["integrity_verified"] is True
    spec_m = table_meta["chronos_run_spec"]
    assert spec_m["method"] == "icn"
    assert spec_m["estimate"] == "paired"
    assert spec_m["direction"] == "forward"
    assert spec_m["pool"]["source"] == "external_frame"
    assert spec_m["design"]["gap_h"] == 2
    assert spec_m["diagnostics"]["n_anchors"] == 11
    assert spec_m["diagnostics"]["covered_hours"] == 72

    # Out-of-support external pool triggers A2 gate and records skip reasons in manifest
    res_oos = CliRunner().invoke(
        _build_cli(),
        [*cli_base, "--resample-data", str(oos_pool_csv), "--out", str(out_oos_csv)],
    )
    assert res_oos.exit_code == 0, res_oos.output
    oos_meta = nm.inspect_run(out_oos_csv)["chronos_run_spec"]["diagnostics"]
    assert oos_meta["n_anchors"] == 0
    assert oos_meta["n_anchors_skipped"] == 11
    assert oos_meta["anchor_skip_reasons"] == {"low_support": 11}


def test_cross_frontend_parity_python_cli_gui_mcp_and_decompose(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Python do_all, CLI deweather, GUI _chronos.deweather, decompose, and MCP Tools share ChronosRunSpec."""
    from click.testing import CliRunner

    from normet.agent.tools import Tools
    from normet.app.cli import _build_cli
    from normet.gui import _chronos as gui_chronos

    idx = pd.date_range("2020-01-01", periods=96, freq="h")
    rng = np.random.default_rng(19)
    ws = 2.0 + np.abs(rng.normal(1.5, 0.5, 96))
    val = 15.0 + 3.0 * ws + rng.normal(0.0, 0.2, 96)
    df = pd.DataFrame({"date": idx, "value": val, "ws": ws})
    src_csv = tmp_path / "site.csv"
    out_csv = tmp_path / "cli_out.csv"
    df.to_csv(src_csv, index=False)

    pipe = _CapturePredictPipe()
    monkeypatch.setattr(
        ChronosEstimator,
        "_load_pipeline",
        lambda self: (
            setattr(self, "_pipeline", pipe),
            setattr(self, "_quantiles", pipe.quantiles),
            pipe,
        )[-1],
    )

    # 1. Python do_all (ICN, paired, seed=0)
    py_out, est, df_prep = nm.do_all(
        df,
        target="value",
        backend="chronos",
        chronos_mode="icn",
        covariates=["ws"],
        variables_resample=["ws"],
        n_samples=2,
        seed=0,
        model_config={
            "context_length": 24,
            "prediction_length": 12,
            "estimate": "paired",
            "device": "cpu",
        },
        verbose=False,
    )

    # 2. GUI _chronos.deweather (seed=0, block_h=prediction_length=12, stride=6)
    gui_out = gui_chronos.deweather(
        est,
        df_prep,
        ["ws"],
        with_quantiles=True,
        n_samples=2,
        method="icn",
        estimate="paired",
    )
    np.testing.assert_allclose(
        gui_out["normalised"].to_numpy(dtype=float),
        py_out["normalised"].to_numpy(dtype=float),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    assert gui_out.attrs["chronos_run_spec"]["estimate"] == "paired"

    # 3. CLI deweather (same seed=0, context=24, prediction_length=12, n_samples=2)
    cli_res = CliRunner().invoke(
        _build_cli(),
        [
            "deweather",
            str(src_csv),
            "--target",
            "value",
            "--met-vars",
            "ws",
            "--context-length",
            "24",
            "--prediction-length",
            "12",
            "--n-samples",
            "2",
            "--method",
            "icn",
            "--estimate",
            "paired",
            "--seed",
            "0",
            "--out",
            str(out_csv),
        ],
    )
    assert cli_res.exit_code == 0, cli_res.output
    cli_df = pd.read_csv(out_csv)
    np.testing.assert_allclose(
        cli_df["normalised"].to_numpy(dtype=float),
        py_out["normalised"].to_numpy(dtype=float),
        rtol=1e-10,
        atol=1e-10,
        equal_nan=True,
    )

    # 4. decompose(..., backend="chronos") resolves through ChronosRunSpec & catches conflicts
    with pytest.raises(ConfigError, match="requires method='icn'"):
        nm.decompose(
            df,
            target="value",
            method="meteorology",
            backend="chronos",
            covariates=["ws"],
            model_config={"method": "deweather", "estimate": "paired"},
        )

    # 5. MCP Tools.start_deweather enforces the same ChronosRunSpec task_mode constraints
    from normet.agent.jobs import JobStore

    tools = Tools(store=JobStore(str(tmp_path / "jobs")), roots=[str(tmp_path)])
    with pytest.raises(ValueError, match="origin_forecast"):
        tools.start_deweather(
            target="value",
            met_vars=["ws"],
            data=str(src_csv),
            method="icn",
            task_mode="origin_forecast",
            direction="bidirectional",
        )
    with pytest.raises(ValueError, match="freeze_at"):
        tools.start_deweather(
            target="value",
            met_vars=["ws"],
            data=str(src_csv),
            method="icn",
            task_mode="pre_intervention_frozen",
        )


def test_resolve_model_revision_reads_hf_cache_ref_and_local_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """resolve_model_revision extracts HF snapshot hashes offline and local adapter config hashes."""
    from normet.foundation import resolve_model_revision

    ref_file = tmp_path / "models--amazon--chronos-3-small" / "refs" / "main"
    ref_file.parent.mkdir(parents=True)
    ref_file.write_text("970fce788f2d59b637d65c748afc6e6ee580a14c\n", encoding="utf-8")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))

    class _PretrainedStub:
        @classmethod
        def from_pretrained(cls, *a, **kw):
            return cls()

    est = ChronosEstimator(model_name="amazon/chronos-3-small", device="cpu")
    est._pipeline = _PretrainedStub()
    ident = resolve_model_revision(est)
    assert ident["model_name"] == "amazon/chronos-3-small"
    assert ident["model_revision"] == "970fce788f2d59b637d65c748afc6e6ee580a14c"
    assert ident["from_local_path"] is False

    local_dir = tmp_path / "my_adapter"
    local_dir.mkdir()
    (local_dir / "config.json").write_text('{"hidden_size": 64}\n', encoding="utf-8")
    local_ident = resolve_model_revision(model_name="amazon/chronos-2", model_path=local_dir)
    assert local_ident["from_local_path"] is True
    assert str(local_ident["model_revision"]).startswith("local:")


def test_audit_regressions_deweather_guards_debias_freeze_operating_window_and_cache() -> None:
    """Regression locks for audit findings F1-F6."""
    idx = pd.date_range("2020-01-01", periods=120, freq="h")
    df = pd.DataFrame(
        {
            "date": idx,
            "value": np.arange(120, dtype=float),
            "ws": np.linspace(1.0, 5.0, 120),
            "temp": np.linspace(5.0, 20.0, 120),
        }
    )

    # F1: method='deweather' rejects external pool, pre_intervention_frozen, and past_only_covariates
    with pytest.raises(ConfigError, match="External reference pool"):
        resolve_chronos_run_spec(
            method="deweather", covariates=["ws"], resample_df=df[["date", "ws"]]
        )
    with pytest.raises(ConfigError, match="pre_intervention_frozen"):
        resolve_chronos_run_spec(
            method="deweather",
            task_mode="pre_intervention_frozen",
            freeze_at=idx[60],
            covariates=["ws"],
            model_config={"head": "nan"},
        )
    with pytest.raises(ConfigError, match="past_only_covariates"):
        resolve_chronos_run_spec(
            method="deweather", covariates=["ws"], past_only_covariates=["temp"]
        )

    # F2: pre_intervention_frozen rejects debias=True (would fit on post-freeze targets)
    with pytest.raises(ConfigError, match="debias=True is forbidden"):
        resolve_chronos_run_spec(
            method="icn",
            task_mode="pre_intervention_frozen",
            freeze_at=idx[60],
            covariates=["ws"],
            debias=True,
        )

    # F3: MetPool caches multivariate cKDTree once across anchors & continuity check stays O(d)
    pool = MetPool.from_frame(df.set_index("date")[["ws", "temp"]], ["ws", "temp"])
    assert len(pool._knn_cache) == 0
    a1 = pool.support_audit(df.set_index("date")[["ws", "temp"]].iloc[:12])
    assert len(pool._knn_cache) == 1
    first_entry = next(iter(pool._knn_cache.values()))
    a2 = pool.support_audit(df.set_index("date")[["ws", "temp"]].iloc[12:24])
    assert next(iter(pool._knn_cache.values())) is first_entry
    assert a1["status"] == "completed" and a2["status"] == "completed"
    cont = pool.check_context_continuity(
        df.set_index("date")[["ws", "temp"]].iloc[:1],
        df.set_index("date")[["ws", "temp"]].iloc[1:2],
    )
    assert cont["checked"] is True and cont["continuous"] is True

    # F5: ICNDrawBank.operating_window() aligns default lead_bins with gap_h >= block_h
    est = ChronosEstimator(met_covariates=["ws"], context_length=24, device="cpu")
    bank = build_icn_draw_bank(
        est,
        df.set_index("date")[["value", "ws"]],
        "value",
        design=ICNDesign(
            context_length=24,
            block_h=12,
            stride=12,
            gap_h=12,
            direction="forward",
            n_resamples=2,
            support_min_frac=0.0,
        ),
        pipeline=_UnitTrend(),
        met_features=["ws"],
    )
    ow = bank.operating_window(df.set_index("date")[["value", "ws"]], met_cols=["ws"])
    assert int(ow["lead_start"].min()) == 12
    assert int(ow["lead_end"].max()) == 24
    assert int(ow["n_obs"].sum()) > 0

    # F6: ChronosEstimator.deweather rejects target inside met_features
    pipe = _CapturePredictPipe()
    est._pipeline = pipe
    est._quantiles = pipe.quantiles
    with pytest.raises(ValueError, match="cannot be in met_features"):
        est.deweather(df.set_index("date")[["value", "ws"]], "value", met_features=["value"])


@pytest.mark.parametrize("as_mapping", [False, True])
def test_a_freeze_date_in_the_design_cannot_silently_replace_the_requested_one(as_mapping):
    fields = {
        "task_mode": "pre_intervention_frozen",
        "freeze_at": "2024-03-01",
        "direction": "forward",
    }
    design = fields if as_mapping else ICNDesign.v1(**fields)
    kw = dict(method="icn", covariates=["ws"], model_config={"icn_design": design})

    with pytest.raises(ConfigError, match="freeze_at"):
        resolve_chronos_run_spec(freeze_at="2024-06-01", **kw)
    # a frozen design is frozen for the guards and the manifest too, however it was passed
    with pytest.raises(ConfigError, match="debias"):
        resolve_chronos_run_spec(debias=True, **kw)
    spec, _ = resolve_chronos_run_spec(freeze_at="2024-03-01", n_samples=50, **kw)
    assert spec.task_mode == spec.design.task_mode == "pre_intervention_frozen"
    assert pd.Timestamp(spec.freeze_at) == pd.Timestamp(spec.design.freeze_at)
    assert spec.to_manifest_dict()["sampling"]["n_samples"] == spec.design.n_resamples
