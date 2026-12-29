"""Weightless CI contract tests for Chronos PR 2 (native aggregate + vintage replay + benchmark)."""

from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import normet as nm
from normet.analysis.verification import crps_from_quantiles, interval_score
from normet.foundation import (
    ChronosEstimator,
    VintageForecastTable,
    add_calendar_covariates,
    brier_score,
    build_vintage_table_from_frame,
    chronos_backtest,
    evaluate_aggregate_forecast,
    exceedance_probability,
    fit_aggregate_conformal_calibration,
    is_posthoc_weather,
    normalize_weather_source,
)
from normet.foundation.calibration import CalibratedEstimator

LEVELS = np.asarray([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95], dtype=float)


class _MockChronos3AggPipe:
    """Deterministic Chronos-3-like test double supporting native aggregation and indices."""

    quantiles = list(LEVELS)

    def __init__(
        self,
        *,
        max_native_horizon: int = 72,
        has_head: bool = True,
        spread: float = 1.0,
        agg_bias: float = 0.0,
    ) -> None:
        self.model_prediction_length = max_native_horizon
        self.model = types.SimpleNamespace(
            aggregation_head=object() if has_head else None,
            config=types.SimpleNamespace(use_aggregation_head=has_head),
        )
        self.spread = float(spread)
        self.agg_bias = float(agg_bias)
        self.calls: list[dict[str, Any]] = []

    def predict(
        self,
        inputs: list[dict[str, Any]],
        prediction_length: int = 24,
        *,
        cross_learning: bool = False,
        aggregation: str | None = None,
        aggregation_indices: list[int] | None = None,
        symmetric_averaging: bool = True,
        context_upsampling: bool = True,
        trend_differencing: bool = False,
        **kwargs: Any,
    ) -> list[np.ndarray]:
        self.calls.append(
            {
                "n_inputs": len(inputs),
                "prediction_length": prediction_length,
                "cross_learning": cross_learning,
                "aggregation": aggregation,
                "aggregation_indices": aggregation_indices,
                "symmetric_averaging": symmetric_averaging,
                "context_upsampling": context_upsampling,
                "trend_differencing": trend_differencing,
                "kwargs": dict(kwargs),
            }
        )
        out: list[np.ndarray] = []
        for item in inputs:
            hist = np.asarray(item["target"], dtype=float)
            base_level = float(np.nanmean(hist[-24:])) if np.isfinite(hist).any() else 40.0
            fc = item["future_covariates"]
            ws = np.asarray(fc["ws"], dtype=float) if "ws" in fc else np.zeros(prediction_length)
            hour_sin = (
                np.asarray(fc["hour_sin"], dtype=float)
                if "hour_sin" in fc
                else np.zeros(prediction_length)
            )
            hourly_med = 0.25 * base_level + 55.0 - 6.0 * ws + 15.0 * np.maximum(hour_sin, 0.0)
            if aggregation is None:
                block = np.vstack([hourly_med + 2.0 * self.spread * (q - 0.5) for q in LEVELS])
                out.append(block[None, ...])
            else:
                idx = (
                    np.asarray(aggregation_indices, dtype=int)
                    if aggregation_indices is not None
                    else np.arange(prediction_length)
                )
                sub = hourly_med[idx]
                if aggregation == "max":
                    center = float(np.max(sub)) + self.agg_bias
                elif aggregation == "sum":
                    center = float(np.sum(sub)) + self.agg_bias * len(idx)
                else:
                    raise ValueError(f"unsupported mock aggregation: {aggregation}")
                scale = float(len(idx)) if aggregation == "sum" else 1.0
                q_vec = np.asarray(
                    [center + 2.0 * self.spread * scale * (q - 0.5) for q in LEVELS], dtype=float
                )
                out.append(q_vec[None, :, None])
        return out


class _MockChronos2NoAggPipe:
    """Chronos-2-like pipeline without an `aggregation` parameter on predict()."""

    quantiles = list(LEVELS)

    def predict(
        self,
        inputs: list[dict[str, Any]],
        prediction_length: int = 24,
        *,
        cross_learning: bool = False,
    ) -> list[np.ndarray]:
        return [np.zeros((1, len(LEVELS), prediction_length), dtype=float) for _ in inputs]


def _make_synthetic_aq_frame(
    n_hours: int = 24 * 35,
    *,
    start: str = "2024-01-01",
    seed: int = 11,
    site_offset: float = 0.0,
    noise_sd: float = 4.0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n_hours, freq="h")
    t = np.arange(n_hours, dtype=float)
    ws = np.clip(
        3.0 + 1.5 * np.sin(2.0 * np.pi * t / 72.0) + rng.normal(0.0, 0.5, n_hours), 0.3, 12.0
    )
    t2m = 12.0 + 6.0 * np.sin(2.0 * np.pi * t / 24.0) + rng.normal(0.0, 1.0, n_hours)
    diurnal = 18.0 * np.maximum(np.sin(2.0 * np.pi * idx.hour / 24.0), 0.0)
    no2 = np.clip(
        60.0 + site_offset - 6.0 * ws + diurnal + rng.normal(0.0, noise_sd, n_hours),
        2.0,
        None,
    )
    df = pd.DataFrame({"no2": no2, "ws": ws, "t2m": t2m}, index=idx)
    return add_calendar_covariates(df)


def _attach_pipe(
    pipe: Any,
    *,
    context_length: int = 72,
    prediction_length: int = 24,
    model_name: str = "amazon/chronos-3-small",
) -> ChronosEstimator:
    est = ChronosEstimator(
        model_name=model_name,
        context_length=context_length,
        prediction_length=prediction_length,
        device="cpu",
    )
    est._pipeline = pipe
    est._quantiles = np.asarray(LEVELS, dtype=float)
    return est


def _make_operational_vintage(
    df: pd.DataFrame,
    *,
    issue_step_hours: int = 6,
    arrival_delay_hours: float = 3.0,
    max_lead_hours: int = 54,
    members: tuple[str, ...] = ("m0",),
    seed: int = 7,
) -> pd.DataFrame:
    """Generate realistic multi-cycle NWP vintage table where issue T arrives at T + delay."""
    rng = np.random.default_rng(seed)
    rows: list[pd.DataFrame] = []
    start_ts, end_ts = df.index[0], df.index[-1]
    issues = pd.date_range(start_ts, end_ts, freq=f"{issue_step_hours}h")
    for mem_i, mem in enumerate(members):
        mem_bias = (mem_i - 0.5 * (len(members) - 1)) * 0.4
        for issue_ts in issues:
            valid_idx = pd.date_range(issue_ts, periods=max_lead_hours, freq="h")
            sub = df.reindex(valid_idx)
            valid_mask = sub["ws"].notna()
            if not bool(valid_mask.any()):
                continue
            sub = sub.loc[valid_mask]
            leads = (sub.index - issue_ts).total_seconds() / 3600.0
            noise = rng.normal(0.0, 0.05, len(sub))
            part = pd.DataFrame(
                {
                    "issue_time": issue_ts,
                    "available_time": issue_ts + pd.Timedelta(hours=arrival_delay_hours),
                    "valid_time": sub.index,
                    "lead_hours": leads,
                    "member": mem,
                    "weather_source": "operational_forecast",
                    "ws": np.clip(sub["ws"].to_numpy(dtype=float) + mem_bias + noise, 0.1, None),
                    "t2m": sub["t2m"].to_numpy(dtype=float) + mem_bias,
                }
            )
            rows.append(part)
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------------------
# 1. Runtime capability detection against actual loaded weights
# ---------------------------------------------------------------------------


def test_capability_detection_inspects_loaded_weights_and_limits() -> None:
    df = _make_synthetic_aq_frame(24 * 10, seed=1)
    anchor = df.index[96]

    # Case A: Chronos-3-like pipeline WITH aggregation head
    pipe_ok = _MockChronos3AggPipe(max_native_horizon=48, has_head=True)
    est_ok = _attach_pipe(pipe_ok, context_length=72, prediction_length=24)
    caps = est_ok.aggregation_capabilities()
    assert caps["supported"] is True
    assert caps["has_aggregation_param"] is True
    assert caps["has_aggregation_head"] is True
    assert caps["max_native_horizon"] == 48
    assert caps["supported_aggregations"] == ("max", "mean")
    assert caps["complete_window_only"] is True

    # Exceeding native horizon limit raises explicitly
    with pytest.raises(ValueError, match="exceeds loaded checkpoint native limit"):
        est_ok.predict_aggregate_quantiles(
            df, "no2", anchor, horizon=54, aggregation="max", covariates=["ws", "hour_sin"]
        )

    # Unsupported aggregation targets and incomplete windows are rejected in v1
    with pytest.raises(ValueError, match="Unsupported target_aggregation"):
        est_ok.predict_aggregate_quantiles(
            df, "no2", anchor, horizon=24, aggregation="min", covariates=["ws"]
        )
    with pytest.raises(ValueError, match="Incomplete-window"):
        est_ok.predict_aggregate_quantiles(
            df, "no2", anchor, horizon=24, aggregation="max", require_complete_window=False
        )

    # Case B: Chronos-2 pipeline without `aggregation` parameter
    est_c2 = _attach_pipe(_MockChronos2NoAggPipe(), model_name="amazon/chronos-2")
    caps_c2 = est_c2.aggregation_capabilities()
    assert caps_c2["supported"] is False
    assert caps_c2["has_aggregation_param"] is False
    with pytest.raises(ValueError, match="does not support native aggregate forecasting"):
        est_c2.predict_aggregate_quantiles(df, "no2", anchor, horizon=24, aggregation="max")

    # Case C: Chronos-3 pipeline whose weights have aggregation_head=None
    est_nohead = _attach_pipe(_MockChronos3AggPipe(has_head=False))
    caps_nh = est_nohead.aggregation_capabilities()
    assert caps_nh["supported"] is False
    assert caps_nh["has_aggregation_param"] is True
    assert caps_nh["has_aggregation_head"] is False
    with pytest.raises(ValueError, match="no aggregation head"):
        est_nohead.predict_aggregate_quantiles(df, "no2", anchor, horizon=24, aggregation="max")

    # Case D: Broken pipeline ignoring `aggregation=` and returning per-step output
    class _BrokenAggPipe:
        quantiles = list(LEVELS)

        def predict(self, inputs, prediction_length=24, cross_learning=False, aggregation=None):
            return [np.zeros((1, len(LEVELS), prediction_length)) for _ in inputs]

    est_broken = _attach_pipe(_BrokenAggPipe())
    with pytest.raises(RuntimeError, match="expected output shape"):
        est_broken.predict_aggregate_quantiles(df, "no2", anchor, horizon=24, aggregation="max")


# ---------------------------------------------------------------------------
# 2. Native max/mean mapping, heuristic disabling, complete windows & causality
# ---------------------------------------------------------------------------


def test_native_max_mean_mapping_and_issue_time_causality() -> None:
    df = _make_synthetic_aq_frame(24 * 10, seed=2)
    pipe = _MockChronos3AggPipe(max_native_horizon=72)
    est = _attach_pipe(pipe, context_length=72, prediction_length=24)

    anchor = df.index[120]
    out_max = est.predict_aggregate_quantiles(
        df,
        "no2",
        anchor,
        horizon=24,
        aggregation="max",
        covariates=["ws", "hour_sin"],
        weather_source="era5_reanalysis",
    )
    out_mean = est.predict_aggregate_quantiles(
        df,
        "no2",
        anchor,
        horizon=24,
        aggregation="mean",
        covariates=["ws", "hour_sin"],
        weather_source="era5_reanalysis",
    )
    assert pipe.calls[0]["aggregation"] == "max"
    assert pipe.calls[1]["aggregation"] == "sum"
    # Chronos-3 heuristics are explicitly disabled for native aggregation
    for c in pipe.calls[:2]:
        assert c["symmetric_averaging"] is False
        assert c["context_upsampling"] is False
        assert c["trend_differencing"] is False
    assert out_max["q0.5"].iloc[0] > out_mean["q0.5"].iloc[0]
    assert out_max["weather_source"].iloc[0] == "era5_reanalysis"
    assert out_max["lead_hours"].iloc[0] == 24.0

    # Issuing 6 hours before anchor: must NOT read observations between issue_time and anchor!
    issue_ts = anchor - pd.Timedelta(hours=6)
    df_mut = df.copy()
    df_mut.loc[issue_ts:, "no2"] = 99999.0  # corrupt target at and after issue_time
    out_early_orig = est.predict_aggregate_quantiles(
        df,
        "no2",
        anchor,
        issue_time=issue_ts,
        horizon=24,
        aggregation="max",
        covariates=["ws", "hour_sin"],
    )
    out_early_mut = est.predict_aggregate_quantiles(
        df_mut,
        "no2",
        anchor,
        issue_time=issue_ts,
        horizon=24,
        aggregation="max",
        covariates=["ws", "hour_sin"],
    )
    np.testing.assert_allclose(
        out_early_orig[["q0.1", "q0.5", "q0.9"]].to_numpy(),
        out_early_mut[["q0.1", "q0.5", "q0.9"]].to_numpy(),
    )
    assert out_early_orig["lead_start_hours"].iloc[0] == 6.0
    assert out_early_orig["lead_hours"].iloc[0] == 30.0
    assert pipe.calls[-1]["aggregation_indices"] == list(range(6, 30))

    # issue_time after anchor is rejected
    with pytest.raises(ValueError, match="cannot be after anchor"):
        est.predict_aggregate_quantiles(
            df,
            "no2",
            anchor,
            issue_time=anchor + pd.Timedelta(hours=1),
            horizon=24,
            aggregation="max",
        )

    # Target inside explicit covariates is rejected
    with pytest.raises(ValueError, match="target column"):
        est.predict_aggregate_quantiles(
            df, "no2", anchor, horizon=24, aggregation="max", covariates=["no2", "ws"]
        )

    # Incomplete future window at tail of DataFrame is rejected
    with pytest.raises(ValueError, match="Incomplete target window"):
        est.predict_aggregate_quantiles(
            df, "no2", df.index[-10], horizon=24, aggregation="max", covariates=["ws"]
        )


# ---------------------------------------------------------------------------
# 3. Vintage forecast table schema, strict arrival causality & ensembles
# ---------------------------------------------------------------------------


def test_vintage_table_validation_and_zero_future_arrival_leakage() -> None:
    df = _make_synthetic_aq_frame(24 * 12, seed=3)
    vdf = _make_operational_vintage(
        df, issue_step_hours=6, arrival_delay_hours=3.0, members=("m0", "m1", "m2")
    )

    # Schema validation errors
    bad_avail = vdf.iloc[:10].copy()
    bad_avail["available_time"] = bad_avail["issue_time"] - pd.Timedelta(hours=1)
    with pytest.raises(ValueError, match="available_time < issue_time"):
        VintageForecastTable(bad_avail)

    bad_lead = vdf.iloc[:10].copy()
    bad_lead["lead_hours"] = bad_lead["lead_hours"] + 5.0
    with pytest.raises(ValueError, match="lead_hours"):
        VintageForecastTable(bad_lead)

    with pytest.raises(ValueError, match="conflict"):
        VintageForecastTable(vdf, weather_source="era5_reanalysis")

    assert is_posthoc_weather("era5_reanalysis") is True
    assert is_posthoc_weather("historical_obs") is True
    assert is_posthoc_weather("operational_forecast") is False
    assert normalize_weather_source("ERA5_Reanalysis") == "era5_reanalysis"

    # Strict arrival causality test: corrupt ALL rows arriving AFTER origin (including cycle issued at origin!)
    origin = df.index[120]
    pipe = _MockChronos3AggPipe()
    est = _attach_pipe(pipe, context_length=72, prediction_length=24)

    vdf_corrupt = vdf.copy()
    future_arrival = vdf_corrupt["available_time"] > origin
    assert bool(future_arrival.any())
    # Confirm there actually exists a cycle issued AT origin whose available_time = origin + 3h > origin
    assert bool(((vdf_corrupt["issue_time"] == origin) & future_arrival).any())
    vdf_corrupt.loc[future_arrival, "ws"] = 9999.0

    pred_clean = est.predict_aggregate_quantiles(
        df,
        "no2",
        origin,
        horizon=24,
        aggregation="max",
        covariates=["ws", "hour_sin"],
        vintage_df=vdf,
        return_members=True,
    )
    pred_corrupt = est.predict_aggregate_quantiles(
        df,
        "no2",
        origin,
        horizon=24,
        aggregation="max",
        covariates=["ws", "hour_sin"],
        vintage_df=vdf_corrupt,
        return_members=True,
    )
    # Bit-identical forecast regardless of post-origin arrivals!
    np.testing.assert_array_equal(
        pred_clean[["q0.1", "q0.5", "q0.9"]].to_numpy(),
        pred_corrupt[["q0.1", "q0.5", "q0.9"]].to_numpy(),
    )
    # Must use the 6h-earlier arrived cycle (available_time = origin - 3h <= origin)
    assert (pred_clean["available_time"] <= origin).all()
    assert pred_clean["met_issue_time"].iloc[0] == origin - pd.Timedelta(hours=6)
    assert pred_clean["weather_source"].iloc[0] == "operational_forecast"
    # Ensemble mixture row + 3 individual member rows
    assert list(pred_clean["member"]) == ["ensemble_mixture", "m0", "m1", "m2"]
    assert int(pred_clean.loc[pred_clean["member"] == "ensemble_mixture", "n_members"].iloc[0]) == 3


# ---------------------------------------------------------------------------
# 4. Exceedance probability, Brier score, stratified metrics, and backtest
# ---------------------------------------------------------------------------


def test_exceedance_probability_and_brier_score_exact_properties() -> None:
    q_levels = np.array([0.1, 0.5, 0.9])
    q_vals = np.array([20.0, 50.0, 80.0])
    # Exact knot values
    assert exceedance_probability(q_vals, q_levels, 20.0) == pytest.approx(0.9)
    assert exceedance_probability(q_vals, q_levels, 50.0) == pytest.approx(0.5)
    assert exceedance_probability(q_vals, q_levels, 80.0) == pytest.approx(0.1)
    # Midpoint linear interpolation
    assert exceedance_probability(q_vals, q_levels, 65.0) == pytest.approx(0.3)
    # Monotone non-increasing across tails
    grid = [0.0, 10.0, 20.0, 35.0, 50.0, 65.0, 80.0, 100.0, 150.0]
    probs = [exceedance_probability(q_vals, q_levels, t) for t in grid]
    assert all(0.0 <= p <= 1.0 for p in probs)
    assert all(probs[i] >= probs[i + 1] for i in range(len(probs) - 1))

    # Brier score exact verification
    y = np.array([30.0, 60.0, 80.0, 20.0])
    p_perfect = np.array([0.0, 1.0, 1.0, 0.0])
    res_perf = brier_score(y, p_perfect, threshold=50.0)
    assert res_perf["brier_score"] == pytest.approx(0.0)
    assert res_perf["brier_skill_score"] == pytest.approx(1.0)
    assert res_perf["exceedance_rate"] == pytest.approx(0.5)

    p_clim = np.array([0.5, 0.5, 0.5, 0.5])
    res_clim = brier_score(y, p_clim, threshold=50.0)
    assert res_clim["brier_score"] == pytest.approx(0.25)
    assert res_clim["brier_skill_score"] == pytest.approx(0.0)


def test_chronos_backtest_aggregate_vintage_stratified_and_calibration() -> None:
    df = _make_synthetic_aq_frame(24 * 32, start="2024-02-15", seed=19, noise_sd=8.0)
    # Inject one NaN in the middle of a day to verify incomplete-window skipping
    df.iloc[24 * 12 + 5, df.columns.get_loc("no2")] = np.nan

    vdf = _make_operational_vintage(
        df, issue_step_hours=6, arrival_delay_hours=2.0, members=("m0", "m1")
    )
    # Narrow spread (0.4) vs noise_sd=8.0 so calibration visibly widens intervals
    pipe = _MockChronos3AggPipe(max_native_horizon=72, spread=0.4)
    est = _attach_pipe(pipe, context_length=72, prediction_length=24)

    bt = chronos_backtest(
        est,
        df,
        "no2",
        covariates=["ws", "hour_sin"],
        horizon=24,
        stride=24,
        target_aggregation="max",
        lead_offsets=(0, 24),
        vintage_df=vdf,
        weather_source="operational_forecast",
        thresholds=(55.0, 75.0),
        site="MY1",
        calibrate=True,
        calibration_frac=0.45,
        track_resources=True,
    )

    assert {
        "predictions",
        "by_lead",
        "summary",
        "calibration",
        "calibrated_summary",
        "holdout_uncalibrated_summary",
        "stratified",
        "resources",
        "metadata",
    } <= set(bt)

    preds = bt["predictions"]
    assert {
        "site",
        "issue_time",
        "available_time",
        "valid_start",
        "valid_end",
        "lead_hours",
        "member",
        "n_members",
        "weather_source",
        "observed",
        "q10",
        "q50",
        "q90",
        "p_exceed_55",
        "p_exceed_75",
    } <= set(preds.columns)
    assert (preds["available_time"] <= preds["issue_time"]).all()
    assert (preds["weather_source"] == "operational_forecast").all()
    assert (preds["member"] == "ensemble_mixture").all()
    assert (preds["n_members"] == 2).all()
    assert set(bt["by_lead"]["lead"]) == {24, 48}
    assert bt["metadata"]["n_incomplete_windows_skipped"] >= 1
    assert bt["metadata"]["is_posthoc_weather"] is False

    # Interval score matches normet.analysis.verification.interval_score exactly
    expected_is80 = interval_score(
        preds["q10"], preds["q90"], preds["observed"], alpha=0.2, rearrange=True
    )
    assert bt["summary"]["interval_score_80"] == pytest.approx(expected_is80, rel=1e-6)
    assert np.isfinite(bt["summary"]["brier_55"])
    assert np.isfinite(bt["summary"]["brier_score"])

    # Stratified breakdown includes overall, site, season (Feb+Mar = DJF & MAM), lead_hours, pollution_level
    dims = set(bt["stratified"]["dimension"])
    assert {"overall", "site", "season", "lead_hours", "pollution_level"} <= dims
    seasons = set(bt["stratified"].loc[bt["stratified"]["dimension"] == "season", "stratum"])
    assert {"DJF", "MAM"} <= seasons

    # Resources recorded
    assert bt["resources"]["latency_s"] >= 0.0
    assert bt["resources"]["peak_tracemalloc_mb"] >= 0.0
    assert bt["resources"]["peak_rss_mb"] > 0.0

    # Independent calibration improves coverage on under-dispersed holdout
    assert bt["calibration"] is not None
    assert (
        bt["calibrated_summary"]["coverage_80"] > bt["holdout_uncalibrated_summary"]["coverage_80"]
    )
    assert (
        bt["calibrated_summary"]["interval_score_80"]
        < bt["holdout_uncalibrated_summary"]["interval_score_80"]
    )


def test_chronos_backtest_preserves_legacy_six_key_contract() -> None:
    df = _make_synthetic_aq_frame(24 * 8, seed=21)
    est = _attach_pipe(_MockChronos3AggPipe(), context_length=48, prediction_length=12)
    bt = est.backtest(df, "no2", covariates=["ws"])
    assert set(bt) == {
        "predictions",
        "by_lead",
        "summary",
        "calibration",
        "calibrated_summary",
        "holdout_uncalibrated_summary",
    }
    assert "interval_score_80" in bt["summary"]


def test_chronos_backtest_hourly_vintage_causality() -> None:
    df = _make_synthetic_aq_frame(24 * 8, seed=22)
    vdf = _make_operational_vintage(
        df, issue_step_hours=6, arrival_delay_hours=2.0, max_lead_hours=30
    )
    est = _attach_pipe(_MockChronos3AggPipe(), context_length=48, prediction_length=12)

    bt = chronos_backtest(
        est,
        df,
        "no2",
        covariates=["ws", "hour_sin"],
        horizon=12,
        stride=24,
        vintage_df=vdf,
        thresholds=(50.0,),
        site="MY1",
    )
    assert (bt["predictions"]["available_time"] <= bt["predictions"]["issue_time"]).all()
    assert bt["metadata"]["weather_source"] == "operational_forecast"
    assert "brier_50" in bt["summary"]


def test_fit_aggregate_conformal_calibration_separate_tails() -> None:
    rng = np.random.default_rng(5)
    n_cal = 40
    med = rng.normal(50.0, 5.0, n_cal)
    # Asymmetric positive skew errors
    y = med + rng.exponential(scale=8.0, size=n_cal) - 2.0
    raw = np.stack([med + 2.0 * (q - 0.5) for q in LEVELS], axis=1)[:, :, None]
    cal = fit_aggregate_conformal_calibration(raw, y, LEVELS, intervals=(0.8,), tails="separate")
    assert cal.threshold_lower is not None
    assert cal.threshold[0] > cal.threshold_lower[0]


# ---------------------------------------------------------------------------
# 5. Multi-history, common-sample, leave-site-out & walk-forward benchmark
# ---------------------------------------------------------------------------


def test_evaluate_aggregate_forecast_common_samples_and_baselines() -> None:
    df = _make_synthetic_aq_frame(24 * 32, start="2024-01-01", seed=31, noise_sd=3.5)
    vtab = build_vintage_table_from_frame(
        df,
        ["ws", "t2m"],
        issue_times=df.index[24 * 7 :: 24],
        horizon=24,
        weather_source="era5_reanalysis",
        arrival_delay_hours=0.0,
    )
    est = _attach_pipe(
        _MockChronos3AggPipe(spread=1.2), context_length=24 * 14, prediction_length=24
    )

    res = evaluate_aggregate_forecast(
        df,
        "no2",
        estimator=est,
        covariates=["ws", "t2m"],
        target_aggregation="max",
        horizon=24,
        stride=24,
        history_days=(7, 14),
        models=(
            "chronos_aggregate",
            "hourly_proxy",
            "persistence",
            "tree_lagged",
            "tree_long_history",
            "tree_direct_aggregate",
        ),
        split_mode="rolling",
        vintage_df=vtab,
        weather_source="era5_reanalysis",
        thresholds=(55.0,),
        calibration_frac=0.4,
        common_samples=True,
        seed=42,
    )

    summary = res["summary"]
    assert not summary.empty
    assert set(summary["model"]) == {
        "chronos_aggregate",
        "hourly_proxy",
        "persistence",
        "tree_lagged",
        "tree_long_history",
        "tree_direct_aggregate",
    }
    assert set(summary["history_days"]) == {7, 14}
    # Common valid samples: every model and history length shares the exact same test n_obs
    assert summary["n_obs"].nunique() == 1
    assert int(summary["n_obs"].iloc[0]) >= 5
    assert (summary["weather_source"] == "era5_reanalysis").all()
    assert bool(summary["is_posthoc_weather"].all())
    # Post-hoc ERA5 cannot pass operational default-adoption gate
    assert res["promotion_readiness"]["default_changed"] is False
    assert res["promotion_readiness"]["uses_operational_forecast_weather"] is False
    assert res["promotion_readiness"]["ready_for_default_adoption"] is False
    # Zero overlap between calibration and test windows in predictions
    preds = res["predictions"]
    for (_, _), grp in preds.groupby(["model", "history_days"]):
        cal_g = grp[grp["is_calibration"]]
        tst_g = grp[grp["is_test"]]
        assert not cal_g.empty and not tst_g.empty
        assert cal_g["valid_end"].max() < tst_g["issue_time"].min()


def test_evaluate_aggregate_forecast_leave_site_out_and_walk_forward_yearly() -> None:
    site_a = _make_synthetic_aq_frame(24 * 26, start="2024-01-01", seed=41, site_offset=0.0)
    site_b = _make_synthetic_aq_frame(24 * 26, start="2024-01-01", seed=42, site_offset=12.0)
    est = _attach_pipe(
        _MockChronos3AggPipe(spread=1.0), context_length=24 * 7, prediction_length=24
    )

    lso = evaluate_aggregate_forecast(
        {"MY1": site_a, "KC1": site_b},
        "no2",
        estimator=est,
        covariates=["ws", "t2m"],
        target_aggregation="max",
        horizon=24,
        stride=48,
        history_days=(7,),
        models=("chronos_aggregate", "persistence", "tree_long_history", "tree_direct_aggregate"),
        split_mode="leave_site_out",
        weather_source="operational_forecast",
        thresholds=(60.0,),
        calibration_frac=0.4,
    )
    assert set(lso["summary"]["split"]) == {"lso:MY1", "lso:KC1"}
    assert lso["promotion_readiness"]["uses_heldout_site_split"] is True
    assert lso["promotion_readiness"]["default_changed"] is False

    # Walk-forward year-by-year across 2023 -> 2024
    multi_yr = _make_synthetic_aq_frame(24 * 40, start="2023-12-10", seed=43)
    wf = evaluate_aggregate_forecast(
        multi_yr,
        "no2",
        estimator=est,
        covariates=["ws", "t2m"],
        target_aggregation="mean",
        horizon=24,
        stride=48,
        history_days=(7,),
        models=("chronos_aggregate", "persistence", "tree_lagged"),
        split_mode="walk_forward_yearly",
        weather_source="historical_obs",
        thresholds=(45.0,),
    )
    assert set(wf["summary"]["split"]) == {"wf_year:2024"}
    assert (wf["summary"]["target_aggregation"] == "mean").all()
    assert nm.evaluate_aggregate_forecast is evaluate_aggregate_forecast


# ---------------------------------------------------------------------------
# 6. CLI opt-in aggregate backtest & checksummed manifest
# ---------------------------------------------------------------------------


def test_cli_backtest_aggregate_vintage_and_manifest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from click.testing import CliRunner

    from normet.app.cli import _build_cli

    df = _make_synthetic_aq_frame(24 * 14, seed=51)
    vdf = _make_operational_vintage(df, issue_step_hours=6, arrival_delay_hours=2.0)

    data_csv = tmp_path / "aq.csv"
    vintage_csv = tmp_path / "vintage.csv"
    df.reset_index(names="date").to_csv(data_csv, index=False)
    vdf.to_csv(vintage_csv, index=False)

    out_csv = tmp_path / "by_lead.csv"
    pred_csv = tmp_path / "preds.csv"
    strat_csv = tmp_path / "strat.csv"
    manifest_json = tmp_path / "bt_manifest.json"

    fake_est = _attach_pipe(_MockChronos3AggPipe(), context_length=72, prediction_length=24)
    monkeypatch.setattr(ChronosEstimator, "_load_pipeline", lambda self: fake_est._pipeline)

    def _patched_init_load(self: ChronosEstimator) -> Any:
        self._pipeline = fake_est._pipeline
        self._quantiles = np.asarray(LEVELS, dtype=float)
        return self._pipeline

    monkeypatch.setattr(ChronosEstimator, "_load_pipeline", _patched_init_load)

    runner = CliRunner()
    cli = _build_cli()
    result = runner.invoke(
        cli,
        [
            "audit",
            "backtest",
            str(data_csv),
            "--target",
            "no2",
            "--met-vars",
            "ws,t2m",
            "--horizon",
            "24",
            "--stride",
            "24",
            "--context-length",
            "72",
            "--target-aggregation",
            "max",
            "--vintage-data",
            str(vintage_csv),
            "--weather-source",
            "operational_forecast",
            "--thresholds",
            "50,70",
            "--site",
            "MY1",
            "--calibrate",
            "--out",
            str(out_csv),
            "--predictions-out",
            str(pred_csv),
            "--stratified-out",
            str(strat_csv),
            "--manifest-out",
            str(manifest_json),
        ],
    )
    assert result.exit_code == 0, result.output
    assert out_csv.is_file()
    assert pred_csv.is_file()
    assert strat_csv.is_file()
    assert manifest_json.is_file()
    manifest = json.loads(manifest_json.read_text(encoding="utf-8"))
    assert "artifact_sha256" in manifest
    assert "manifest_sha256" in manifest
    assert manifest["chronos_backtest"]["metadata"]["target_aggregation"] == "max"
    assert manifest["chronos_backtest"]["metadata"]["weather_source"] == "operational_forecast"


# ---------------------------------------------------------------------------
# 7. PR 2 line-by-line audit regression tests (A1, A2, A3, A4, A7)
# ---------------------------------------------------------------------------


def test_audit_a4_vintage_rejects_missing_non_calendar_covariate() -> None:
    """Never silently mix vintage 'ws' with post-hoc 't2m' from df."""
    df = _make_synthetic_aq_frame(24 * 8, seed=61)
    vdf = _make_operational_vintage(df, issue_step_hours=6, arrival_delay_hours=2.0).drop(
        columns=["t2m"]
    )
    est = _attach_pipe(_MockChronos3AggPipe(), context_length=48, prediction_length=24)
    with pytest.raises(KeyError, match="t2m"):
        est.predict_aggregate_quantiles(
            df,
            "no2",
            df.index[96],
            horizon=24,
            aggregation="max",
            covariates=["ws", "t2m", "hour_sin"],
            vintage_df=vdf,
        )


def test_audit_a2_hourly_vintage_calibration_never_falls_back_to_raw_df(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hourly backtest with vintage_df + stride != horizon + calibrate=True stays 100% cached."""
    df = _make_synthetic_aq_frame(24 * 12, seed=62)
    vdf = _make_operational_vintage(
        df, issue_step_hours=6, arrival_delay_hours=2.0, max_lead_hours=30
    )
    # Corrupt raw df future ws values to catch any leakage if calibration fell back to raw df
    df_poison = df.copy()
    df_poison.loc[df_poison.index[72:], "ws"] = 1e6

    pipe = _MockChronos3AggPipe(spread=0.3)
    est = _attach_pipe(pipe, context_length=48, prediction_length=24)

    def _forbid_fallback(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("vintage calibration must never fall back to raw df predict_quantiles")

    monkeypatch.setattr(ChronosEstimator, "predict_quantiles", _forbid_fallback)

    bt = chronos_backtest(
        est,
        df_poison,
        "no2",
        covariates=["ws", "hour_sin"],
        horizon=24,
        stride=12,
        vintage_df=vdf,
        calibrate=True,
        calibration_frac=0.5,
    )
    assert bt["calibration"] is not None
    # Total forward-pass inputs equals exact number of unique active anchors (zero extra cal calls)
    n_anchors = int(bt["predictions"]["anchor"].nunique())
    assert sum(c["n_inputs"] for c in pipe.calls) == n_anchors
    assert np.isfinite(bt["calibrated_summary"]["interval_score_80"])
    assert bt["calibrated_summary"]["mae"] < 100.0


def test_audit_a3_leave_site_out_zero_future_temporal_leakage_across_sites() -> None:
    """Mutating external training sites after test start must not alter held-out test predictions."""
    site_a = _make_synthetic_aq_frame(24 * 24, start="2024-01-01", seed=63, site_offset=0.0)
    site_b = _make_synthetic_aq_frame(24 * 24, start="2024-01-01", seed=64, site_offset=10.0)
    est = _attach_pipe(_MockChronos3AggPipe(), context_length=24 * 7, prediction_length=24)

    res1 = evaluate_aggregate_forecast(
        {"A": site_a, "B": site_b},
        "no2",
        estimator=est,
        covariates=["ws", "t2m"],
        target_aggregation="max",
        horizon=24,
        stride=48,
        history_days=(7,),
        models=("tree_long_history", "tree_direct_aggregate"),
        split_mode="leave_site_out",
        weather_source="operational_forecast",
        calibration_frac=0.4,
    )
    # Find earliest test issue time in split lso:A and corrupt site B target from that timestamp onward
    p1 = res1["predictions"]
    t0_a = p1.loc[(p1["split"] == "lso:A") & p1["is_test"], "issue_time"].min()
    site_b_mut = site_b.copy()
    site_b_mut.loc[site_b_mut.index >= t0_a, "no2"] = 5000.0

    res2 = evaluate_aggregate_forecast(
        {"A": site_a, "B": site_b_mut},
        "no2",
        estimator=est,
        covariates=["ws", "t2m"],
        target_aggregation="max",
        horizon=24,
        stride=48,
        history_days=(7,),
        models=("tree_long_history", "tree_direct_aggregate"),
        split_mode="leave_site_out",
        weather_source="operational_forecast",
        calibration_frac=0.4,
    )
    p1_a = p1[(p1["split"] == "lso:A") & p1["is_test"]].sort_values(["model", "issue_time"])
    p2_a = res2["predictions"][
        (res2["predictions"]["split"] == "lso:A") & res2["predictions"]["is_test"]
    ].sort_values(["model", "issue_time"])
    np.testing.assert_allclose(p1_a["cal_q50"].to_numpy(), p2_a["cal_q50"].to_numpy())
    np.testing.assert_allclose(p1_a["cal_q90"].to_numpy(), p2_a["cal_q90"].to_numpy())


def test_audit_a1_a7_calibration_scale_stability_and_uncertifiable_warning() -> None:
    """Tree baselines must not suffer scale explosion after conformal calibration, and tiny n_cal warns."""
    # A7: tiny n_cal triggers uncertifiable warning for 90% band
    raw = np.tile(LEVELS * 10.0, (5, 1))[:, :, None]
    obs = np.array([4.0, 5.0, 6.0, 4.5, 5.5])
    cal_small = fit_aggregate_conformal_calibration(raw, obs, LEVELS, intervals=(0.8, 0.9))
    assert any("uncertifiable" in w for w in cal_small.warnings)

    # A1: tree_lagged / tree_long_history calibrated IS80 stays bounded (no 8x scale-shift explosion)
    df = _make_synthetic_aq_frame(24 * 35, start="2024-01-01", seed=65, noise_sd=8.0)
    ev = evaluate_aggregate_forecast(
        df,
        "no2",
        covariates=["ws", "t2m"],
        target_aggregation="max",
        horizon=24,
        stride=24,
        history_days=(7,),
        models=("tree_lagged", "tree_long_history", "persistence"),
        split_mode="rolling",
        weather_source="era5_reanalysis",
        calibration_frac=0.45,
    )
    s = ev["summary"]
    for m in ("tree_lagged", "tree_long_history", "persistence"):
        raw_is = float(s[(s["model"] == m) & (~s["calibrated"])]["interval_score_80"].iloc[0])
        cal_is = float(s[(s["model"] == m) & (s["calibrated"])]["interval_score_80"].iloc[0])
        assert np.isfinite(cal_is)
        assert cal_is < 2.5 * raw_is


def test_a_blank_newer_cycle_falls_back_to_the_complete_older_one() -> None:
    df = _make_synthetic_aq_frame(24 * 6, seed=5)
    vdf = _make_operational_vintage(df, issue_step_hours=6, arrival_delay_hours=3.0)
    origin = df.index[72]
    window = df.index[72:96]
    newest = vdf["issue_time"] == origin - pd.Timedelta(hours=6)
    blank = vdf.copy()
    blank.loc[newest, "ws"] = np.nan
    got = VintageForecastTable(blank).resolve_window(origin, window, ["ws"])
    want = VintageForecastTable(vdf[~newest]).resolve_window(origin, window, ["ws"])
    assert got is not None and want is not None
    assert got.met_issue_time == origin - pd.Timedelta(hours=12)
    pd.testing.assert_frame_equal(got.member_frames["m0"], want.member_frames["m0"])


def test_vintage_weather_is_matched_to_sites_by_name() -> None:
    sites = {k: _make_synthetic_aq_frame(24 * 20, seed=i) for i, k in enumerate(("A", "B"))}
    tables = {k: _make_operational_vintage(v) for k, v in sites.items()}
    kw = dict(covariates=["ws", "t2m"], models=("persistence", "tree_lagged"), history_days=(7,))
    named = pd.concat([t.assign(site=k) for k, t in tables.items()], ignore_index=True)
    one_frame = evaluate_aggregate_forecast(sites, "no2", vintage_df=named, **kw)
    by_site = evaluate_aggregate_forecast(sites, "no2", vintage_df=tables, **kw)
    pd.testing.assert_series_equal(one_frame["predictions"]["q50"], by_site["predictions"]["q50"])
    with pytest.raises(ValueError, match="no forecasts for site"):
        evaluate_aggregate_forecast(sites, "no2", vintage_df=named[named["site"] == "A"], **kw)


def test_calibration_rows_are_never_scored_as_test_rows() -> None:
    from normet.core.exceptions import DataError
    from normet.foundation.forecast_replay import _calibrate_and_package_origin_records

    records = [{"observed": float(v)} for v in range(4)]
    raw_q = [np.array([v - 1.0, v, v + 1.0]) for v in range(4)]
    kw = dict(intervals=(0.8,), thresholds=None, resources={})
    levels = np.array([0.1, 0.5, 0.9])
    none = np.zeros(4, dtype=bool)
    cal = np.array([True, True, False, False])
    preds = _calibrate_and_package_origin_records(
        records, raw_q, levels, cal_mask=cal, test_mask=none, **kw
    )[0]
    assert list(preds["is_test"]) == [False, False, True, True]
    with pytest.raises(DataError, match="No test origins"):
        _calibrate_and_package_origin_records(
            records, raw_q, levels, cal_mask=~none, test_mask=none, **kw
        )


def test_untraced_replay_and_shared_training_rows_leave_the_forecasts_alone(monkeypatch) -> None:
    import normet.foundation.forecast_replay as replay

    df = _make_synthetic_aq_frame(24 * 40, seed=2)
    kw = dict(covariates=["ws", "t2m"], models=("tree_direct_aggregate",), history_days=(7, 21))
    fast = evaluate_aggregate_forecast(df, "no2", **kw)  # tracing is off by default
    assert fast["resources"]["peak_tracemalloc_mb"].isna().all()
    assert (fast["resources"]["latency_s"] > 0).all()

    real = replay._collect_window_training_rows
    monkeypatch.setattr(
        replay,
        "_collect_window_training_rows",
        lambda *a, row_cache=None, **k: real(*a, **k),
    )
    plain = evaluate_aggregate_forecast(df, "no2", trace_memory=True, **kw)
    assert (plain["resources"]["peak_tracemalloc_mb"] > 0).all()
    pd.testing.assert_frame_equal(fast["predictions"], plain["predictions"])


def test_replay_imports_without_the_unix_resource_module(monkeypatch) -> None:
    """Windows has no `resource`; importing the package must not need it."""
    import builtins
    import importlib.util
    import sys

    import normet.foundation.forecast_replay as replay

    real_import = builtins.__import__

    def no_resource(name, *args, **kwargs):
        if name == "resource":
            raise ModuleNotFoundError("No module named 'resource'")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "resource", raising=False)
    monkeypatch.setattr(builtins, "__import__", no_resource)
    spec = importlib.util.spec_from_file_location(
        "normet.foundation._replay_no_resource", replay.__file__
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    with module.measure_resources() as stats:
        pass
    assert np.isnan(stats["peak_rss_mb"]) and stats["latency_s"] >= 0.0


def test_ensemble_calibration_is_applied_to_the_pooled_law_as_in_the_backtest() -> None:
    """Rescaling each member before pooling left the live band wider than the one validated."""
    df = _make_synthetic_aq_frame(24 * 30, noise_sd=6.0)
    vintage = _make_operational_vintage(df, members=("m0", "m1", "m2", "m3"), issue_step_hours=12)
    vintage["ws"] += vintage["member"].map({"m0": -0.6, "m1": -0.2, "m2": 0.2, "m3": 0.6})
    est = _attach_pipe(_MockChronos3AggPipe(spread=1.0))
    covs = ["ws", "hour_sin"]
    kw = dict(covariates=covs, horizon=24, stride=24, target_aggregation="max", vintage_df=vintage)
    cal = chronos_backtest(est, df, "no2", calibrate=True, **kw)["calibration"]
    wrapped = CalibratedEstimator(est, calibration=cal, quantiles=(0.1, 0.5, 0.9))
    validated = chronos_backtest(wrapped, df, "no2", **kw)["predictions"].iloc[-1]

    live = est.predict_aggregate_quantiles(
        df,
        "no2",
        validated["valid_start"],
        horizon=24,
        aggregation="max",
        covariates=covs,
        vintage_df=vintage,
        calibration=cal,
    ).iloc[0]
    assert live["member"] == "ensemble_mixture"
    np.testing.assert_allclose(
        live[["q0.1", "q0.5", "q0.9"]].to_numpy(dtype=float),
        validated[["q10", "q50", "q90"]].to_numpy(dtype=float),
        rtol=1e-6,
    )


@pytest.mark.parametrize("kind", ["three_hourly", "gap"])
def test_replay_rejects_records_whose_rows_are_not_hours(kind) -> None:
    from normet.foundation.estimator import IrregularIndexError

    idx = pd.date_range("2024-01-01", periods=24 * 60, freq="3h" if kind == "three_hourly" else "h")
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"y": rng.normal(20, 2, len(idx)), "ws": rng.gamma(2, 2, len(idx))}, idx)
    if kind == "gap":
        df = df.drop(df.index[500:700])
    with pytest.raises(IrregularIndexError, match="not one hour"):
        evaluate_aggregate_forecast(
            df, "y", history_days=(7,), models=("persistence",), trace_memory=False
        )


def test_every_model_of_a_replay_is_scored_against_the_same_climatology() -> None:
    df = _make_synthetic_aq_frame(24 * 40, seed=2)
    out = evaluate_aggregate_forecast(
        df,
        "no2",
        covariates=["ws", "t2m"],
        models=("tree_direct_aggregate", "persistence"),
        history_days=(7, 21),
    )
    summ = out["summary"]
    assert len(summ) == 8 and summ["crps_reference"].nunique() == 1
    np.testing.assert_allclose(summ["crps_skill"], 1.0 - summ["crps"] / summ["crps_reference"])

    # The reference of the test origins, rebuilt from the hours before each of them
    preds = out["predictions"]
    one = preds[preds["is_test"] & (preds["model"] == "persistence") & (preds["history_days"] == 7)]
    ref = [
        df.loc[df.index < issue, "no2"].iloc[-21 * 24 :].rolling(24).max().dropna().quantile(LEVELS)
        for issue in one["issue_time"]
    ]
    expected = crps_from_quantiles(
        np.vstack(ref), one["observed"].to_numpy(), quantiles=list(LEVELS)
    )
    assert summ["crps_reference"].iloc[0] == pytest.approx(expected)
