"""Stress options of the synthetic benchmarks, and the lazily loaded Chronos quantile grid."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from normet.eval.benchmarks import make_synthetic_benchmark


def test_synthetic_benchmarks_memory_pulses_null_missing_and_drift() -> None:
    # Backward compatibility: default kwargs match explicit zeros bit-for-bit
    b_def = make_synthetic_benchmark("F1_additive", n_days=14, seed=42)
    b_exp = make_synthetic_benchmark(
        "F1_additive",
        n_days=14,
        met_memory_hours=0.0,
        null_control=False,
        missing_frac=0.0,
        nonstationary_weather_drift=0.0,
        seed=42,
    )
    pd.testing.assert_frame_equal(b_def.df, b_exp.df)
    pd.testing.assert_frame_equal(b_def.truth, b_exp.truth)

    # Meteorological memory (0h < 6h < 24h < 72h): lag-6h autocorrelation strictly increases
    acs = []
    for tau in (0.0, 6.0, 24.0, 72.0):
        bm = make_synthetic_benchmark("F1_additive", n_days=25, met_memory_hours=tau, seed=7)
        w = bm.truth["weather_true"].to_numpy(dtype=float)
        assert abs(float(np.mean(w))) < 1e-10
        acs.append(float(np.corrcoef(w[:-6], w[6:])[0, 1]))
    assert acs[0] < acs[1] < acs[2] < acs[3]

    # Pulse durations from hours to weeks
    for dur_h in (6, 24, 72, 336):
        bm_p = make_synthetic_benchmark(
            "F2_multiplicative", n_days=30, event_start_day=10, event_duration_hours=dur_h, seed=8
        )
        assert int(bm_p.truth["event_mask"].sum()) == dur_h

    # Null control matched twin: identical weather and pre-event series, zero shock
    b_ev = make_synthetic_benchmark(
        "F2_multiplicative",
        n_days=20,
        event_start_day=10,
        event_duration_hours=72,
        event_reduction_pct=-30.0,
        seed=9,
    )
    b_null = make_synthetic_benchmark(
        "F2_multiplicative",
        n_days=20,
        event_start_day=10,
        event_duration_hours=72,
        null_control=True,
        seed=9,
    )
    pd.testing.assert_frame_equal(b_ev.df[b_ev.met_covariates], b_null.df[b_null.met_covariates])
    np.testing.assert_allclose(b_null.truth["emission_true"], b_null.truth["baseline_true"])
    assert (
        b_ev.truth.loc[b_ev.truth["event_mask"], "emission_true"]
        < b_null.truth.loc[b_null.truth["event_mask"], "emission_true"]
    ).all()

    # Station missingness preserves complete truth & non-missing values
    b_miss = make_synthetic_benchmark(
        "F1_additive", n_days=20, missing_frac=0.20, missing_block_hours=12, seed=9
    )
    b_full = make_synthetic_benchmark("F1_additive", n_days=20, seed=9)
    obs_m = b_miss.df["value"].to_numpy(dtype=float)
    assert 0.15 <= float(np.isnan(obs_m).mean()) <= 0.28
    fin = np.isfinite(obs_m)
    np.testing.assert_allclose(obs_m[fin], b_full.df["value"].to_numpy(dtype=float)[fin])
    np.testing.assert_allclose(b_miss.truth["observed_complete"], b_full.truth["observed"])

    # Non-stationary weather drift lowers wind/BLH and raises temperature progressively vs no-drift twin
    b_nodrift = make_synthetic_benchmark(
        "F4_nonstationary", n_days=30, nonstationary_weather_drift=0.0, seed=10
    )
    b_drift = make_synthetic_benchmark(
        "F4_nonstationary", n_days=30, nonstationary_weather_drift=1.0, seed=10
    )
    half = len(b_drift.df) // 2
    ws_diff = b_drift.df["ws"] - b_nodrift.df["ws"]
    t_diff = b_drift.df["t2m"] - b_nodrift.df["t2m"]
    assert float(ws_diff.iloc[half:].mean()) < float(ws_diff.iloc[:half].mean())
    assert float(t_diff.iloc[half:].mean()) > float(t_diff.iloc[:half].mean())


def test_cold_estimator_matches_warm_estimator() -> None:
    """A lazily loaded pipeline must use its own quantile grid, as a loaded one does."""
    from normet.foundation import ChronosEstimator, ICNDesign, add_calendar_covariates

    bm = make_synthetic_benchmark("F1_additive", n_days=14, seed=31)
    met = ["ws", "blh", "t2m", "tp"]
    df = add_calendar_covariates(bm.df.set_index("date")[["value", *met]])
    levels = np.round(np.linspace(0.05, 0.95, 19), 4)

    class _Pipe:
        quantiles = list(levels)

        def predict(
            self,
            inputs: list[dict[str, Any]],
            prediction_length: int = 24,
            *,
            cross_learning: bool = False,
            **kwargs: Any,
        ) -> list[np.ndarray]:
            out = []
            for item in inputs:
                hist = np.asarray(item["target"], dtype=float)
                ws = np.asarray(item["future_covariates"]["ws"], dtype=float)
                med = np.nanmean(hist[-48:]) + 10.0 * np.exp(-np.maximum(ws, 0.3) / 3.0)
                # a skewed fan, so the quantile mean depends on the grid
                out.append(np.vstack([med + 8.0 * (q**3 - 0.125) for q in levels])[None, ...])
            return out

    def run(warm: bool) -> pd.Series:
        est = ChronosEstimator(
            model_name="amazon/chronos-3-small",
            context_length=120,
            prediction_length=24,
            device="cpu",
        )

        def load() -> Any:
            est._pipeline = est._pipeline or _Pipe()
            est._quantiles = levels
            return est._pipeline

        est._load_pipeline = load  # type: ignore[method-assign]
        if warm:
            load()
        design = ICNDesign(
            context_length=120, block_h=24, stride=24, n_resamples=3, point_estimate="quantile_mean"
        )
        return est.normalise_in_context(df, target="value", met_features=met, design=design).level

    pd.testing.assert_series_equal(run(warm=False), run(warm=True))


def test_debias_zero_skill_gating_and_cli_agent_benchmark_stress_flags(tmp_path: Any) -> None:
    """Zero-skill OOF debias is gated off even at min_rc_score=0.0; CLI & agent expose stress benchmark flags."""
    from click.testing import CliRunner

    from normet.agent.tools import Tools
    from normet.app.cli import _build_cli
    from normet.foundation.in_context import ICNResult, debias_icn_residuals

    # Pure random noise residual has zero/negative OOF skill -> must NOT apply debias
    rng = np.random.default_rng(123)
    n = 168
    idx = pd.date_range("2023-05-01", periods=n, freq="h")
    met_df = pd.DataFrame(
        {f"w{i}": rng.normal(0.0, 1.0, size=n) for i in range(6)},
        index=idx,
    )
    obs = pd.Series(40.0 + rng.normal(0.0, 3.0, size=n), index=idx)
    fact = pd.Series(np.full(n, 40.0), index=idx)
    lvl = pd.Series(np.full(n, 40.0), index=idx)
    base = ICNResult(
        level=lvl,
        paired=obs.copy(),
        weather_effect=obs - lvl,
        spread_by_source=pd.DataFrame({"anchor": 0.0, "mc": 0.5}, index=idx),
        hour_contrib=pd.Series(1, index=idx, dtype=int),
        diagnostics={"paired_mode": "log_ratio"},
        observed=obs,
        factual=fact,
    )
    deb = debias_icn_residuals(base, met_df, min_rc_score=0.0, min_days=0, seed=1)
    assert deb.diagnostics["residual_debias"]["applied"] is False
    pd.testing.assert_series_equal(deb.paired, base.paired)

    # CLI `normet benchmark` wires stress stress options through to metadata.json
    out_dir = tmp_path / "bench_pr3"
    runner = CliRunner()
    res = runner.invoke(
        _build_cli(),
        [
            "lab",
            "benchmark",
            "--family",
            "F2_multiplicative",
            "--n-days",
            "14",
            "--event-start-day",
            "7",
            "--event-duration-hours",
            "24",
            "--null-control",
            "--met-memory-hours",
            "24",
            "--missing-frac",
            "0.15",
            "--missing-block-hours",
            "6",
            "--nonstationary-weather-drift",
            "0.5",
            "--seed",
            "19",
            "--out",
            str(out_dir),
        ],
    )
    assert res.exit_code == 0, res.output
    import json

    meta = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["null_control"] is True
    assert meta["event_duration_hours"] == 24
    assert meta["met_memory_hours"] == pytest.approx(24.0)
    assert meta["missing_frac"] == pytest.approx(0.15)
    assert meta["missing_block_hours"] == 6
    assert meta["nonstationary_weather_drift"] == pytest.approx(0.5)

    # Agent Tools.make_benchmark forwards stress flags onto the CLI argv
    captured_argv: list[str] = []

    def _capture(self: Any, kind: str, cmd: Any, **kwargs: Any) -> str:
        captured_argv.append(" ".join(cmd) if isinstance(cmd, (list, tuple)) else str(cmd))
        captured_argv.extend(f"{k}={v}" for k, v in sorted(kwargs.items()) if v is not None)
        return "job-test"

    tools = Tools(tmp_path)
    tools._start_cli = _capture.__get__(tools, Tools)  # type: ignore[method-assign]
    tools.make_benchmark(
        family="F1_additive",
        n_days=20,
        event_duration_hours=72,
        null_control=True,
        met_memory_hours=72.0,
        missing_frac=0.2,
        missing_block_hours=12,
        nonstationary_weather_drift=1.0,
    )
    joined = " ".join(captured_argv)
    for token in (
        "event_duration_hours=72",
        "--null-control",
        "met_memory_hours=72.0",
        "missing_frac=0.2",
        "missing_block_hours=12",
        "nonstationary_weather_drift=1.0",
    ):
        assert token in joined
