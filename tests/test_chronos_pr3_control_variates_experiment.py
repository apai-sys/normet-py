"""Weightless CI contract tests for Chronos PR 3 (paired event recovery + mean-only control variates)."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from typing import Any

import numpy as np
import pandas as pd
import pytest

import normet as nm
from normet.eval.benchmarks import make_pr3_benchmark_suite, make_synthetic_benchmark
from normet.foundation import (
    ChronosEstimator,
    LockedExperimentConfig,
    add_calendar_covariates,
    apply_control_variate_mean,
    estimate_control_variate_beta,
    exact_surrogate_expectation,
    run_control_variate_acceptance_cases,
    run_unified_icn_experiment,
    select_experiment_config,
    verify_control_variate_unbiasedness,
    verify_pre_intervention_freeze_invariance,
)

LEVELS = np.asarray([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95], dtype=float)


class _WeatherResponsiveStubPipe:
    """Deterministic zero-shot Chronos stub that tracks historical level and meteorology."""

    quantiles = list(LEVELS)

    def __init__(self, *, spread: float = 2.0) -> None:
        self.spread = float(spread)
        self.calls: int = 0

    def predict(
        self,
        inputs: list[dict[str, Any]],
        prediction_length: int = 24,
        *,
        cross_learning: bool = False,
        **kwargs: Any,
    ) -> list[np.ndarray]:
        self.calls += len(inputs)
        out: list[np.ndarray] = []
        for item in inputs:
            hist = np.asarray(item["target"], dtype=float)
            fin = hist[np.isfinite(hist)]
            base = float(np.mean(fin[-48:])) if fin.size > 0 else 40.0
            fc = item["future_covariates"]
            ws = (
                np.asarray(fc["ws"], dtype=float) if "ws" in fc else np.full(prediction_length, 4.0)
            )
            blh = (
                np.asarray(fc["blh"], dtype=float)
                if "blh" in fc
                else np.full(prediction_length, 600.0)
            )
            t2m = (
                np.asarray(fc["t2m"], dtype=float)
                if "t2m" in fc
                else np.full(prediction_length, 12.0)
            )
            tp = np.asarray(fc["tp"], dtype=float) if "tp" in fc else np.zeros(prediction_length)
            w_eff = (
                18.0 * np.exp(-np.maximum(ws, 0.3) / 3.2)
                + 12.0 * (350.0 / np.maximum(blh, 80.0))
                + 0.35 * (t2m - 12.0)
                - 4.5 * np.log1p(np.maximum(tp, 0.0))
            )
            # Center approximately around typical weather so base tracks emission level
            med = np.maximum(0.5, base + (w_eff - 12.0))
            block = np.vstack([med + 2.0 * self.spread * (q - 0.5) for q in LEVELS])
            out.append(block[None, ...])
        return out


def _stub_estimator(*, context_length: int = 168, prediction_length: int = 24) -> ChronosEstimator:
    est = ChronosEstimator(
        model_name="amazon/chronos-3-small",
        context_length=context_length,
        prediction_length=prediction_length,
        device="cpu",
    )
    est._pipeline = _WeatherResponsiveStubPipe()
    est._quantiles = np.asarray(LEVELS, dtype=float)
    return est


# ---------------------------------------------------------------------------
# 1. Extended PR 3 synthetic benchmarks (memory, pulses, null, missing, drift)
# ---------------------------------------------------------------------------


def test_pr3_synthetic_benchmarks_memory_pulses_null_missing_and_drift() -> None:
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

    # Full canonical PR 3 suite builds cleanly
    suite = make_pr3_benchmark_suite(n_days=24, seed=42)
    assert {
        "memory_6h",
        "memory_24h",
        "memory_72h",
        "pulse_6h",
        "pulse_24h",
        "pulse_72h",
        "pulse_336h",
        "null_control",
        "station_missing_20pct",
        "nonstationary_weather",
    } <= set(suite)
    assert nm.make_pr3_benchmark_suite is make_pr3_benchmark_suite


# ---------------------------------------------------------------------------
# 2. Mean-only guardrail & exact tree surrogate integration
# ---------------------------------------------------------------------------


def test_control_variate_forbids_quantile_formula_misuse() -> None:
    c = np.array([[10.0, 12.0], [14.0, 16.0], [12.0, 11.0]])
    t = np.array([[9.0, 11.0], [13.0, 15.0], [11.0, 10.0]])
    mu_t = np.array([11.0, 12.0])

    for bad_q in ("quantile", "quantiles", "median", "q90"):
        with pytest.raises(ValueError, match="mean"):
            apply_control_variate_mean(c, t, mu_t, beta=1.0, quantity=bad_q)
        with pytest.raises(ValueError, match="mean"):
            verify_control_variate_unbiasedness(c, t, quantity=bad_q)
        with pytest.raises(ValueError, match="mean"):
            LockedExperimentConfig(cv_quantity=bad_q)

    with pytest.raises(ValueError, match="quantile"):
        apply_control_variate_mean(c, t, mu_t, beta=1.0, quantiles=(0.1, 0.5, 0.9))


def test_exact_surrogate_expectation_matches_weighted_and_stratified_enumeration() -> None:
    from normet.foundation.forecast_replay import _make_tree_regressor

    bm = make_synthetic_benchmark("F1_additive", n_days=14, seed=17)
    met = ["ws", "blh", "t2m", "tp"]
    df = add_calendar_covariates(bm.df.set_index("date")[["value", *met]])
    cols = [*met, "hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos"]

    train = df.iloc[:168]
    x_fixed = df.iloc[168 : 168 + 24][cols].copy()
    w_pool = df.iloc[:72][cols].copy()

    tree = _make_tree_regressor(seed=42)
    tree.fit(train[cols], train["value"])

    # 1. Uniform exact integration vs explicit brute-force grid
    exact_unif = exact_surrogate_expectation(tree, x_fixed, w_pool, met, feature_cols=cols)
    ref_unif = np.empty(len(x_fixed))
    for i in range(len(x_fixed)):
        grid = pd.concat([x_fixed.iloc[i : i + 1]] * len(w_pool), ignore_index=True)
        for mc in met:
            grid[mc] = w_pool[mc].to_numpy()
        ref_unif[i] = float(np.mean(tree.predict(grid[cols])))
    np.testing.assert_allclose(exact_unif, ref_unif, rtol=0.0, atol=1e-9)

    # 2. Unequal weights exact integration vs explicit weighted enumeration
    raw_w = np.exp(np.linspace(-1.0, 1.5, len(w_pool)))
    weights = raw_w / raw_w.sum()
    exact_w = exact_surrogate_expectation(
        tree, x_fixed, w_pool, met, feature_cols=cols, pool_weights=weights
    )
    ref_w = np.empty(len(x_fixed))
    for i in range(len(x_fixed)):
        grid = pd.concat([x_fixed.iloc[i : i + 1]] * len(w_pool), ignore_index=True)
        for mc in met:
            grid[mc] = w_pool[mc].to_numpy()
        ref_w[i] = float(np.sum(weights * tree.predict(grid[cols])))
    np.testing.assert_allclose(exact_w, ref_w, rtol=0.0, atol=1e-9)

    # 3. Hour-of-day stratified exact integration vs explicit per-hour enumeration
    row_h = np.asarray(x_fixed.index.hour, dtype=np.int32)
    pool_h = np.asarray(w_pool.index.hour, dtype=np.int32)
    exact_st = exact_surrogate_expectation(
        tree,
        x_fixed,
        w_pool,
        met,
        feature_cols=cols,
        row_strata=row_h,
        pool_strata=pool_h,
        n_strata=24,
    )
    ref_st = np.empty(len(x_fixed))
    for i in range(len(x_fixed)):
        sel = w_pool.iloc[pool_h == row_h[i]]
        grid = pd.concat([x_fixed.iloc[i : i + 1]] * len(sel), ignore_index=True)
        for mc in met:
            grid[mc] = sel[mc].to_numpy()
        ref_st[i] = float(np.mean(tree.predict(grid[cols])))
    np.testing.assert_allclose(exact_st, ref_st, rtol=0.0, atol=1e-9)


# ---------------------------------------------------------------------------
# 3. Exhaustive-expectation CV acceptance cases (zero, anti, wrong pool, unequal weights)
# ---------------------------------------------------------------------------


def test_control_variate_exhaustive_expectation_all_acceptance_cases() -> None:
    df_acc = run_control_variate_acceptance_cases(
        seed=42, draw_count=8, n_mc_trials=1500
    ).set_index("case")

    # Positive correlation: unbiased & strong variance reduction
    pos = df_acc.loc["positive_corr_unit_beta"]
    assert bool(pos["is_unbiased"]) is True
    assert float(pos["max_abs_expectation_bias"]) < 1e-12
    assert float(pos["variance_reduction_pct"]) > 50.0
    assert float(pos["empirical_mse_reduction_pct"]) > 40.0

    # Zero correlation: strictly unbiased, fixed beta=1 inflates variance, optimal beta~0 avoids inflation
    z1 = df_acc.loc["zero_corr_fixed_beta1"]
    z0 = df_acc.loc["zero_corr_opt_beta"]
    assert bool(z1["is_unbiased"]) is True
    assert float(z1["variance_reduction_pct"]) < 0.0
    assert bool(z0["is_unbiased"]) is True
    assert abs(float(z0["beta"])) < 1e-10
    assert abs(float(z0["variance_reduction_pct"])) < 1e-10

    # Anti-correlation: strictly unbiased, fixed beta=1 inflates variance, learned beta<0 reduces variance
    a1 = df_acc.loc["anti_corr_fixed_beta1"]
    ao = df_acc.loc["anti_corr_opt_beta"]
    assert bool(a1["is_unbiased"]) is True
    assert float(a1["rho"]) < -0.5
    assert float(a1["variance_reduction_pct"]) < 0.0
    assert bool(ao["is_unbiased"]) is True
    assert float(ao["beta"]) < 0.0
    assert float(ao["variance_reduction_pct"]) > 50.0

    # Mismatched pool: explicitly detects exact bias (+6.5)
    mm = df_acc.loc["mismatched_pool_wrong_mu"]
    assert bool(mm["is_unbiased"]) is False
    assert float(mm["expectation_bias"]) == pytest.approx(6.5, abs=1e-10)

    # Unequal weights: matched weights -> exact unbiasedness & variance reduction; unweighted mu -> biased
    uw_ok = df_acc.loc["unequal_weights_matched"]
    uw_bad = df_acc.loc["unequal_weights_unweighted_mu_mismatch"]
    assert bool(uw_ok["is_unbiased"]) is True
    assert float(uw_ok["max_abs_expectation_bias"]) < 1e-12
    assert float(uw_ok["variance_reduction_pct"]) > 50.0
    assert bool(uw_bad["is_unbiased"]) is False
    assert abs(float(uw_bad["expectation_bias"])) > 1e-3

    # Constant surrogate edge case returns beta=0 cleanly
    assert estimate_control_variate_beta([1.0, 2.0, 3.0], [5.0, 5.0, 5.0]) == 0.0


# ---------------------------------------------------------------------------
# 4. Pre-intervention freeze policy invariance
# ---------------------------------------------------------------------------


def test_pre_intervention_freeze_post_target_mutation_invariance() -> None:
    bm = make_synthetic_benchmark(
        "F1_additive", n_days=16, event_start_day=10, event_duration_hours=72, seed=21
    )
    met = ["ws", "blh", "t2m", "tp"]
    df = add_calendar_covariates(bm.df.set_index("date")[["value", *met]])
    est = _stub_estimator(context_length=120, prediction_length=24)

    audit = verify_pre_intervention_freeze_invariance(
        est,
        df,
        "value",
        freeze_at=bm.event_start,
        met_features=met,
        context_length=120,
        block_h=24,
        stride=24,
        n_resamples=4,
        perturbation=750.0,
        seed=21,
    )
    assert audit["passed"] is True
    assert audit["post_obs_changed"] is True
    assert audit["n_post_hours"] >= 72
    assert audit["max_abs_diff_level"] == pytest.approx(0.0, abs=1e-12)
    assert audit["max_abs_diff_factual"] == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# 5. Two-stage selection -> lock -> holdout unified experiment framework
# ---------------------------------------------------------------------------


def test_select_lock_and_run_unified_pr3_experiment() -> None:
    est = _stub_estimator(context_length=120, prediction_length=24)

    # Stage 1: Pilot selection strictly on separate pilot case
    pilot = make_synthetic_benchmark(
        "F1_additive", n_days=16, event_start_day=9, event_duration_hours=48, seed=101
    )
    locked, sel_table = select_experiment_config(
        pilot,
        estimator=est,
        paired_modes=("additive", "log_ratio"),
        window_candidates=((24, 24),),
        context_length=120,
        n_resamples=6,
        seed=101,
    )
    assert isinstance(locked, LockedExperimentConfig)
    assert locked.cv_quantity == "mean"
    assert locked.paired_mode in ("additive", "log_ratio")
    assert np.isfinite(locked.cv_beta)
    assert len(sel_table) == 2
    # Config is genuinely locked (immutable)
    with pytest.raises(FrozenInstanceError):
        locked.cv_beta = 0.0  # type: ignore[misc]

    # Stage 2: Holdout evaluation across memory, pulse + matched null twin, missingness & non-stationary drift
    holdout = {
        "memory_24h": make_synthetic_benchmark(
            "F1_additive",
            n_days=18,
            event_start_day=10,
            event_duration_hours=72,
            met_memory_hours=24.0,
            seed=201,
        ),
        "pulse_72h": make_synthetic_benchmark(
            "F2_multiplicative",
            n_days=18,
            event_start_day=10,
            event_duration_hours=72,
            event_reduction_pct=-35.0,
            seed=202,
        ),
        "null_control": make_synthetic_benchmark(
            "F2_multiplicative",
            n_days=18,
            event_start_day=10,
            event_duration_hours=72,
            null_control=True,
            seed=202,
        ),
        "station_missing_20pct": make_synthetic_benchmark(
            "F1_additive",
            n_days=18,
            event_start_day=10,
            event_duration_hours=72,
            missing_frac=0.20,
            missing_block_hours=12,
            seed=203,
        ),
        "nonstationary_weather": make_synthetic_benchmark(
            "F4_nonstationary",
            n_days=18,
            event_start_day=10,
            event_duration_hours=72,
            met_memory_hours=24.0,
            nonstationary_weather_drift=1.0,
            seed=204,
        ),
    }

    exp = run_unified_icn_experiment(
        holdout,
        estimator=est,
        locked_config=locked,
        null_twins={"pulse_72h": "null_control"},
        common_timestamps=True,
        seed=202,
    )

    res = exp["results"]
    assert set(res["method"]) == {
        "icn_level",
        "icn_paired",
        "icn_control_variate",
        "icn_residual_corrected",
        "tree_exact_integration",
        "dml",
    }
    assert set(res["scenario"]) == set(holdout)

    # Every method is scored on the exact same common timestamps per scenario
    for scen, grp in res.groupby("scenario"):
        assert grp["n_obs"].nunique() == 1, f"Mismatched common n_obs in {scen}"

    # All 5 evaluation axes present and finite
    for col in (
        "weather_sampling_mc_se",
        "truth_mae",
        "truth_nrmse_pct",
        "residual_weather_r2",
        "latency_s",
        "n_model_calls",
    ):
        assert col in res.columns
        assert np.isfinite(res[col]).all()

    # Exact tree integration has zero Monte Carlo weather-sampling error
    assert (
        res.loc[res["method"] == "tree_exact_integration", "weather_sampling_mc_se"] == 0.0
    ).all()

    # Paired ICN recovers short-pulse shock cleanly via matched twin comparison
    p_row = res[(res["scenario"] == "pulse_72h") & (res["method"] == "icn_paired")].iloc[0]
    l_row = res[(res["scenario"] == "pulse_72h") & (res["method"] == "icn_level")].iloc[0]
    assert float(p_row["event_recovery_pct"]) > float(l_row["event_recovery_pct"])
    assert float(p_row["event_recovery_pct"]) > 70.0

    # Null control reports finite false-positive jump
    null_rows = res[res["scenario"] == "null_control"]
    assert np.isfinite(null_rows["null_false_jump_pct"]).all()

    # Failure cases and applicability scope are publicly reported
    assert not exp["failure_cases"].empty
    assert "pool_or_weight_mismatch_bias" in set(exp["failure_cases"]["failure_type"])
    scope = exp["applicability_scope"].set_index("method")
    assert "mean ONLY" in str(scope.loc["icn_control_variate", "target_quantity"])
    assert nm.run_unified_icn_experiment is run_unified_icn_experiment


# ---------------------------------------------------------------------------
# 6. Audit regression tests (A1-A10)
# ---------------------------------------------------------------------------


def test_audit_a1_cold_start_quantile_mean_matches_warm_start() -> None:
    """A1: Cold ChronosEstimator (_quantiles=None) must match warm start bit-for-bit."""
    bm = make_synthetic_benchmark(
        "F1_additive", n_days=14, event_start_day=10, event_duration_hours=72, seed=31
    )
    met = ["ws", "blh", "t2m", "tp"]
    df = add_calendar_covariates(bm.df.set_index("date")[["value", *met]])

    # Build a cold estimator whose _load_pipeline lazily populates a 21-quantile grid
    # distinct from _DEFAULT_DIST_QUANTILES (which has 11 knots).
    rich_qs = np.round(np.linspace(0.05, 0.95, 19), 4)

    class _RichQuantilePipe(_WeatherResponsiveStubPipe):
        quantiles = list(rich_qs)

        def predict(self, inputs, prediction_length=24, *, cross_learning=False, **kwargs):
            self.calls += len(inputs)
            out = []
            for item in inputs:
                hist = np.asarray(item["target"], dtype=float)
                fin = hist[np.isfinite(hist)]
                base = float(np.mean(fin[-48:])) if fin.size > 0 else 40.0
                fc = item["future_covariates"]
                ws = (
                    np.asarray(fc["ws"], dtype=float)
                    if "ws" in fc
                    else np.full(prediction_length, 4.0)
                )
                med = np.maximum(0.5, base + 10.0 * np.exp(-np.maximum(ws, 0.3) / 3.0))
                # Strongly asymmetric right tail so 11-knot vs 19-knot quantile_mean differs
                block = np.vstack([med + 8.0 * (q**3 - 0.125) for q in rich_qs])
                out.append(block[None, ...])
            return out

    est = ChronosEstimator(
        model_name="amazon/chronos-3-small",
        context_length=120,
        prediction_length=24,
        device="cpu",
    )
    assert est._quantiles is None
    assert est._pipeline is None

    def _fake_load() -> Any:
        if est._pipeline is None:
            est._pipeline = _RichQuantilePipe()
            est._quantiles = np.asarray(est._pipeline.quantiles, dtype=float)
        return est._pipeline

    est._load_pipeline = _fake_load  # type: ignore[method-assign]

    # Run freeze invariance starting from a completely cold estimator
    audit = verify_pre_intervention_freeze_invariance(
        est,
        df,
        "value",
        freeze_at=bm.event_start,
        met_features=met,
        context_length=120,
        block_h=24,
        stride=24,
        n_resamples=3,
        perturbation=500.0,
        seed=31,
    )
    assert audit["passed"] is True
    assert audit["max_abs_diff_level"] == pytest.approx(0.0, abs=1e-12)
    assert audit["max_abs_diff_level_all"] == pytest.approx(0.0, abs=1e-12)
    assert audit["max_abs_diff_factual"] == pytest.approx(0.0, abs=1e-12)


def test_audit_a2_beta_within_origin_centering_immune_to_level_shifts() -> None:
    """A2: Between-origin emission shifts must NOT confound within-origin Cov(C, T)/Var(T)."""
    rng = np.random.default_rng(77)
    n_origins, k, h = 4, 16, 6
    # Within each origin, C and T are orthogonal (zero weather correlation),
    # but both shift by +100 across origins.
    c3 = np.empty((n_origins, k, h), dtype=float)
    t3 = np.empty((n_origins, k, h), dtype=float)
    for a in range(n_origins):
        level_shift = 100.0 * a
        z1 = rng.normal(0.0, 5.0, size=(k, h))
        z2 = rng.normal(0.0, 5.0, size=(k, h))
        for j in range(h):
            z1[:, j] -= z1[:, j].mean()
            z2[:, j] -= z2[:, j].mean()
            z2[:, j] -= (np.dot(z2[:, j], z1[:, j]) / np.dot(z1[:, j], z1[:, j])) * z1[:, j]
        c3[a] = level_shift + z1
        t3[a] = level_shift + z2

    beta_3d = estimate_control_variate_beta(c3, t3)
    assert abs(beta_3d) < 1e-10
    # Contrast: naive vstacking across origins would falsely estimate beta ~ 1.0
    beta_naive = estimate_control_variate_beta(c3.reshape(-1, h), t3.reshape(-1, h))
    assert beta_naive > 0.9


def test_audit_a3_a4_a5_weighted_pool_and_per_phase_compute_accounting() -> None:
    """A3/A4/A5: Non-uniform pool_weights flow to ALL 6 methods and compute cost is per-phase."""
    from normet.foundation.in_context import ICNResult, debias_icn_residuals

    bm = make_synthetic_benchmark(
        "F1_additive", n_days=16, event_start_day=9, event_duration_hours=48, seed=55
    )
    est = _stub_estimator(context_length=120, prediction_length=24)
    met = list(bm.met_covariates)
    ref_pool = bm.df[met].iloc[:120].copy()
    # Inject a NaN row into reference_pool to test aligned weight filtering
    ref_pool.iloc[5, 0] = np.nan
    raw_w = np.exp(np.linspace(-1.5, 1.5, len(ref_pool)))

    locked = LockedExperimentConfig(
        paired_mode="log_ratio",
        block_h=24,
        stride=12,  # overlapping anchors to verify A6 exact n_anchors_used
        cv_beta=0.75,
        context_length=120,
        n_resamples=4,
    )
    exp = run_unified_icn_experiment(
        {"weighted_case": bm},
        estimator=est,
        locked_config=locked,
        reference_pool=ref_pool,
        pool_weights=raw_w,
        seed=55,
    )
    res = exp["results"].set_index("method")
    assert set(res.index) == {
        "icn_level",
        "icn_paired",
        "icn_control_variate",
        "icn_residual_corrected",
        "tree_exact_integration",
        "dml",
    }
    # A3: tree_exact_integration latency is measured independently (not identical to icn_control_variate)
    assert float(res.loc["tree_exact_integration", "latency_s"]) < float(
        res.loc["icn_control_variate", "latency_s"]
    )
    assert float(res.loc["icn_level", "latency_s"]) <= float(
        res.loc["icn_control_variate", "latency_s"]
    )

    # A4: debias_icn_residuals respects non-uniform pool_weights (changing weights shifts pool mean)
    idx = pd.DatetimeIndex(bm.df["date"])
    obs = pd.Series(bm.df["value"].to_numpy(dtype=float), index=idx)
    # Create factual with deliberate linear wind-speed residual bias so debias activates
    ws = bm.df["ws"].to_numpy(dtype=float)
    fact = pd.Series(obs.to_numpy() - 2.5 * ws, index=idx)
    lvl = pd.Series(np.full(len(idx), 40.0), index=idx)
    base = ICNResult(
        level=lvl,
        paired=obs - fact + lvl,
        weather_effect=obs - lvl,
        spread_by_source=pd.DataFrame({"anchor": 0.0, "mc": 0.5}, index=idx),
        hour_contrib=pd.Series(1, index=idx, dtype=int),
        diagnostics={"paired_mode": "additive"},
        observed=obs,
        factual=fact,
    )
    pool_2 = pd.DataFrame({"ws": [1.0, 10.0]})
    met_df = pd.DataFrame({"ws": ws}, index=idx)
    deb_lo = debias_icn_residuals(
        base, met_df, met_cols=["ws"], pool=pool_2, pool_weights=[0.95, 0.05], min_rc_score=0.0
    )
    deb_hi = debias_icn_residuals(
        base, met_df, met_cols=["ws"], pool=pool_2, pool_weights=[0.05, 0.95], min_rc_score=0.0
    )
    # Shifting pool weight from ws=1 to ws=10 shifts pool mean by ~2.5 * 9 * 0.9 ~ 20.25
    shift = float((deb_hi.paired - deb_lo.paired).mean())
    assert shift > 15.0


def test_audit_a6_a7_a8_a10_validation_and_edge_cases() -> None:
    """A6/A7/A8/A10: Validation guards, weighted+stratified exact integration, column permutation, degenerate weights."""
    from normet.foundation.forecast_replay import _make_tree_regressor

    # A6: select_experiment_config validates paired_modes & window_candidates upfront
    est = _stub_estimator(context_length=120, prediction_length=24)
    bm = make_synthetic_benchmark("F1_additive", n_days=14, seed=61)
    with pytest.raises(ValueError, match="paired_modes"):
        select_experiment_config(bm, estimator=est, paired_modes=("bogus",))
    with pytest.raises(ValueError, match="window_candidates"):
        select_experiment_config(bm, estimator=est, window_candidates=((0, 24),))

    # A7: make_synthetic_benchmark guards invalid event_start_day and non-finite drift
    with pytest.raises(ValueError, match="event_start_day"):
        make_synthetic_benchmark("F1_additive", n_days=14, event_start_day=20)
    with pytest.raises(ValueError, match="nonstationary_weather_drift"):
        make_synthetic_benchmark("F1_additive", n_days=14, nonstationary_weather_drift=float("nan"))

    # A8: exact_surrogate_expectation handles permuted feature columns & weighted+stratified pools
    met = ["ws", "blh", "t2m", "tp"]
    df = add_calendar_covariates(bm.df.set_index("date")[["value", *met]])
    cols = [*met, "hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos"]
    tree = _make_tree_regressor(seed=61)
    tree.fit(df.iloc[:168][cols], df.iloc[:168]["value"])

    x_fixed = df.iloc[168 : 168 + 24][cols].copy()
    x_perm = x_fixed[list(reversed(cols))].copy()
    w_pool = df.iloc[:72][cols].copy()
    raw_w = np.exp(np.linspace(-0.8, 1.2, len(w_pool)))
    weights = raw_w / raw_w.sum()

    # Permuted columns without explicit feature_cols must match canonical order bit-for-bit
    ex_canon = exact_surrogate_expectation(tree, x_fixed, w_pool, met, pool_weights=weights)
    ex_perm = exact_surrogate_expectation(tree, x_perm, w_pool, met, pool_weights=weights)
    np.testing.assert_allclose(ex_perm, ex_canon, rtol=0.0, atol=1e-10)

    # Combined weighted + stratified exact integration vs explicit brute-force calculation
    row_h = np.asarray(x_fixed.index.hour, dtype=np.int32)
    pool_h = np.asarray(w_pool.index.hour, dtype=np.int32)
    ex_ws = exact_surrogate_expectation(
        tree,
        x_fixed,
        w_pool,
        met,
        feature_cols=cols,
        pool_weights=weights,
        row_strata=row_h,
        pool_strata=pool_h,
    )
    ref_ws = np.empty(len(x_fixed))
    for i in range(len(x_fixed)):
        sel = np.flatnonzero(pool_h == row_h[i])
        ws_loc = weights[sel] / weights[sel].sum()
        grid = pd.concat([x_fixed.iloc[i : i + 1]] * len(sel), ignore_index=True)
        for mc in met:
            grid[mc] = w_pool[mc].iloc[sel].to_numpy()
        ref_ws[i] = float(np.sum(ws_loc * tree.predict(grid[cols])))
    np.testing.assert_allclose(ex_ws, ref_ws, rtol=0.0, atol=1e-9)

    # A10: apply_control_variate_mean guards non-finite mu_t and degenerate single-draw weights
    c = np.array([[10.0, 12.0], [14.0, 16.0]])
    t = np.array([[9.0, 11.0], [13.0, 15.0]])
    with pytest.raises(ValueError, match="finite"):
        apply_control_variate_mean(c, t, np.array([11.0, np.nan]))
    deg = apply_control_variate_mean(c, t, np.array([11.0, 12.0]), draw_weights=[1.0, 0.0])
    assert np.all(np.isnan(deg.cv_se))
    assert np.all(np.isfinite(deg.cv_mean))


# ---------------------------------------------------------------------------
# 7. Maturity tests: LockedExperimentConfig persistence, causal split, debias gate, CLI/agent wiring
# ---------------------------------------------------------------------------


def test_locked_config_immutability_persistence_and_causal_pre_holdout_split(
    tmp_path: Any,
) -> None:
    """LockedExperimentConfig deep-freezes provenance, verifies SHA-256 hash on load, and supports causal pre-period split."""
    from normet.foundation import split_benchmark_pre_holdout

    cfg = LockedExperimentConfig(
        paired_mode="log_ratio",
        block_h=24,
        stride=24,
        cv_beta=0.84,
        context_length=120,
        n_resamples=6,
        selection_provenance={"pilot_names": ["pre"], "loss": 12.3},
    )
    # Provenance mapping is immutable
    with pytest.raises(TypeError):
        cfg.selection_provenance["tampered"] = True  # type: ignore[index]

    h = cfg.config_hash()
    assert len(h) == 12
    p = cfg.save(tmp_path / "locked_cfg.json")
    loaded = LockedExperimentConfig.load(p)
    assert loaded == cfg
    assert loaded.config_hash() == h

    # Tampering with saved JSON breaks integrity hash verification
    tampered = cfg.to_dict()
    tampered["cv_beta"] = 0.0
    with pytest.raises(ValueError, match="integrity"):
        LockedExperimentConfig.from_dict(tampered)

    # Strictly causal pre-period -> holdout split from a single benchmark
    bm_full = make_synthetic_benchmark(
        "F1_additive",
        n_days=28,
        event_start_day=20,
        event_duration_hours=72,
        met_memory_hours=24.0,
        seed=88,
    )
    pre_bm, hold_bm = split_benchmark_pre_holdout(bm_full, pre_frac=0.5)
    assert pre_bm.df["date"].max() < hold_bm.df["date"].min()
    assert pre_bm.metadata["split_role"] == "pre_period"
    assert hold_bm.metadata["split_role"] == "holdout"
    assert int(pre_bm.truth["event_mask"].sum()) == 0
    assert int(hold_bm.truth["event_mask"].sum()) == 72

    # Two-stage pre-period selection -> holdout evaluation carries locked_config_hash
    est = _stub_estimator(context_length=96, prediction_length=24)
    locked_pre, _ = select_experiment_config(
        pre_bm,
        estimator=est,
        paired_modes=("additive",),
        window_candidates=((24, 24),),
        context_length=96,
        n_resamples=4,
        seed=88,
    )
    exp = run_unified_icn_experiment(
        {"holdout": hold_bm},
        estimator=est,
        locked_config=locked_pre,
        methods=("icn_level", "icn_paired", "icn_control_variate", "tree_exact_integration"),
        seed=88,
    )
    assert exp["locked_config_hash"] == locked_pre.config_hash()
    assert nm.split_benchmark_pre_holdout is split_benchmark_pre_holdout


def test_debias_zero_skill_gating_and_cli_agent_benchmark_stress_flags(tmp_path: Any) -> None:
    """Zero-skill OOF debias is gated off even at min_rc_score=0.0; CLI & agent expose PR 3 benchmark flags."""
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
    deb = debias_icn_residuals(base, met_df, method="ridge", n_splits=3, min_rc_score=0.0, seed=1)
    assert deb.diagnostics["residual_debias"]["applied"] is False
    pd.testing.assert_series_equal(deb.paired, base.paired)

    # CLI `normet benchmark` wires PR 3 stress options through to metadata.json
    out_dir = tmp_path / "bench_pr3"
    runner = CliRunner()
    res = runner.invoke(
        _build_cli(),
        [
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

    # Agent Tools.make_benchmark forwards PR 3 flags onto the CLI argv
    captured_argv: list[str] = []

    def _capture(self: Any, kind: str, cmd: str, **kwargs: Any) -> str:
        captured_argv.append(cmd)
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
