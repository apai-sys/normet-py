"""Fast weightless CI contract tests for Chronos PR 4 (memory-aware gated CV & OOF budgeting)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

import normet as nm
from normet.eval.benchmarks import make_synthetic_benchmark
from normet.foundation import (
    ChronosEstimator,
    LockedExperimentConfig,
    add_calendar_covariates,
    allocate_cv_draw_budget,
    estimate_control_variate_beta,
    exact_surrogate_expectation,
    exact_trajectory_surrogate_expectation,
    run_unified_icn_experiment,
    select_experiment_config,
    verify_control_variate_unbiasedness,
)
from normet.foundation.control_variates import (
    _augment_with_met_memory,
    _run_anchor_coupled_methods,
    _trajectory_block_weights,
)

LEVELS = np.asarray([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95], dtype=float)


class _FastWeatherStubPipe:
    """Lightweight deterministic Chronos stub responding to meteorology (zero ML overhead)."""

    quantiles = list(LEVELS)

    def __init__(self, *, met_gain: float = 1.0) -> None:
        self.met_gain = float(met_gain)
        self.batch_sizes: list[int] = []

    def predict(
        self,
        inputs: list[dict[str, Any]],
        prediction_length: int = 24,
        *,
        cross_learning: bool = False,
        **kwargs: Any,
    ) -> list[np.ndarray]:
        assert cross_learning is False, "PR 4 invariant: cross_learning must stay False"
        self.batch_sizes.append(len(inputs))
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
            w_eff = self.met_gain * (
                15.0 * np.exp(-np.maximum(ws, 0.3) / 3.2) + 10.0 * (350.0 / np.maximum(blh, 80.0))
            )
            med = np.maximum(0.5, base + (w_eff - 10.0 * self.met_gain))
            block = np.vstack([med + 3.0 * (q - 0.5) for q in LEVELS])
            out.append(block[None, ...])
        return out


def _stub_est(*, met_gain: float = 1.0, batch_size: int = 32) -> ChronosEstimator:
    est = ChronosEstimator(
        model_name="amazon/chronos-3-small",
        context_length=120,
        prediction_length=24,
        device="cpu",
        batch_size=batch_size,
    )
    est._pipeline = _FastWeatherStubPipe(met_gain=met_gain)
    est._quantiles = np.asarray(LEVELS, dtype=float)
    return est


def test_pr4_beta_min_rho_gating_and_empirical_bayes_shrinkage() -> None:
    rng = np.random.default_rng(101)
    n_origins, k, h = 4, 16, 6
    z1 = rng.normal(0.0, 5.0, size=(n_origins, k, h))
    z2 = rng.normal(0.0, 5.0, size=(n_origins, k, h))

    # Weak correlation (rho ~ 0.15)
    t_weak = 30.0 + z1
    c_weak = 40.0 + 0.15 * z1 + np.sqrt(1.0 - 0.15**2) * z2
    b_raw = estimate_control_variate_beta(c_weak, t_weak, min_rho=0.0, shrinkage=0.0)
    b_gated = estimate_control_variate_beta(c_weak, t_weak, min_rho=0.35, shrinkage=0.0)
    b_eb = estimate_control_variate_beta(c_weak, t_weak, min_rho=0.0, shrinkage="eb")
    b_lin = estimate_control_variate_beta(c_weak, t_weak, min_rho=0.0, shrinkage=0.5)

    assert abs(b_raw) > 0.05
    assert b_gated == 0.0
    assert abs(b_eb) < abs(b_raw)
    assert b_lin == pytest.approx(0.5 * b_raw, rel=1e-12)

    # Strong correlation (rho ~ 0.90): EB shrinkage keeps beta close to raw optimum
    c_strong = 40.0 + 0.9 * z1 + 0.2 * z2
    b_s_raw = estimate_control_variate_beta(c_strong, t_weak)
    b_s_eb = estimate_control_variate_beta(c_strong, t_weak, min_rho=0.25, shrinkage="eb")
    assert b_s_eb > 0.85 * b_s_raw
    assert b_s_eb <= b_s_raw + 1e-12

    # Validation guards
    with pytest.raises(ValueError, match="min_rho"):
        estimate_control_variate_beta(c_strong, t_weak, min_rho=1.5)
    with pytest.raises(ValueError, match="shrinkage"):
        estimate_control_variate_beta(c_strong, t_weak, shrinkage="invalid")


def test_pr4_exact_trajectory_expectation_and_pool_memory_unbiasedness() -> None:
    """P1: Contiguous trajectory expectation + pool-intrinsic causal memory match explicit enumeration to 1e-12."""
    from sklearn.ensemble import ExtraTreesRegressor

    bm = make_synthetic_benchmark("F1_additive", n_days=10, met_memory_hours=24.0, seed=42)
    met = ["ws", "wd", "t2m", "rh", "blh", "ssrd", "tp"]
    df = add_calendar_covariates(bm.df.set_index("date")[["value", *met]])
    df_aug, mem_cols = _augment_with_met_memory(df, met, tau_hours=24.0)
    assert "stagnation_memory" in mem_cols
    assert "ventilation_coef" in mem_cols

    # Verify strict causality: perturbing future rows does NOT change earlier memory values
    df_future_mut = df.copy()
    df_future_mut.iloc[120:, df_future_mut.columns.get_loc("blh")] = 2000.0
    df_aug_mut, _ = _augment_with_met_memory(df_future_mut, met, tau_hours=24.0)
    np.testing.assert_allclose(
        df_aug["stagnation_memory"].iloc[:120],
        df_aug_mut["stagnation_memory"].iloc[:120],
        atol=1e-12,
    )

    tree_met = [*met, *mem_cols]
    cal = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos"]
    cols = [*tree_met, *cal]
    tree = ExtraTreesRegressor(n_estimators=16, max_depth=6, random_state=42, n_jobs=1)
    tree.fit(df_aug.iloc[:120][cols], df_aug.iloc[:120]["value"])

    x_fixed = df_aug.iloc[120:132][cols].copy()  # 12h trajectory
    w_pool = df_aug.iloc[:40][tree_met].copy()  # 40h continuous pool -> 29 contiguous 12h blocks
    m = len(w_pool) - len(x_fixed) + 1
    raw_tw = np.exp(np.linspace(-0.8, 1.0, m))
    tw = raw_tw / raw_tw.sum()

    mu_exact = exact_trajectory_surrogate_expectation(
        tree, x_fixed, w_pool, tree_met, feature_cols=cols, traj_weights=tw
    )

    # Explicit enumeration across all M contiguous trajectories
    t_pop = np.empty((m, len(x_fixed)), dtype=float)
    for j in range(m):
        blk = x_fixed.copy()
        for mc in tree_met:
            blk[mc] = w_pool[mc].iloc[j : j + len(x_fixed)].to_numpy()
        t_pop[j] = tree.predict(blk[cols])
    mu_enum = np.sum(tw[:, None] * t_pop, axis=0)
    np.testing.assert_allclose(mu_exact, mu_enum, rtol=0.0, atol=1e-11)

    # Gap-aware trajectory weights assign 0.0 to any block spanning a dropped timestamp gap
    gapped_idx = df_aug.index[:30].delete(10)
    gapped_tw = _trajectory_block_weights(
        np.ones(len(gapped_idx)) / len(gapped_idx), 6, pool_index=gapped_idx
    )
    # Gap sits between positional rows 9 and 10 -> starts 5..9 span the gap and must have 0 weight
    assert np.all(gapped_tw[5:10] == 0.0)
    assert float(gapped_tw.sum()) == pytest.approx(1.0, abs=1e-12)
    assert nm.exact_trajectory_surrogate_expectation is exact_trajectory_surrogate_expectation


def test_pr4_allocate_cv_draw_budget_oof_and_unbiasedness() -> None:
    """P3: OOF pilot draw allocator cuts K vs MC and preserves exact CV unbiasedness."""
    rng = np.random.default_rng(303)
    n_origins, m, h = 4, 48, 6
    z1 = rng.normal(0.0, 10.0, size=(n_origins, m, h))
    z2 = rng.normal(0.0, 3.0, size=(n_origins, m, h))
    t_pop = 35.0 + z1
    c_pop = 42.0 + 0.9 * z1 + z2

    budget = allocate_cv_draw_budget(
        c_pop, t_pop, target_se=2.0, min_draws=4, max_draws=64, safety_factor=1.25
    )
    assert budget["used_loo_origins"] is True
    assert budget["k_cv"] < budget["k_mc"]
    assert budget["speedup_ratio"] > 2.0
    assert budget["oof_variance_reduction_pct"] > 70.0

    # Verify locked pilot K_cv and locked beta stay strictly unbiased on held-out origin
    chk = verify_control_variate_unbiasedness(
        c_pop[0],
        t_pop[0],
        beta=budget["beta_used"],
        draw_count=budget["k_cv"],
        n_mc_trials=1000,
        seed=303,
    )
    assert chk["is_unbiased"] is True
    assert chk["cv_rmse"] <= 2.0
    assert nm.allocate_cv_draw_budget is allocate_cv_draw_budget


def test_pr4_causal_online_gating_batching_parity_and_v1_config_hash(tmp_path: Any) -> None:
    """Verify causal_online avoids variance inflation on mismatched gain, batching matches unbatched bit-for-bit, and v1 hash stays intact."""
    # 1. Backward compatibility of LockedExperimentConfig v1 config_hash
    v1_payload = {
        "schema_version": 1,
        "paired_mode": "log_ratio",
        "block_h": 24,
        "stride": 24,
        "cv_beta": 0.85,
        "cv_quantity": "mean",
        "debias_method": "ridge",
        "context_length": 168,
        "n_resamples": 8,
        "pool_mode": "record_pointwise",
        "selection_objective": "combined",
        "selection_provenance": {"pilot": "p1"},
    }
    cfg_default = LockedExperimentConfig.from_dict(v1_payload)
    h_v1 = cfg_default.config_hash()
    v1_payload["config_hash"] = h_v1
    assert LockedExperimentConfig.from_dict(v1_payload).config_hash() == h_v1

    # Round-trip PR 4 extended fields through save/load
    cfg_pr4 = LockedExperimentConfig(
        paired_mode="log_ratio",
        block_h=24,
        stride=24,
        cv_beta=0.85,
        pool_mode="record_trajectory",
        cv_min_rho=0.3,
        cv_shrinkage="eb",
        cv_use_met_memory=True,
        cv_memory_tau_hours=48.0,
        cv_beta_mode="causal_online",
    )
    assert cfg_pr4.config_hash() != h_v1
    saved = cfg_pr4.save(tmp_path / "pr4_cfg.json")
    assert LockedExperimentConfig.load(saved) == cfg_pr4

    # 2. Batched vs unbatched execution parity (CPU stub must match bit-for-bit)
    bm = make_synthetic_benchmark(
        "F1_additive",
        n_days=12,
        event_start_day=7,
        event_duration_hours=48,
        met_memory_hours=72.0,
        seed=71,
    )
    met = ["ws", "wd", "t2m", "rh", "blh", "ssrd", "tp"]
    df_idx = add_calendar_covariates(bm.df.set_index("date")[["value", *met]])
    pool_df = df_idx[met].copy()
    p_w = np.full(len(pool_df), 1.0 / len(pool_df), dtype=float)

    est_batched = _stub_est(met_gain=1.0, batch_size=32)
    est_single = _stub_est(met_gain=1.0, batch_size=32)
    r_batch = _run_anchor_coupled_methods(
        est_batched,
        df_idx,
        "value",
        met,
        pool_df=pool_df,
        pool_weights=p_w,
        context_length=120,
        block_h=24,
        stride=24,
        n_resamples=4,
        paired_mode="additive",
        cv_beta=0.8,
        need_chronos=True,
        need_tree=False,
        seed=71,
        pool_mode="record_trajectory",
        batch_anchors=True,
    )
    r_single = _run_anchor_coupled_methods(
        est_single,
        df_idx,
        "value",
        met,
        pool_df=pool_df,
        pool_weights=p_w,
        context_length=120,
        block_h=24,
        stride=24,
        n_resamples=4,
        paired_mode="additive",
        cv_beta=0.8,
        need_chronos=True,
        need_tree=False,
        seed=71,
        pool_mode="record_trajectory",
        batch_anchors=False,
    )
    # Batched path issued fewer predict calls with larger batch sizes yet matched bit-for-bit
    assert len(est_batched._pipeline.batch_sizes) < len(est_single._pipeline.batch_sizes)
    pd.testing.assert_series_equal(r_batch["icn_level"], r_single["icn_level"])
    pd.testing.assert_series_equal(r_batch["icn_factual"], r_single["icn_factual"])

    # 3. Causal-online rho gating protects against regime mismatch (met_gain=0 -> zero weather sensitivity)
    est_zero_met = _stub_est(met_gain=0.0, batch_size=32)
    locked_safe, _ = select_experiment_config(
        bm,
        estimator=est_zero_met,
        paired_modes=("additive",),
        window_candidates=((24, 24),),
        context_length=120,
        n_resamples=4,
        pool_mode="record_trajectory",
        cv_min_rho=0.30,
        cv_shrinkage="eb",
        cv_use_met_memory=True,
        cv_beta_mode="causal_online",
        seed=71,
    )
    assert locked_safe.cv_beta == 0.0
    exp_safe = run_unified_icn_experiment(
        {"memory_72h": bm},
        estimator=est_zero_met,
        locked_config=locked_safe,
        methods=("icn_level", "icn_control_variate", "tree_exact_integration"),
        seed=71,
    )
    cv_row = exp_safe["results"][exp_safe["results"]["method"] == "icn_control_variate"].iloc[0]
    assert float(cv_row["cv_variance_reduction_pct"]) >= -1e-9
