"""Regression tests for Item 6 mathematical audit fixes (L1-L6):
Safe-Rust LAPACK-dsteqr Implicit Symmetric QL & Power-of-Two Equilibration (symeig.rs, blas.rs),
Harmonic Counterfactual Paired Missing-Value Means & Boundary Covariate Isolation (harmonic.py),
Diagnostics Log-Model Scale Alignment, Support kNN LOO/NaN Handling & [0,1] Bounds (diagnostics.py),
and LightGBM Categorical/Numeric Missing-Value Parity & Monotone Physics Constraints (lgb_backend.py).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from normet.analysis.diagnostics import (
    counterfactual_separability_audit,
    diagnose_normalisation,
    support_audit,
)
from normet.backends.lgb_backend import train_lgb
from normet.counterfactual.harmonic import HarmonicCounterfactual
from normet.utils._rust import rust_core
from normet.utils.prepare import log1p_target


def test_l1_rust_gram_eigh_graded_multiscale_and_extreme_exponent_stability() -> None:
    """L1: Safe-Rust gram_eigh/sym_eigh solves 1e18-to-1 graded blocks & 1e-155..1e150 scales accurately."""
    pytest.importorskip("normet_rust")
    rc = rust_core()
    X_graded = np.array(
        [
            [1.0e9, 0.0, 0.0],
            [0.0, np.sqrt(1.5), np.sqrt(1.5)],
            [0.0, np.sqrt(0.5), -np.sqrt(0.5)],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    G_true = X_graded.T @ X_graded
    w_rs, v_rs, rows_side = rc.gram_eigh(np.ascontiguousarray(X_graded))
    assert not rows_side
    np.testing.assert_allclose(w_rs[:2], [1.0, 3.0], rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(w_rs[2], 1.0e18, rtol=1e-13)
    # Verify exact eigenpair residuals ||G v_k - w_k v_k||_2 on the O(1) subspace
    for k in (0, 1):
        res_norm = float(np.linalg.norm(G_true @ v_rs[:, k] - w_rs[k] * v_rs[:, k]))
        assert res_norm < 1e-12

    # Extreme scales (1e-155 subnormal Gram and 1e150 near-DBL_MAX Gram)
    base = np.array([[1.0, 2.0], [2.0, 1.0], [1.0, -1.0]], dtype=np.float64)
    w_base, _, _ = rc.gram_eigh(np.ascontiguousarray(base))
    for scale in (1.0e-155, 1.0e150):
        w_sc, v_sc, _ = rc.gram_eigh(np.ascontiguousarray(base * scale))
        assert np.isfinite(w_sc).all() and np.isfinite(v_sc).all()
        np.testing.assert_allclose(w_sc, w_base * (scale * scale), rtol=1e-12)


def test_l2_harmonic_paired_nan_impact_cov_boundary_isolation_and_default_t0() -> None:
    """L2: Post-intervention NaNs never flip net_impact sign, covs do not bfill across interv_ts, & predict defaults t0."""
    idx = pd.date_range("2023-01-01", periods=24 * 60, freq="h")
    is_day = (idx.hour >= 8) & (idx.hour < 20)
    bau_true = np.where(is_day, 60.0, 20.0)
    interv_ts = pd.Timestamp("2023-02-01")
    y_true = bau_true + np.where(idx >= interv_ts, -10.0, 0.0)
    s = pd.Series(y_true, index=idx, dtype=float)
    # Nighttime outage during post-intervention window
    s.loc[(idx >= interv_ts) & (~is_day)] = np.nan

    cov_leak = pd.DataFrame({"x": np.ones(len(idx))}, index=idx)
    cov_leak.loc[idx == pd.Timestamp("2023-01-31 23:00"), "x"] = np.nan
    cov_leak.loc[idx >= interv_ts, "x"] = 101.0

    hc = HarmonicCounterfactual(
        n_harmonics=1, alpha_ridge=1e-4, include_trend=False, standardize_covariates=False
    )
    res = hc.evaluate_intervention(
        s,
        train_end_date="2023-01-28",
        intervention_start_date="2023-02-01",
        covariates=cov_leak,
    )
    assert float(res.summary_metrics["net_impact_ugm3"]) == pytest.approx(-10.0, abs=0.05)
    assert float(res.summary_metrics["net_impact_pct"]) == pytest.approx(-100.0 / 6.0, abs=0.2)
    assert np.isfinite(float(res.summary_metrics["net_impact_hac_se"]))

    # Pre-intervention boundary missing covariate must NOT interpolate/bfill from post-intervention 101.0
    X_split = hc._build_feature_matrix(
        idx, t0_timestamp=idx[0], covariates=cov_leak, split_cov_at=interv_ts
    )
    assert float(X_split.loc[pd.Timestamp("2023-01-31 23:00"), "cov_x"]) == pytest.approx(1.0)

    # Default t0_timestamp in predict() preserves accumulated linear trend
    idx_tr = pd.date_range("2021-01-01", periods=24 * 365, freq="h")
    t_yr = (idx_tr - idx_tr[0]).total_seconds().to_numpy() / (3600.0 * 8766.0)
    s_trend = pd.Series(20.0 + 15.0 * t_yr, index=idx_tr)
    hc_tr = HarmonicCounterfactual(n_harmonics=1, alpha_ridge=1e-6, include_trend=True).fit(s_trend)
    fut = pd.date_range("2023-01-01", periods=24, freq="h")
    pred_default_t0 = hc_tr.predict(fut)
    pred_explicit_t0 = hc_tr.predict(fut, t0_timestamp=idx_tr[0])
    pd.testing.assert_series_equal(pred_default_t0, pred_explicit_t0)
    assert float(pred_default_t0.iloc[0]) == pytest.approx(50.0, abs=0.2)


def test_l3_diagnose_normalisation_log_model_backtransform_and_nan_mrf_str() -> None:
    """L3: diagnose_normalisation back-transforms log1p model predictions & formats NaN MRF cleanly."""
    rng = np.random.default_rng(71)
    n = 120
    dates = pd.date_range("2024-03-01", periods=n, freq="h")
    ws = rng.uniform(1.0, 10.0, n)
    t2m = rng.normal(18.0, 4.0, n)
    y_phys = np.exp(3.4 - 0.12 * ws + 0.04 * t2m + rng.normal(0.0, 0.03, n))
    df_raw = pd.DataFrame({"date": dates, "value": y_phys, "ws": ws, "t2m": t2m})
    df_prelog = log1p_target(df_raw.copy(), "value")

    class _ExactLogOracleModel:
        backend = "flaml"
        feature_names_in_ = ("ws", "t2m")

        def predict(self, X: pd.DataFrame) -> np.ndarray:
            val_p = np.exp(
                3.4 - 0.12 * X["ws"].to_numpy(dtype=float) + 0.04 * X["t2m"].to_numpy(dtype=float)
            )
            return np.log1p(val_p)

    df_norm = pd.DataFrame(
        {
            "date": dates,
            "observed": y_phys,
            "normalised": np.full(n, float(np.mean(y_phys))) + rng.normal(0.0, 0.5, n),
        }
    )
    diag = diagnose_normalisation(
        df_norm,
        df_prelog,
        met_cols=["ws", "t2m"],
        model=_ExactLogOracleModel(),
        nonlinear_mrf=False,
    )
    assert diag.residual_diagnostics is not None and diag.counterfactual_diagnostics is not None
    assert float(diag.residual_diagnostics["rmse"]) < 2.0
    assert float(diag.counterfactual_diagnostics["rc_score_linear"]) < 0.05
    assert not any("RC-score" in w for w in diag.warnings)

    df_const_met = pd.DataFrame({"date": dates[:20], "ws": np.ones(20)})
    df_const_norm = pd.DataFrame(
        {"date": dates[:20], "observed": y_phys[:20], "normalised": y_phys[:20]}
    )
    diag_nan_mrf = diagnose_normalisation(
        df_const_norm,
        df_const_met,
        met_cols=["ws"],
        nonlinear_mrf=False,
        audit_mediation=False,
        audit_eiv=False,
    )
    assert "nan%" not in str(diag_nan_mrf)
    assert "MRF(lin)=n/a" in str(diag_nan_mrf)


def test_l4_l5_support_audit_nan_and_loo_symmetry_plus_separability_bounds_and_folds() -> None:
    """L4 & L5: support_audit flags NaN/outliers properly; separability bounds <= 1.0 & preserves folds."""
    rng = np.random.default_rng(64)
    pool = pd.DataFrame({"ws": rng.normal(5.0, 1.0, 100), "t2m": rng.normal(15.0, 3.0, 100)})
    df_nan_tgt = pd.DataFrame({"ws": np.full(20, np.nan), "t2m": np.full(20, np.nan)})
    sup_nan = support_audit(df_nan_tgt, pool, ["ws", "t2m"], k=5)
    assert sup_nan["support_fraction"] == 0.0
    assert sup_nan["extrapolation_rate"] == 1.0

    pool_outliers = pool.copy()
    pool_outliers.iloc[-2] = [30.0, 90.0]
    pool_outliers.iloc[-1] = [-20.0, -60.0]
    sup_self = support_audit(pool_outliers, pool_outliers, ["ws", "t2m"], k=1, quantile=0.95)
    assert sup_self["extrapolation_rate"] == pytest.approx(0.05, abs=0.015)

    n = 400
    w = rng.uniform(0.0, 1.0, n)
    eta = np.where(rng.random(n) < 0.5, -1.0, 1.0)
    y_fact = 10.0 + 2.0 * w
    y_obs = y_fact + (w**4) * eta
    aud = counterfactual_separability_audit(
        y_obs, y_fact, w[:, None], nonlinear=True, n_boot=0, seed=1
    )
    assert 0.0 <= aud["interaction_rho_lb_raw"] <= 1.0
    assert 0.0 <= aud["interaction_w2_lb_raw"] <= 1.0

    custom_folds = [(np.arange(0, 150), np.arange(300, 399))]
    y_drift = y_fact + np.where(np.arange(n) < 250, 2.0 * w, 0.2 * w) + 0.2 * eta
    y_drift_1nan = y_drift.copy()
    y_drift_1nan[0] = np.nan
    aud_clean = counterfactual_separability_audit(
        y_drift[1:],
        y_fact[1:],
        w[1:, None],
        folds=[(np.arange(0, 149), np.arange(299, 398))],
        nonlinear=False,
        n_boot=0,
        seed=1,
    )
    aud_1nan = counterfactual_separability_audit(
        y_drift_1nan, y_fact, w[:, None], folds=custom_folds, nonlinear=False, n_boot=0, seed=1
    )
    assert aud_1nan["rc_score_linear"] == pytest.approx(aud_clean["rc_score_linear"], abs=1e-12)


def test_l6_lgb_categorical_missing_policy_parity_monotone_constraints_and_poisson_guard() -> None:
    """L6: LgbModel honours native_nan on numeric cols with categories, monotone_constraints, & poisson non-negativity."""
    rng = np.random.default_rng(19)
    n = 120
    ws = rng.uniform(0.5, 10.0, n)
    sector = pd.Categorical(
        rng.choice(["N", "E", "S", "W"], size=n), categories=["N", "E", "S", "W"]
    )
    y = 40.0 - 2.5 * ws + rng.normal(0.0, 5.0, n)
    df = pd.DataFrame({"value": y, "ws": ws, "sector": sector})

    mdl = train_lgb(
        df,
        target="value",
        covariates=["ws", "sector"],
        model_config={"n_trials": 1, "cv_folds": 2, "n_estimators": 15, "early_stopping_rounds": 0},
        seed=7,
        n_cores=1,
    )
    assert mdl.booster.num_trees() <= 15
    probe = pd.DataFrame(
        {
            "ws": [np.nan, 3.0],
            "sector": pd.Categorical(["N", np.nan], categories=["N", "E", "S", "W"]),
        }
    )
    arr_prep = mdl._prepare_array(probe)
    # Numeric NaN mapped to 0.0 under default native_nan=False; missing category stays NaN (not category 0!)
    assert arr_prep[0, 0] == 0.0
    assert np.isnan(arr_prep[1, 1])

    # Physics-guided monotone constraint (both dict and list supported): ws -> -1 (non-increasing)
    mdl_mono = train_lgb(
        df,
        target="value",
        covariates=["ws", "sector"],
        model_config={
            "n_trials": 1,
            "cv_folds": 2,
            "n_estimators": 30,
            "early_stopping_rounds": 0,
            "num_leaves_min": 15,
            "num_leaves_max": 20,
            "monotone_constraints": {"ws": -1},
        },
        seed=7,
        n_cores=1,
    )
    grid_df = pd.DataFrame(
        {
            "ws": np.linspace(0.5, 10.0, 80),
            "sector": pd.Categorical(["N"] * 80, categories=["N", "E", "S", "W"]),
        }
    )
    preds = mdl_mono.predict(grid_df)
    assert int(np.sum(np.diff(preds) > 1e-12)) == 0

    df_neg = df.assign(value=df["value"] - 100.0)
    with pytest.raises(ValueError, match="non-negative"):
        train_lgb(
            df_neg,
            target="value",
            covariates=["ws"],
            model_config={"objective": "poisson", "n_trials": 1, "cv_folds": 2, "nrounds": 5},
        )


def test_directional_pool_and_train_support_audits() -> None:
    """diagnose_normalisation distinguishes Workflow A (pool wider than train) from Workflow B (trained on wide pool)."""
    from normet.agent.readings import separability_report

    rng = np.random.default_rng(2026)
    n_win, n_ann = 120, 360
    dates_win = pd.date_range("2024-01-01", periods=n_win, freq="h")
    dates_ann = pd.date_range("2023-01-01", periods=n_ann, freq="D")

    met_winter = pd.DataFrame(
        {
            "date": dates_win,
            "ws": rng.uniform(2.0, 8.0, n_win),
            "t2m": rng.uniform(0.0, 12.0, n_win),
        }
    )
    # Full-year pool spans winter (0..12 C) and summer (12..35 C) so winter subset is strictly inside
    t_ann = np.concatenate(
        [
            [0.0, 12.0],
            rng.uniform(1.0, 11.0, n_ann // 3 - 2),
            rng.uniform(15.0, 35.0, n_ann - n_ann // 3),
        ]
    )
    ws_ann = np.concatenate([[2.0, 8.0], rng.uniform(2.2, 7.8, n_ann - 2)])
    met_annual = pd.DataFrame({"date": dates_ann, "ws": ws_ann, "t2m": t_ann})

    y_obs = 40.0 - 2.0 * met_winter["ws"].to_numpy() + 0.8 * met_winter["t2m"].to_numpy()
    df_norm_win = pd.DataFrame(
        {
            "date": dates_win,
            "observed": y_obs,
            "normalised": np.full(n_win, 35.0) + rng.normal(0.0, 0.15, n_win),
        }
    )

    # 1. Workflow A without train_df: forward target-in-pool passes (1.0), reverse pool-in-target flags extrapolation
    diag_wf_a = diagnose_normalisation(
        df_norm_win,
        met_winter,
        met_cols=["ws", "t2m"],
        resample_df=met_annual,
        nonlinear_mrf=False,
        audit_mediation=False,
        audit_eiv=False,
    )
    assert diag_wf_a.support_fraction == pytest.approx(1.0)
    assert diag_wf_a.extrapolation_rate is not None and diag_wf_a.extrapolation_rate < 0.05
    assert diag_wf_a.pool_support_fraction is not None and diag_wf_a.pool_support_fraction < 0.75
    assert (
        diag_wf_a.pool_extrapolation_rate is not None and diag_wf_a.pool_extrapolation_rate > 0.50
    )
    assert any(
        "Resampling pool extends outside target meteorology" in w for w in diag_wf_a.warnings
    )
    assert "pool_support_fraction" in set(diag_wf_a.summary()["metric"])
    assert "pool_support=" in str(diag_wf_a)
    assert "Pool-in-target support" in separability_report(diag_wf_a, lang="en")
    assert "重采样池反向支撑" in separability_report(diag_wf_a, lang="zh")

    # 2. Workflow A with explicit train_df=met_winter (undated plain frame also accepted): flags pool vs training data
    diag_wf_a_explicit = diagnose_normalisation(
        df_norm_win,
        met_winter,
        met_cols=["ws", "t2m"],
        resample_df=met_annual[["ws", "t2m"]],
        train_df=met_winter[["ws", "t2m"]],
        nonlinear_mrf=False,
        audit_mediation=False,
        audit_eiv=False,
    )
    assert diag_wf_a_explicit.train_support is not None
    assert diag_wf_a_explicit.train_support["source"] == "train_df"
    assert diag_wf_a_explicit.train_support["target_support_fraction"] == pytest.approx(1.0)
    assert diag_wf_a_explicit.train_support["pool_extrapolation_rate"] > 0.50
    assert any(
        "resampling-pool" in w and "vs training data" in w for w in diag_wf_a_explicit.warnings
    )
    assert not any("target" in w and "vs training data" in w for w in diag_wf_a_explicit.warnings)

    # 3. Workflow B with explicit train_df=met_annual: narrow winter target + wide annual pool -> ZERO false alarms
    diag_wf_b = diagnose_normalisation(
        df_norm_win,
        met_winter,
        met_cols=["ws", "t2m"],
        resample_df=met_annual,
        train_df=met_annual,
        nonlinear_mrf=False,
        audit_mediation=False,
        audit_eiv=False,
    )
    assert diag_wf_b.train_support is not None
    assert diag_wf_b.train_support["target_support_fraction"] == pytest.approx(1.0)
    assert diag_wf_b.train_support["pool_support_fraction"] == pytest.approx(1.0)
    assert diag_wf_b.warnings == []
    assert "Training support (target in train)" in separability_report(diag_wf_b, lang="en")

    # 3b. Workflow B with narrow intentional sub-regime resample_df inside wide train_df -> ZERO false alarms
    met_regime = pd.DataFrame({"ws": rng.uniform(3.0, 5.0, 80), "t2m": rng.uniform(4.0, 8.0, 80)})
    diag_wf_b_sub = diagnose_normalisation(
        df_norm_win,
        met_winter,
        met_cols=["ws", "t2m"],
        resample_df=met_regime,
        train_df=met_annual,
        nonlinear_mrf=False,
        audit_mediation=False,
        audit_eiv=False,
    )
    assert diag_wf_b_sub.support_fraction is not None and diag_wf_b_sub.support_fraction < 0.8
    assert diag_wf_b_sub.warnings == []

    # 4. Workflow B with extreme out-of-training target heatwave -> flags target vs training data only
    met_heatwave = met_winter.assign(t2m=rng.uniform(38.0, 46.0, n_win))
    diag_wf_b_oot = diagnose_normalisation(
        df_norm_win,
        met_heatwave,
        met_cols=["ws", "t2m"],
        resample_df=met_annual,
        train_df=met_annual,
        nonlinear_mrf=False,
        audit_mediation=False,
        audit_eiv=False,
    )
    assert any("target" in w and "vs training data" in w for w in diag_wf_b_oot.warnings)
    assert not any("resampling-pool" in w for w in diag_wf_b_oot.warnings)

    # 5. Time-series train/test split (`set` column) with resample_df=None catches seasonal test extrapolation
    met_ts_split = met_winter.copy()
    met_ts_split["t2m"] = np.where(
        np.arange(n_win) < 60, rng.uniform(0.0, 10.0, n_win), rng.uniform(22.0, 32.0, n_win)
    )
    met_ts_split["set"] = ["training"] * 60 + ["testing"] * 60
    y_ts = 40.0 - 2.0 * met_ts_split["ws"].to_numpy() + 0.5 * met_ts_split["t2m"].to_numpy()
    df_norm_ts = pd.DataFrame(
        {
            "date": dates_win,
            "observed": y_ts,
            "normalised": np.full(n_win, 35.0) + rng.normal(0.0, 0.15, n_win),
        }
    )
    diag_ts = diagnose_normalisation(
        df_norm_ts,
        met_ts_split,
        met_cols=["ws", "t2m"],
        nonlinear_mrf=False,
        audit_mediation=False,
        audit_eiv=False,
    )
    assert diag_ts.train_support is not None and diag_ts.train_support["source"] == "set_column"
    assert diag_ts.train_support["target_extrapolation_rate"] > 0.40
    assert any("vs training split" in w for w in diag_ts.warnings)

    # 5b. `set` column + external wider pool hints to pass train_df=...
    met_winter_set = met_winter.assign(set=["training"] * 90 + ["testing"] * (n_win - 90))
    diag_set_pool = diagnose_normalisation(
        df_norm_win,
        met_winter_set,
        met_cols=["ws", "t2m"],
        resample_df=met_annual,
        nonlinear_mrf=False,
        audit_mediation=False,
        audit_eiv=False,
    )
    assert any(
        "vs training split" in w and "pass train_df=..." in w for w in diag_set_pool.warnings
    )

    # 6. Validation guards reject empty, partial, or column-mismatched train_df
    with pytest.raises(ValueError, match="t2m"):
        diagnose_normalisation(
            df_norm_win,
            met_winter,
            met_cols=["ws", "t2m"],
            train_df=pd.DataFrame({"ws": [3.0, 4.0, 5.0]}),
            nonlinear_mrf=False,
            audit_mediation=False,
            audit_eiv=False,
        )
    with pytest.raises(ValueError, match="train_df"):
        diagnose_normalisation(
            df_norm_win,
            met_winter,
            met_cols=["ws", "t2m"],
            train_df=pd.DataFrame({"other": [1.0, 2.0]}),
            nonlinear_mrf=False,
            audit_mediation=False,
            audit_eiv=False,
        )
    with pytest.raises(ValueError, match="train_df"):
        diagnose_normalisation(
            df_norm_win,
            met_winter,
            met_cols=["ws", "t2m"],
            train_df=met_winter.iloc[0:0],
            nonlinear_mrf=False,
            audit_mediation=False,
            audit_eiv=False,
        )
