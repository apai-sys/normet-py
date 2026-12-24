"""Regression tests for N1-N9 audit fixes across core normalisation, Rust tree
marginalisation, fast quadrature, DML, uncertainty decomposition, and rolling.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import normet as nm
from normet.analysis.normalise import (
    _build_dml_basis,
    _draw_rows_block,
    _numeric_matrix,
    dml_normalise,
    normalise,
    normalise_auto,
)
from normet.analysis.rolling import rolling, window_columns
from normet.analysis.uncertainty import _decompose, _met_matrix, decompose_uncertainty
from normet.backends import backend_registry
from normet.core.rust_accel import (
    CompiledTreeEnsemble,
    extract_tree_ensemble,
    load_rust,
    rust_exact_normalise,
    rust_exact_normalise_multi,
    rust_exact_rolling,
)


def _fast_lgb() -> dict[str, object]:
    return {"n_trials": 1, "cv_folds": 2, "n_estimators": 35, "num_leaves": 15}


def test_n1_rust_deep_trees_above_128_levels_do_not_panic() -> None:
    """N1: Trees deeper than 128 levels must not trigger fixed-stack FFI panics."""
    if load_rust() is None:
        pytest.skip("normet_rust extension not available")

    # 1. Explicit depth-220 alternating fixed/resampled chain
    depth = 220
    n_nodes = 2 * depth + 1
    left = np.full(n_nodes, -1, dtype=np.int32)
    right = np.full(n_nodes, -1, dtype=np.int32)
    feature = np.zeros(n_nodes, dtype=np.int32)
    threshold = np.zeros(n_nodes, dtype=np.float64)
    default_left = np.ones(n_nodes, dtype=np.uint8)
    cat_mask = np.zeros(n_nodes, dtype=np.uint64)
    value = np.zeros(n_nodes, dtype=np.float64)

    for d in range(depth):
        u = 2 * d
        left[u] = 2 * d + 1
        right[u] = 2 * d + 2
        feature[u] = d % 2
        threshold[u] = float(d)
        value[2 * d + 1] = float(d + 1)
    value[2 * depth] = 500.0

    ens = CompiledTreeEnsemble(
        left=left,
        right=right,
        feature=feature,
        threshold=threshold,
        default_left=default_left,
        cat_mask=cat_mask,
        value=value,
        tree_roots=np.array([0], dtype=np.int64),
        tree_ends=np.array([n_nodes], dtype=np.int64),
        base_offset=1.5,
        feature_names=("date_unix", "ws"),
    )
    x_mat = np.array([[40.0, 0.0], [150.0, 0.0], [260.0, 0.0]], dtype=np.float64)
    w_mat = np.array([[0.0, 20.0], [0.0, 95.0], [0.0, 175.0], [0.0, 240.0]], dtype=np.float64)
    is_res = np.array([0, 1], dtype=np.uint8)

    exact = rust_exact_normalise(ens, x_mat, w_mat, is_res)
    assert exact is not None and exact.shape == (3,)
    assert np.all(np.isfinite(exact))

    masks = np.array([[0, 1], [1, 0], [1, 1]], dtype=np.uint8)
    multi = rust_exact_normalise_multi(ens, x_mat, w_mat, masks)
    assert multi is not None
    np.testing.assert_array_equal(multi[0], exact)

    roll = rust_exact_rolling(
        ens,
        x_mat,
        w_mat,
        is_res,
        np.array([0, 1], dtype=np.int64),
        np.array([3, 4], dtype=np.int64),
    )
    assert roll is not None and roll.shape == (3, 2)

    # 2. Unpruned scikit-learn RandomForestRegressor naturally exceeding depth 128
    from sklearn.ensemble import RandomForestRegressor

    n = 150
    du = np.arange(n, dtype=float)
    ws = np.ones(n, dtype=float)
    ws[-4:] = [1.0, 10.0, 1.0, 10.0]
    y = np.where(du % 2 == 0, du, -du) + 50.0 * ws
    df = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="h"),
            "value": y,
            "date_unix": du,
            "ws": ws,
        }
    )
    rf = RandomForestRegressor(n_estimators=4, max_depth=None, bootstrap=False, random_state=0).fit(
        df[["date_unix", "ws"]], y
    )
    assert max(est.get_depth() for est in rf.estimators_) > 130
    rf_ens = extract_tree_ensemble(rf)
    assert rf_ens is not None
    x_rf = rf_ens.prepare_matrix(df)
    assert x_rf is not None
    out_rf = rust_exact_normalise(rf_ens, x_rf, x_rf, np.array([0, 1], dtype=np.uint8))
    assert out_rf is not None and np.all(np.isfinite(out_rf))


def test_n2_block_hours_preserves_conditional_k_and_unbiased_control_variates() -> None:
    """N2: block_hours > 1 draws block starts from conditional_k neighbours with exact CV mean."""
    rng = np.random.default_rng(202)
    n = 400
    is_winter = np.arange(n) < 100
    t2m = np.where(is_winter, -5.0 + rng.normal(0.0, 0.4, n), 20.0 + rng.normal(0.0, 0.8, n))
    blh = np.where(is_winter, 150.0 + rng.normal(0.0, 15.0, n), 1150.0 + rng.normal(0.0, 60.0, n))
    df = pd.DataFrame(
        {
            "date": pd.date_range("2022-01-01", periods=n, freq="h"),
            "value": 50.0 + 0.04 * blh + 0.5 * t2m,
            "blh": blh,
            "t2m": t2m,
        }
    )

    class _WinterModel:
        backend = "flaml"
        feature_names_in_ = np.array(["blh", "t2m"])

        def predict(self, x: pd.DataFrame) -> np.ndarray:
            return 50.0 + 0.04 * x["blh"].to_numpy(float) + 0.5 * x["t2m"].to_numpy(float)

    res_knn = normalise(
        df,
        _WinterModel(),
        covariates=["blh", "t2m"],
        variables_resample=["blh"],
        conditional_k=30,
        n_samples=80,
        method="mc",
        seed=7,
        n_cores=1,
    )
    res_knn_blk = normalise(
        df,
        _WinterModel(),
        covariates=["blh", "t2m"],
        variables_resample=["blh"],
        conditional_k=30,
        block_hours=8,
        n_samples=80,
        method="mc",
        seed=7,
        n_cores=1,
    )
    res_knn_blk_cv = normalise(
        df,
        _WinterModel(),
        covariates=["blh", "t2m"],
        variables_resample=["blh"],
        conditional_k=30,
        block_hours=8,
        control_variates=True,
        n_samples=80,
        method="mc",
        seed=7,
        n_cores=1,
    )
    w_knn = float(res_knn["normalised"].iloc[:80].mean())
    w_blk = float(res_knn_blk["normalised"].iloc[:80].mean())
    w_blk_cv = float(res_knn_blk_cv["normalised"].iloc[:80].mean())
    # True winter conditional expectation is ~50 + 6 - 2.5 = 53.5 (unconditional pool would be ~83.5)
    assert abs(w_knn - 53.5) < 1.5
    assert abs(w_blk - w_knn) < 2.5
    assert abs(w_blk_cv - w_blk) < 1.5

    # Circular block bootstrap visits boundary indices with exact uniform expectation 1/n_pool
    n_pool = 20
    counts = np.zeros(n_pool, dtype=np.int64)
    for s in range(1, 2001):
        idx = _draw_rows_block(0, s, n_pool, 20, block_hours=8)
        counts += np.bincount(idx, minlength=n_pool)
    freq = counts / float(counts.sum())
    np.testing.assert_allclose(freq, 1.0 / n_pool, atol=0.01)


def test_n3_control_variates_preserve_counterfactual_quantile_spread() -> None:
    """N3: control_variates=True shifts quantile centres without collapsing weather spread."""
    rng = np.random.default_rng(303)
    n = 240
    ws = rng.uniform(0.0, 20.0, n)
    t2m = rng.normal(15.0, 6.0, n)
    df = pd.DataFrame(
        {
            "date": pd.date_range("2022-05-01", periods=n, freq="h"),
            "value": 30.0 + 3.0 * ws - 1.5 * t2m,
            "ws": ws,
            "t2m": t2m,
        }
    )

    class _LinearWeatherModel:
        backend = "flaml"
        feature_names_in_ = np.array(["ws", "t2m"])

        def predict(self, x: pd.DataFrame) -> np.ndarray:
            return 30.0 + 3.0 * x["ws"].to_numpy(float) - 1.5 * x["t2m"].to_numpy(float)

    common = dict(
        df=df,
        model=_LinearWeatherModel(),
        covariates=["ws", "t2m"],
        variables_resample=["ws", "t2m"],
        return_quantiles=(0.05, 0.5, 0.95),
        n_samples=120,
        method="mc",
        seed=42,
        n_cores=1,
    )
    q_no_cv = normalise(**common, control_variates=False)
    q_cv_bat = normalise(**common, control_variates=True, batch_size=25)
    q_cv_vec = normalise(**common, control_variates=True, batch_size=0)
    q_cv_mem = normalise(**common, control_variates=True, memory_save=True)

    spread_raw = float((q_no_cv["q950"] - q_no_cv["q050"]).mean())
    spread_cv = float((q_cv_bat["q950"] - q_cv_bat["q050"]).mean())
    assert spread_raw > 40.0
    assert spread_cv == pytest.approx(spread_raw, rel=1e-12)
    pd.testing.assert_frame_equal(q_cv_bat, q_cv_vec)
    pd.testing.assert_frame_equal(q_cv_bat, q_cv_mem)


def test_n4_dml_oof_unbiased_annual_calendar_invariance_band_and_harmonics() -> None:
    """N4a-d: strict OOF metrics, annual calendar invariance, discretisation_band, and harmonic cap."""
    pytest.importorskip("lightgbm")
    rng = np.random.default_rng(404)

    # N4a: Pure white noise independent of ws -> OOF R2 must not be inflated to ~0.47
    n_wn = 160
    df_wn = pd.DataFrame(
        {
            "date": pd.date_range("2021-01-01", periods=n_wn, freq="D"),
            "value": 25.0 + rng.normal(0.0, 2.0, n_wn),
            "ws": rng.normal(4.0, 1.2, n_wn),
        }
    )
    for part in ("robinson", "time"):
        res_wn = dml_normalise(
            df_wn,
            target="value",
            covariates=["ws"],
            backend="lightgbm",
            model_config=_fast_lgb(),
            partialling=part,
            cutoff_days=14.0,
            n_splits=4,
            embargo=3,
            return_discretisation_band=True,
            method="quantized",
            n_strata=20,
            seed=11,
            n_cores=1,
        )
        r2_all = float(res_wn.oof_metrics.loc[res_wn.oof_metrics["fold"] == "all", "R2"].iloc[0])
        assert r2_all < 0.12, (
            f"partialling={part} leaked in-sample basis into oof_metrics: R2={r2_all}"
        )
        # N4c: discretisation_band forwarded into output frame
        assert "discretisation_band" in res_wn.normalised.columns

    # N4b: 1-year record invariance to redundant annual cyclical calendar covariates + string _numeric_matrix
    n_1y = 365
    dates_1y = pd.date_range("2022-01-01", periods=n_1y, freq="D")
    u = np.linspace(0.0, 1.0, n_1y)
    ws_1y = 4.0 + 1.5 * np.cos(2.0 * np.pi * u) + rng.normal(0.0, 0.8, n_1y)
    y_1y = 40.0 - 12.0 * u + 3.0 * ws_1y + rng.normal(0.0, 0.5, n_1y)
    df_1y = pd.DataFrame(
        {
            "date": dates_1y,
            "value": y_1y,
            "ws": ws_1y,
            "dayofyear": dates_1y.dayofyear,
            "doy_sin": np.sin(2.0 * np.pi * dates_1y.dayofyear / 365.25),
            "doy_cos": np.cos(2.0 * np.pi * dates_1y.dayofyear / 365.25),
        }
    )
    r_clean = dml_normalise(
        df_1y,
        target="value",
        covariates=["ws"],
        backend="lightgbm",
        model_config=_fast_lgb(),
        cutoff_days=45.0,
        n_splits=4,
        embargo=5,
        seed=21,
        n_cores=1,
    )
    r_doy = dml_normalise(
        df_1y,
        target="value",
        covariates=["ws", "dayofyear", "doy_sin", "doy_cos"],
        variables_resample=["ws"],
        backend="lightgbm",
        model_config=_fast_lgb(),
        cutoff_days=45.0,
        n_splits=4,
        embargo=5,
        seed=21,
        n_cores=1,
    )
    np.testing.assert_allclose(
        r_clean.normalised["normalised"].to_numpy(),
        r_doy.normalised["normalised"].to_numpy(),
        rtol=1e-10,
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mat_cat = _numeric_matrix(
            pd.DataFrame({"num": [1.0, np.nan, 3.0], "cat": ["N", "S", "N"]}),
            ["num", "cat"],
        )
    assert not any("All-NaN slice" in str(w.message) for w in caught)
    assert mat_cat.shape == (3, 2) and np.isfinite(mat_cat).all()

    # N4d: 10-year daily record gets ~243 harmonics (30-day cutoff), and warns when capped by len//8
    dates_10y = pd.date_range("2014-01-01", periods=3652, freq="D")
    _, k_10y = _build_dml_basis(
        dates_10y,
        t0=dates_10y[0],
        span_seconds=float((dates_10y[-1] - dates_10y[0]).total_seconds()),
        cutoff_days=30.0,
        n_harmonics=None,
    )
    assert k_10y >= 240

    dates_short = pd.date_range("2023-01-01", periods=80, freq="D")
    with pytest.warns(RuntimeWarning, match="harmonic count capped"):
        _, k_short = _build_dml_basis(
            dates_short,
            t0=dates_short[0],
            span_seconds=float((dates_short[-1] - dates_short[0]).total_seconds()),
            cutoff_days=2.0,
            n_harmonics=None,
        )
    assert k_short == 10


def test_n5_n6_fast_quadrature_within_stratum_band_and_tail_quantile_ordering() -> None:
    """N5 & N6: short-query discretisation_band is local O(K^-3/2), and q000 <= normalised <= q1000."""
    pytest.importorskip("lightgbm")
    from lightgbm import LGBMRegressor

    from normet.backends.lgb_backend import LgbModel

    # N5: Short 10-row query against 400-row pool (anchors skipped by budget)
    rng = np.random.default_rng(505)
    n_p = 400
    du_p = np.arange(n_p, dtype=float)
    ws_p = rng.gamma(2.0, 2.0, n_p)
    y_p = 15.0 + 0.01 * du_p + 2.5 * ws_p
    df_p = pd.DataFrame(
        {
            "date": pd.date_range("2022-01-01", periods=n_p, freq="h"),
            "value": y_p,
            "date_unix": du_p,
            "ws": ws_p,
        }
    )
    bst_p = LGBMRegressor(n_estimators=25, num_leaves=15, random_state=0, verbose=-1).fit(
        df_p[["date_unix", "ws"]], y_p
    )
    mdl_p = LgbModel(bst_p._Booster, ["date_unix", "ws"])
    res_short = normalise(
        df_p.iloc[:10],
        mdl_p,
        covariates=["date_unix", "ws"],
        variables_resample=["ws"],
        resample_df=df_p,
        method="quantized",
        n_strata=80,
        return_discretisation_band=True,
    )
    assert float(res_short["discretisation_band"].mean()) < 0.05

    # N6: 10,000-row pool with top-0.1% (10-hour) extreme spike
    n10k = 10_000
    du10k = np.arange(n10k, dtype=float)
    ws10k = np.where(np.arange(n10k) >= 9990, 100.0, 1.0)
    y10k = np.where(ws10k > 50.0, 5000.0, 10.0 + 0.001 * du10k)
    df10k = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n10k, freq="h"),
            "value": y10k,
            "date_unix": du10k,
            "ws": ws10k,
        }
    )
    bst10k = LGBMRegressor(
        n_estimators=30, min_child_samples=5, num_leaves=15, random_state=0, verbose=-1
    ).fit(df10k[["date_unix", "ws"]], y10k)
    lgb10k = LgbModel(bst10k._Booster, ["date_unix", "ws"])
    res_q = normalise(
        df10k.iloc[:100],
        lgb10k,
        covariates=["date_unix", "ws"],
        variables_resample=["ws"],
        resample_df=df10k,
        method="quantized",
        n_strata=160,
        n_anchors=4,
        return_quantiles=(0.0, 0.5, 1.0),
    )
    assert (res_q["q000"] <= res_q["normalised"] + 1e-9).all()
    assert (res_q["normalised"] <= res_q["q1000"] + 1e-9).all()


def test_n7_normalise_auto_caps_max_samples_keeps_columns_and_balanced_cycles() -> None:
    """N7: normalise_auto obeys max_samples, forwards paired & quantiles, and preserves balanced cycles."""
    rng = np.random.default_rng(707)
    n = 60
    df = pd.DataFrame(
        {
            "date": pd.date_range("2023-06-01", periods=n, freq="h"),
            "value": rng.uniform(10.0, 40.0, n),
            "ws": rng.uniform(1.0, 10.0, n),
        }
    )

    class _LinStub:
        backend = "flaml"
        feature_names_in_ = np.array(["ws"])

        def predict(self, x: pd.DataFrame) -> np.ndarray:
            return 12.0 + 2.5 * x["ws"].to_numpy(float)

    with pytest.warns(UserWarning, match="without strict convergence"):
        out = normalise_auto(
            df,
            _LinStub(),
            covariates=["ws"],
            variables_resample=["ws"],
            convergence_tol="0.00001%",
            batch_size=80,
            max_samples=120,
            paired=True,
            return_quantiles=(0.1, 0.9),
            return_mc_se=True,
            verbose=False,
            n_cores=1,
        )
    assert out["best_n"] == 120
    assert {
        "date",
        "observed",
        "normalised",
        "mc_se",
        "q100",
        "q900",
        "factual",
        "weather_effect",
        "paired",
    } <= set(out["res"].columns)

    # Full-pool multiple (max_samples=60 == len(df)) with sampling="balanced" has zero seed variance
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        b1 = normalise_auto(
            df,
            _LinStub(),
            covariates=["ws"],
            variables_resample=["ws"],
            convergence_tol="0.00001%",
            batch_size=25,
            max_samples=60,
            sampling="balanced",
            seed=11,
            verbose=False,
            n_cores=1,
        )["res"]["normalised"].to_numpy()
        b2 = normalise_auto(
            df,
            _LinStub(),
            covariates=["ws"],
            variables_resample=["ws"],
            convergence_tol="0.00001%",
            batch_size=20,
            max_samples=60,
            sampling="balanced",
            seed=99,
            verbose=False,
            n_cores=1,
        )["res"]["normalised"].to_numpy()
    np.testing.assert_allclose(b1, b2, rtol=1e-12, atol=1e-12)


def test_n8_uncertainty_duplicate_dates_world_model_crn_and_bootstrap_train() -> None:
    """N8: duplicate timestamps align cleanly, SeparableWorldModel uses CRN, bootstrap_train works."""
    from normet.world_model import WorldModelConfig, fit_world_model

    rng = np.random.default_rng(808)
    n = 80
    ws = rng.normal(5.0, 1.5, n)
    ws_centered = ws - float(np.mean(ws))
    df = pd.DataFrame(
        {
            "date": pd.date_range("2023-03-01", periods=n, freq="h"),
            "value": 30.0 + 2.0 * ws_centered + rng.normal(0.0, 0.5, n),
            "ws": ws,
        }
    )

    # 1. Opposite-slope linear SeparableWorldModels -> ~100% model x weather interaction under CRN
    cfg_lin = WorldModelConfig(ar_persistence=False, fixed_gamma=1.0, seed=1)
    wm_pos = fit_world_model(
        df.assign(value=30.0 + 3.0 * ws_centered), "value", ["ws"], config=cfg_lin
    )
    wm_neg = fit_world_model(
        df.assign(value=30.0 - 3.0 * ws_centered), "value", ["ws"], config=cfg_lin
    )
    m_pos = _met_matrix(df, wm_pos, ["ws"], ["ws"], df, 30, 7)
    m_neg = _met_matrix(df, wm_neg, ["ws"], ["ws"], df, 30, 7)
    _, _, vi, vt = _decompose(np.stack([m_pos, m_neg], axis=0))
    inter_share = float(np.median(vi / np.maximum(vt, 1e-12)))
    assert inter_share > 0.98

    # 2. Duplicate timestamps + deterministic seed-invariant backend with bootstrap_train=True
    class _OlsModel:
        backend = "_ols_det_n8"

        def __init__(self, a: float, b: float) -> None:
            self.a, self.b = a, b
            self.feature_names_in_ = np.array(["ws"])

        def predict(self, x: pd.DataFrame) -> np.ndarray:
            return self.a + self.b * x["ws"].to_numpy(float)

    class _OlsBackend:
        name = "_ols_det_n8"

        def train(self, df_in: pd.DataFrame, target: str = "value", **kw: object) -> _OlsModel:
            tr = df_in[df_in["set"] == "training"] if "set" in df_in.columns else df_in
            w = tr["ws"].to_numpy(float)
            y = tr[target].to_numpy(float)
            b, a = np.polyfit(w, y, 1)
            return _OlsModel(float(a), float(b))

        def save(self, model: object, path: str = ".", filename: str = "m.pkl") -> str:
            return path

        def load(self, path: str = ".", filename: str | None = None) -> object:
            raise NotImplementedError

    backend_registry._backends["_ols_det_n8"] = _OlsBackend()
    try:
        df_dup = pd.concat([df, df.iloc[:5]], ignore_index=True)
        unc_fixed = decompose_uncertainty(
            df_dup,
            "value",
            backend="_ols_det_n8",
            covariates=["ws"],
            n_models=4,
            n_samples=12,
            estimate="paired",
            bootstrap_train=False,
            n_cores=1,
        )
        assert len(unc_fixed.index) == n
        assert float(np.max(unc_fixed.var_model)) == pytest.approx(0.0, abs=1e-12)

        unc_boot = decompose_uncertainty(
            df_dup,
            "value",
            backend="_ols_det_n8",
            covariates=["ws"],
            n_models=5,
            n_samples=12,
            bootstrap_train=True,
            n_cores=1,
        )
        assert len(unc_boot.index) == n
        assert float(np.median(unc_boot.var_model)) > 0.0
    finally:
        backend_registry._backends.pop("_ols_det_n8", None)


def test_n9_rolling_rust_geometric_nonneg_clamp_and_prelogged_contract() -> None:
    """N9: rolling Rust geometric path clamps at 0.0 and accepts pre-logged build_model df_prep."""
    pytest.importorskip("lightgbm")
    from lightgbm import LGBMRegressor

    from normet.backends.lgb_backend import LgbModel

    # 1. Negative log-scale leaf prediction clamped to 0.0 on both Rust and Python rolling paths
    n = 120
    du = np.arange(n, dtype=float)
    ws = np.where(du >= 100, 50.0, 1.0)
    df_neg = pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=n, freq="D"),
            "value": np.full(n, 0.01),
            "date_unix": du,
            "ws": ws,
        }
    )
    bst = LGBMRegressor(
        n_estimators=15, learning_rate=0.3, min_child_samples=5, random_state=0, verbose=-1
    ).fit(df_neg[["date_unix", "ws"]], np.where(ws > 10.0, -0.08, -0.02))
    mdl_neg = LgbModel(bst._Booster, ["date_unix", "ws"])

    r_fast = rolling(
        df_neg,
        mdl_neg,
        covariates=["date_unix", "ws"],
        window_days=30,
        rolling_every=15,
        log_transform=True,
        back_transform="geometric",
    )
    r_py = rolling(
        df_neg,
        mdl_neg,
        covariates=["date_unix", "ws"],
        window_days=30,
        rolling_every=15,
        log_transform=True,
        back_transform="geometric",
        block_hours=1,
    )
    wcols = window_columns(r_fast)
    assert float(np.nanmin(r_fast[wcols].to_numpy())) >= 0.0
    np.testing.assert_allclose(r_fast[wcols].to_numpy(), r_py[wcols].to_numpy(), atol=1e-12)

    # 2. Pre-logged df_prep from build_model(..., log_transform=True) is not double-logged
    rng = np.random.default_rng(909)
    df_raw = pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=90, freq="D"),
            "value": 15.0 + 4.0 * rng.uniform(0.0, 3.0, 90),
            "ws": rng.uniform(0.0, 3.0, 90),
        }
    )
    df_prep, mdl = nm.build_model(
        df_raw,
        target="value",
        backend="lightgbm",
        covariates=["ws"],
        model_config=_fast_lgb(),
        log_transform=True,
        seed=9,
        n_cores=1,
    )
    n_res = normalise(df_prep, mdl, covariates=["ws"], log_transform=True)
    r_res = rolling(
        df_prep,
        mdl,
        covariates=["ws"],
        window_days=30,
        rolling_every=15,
        log_transform=True,
        paired=True,
    )
    np.testing.assert_allclose(
        r_res["observed"].to_numpy(), n_res["observed"].to_numpy(), rtol=1e-12
    )


@pytest.mark.parametrize("use_rust", [True, False])
def test_knn_ties_draw_on_the_whole_pool(use_rust: bool, monkeypatch) -> None:
    """Matching on hour leaves ~120 tied rows per query; k=12 must not take only the earliest."""
    import normet.core.rust_accel as rust_accel
    from normet.analysis._resampling import _build_knn_indices

    if use_rust and rust_accel.load_rust() is None:
        pytest.skip("native kernels are not built")
    if not use_rust:
        monkeypatch.setattr(rust_accel, "load_rust", lambda: None)
    idx = pd.date_range("2024-01-01", periods=24 * 120, freq="h")
    df = pd.DataFrame({"hour": idx.hour.astype(float)}, index=idx)
    nbr, counts = _build_knn_indices(df, df, ["hour"], 12)
    assert counts is None and nbr.shape == (len(df), 12)
    # still exact matches, still distinct rows, and the same answer each time
    assert (df["hour"].to_numpy()[nbr] == df["hour"].to_numpy()[:, None]).all()
    assert all(len(set(row)) == 12 for row in nbr[:200])
    np.testing.assert_array_equal(nbr, _build_knn_indices(df, df, ["hour"], 12)[0])
    # every part of the record is used about equally
    share = np.bincount(nbr.ravel() * 4 // len(df), minlength=4) / nbr.size
    np.testing.assert_allclose(share, 0.25, atol=0.05)


def test_knn_without_repeated_rows_is_unchanged() -> None:
    from normet.analysis._resampling import _spread_knn_ties

    z = np.random.default_rng(0).normal(size=(50, 2))
    out_df, out_pool = _spread_knn_ties(z[:10], z)
    assert out_df.shape == (10, 2) and out_pool is z
