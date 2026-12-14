"""Internal callers pick the compiled kernels on their own, with unchanged numbers."""

from __future__ import annotations

import importlib
import sys

import numpy as np
import pandas as pd
import pytest

from normet.core.rust_accel import load_rust

importlib.import_module("normet.analysis.trend")
importlib.import_module("normet.analysis.decomposition")
T = sys.modules["normet.analysis.trend"]

pytestmark = pytest.mark.skipif(load_rust() is None, reason="normet_rust extension not built")


def _python_only(monkeypatch):
    monkeypatch.setattr(T, "_auto_backend", lambda: "python")


def test_rust_core_resolves_the_in_package_build():
    from normet.utils._rust import rust_core

    assert rust_core() is load_rust()


def test_safe_theil_sen_is_bit_identical(monkeypatch):
    from normet.analysis.mediation import _safe_theil_sen_per_year

    rng = np.random.default_rng(1)
    idx = pd.date_range("2022-01-01", periods=6000, freq="h")  # above the large-n switch
    s = pd.Series(np.cumsum(rng.normal(size=idx.size)) * 0.05 + rng.normal(size=idx.size), idx)
    fast = _safe_theil_sen_per_year(s)
    _python_only(monkeypatch)
    assert _safe_theil_sen_per_year(s) == fast


def test_trend_break_segments_are_bit_identical(monkeypatch):
    rng = np.random.default_rng(2)
    n = 900
    idx = pd.date_range("2020-01-01", periods=n, freq="D")
    y = np.where(np.arange(n) < 450, 0.02 * np.arange(n), 9.0 - 0.03 * (np.arange(n) - 450))
    s = pd.Series(y + rng.normal(0, 0.5, n), idx)
    fast = T.detect_trend_breaks(s, max_segments=3, n_bootstrap=50)
    assert len(fast.segments) >= 2, "the planted break should split the record"
    _python_only(monkeypatch)
    ref = T.detect_trend_breaks(s, max_segments=3, n_bootstrap=50)
    got = [(g.slope, g.ci_low, g.ci_high) for g in fast.segments]
    want = [(r.slope, r.ci_low, r.ci_high) for r in ref.segments]
    assert got == want


@pytest.fixture(scope="module")
def decomposition_case():
    import normet as nm

    bench = nm.make_synthetic_benchmark("F1_additive", n_days=60)
    met = bench.met_covariates[:6]  # 6 players -> 64 coalitions (the batched path)
    covs = [*met, "date_unix", "day_julian", "weekday", "hour"]
    dfp = nm.prepare_data(bench.df, bench.target, covs, split_method="random")
    model = nm.train_model(
        dfp,
        target=bench.target,
        backend="lightgbm",
        covariates=covs,
        model_config={"n_trials": 1, "cv_folds": 2},
    )
    return dfp, model, covs


def _frames_bitwise_equal(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    if not a.columns.equals(b.columns) or not a.index.equals(b.index):
        return False
    for c in a.columns:
        x, y = a[c].to_numpy(), b[c].to_numpy()
        if x.dtype.kind == "f":
            if not np.array_equal(x.view(np.int64), y.astype(float).view(np.int64)):
                return False
        elif not np.array_equal(x, y):
            return False
    return True


@pytest.mark.parametrize("attribution", ["sequential", "shapley"])
def test_batched_coalitions_match_per_mask_decom_met(monkeypatch, decomposition_case, attribution):
    import normet as nm

    D = sys.modules["normet.analysis.decomposition"]
    dfp, model, covs = decomposition_case
    fast = nm.decom_met(dfp, model, covariates=covs, attribution=attribution)
    monkeypatch.setattr(D, "_prefetch_coalitions", lambda *a, **k: {})
    ref = nm.decom_met(dfp, model, covariates=covs, attribution=attribution)
    assert _frames_bitwise_equal(fast, ref)


def test_batched_coalitions_match_per_mask_shapley_interactions(monkeypatch, decomposition_case):
    import normet as nm

    D = sys.modules["normet.analysis.decomposition"]
    dfp, model, covs = decomposition_case
    calls: list[int] = []
    real = D._prefetch_coalitions

    def counting(*a, **k):
        out = real(*a, **k)
        calls.append(len(out))
        return out

    monkeypatch.setattr(D, "_prefetch_coalitions", counting)
    fast = nm.shapley_interactions(dfp, model, covariates=covs)
    assert calls == [64]
    monkeypatch.setattr(D, "_prefetch_coalitions", lambda *a, **k: {})
    ref = nm.shapley_interactions(dfp, model, covariates=covs)
    for field in ("decomposition", "main_effects", "pairwise", "mean_matrix", "std_matrix"):
        assert _frames_bitwise_equal(getattr(fast, field), getattr(ref, field)), field


def test_planned_coalitions_cover_what_attribution_visits():
    D = sys.modules["normet.analysis.decomposition"]
    assert D._planned_coalitions(3, "sequential", None) == [
        frozenset(),
        frozenset({0}),
        frozenset({0, 1}),
        frozenset({0, 1, 2}),
    ]
    full = D._planned_coalitions(4, "shapley", None)
    assert len(full) == 16 and set(full) == {
        frozenset(i for i in range(4) if m >> i & 1) for m in range(16)
    }
    assert D._planned_coalitions(10, "shapley", 4) == []  # sampled orders: not known upfront


@pytest.mark.parametrize(
    "params,supported",
    [
        ({}, True),
        ({"boosting": "dart"}, True),
        ({"linear_tree": True}, False),
        ({"boosting": "rf", "bagging_fraction": 0.7, "bagging_freq": 1}, False),
    ],
    ids=["gbdt", "dart", "linear_tree", "rf"],
)
def test_extractor_supports_only_sum_of_leaves_boosters(params, supported):
    lgb = pytest.importorskip("lightgbm")
    from normet.core.rust_accel import _extract_lgb_booster

    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 4))
    y = X @ np.array([1.0, -2.0, 0.5, 0.0]) + rng.normal(size=600)
    bst = lgb.train(
        {"objective": "regression", "verbose": -1, **params}, lgb.Dataset(X, y), num_boost_round=15
    )
    ens = _extract_lgb_booster(bst, [f"Column_{i}" for i in range(4)], native_nan=True)
    assert (ens is not None) is supported
    if ens is not None:
        rs = load_rust()
        got = np.asarray(
            rs.batch_tree_predict(
                ens.left,
                ens.right,
                ens.feature,
                ens.threshold,
                ens.default_left,
                ens.cat_mask,
                ens.value,
                ens.tree_roots,
                ens.tree_ends,
                ens.base_offset,
                np.ascontiguousarray(X),
            )
        )
        np.testing.assert_array_equal(got, bst.predict(X))


def test_flaml_lightgbm_models_extract_with_lightgbm_encoding():
    pytest.importorskip("flaml")
    import normet as nm
    from normet.core.rust_accel import extract_tree_ensemble, rust_tree_predict

    bench = nm.make_synthetic_benchmark("F1_additive", n_days=40)
    covs = [*bench.met_covariates[:4], "date_unix", "day_julian", "weekday", "hour"]
    dfp = nm.prepare_data(bench.df, bench.target, covs, split_method="random")
    model = nm.train_model(
        dfp,
        target=bench.target,
        backend="flaml",
        covariates=covs,
        model_config={"time_budget": 5, "estimator_list": ["lgbm"]},
    )
    ens = extract_tree_ensemble(model)
    assert ens is not None, "FLAML's LightGBM must not be silently 'unsupported'"
    assert ens.reference_predict is not None

    def reference(frame):
        return np.asarray(model.predict(frame), dtype=float)

    got = rust_tree_predict(model, dfp, reference)
    assert got is not None
    np.testing.assert_array_equal(got, reference(dfp))
    unseen = dfp.copy()
    unseen["weekday"] = unseen["weekday"].cat.add_categories([8])
    unseen.loc[unseen.index[::5], "weekday"] = 8
    X = ens.prepare_matrix(unseen)
    assert X is not None
    np.testing.assert_array_equal(rust_tree_predict(model, unseen, reference), reference(unseen))
    # Where the encoding check cannot vouch for a frame, every Rust path declines.
    odd = dfp.copy()
    odd.loc[odd.index[::11], covs[0]] = np.inf
    X_odd = ens.prepare_matrix(odd)
    if X_odd is not None:
        np.testing.assert_array_equal(rust_tree_predict(model, odd, reference), reference(odd))


def test_ml_predict_rust_path_matches_lightgbm(monkeypatch, decomposition_case):
    P = importlib.import_module("normet.model.predict")
    dfp, model, _ = decomposition_case
    big = pd.concat([dfp] * 2, ignore_index=True)
    assert len(big) >= P._RUST_PREDICT_MIN_ROWS
    calls: list[bool] = []
    RA = importlib.import_module("normet.core.rust_accel")
    real = RA.rust_tree_predict

    def spy(*a, **k):
        out = real(*a, **k)
        calls.append(out is not None)
        return out

    monkeypatch.setattr(RA, "rust_tree_predict", spy)
    fast = P.ml_predict(model, big)
    assert calls == [True]
    monkeypatch.setattr(P, "_RUST_PREDICT_MIN_ROWS", 10**12)
    np.testing.assert_array_equal(fast, P.ml_predict(model, big))
