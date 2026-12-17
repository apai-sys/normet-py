"""Regression invariants for the 2026-12-16 normalisation review."""

from importlib import import_module
from itertools import product
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor

from normet.analysis.uncertainty import UncDecomposition, _decompose
from normet.core.rust_accel import extract_tree_ensemble, rust_exact_normalise

nm = import_module("normet.analysis.normalise")


def held_out_prediction(mode, shift):
    rng = np.random.default_rng(17)
    df = pd.DataFrame(
        dict(
            date=pd.date_range("2020", periods=240),
            w=rng.normal(size=240),
            value=rng.normal(size=240),
        )
    )
    df.loc[:59, "value"] += shift
    original = nm._fold_stat_row
    preds = []

    def record(fact, obs, fold, *args):
        if fold == 0:
            preds.append(fact.copy())
        return original(fact, obs, fold, *args)

    with patch.object(nm, "_fold_stat_row", record):
        nm.dml_normalise(
            df,
            covariates=["w"],
            n_splits=4,
            embargo=2,
            partialling=mode,
            n_harmonics=6,
            n_cores=1,
            seed=13,
            model_config=dict(n_trials=1, cv_folds=2, n_estimators=35, num_leaves=15),
        )
    return preds[0]


@pytest.mark.parametrize("mode", ["time", "robinson"])
def test_outer_fold_label_invariance(mode):
    pytest.importorskip("lightgbm")
    np.testing.assert_allclose(
        held_out_prediction(mode, 0.0), held_out_prediction(mode, 10.0), atol=1e-12, rtol=0
    )


def test_forest_boundary():
    model = RandomForestRegressor(n_estimators=1, bootstrap=False, random_state=1)
    model.fit(pd.DataFrame({"w": [0.0, 2.0]}), [0.0, 10.0])
    x = pd.DataFrame({"w": [1.0 + 1e-8]})
    ens = extract_tree_ensemble(model)
    mat = ens.prepare_matrix(x)
    got = rust_exact_normalise(ens, mat, mat, np.ones(1, dtype=np.uint8))
    if got is None:
        pytest.skip("optional Rust extension unavailable")
    np.testing.assert_array_equal(got, model.predict(x))


def test_quadrature():
    df = pd.DataFrame(
        dict(date=pd.date_range("2020", periods=100), value=0.0, w=np.r_[np.zeros(99), 1.0])
    )

    def predict(model, frame, **kwargs):
        return np.log(101.0) * frame["w"].to_numpy()

    with patch.object(nm, "ml_predict", predict):
        out = nm.normalise(
            df,
            object(),
            covariates=["w"],
            method="fast",
            n_anchors=0,
            n_strata=2,
            log_transform=True,
            back_transform="arithmetic",
            return_quantiles=[0.0, 1.0],
            return_discretisation_band=True,
            verbose=False,
        )
        np.testing.assert_allclose(out.normalised, 1.0)
        np.testing.assert_allclose(out.q1000, 100.0)


def test_hidden_peak():
    df = pd.DataFrame(
        dict(
            date=pd.date_range("2020", periods=100),
            value=0.0,
            x=np.r_[np.zeros(99), 1.0],
            w=np.r_[np.zeros(99), 100.0],
        )
    )

    def predict(model, frame, **kwargs):
        return (frame["w"] * frame["x"]).to_numpy()

    with patch.object(nm, "ml_predict", predict):
        out = nm.normalise(
            df,
            object(),
            covariates=["x", "w"],
            variables_resample=["w"],
            method="fast",
            n_strata=2,
            return_discretisation_band=True,
            verbose=False,
        )
        assert abs(out.normalised.iloc[-1] - 1.0) <= out.discretisation_band.iloc[-1] + 1e-12


def _auto(**options):
    df = pd.DataFrame(dict(date=pd.date_range("2020", periods=20), value=0.0, w=np.arange(20.0)))

    def predict(model, frame, **kwargs):
        return frame["w"].to_numpy()

    with patch.object(nm, "ml_predict", predict):

        def run(**kwargs):
            return nm.normalise_auto(
                df,
                object(),
                covariates=["w"],
                n_cores=1,
                batch_size=5,
                max_samples=20,
                stability_streak=4,
                seed=7,
                return_mc_se=True,
                verbose=False,
                **kwargs,
            )["res"]

        with pytest.warns(UserWarning, match="max_samples"):
            return run(**options)


def test_balanced_complete_cycle():
    b = _auto(sampling="balanced")
    np.testing.assert_allclose(b.normalised, 9.5)
    np.testing.assert_array_equal(b.mc_se, 0.0)


def test_quantiles_leave_auto_control_estimate_unchanged():
    a = _auto(control_variates=True)
    q = _auto(control_variates=True, return_quantiles=[0.5])
    pd.testing.assert_frame_equal(a, q[a.columns])


def test_unbiased_ems():

    # All 16 equiprobable tables, pure iid interaction of variance 1.
    z = np.array(list(product([-1.0, 1.0], repeat=4))).T.reshape(2, 2, 16)
    parts = UncDecomposition(*_decompose(z), pd.RangeIndex(16), "value", 2, 2, 0)
    np.testing.assert_allclose(
        [a.mean() for a in parts._ems_components()], [0.0, 0.0, 0.5], atol=1e-14
    )


def test_inner_embargo_and_dictionary_use_training_groups():
    dates = pd.date_range("2021", periods=100).repeat(3)
    splits = nm._nuisance_splits(dates, 4, 3)
    np.testing.assert_array_equal(
        np.sort(np.concatenate([te for _, te in splits])), np.arange(len(dates))
    )
    for tr, te in splits:
        assert np.min(abs(tr[:, None] // 3 - te[None, :] // 3)) > 3
    train = pd.DataFrame({"wind": ["N", "S"], "speed": [2.0, 4.0]})
    test = pd.DataFrame({"wind": ["S", "E"], "speed": [np.nan, 100.0]})
    np.testing.assert_allclose(
        nm._numeric_matrix(test, ["wind", "speed"], training=train), [[1.0, 3.0], [0.5, 100.0]]
    )


def test_forest_boundary_direct_array_kernels():
    from normet.core.rust_accel import (
        load_rust,
        rust_batch_predict_resampled,
        rust_exact_normalise_multi,
        rust_exact_rolling,
    )

    if load_rust() is None:
        pytest.skip("optional Rust extension unavailable")
    model = RandomForestRegressor(n_estimators=1, bootstrap=False, random_state=1)
    model.fit(pd.DataFrame({"w": [0.0, 2.0]}), [0.0, 10.0])
    ens = extract_tree_ensemble(model)
    raw = np.array([[1.0 + 1e-8], [1.0 + 1e-7], [1.0 - 1e-8]])
    expected = model.predict(pd.DataFrame(raw, columns=["w"]))
    mask = np.ones(1, dtype=np.uint8)
    multi = rust_exact_normalise_multi(ens, raw, raw, np.array([[0], [1]], dtype=np.uint8))
    np.testing.assert_allclose(multi[0], expected)
    np.testing.assert_allclose(multi[1], expected.mean())
    rolled = rust_exact_rolling(ens, raw, raw, mask, np.arange(3), np.arange(1, 4))
    np.testing.assert_allclose(rolled.diagonal(), expected)
    means, _ = rust_batch_predict_resampled(ens, raw, raw, mask, np.arange(3)[:, None])
    np.testing.assert_allclose(means, expected)
    with pytest.raises(ValueError, match="pool_weights"):
        rust_exact_normalise(ens, raw, raw, mask, np.array([1.0, 1.0, -1.0]))
    assert ens.prepare_matrix(pd.DataFrame({"w": [np.inf]})) is None


def test_partial_cycle_factor_is_unbiased_across_offsets():
    from itertools import permutations

    cycles = np.array(list(permutations([1.0, 4.0, 9.0])))
    paths = np.vstack([np.r_[a, b, c] for a, b, c in product(cycles, repeat=3)])
    for off, n in [(0, 2), (0, 5), (2, 3), (1, 7), (0, 6)]:
        y = paths[:, off : off + n]
        f = nm._cycle_factor(np.array([3]), n, off)
        np.testing.assert_allclose(
            y.var(axis=1, ddof=1).mean() / n * f**2, y.mean(axis=1).var(), atol=1e-14
        )


@pytest.mark.parametrize(
    "design",
    [
        {},
        {"sampling": "balanced"},
        {"sampling": "balanced", "stratify_by": "weekday"},
        {"sampling": "balanced", "conditional_k": 5},
    ],
)
def test_auto_chunk_invariance_and_mc_se(design):
    df = pd.DataFrame(
        dict(
            date=pd.date_range("2020", periods=21), w=np.arange(21.0), x=np.arange(21.0), value=0.0
        )
    )

    def predict(model, frame, **kwargs):
        return frame["w"].to_numpy() ** 2

    common = dict(
        covariates=["x", "w"], variables_resample=["w"], seed=13, return_mc_se=True, **design
    )
    with patch.object(nm, "ml_predict", predict):
        direct = nm.normalise(df, object(), n_samples=15, method="mc", **common)
        with pytest.warns(UserWarning):
            auto = nm.normalise_auto(
                df, object(), max_samples=15, batch_size=7, stability_streak=10, **common
            )["res"]
        np.testing.assert_allclose(auto.normalised, direct.normalised, atol=1e-12)
        np.testing.assert_allclose(auto.mc_se, direct.mc_se, atol=1e-12)
        if "stratify_by" in design or "conditional_k" in design:
            np.testing.assert_array_equal(auto.mc_se, 0.0)


def test_multi_pool_balanced_uncertainty_uses_independent_runs():
    df = pd.DataFrame(
        dict(
            date=pd.date_range("2020", periods=10), w=np.arange(10.0), x=np.arange(10.0), value=0.0
        )
    )

    def predict(model, frame, **kwargs):
        return (frame["w"] * frame["x"]).to_numpy()

    opts = dict(
        covariates=["x", "w"],
        sampling="balanced",
        resample_pools={"aux": df[["x"]]},
        return_mc_se=True,
        seed=27,
    )
    with patch.object(nm, "ml_predict", predict):
        result = nm.normalise(df, object(), method="mc", n_samples=10, **opts)
        with pytest.warns(UserWarning):
            auto = nm.normalise_auto(
                df, object(), max_samples=10, batch_size=3, stability_streak=10, **opts
            )["res"]
    assert result.mc_se.max() > 0.0
    np.testing.assert_allclose(result.mc_se, auto.mc_se, atol=1e-12)


def test_geometric_estimator_averages_logs_before_back_transform(monkeypatch):
    from normet.analysis import uncertainty as u

    df = pd.DataFrame(dict(date=pd.date_range("2020", periods=24), w=np.arange(24.0), value=1.0))
    monkeypatch.setattr(u, "train_model", lambda **kw: object())

    def draws(df, model, cov, variables, pool, n_samples, seed, **kw):
        assert not kw["log_transform"]
        return np.tile(np.log1p([0.0, 8.0] if seed == 13 else [2.0, 2.0])[:, None], (1, len(df)))

    monkeypatch.setattr(u, "_met_matrix", draws)
    out = u.decompose_uncertainty(
        df, "value", covariates=["w"], n_samples=2, n_models=2, log_transform=True, seed=13
    )
    np.testing.assert_allclose(out.var_estimator_total, 0.0, atol=1e-14)
    np.testing.assert_allclose(out.var_total, 16.0)


def test_signed_and_clipped_ems_are_distinct():
    z = np.array(list(product([-1.0, 1.0], repeat=4))).T.reshape(2, 2, 16)
    parts = UncDecomposition(*_decompose(z), pd.RangeIndex(16), "value", 2, 2, 0)
    assert parts.frame(scale="estimator").var_estimator_total.mean() == pytest.approx(0.5)
    assert parts.frame(scale="estimator_clipped").var_estimator_total.mean() == pytest.approx(0.875)


def test_dml_duplicate_dates_arithmetic_and_effective_cutoff():
    pytest.importorskip("lightgbm")
    df = pd.DataFrame(
        dict(
            date=pd.date_range("2020", periods=60).repeat(2),
            w=np.arange(120.0),
            value=np.tile([0.0, 8.0], 60),
        )
    )
    res = nm.dml_normalise(
        df,
        covariates=["w"],
        partialling="time",
        n_splits=3,
        embargo=2,
        n_harmonics=2,
        log_transform=True,
        back_transform="arithmetic",
        n_cores=1,
        model_config=dict(n_trials=1, cv_folds=2, n_estimators=5, num_leaves=5),
    )
    np.testing.assert_allclose(res.normalised.observed, 4.0)
    assert res.effective_cutoff_days == pytest.approx(59.0)


def test_balanced_block_starts_respect_candidate_width_and_wrap():
    df = pd.DataFrame(
        dict(
            date=pd.date_range("2020", periods=12), value=0.0, w=np.arange(12.0), x=np.arange(12.0)
        )
    )

    def predict(model, frame, **kwargs):
        return frame["w"].to_numpy()

    opts = dict(
        covariates=["w", "x"],
        variables_resample=["w"],
        conditional_k=3,
        sampling="balanced",
        block_hours=4,
        method="mc",
        n_samples=3,
    )
    with patch.object(nm, "ml_predict", predict):
        got = nm.normalise(df, object(), **opts, return_mc_se=True)
        draws = (
            nm.normalise(df, object(), **opts, aggregate=False).drop(columns="observed").to_numpy()
        )
    np.testing.assert_array_equal(got.mc_se, 0.0)
    for start in [0, 4, 8]:
        np.testing.assert_array_equal(np.diff(draws[start : start + 4], axis=0) % 12, 1.0)
    np.testing.assert_array_equal(np.sort(draws[0]), [0.0, 1.0, 2.0])


def test_rolling_explicit_scale_without_attrs():
    from normet.analysis.rolling import rolling

    df = pd.DataFrame(
        dict(date=pd.date_range("2020", periods=40), value=np.log1p(8.0), w=np.arange(40.0))
    )
    model = RandomForestRegressor(n_estimators=1, random_state=1).fit(df[["w"]], df.value)
    model.backend = "flaml"
    got = rolling(
        df, model, covariates=["w"], window_days=35, log_transform=True, input_is_log1p=True
    )
    np.testing.assert_allclose(got.observed, 8.0)


@pytest.mark.parametrize("batch_size", [0, 5])
def test_log_quantiles_do_not_absorb_smearing_or_control_shift(batch_size):
    df = pd.DataFrame(
        dict(date=pd.date_range("2020", periods=16), value=0.0, w=np.linspace(0, 2, 16))
    )

    def predict(model, frame, **kwargs):
        return frame["w"].to_numpy()

    opts = dict(
        covariates=["w"],
        n_samples=17,
        method="mc",
        batch_size=batch_size,
        log_transform=True,
        return_quantiles=[0.05, 0.95],
    )
    with patch.object(nm, "ml_predict", predict):
        raw = nm.normalise(df, object(), **opts)
        adjusted = nm.normalise(
            df,
            object(),
            **opts,
            control_variates=True,
            back_transform="smearing",
            smearing_factor=1.5,
        )
    np.testing.assert_allclose(raw[["q050", "q950"]], adjusted[["q050", "q950"]])


def test_control_translation_is_shared_within_duplicate_date_mixture():
    df = pd.DataFrame(
        dict(date=pd.date_range("2020", periods=6).repeat(2), value=0.0, w=np.arange(12.0))
    )

    def predict(model, frame, **kwargs):
        return frame["w"].to_numpy()

    opts = dict(
        covariates=["w"],
        n_samples=7,
        method="mc",
        control_variates=True,
        return_quantiles=[0.1, 0.9],
    )
    with patch.object(nm, "ml_predict", predict):
        vector = nm.normalise(df, object(), batch_size=0, **opts)
        chunks = nm.normalise(df, object(), batch_size=3, **opts)
    pd.testing.assert_frame_equal(vector, chunks)
