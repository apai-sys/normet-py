"""normalise(resample_pools=...): variables drawn from their own pools.

The model predicts ``a + 1000 * b``, and ``a`` stays below 1000, so every
per-draw prediction (``aggregate=False``) can be decoded back into the ``a`` and
``b`` values that draw used -- which shows exactly which pool each came from.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from normet import normalise
from normet.analysis.normalise import generate_resampled
from normet.core.exceptions import ConfigError, DataError

N = 40
COVS = ["a", "b", "hour"]


class Model:
    backend = "flaml"
    feature_names_in_ = np.array(COVS)
    feature_importances_ = np.ones(len(COVS))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X["a"].to_numpy(float) + 1000.0 * X["b"].to_numpy(float)


def _frame() -> pd.DataFrame:
    t = np.arange(N)
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=N, freq="h"),
            "value": 1.0,
            "a": t.astype(float),  # 0..39
            "b": 1.0 + (t % 3),  # 1, 2, 3
            "hour": t % 24,
        }
    )


CLEAN = pd.DataFrame({"b": [7.0, 8.0]})


def _draws(res: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    wide = res.drop(columns="observed").to_numpy(float)
    b = np.floor(wide / 1000.0)
    return wide - 1000.0 * b, b


def _run(**kw) -> pd.DataFrame:
    base = {"covariates": COVS, "n_samples": 12, "seed": 3, "n_cores": 1, "batch_size": 0}
    return normalise(_frame(), Model(), **{**base, **kw})


def test_pool_variables_come_from_the_pool_and_the_rest_from_the_record():
    a, b = _draws(
        _run(variables_resample=["a", "b"], resample_pools={"clean": CLEAN}, aggregate=False)
    )

    assert set(np.unique(b)) == {7.0, 8.0}
    assert set(np.unique(a)) <= set(_frame()["a"])
    assert len(np.unique(a)) > 10


def test_without_pools_both_come_from_the_record():
    _, b = _draws(_run(variables_resample=["a", "b"], aggregate=False))
    assert set(np.unique(b)) == {1.0, 2.0, 3.0}


def test_a_pool_keeps_its_rows_together():
    pool = pd.DataFrame({"a": [100.0, 200.0, 300.0], "b": [1.0, 2.0, 3.0]})
    a, b = _draws(_run(variables_resample=["a", "b"], resample_pools={"p": pool}, aggregate=False))

    np.testing.assert_array_equal(a, 100.0 * b)


def test_adding_a_pool_leaves_the_other_variables_draws_alone():
    """The record's stream is untouched: a is drawn identically with or without
    a pool for b."""
    a_plain, _ = _draws(_run(variables_resample=["a", "b"], aggregate=False))
    a_pooled, _ = _draws(
        _run(variables_resample=["a", "b"], resample_pools={"clean": CLEAN}, aggregate=False)
    )
    np.testing.assert_array_equal(a_plain, a_pooled)


def test_a_pooled_variable_draws_do_not_move_when_others_are_fixed():
    """Paired differences need common random numbers: b's draws must not depend
    on whether a is resampled in the same call."""
    _, b_both = _draws(
        _run(variables_resample=["a", "b"], resample_pools={"clean": CLEAN}, aggregate=False)
    )
    _, b_alone = _draws(
        _run(variables_resample=["b"], resample_pools={"clean": CLEAN}, aggregate=False)
    )
    np.testing.assert_array_equal(b_both, b_alone)


def test_a_pool_draws_do_not_depend_on_the_other_pools():
    """A pool's stream comes from its name, so adding a pool that sorts before
    it does not move its draws."""
    _, b_one = _draws(
        _run(variables_resample=["a", "b"], resample_pools={"clean": CLEAN}, aggregate=False)
    )
    _, b_two = _draws(
        _run(
            variables_resample=["a", "b"],
            resample_pools={"a-pool": pd.DataFrame({"a": [100.0, 200.0]}), "clean": CLEAN},
            aggregate=False,
        )
    )
    np.testing.assert_array_equal(b_one, b_two)


def test_a_pool_whose_variables_are_all_fixed_is_ignored():
    fixed = _run(variables_resample=["a"], resample_pools={"clean": CLEAN})
    plain = _run(variables_resample=["a"])
    pd.testing.assert_frame_equal(fixed, plain)


def test_vectorised_and_batched_paths_agree():
    kw = {"variables_resample": ["a", "b"], "resample_pools": {"clean": CLEAN}}
    pd.testing.assert_frame_equal(_run(batch_size=0, **kw), _run(batch_size=5, **kw))


def test_memory_save_path_agrees_with_the_default_path():
    """The seed picks the resample, not the memory setting.

    ``generate_resampled`` used pandas' ``sample(random_state=seed)``, whose
    integer seed selects the legacy RandomState, while the batch and
    vectorised paths drew with ``np.random.default_rng(seed)``; the same
    ``normalise(..., seed=...)`` therefore de-weathered differently under
    ``memory_save=True``.
    """
    kw = {"variables_resample": ["a", "b"], "resample_pools": {"clean": CLEAN}}
    plain = _run(batch_size=0, **kw)
    threaded = _run(memory_save=True, batch_size=None, **kw)
    pd.testing.assert_frame_equal(plain, threaded)


def test_memory_save_path_draws_from_the_pool_too():
    res = _run(
        variables_resample=["a", "b"],
        resample_pools={"clean": CLEAN},
        memory_save=True,
        batch_size=None,
        aggregate=False,
    )
    _, b = _draws(res)
    assert set(np.unique(b)) <= {7.0, 8.0}


def test_generate_resampled_uses_the_pool():
    out = generate_resampled(_frame(), ["a", "b"], True, 11, _frame(), resample_pools={"c": CLEAN})
    assert set(out["b"]) <= {7.0, 8.0}
    assert set(out["a"]) <= set(_frame()["a"])


def test_conditional_on_filters_the_record_not_the_pools():
    a, b = _draws(
        _run(
            variables_resample=["a", "b"],
            resample_pools={"clean": CLEAN},
            conditional_on={"hour": [0, 1]},
            aggregate=False,
        )
    )
    assert set(np.unique(a)) <= {0.0, 1.0, 24.0, 25.0}
    assert set(np.unique(b)) <= {7.0, 8.0}


@pytest.mark.parametrize(
    ("pools", "error", "match"),
    [
        ({"p": CLEAN, "q": pd.DataFrame({"b": [9.0]})}, ConfigError, "two resample pools"),
        ({"p": CLEAN.iloc[:0]}, DataError, "no rows"),
        ({"p": pd.DataFrame({"traj_resid_contnent": [0.5]})}, ConfigError, "no covariate"),
        ({"p": [1, 2, 3]}, ConfigError, "must be a DataFrame"),
    ],
)
def test_bad_pools_are_refused(pools, error, match):
    with pytest.raises(error, match=match):
        _run(variables_resample=["a", "b"], resample_pools=pools)


@pytest.mark.parametrize("cached", [False, True])
def test_pools_must_be_a_mapping(tmp_path, cached):
    with pytest.raises(ConfigError, match="mapping of name -> DataFrame"):
        _run(
            variables_resample=["a", "b"],
            resample_pools=[("clean", CLEAN)],
            cache=str(tmp_path) if cached else None,
        )


def test_cache_tells_pools_apart(tmp_path):
    kw = {"variables_resample": ["b"], "cache": str(tmp_path)}
    first = _run(resample_pools={"clean": CLEAN}, **kw)
    other = _run(resample_pools={"clean": pd.DataFrame({"b": [5.0]})}, **kw)
    again = _run(resample_pools={"clean": CLEAN}, **kw)

    assert (other["normalised"] != first["normalised"]).all()
    pd.testing.assert_frame_equal(first, again)


# ---------------------------------------------------------------------------
# log_transform: df and model on the log1p scale, result back in original units
# ---------------------------------------------------------------------------


class _LogModel:
    """Small log-scale predictions, so expm1 stays in a sane range."""

    backend = "flaml"
    feature_names_in_ = np.array(["w"])
    feature_importances_ = np.ones(1)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return 0.5 + 0.2 * X["w"].to_numpy(float)


def _log_frame() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(original-unit frame, its log1p-space twin) for the log tests."""
    n = 20
    df_orig = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=n, freq="h"),
            "value": 1.0 + np.arange(n) / 10.0,  # 1.0 .. 2.9 in original units
            "w": np.tile([0.0, 1.0, 2.0], n // 3 + 1)[:n],
        }
    )
    df_log = df_orig.copy()
    df_log["value"] = np.log1p(df_orig["value"])  # the log-space frame do_all hands over
    return df_orig, df_log


def _log_run(**kw) -> pd.DataFrame:
    # These tests pin the Monte Carlo inversion (per-draw expm1 vs expm1 of the
    # mean, and quantile equivariance against a wide per-seed table), so they
    # ask for the MC engine explicitly instead of inheriting method="auto".
    kw = {
        "covariates": ["w"],
        "n_samples": 12,
        "seed": 3,
        "n_cores": 1,
        "method": "mc",
        **kw,
    }
    _, df_log = _log_frame()
    return normalise(df_log, _LogModel(), **kw)


def test_log_transform_inverts_point_and_quantiles():
    """Verify arithmetic vs geometric log1p inversion and quantile equivariance."""
    df_orig, _ = _log_frame()
    lin = _log_run(return_quantiles=[0.1, 0.5, 0.9])
    log_arith = _log_run(
        log_transform=True, back_transform="arithmetic", return_quantiles=[0.1, 0.5, 0.9]
    )
    log_geom = _log_run(
        log_transform=True, back_transform="geometric", return_quantiles=[0.1, 0.5, 0.9]
    )
    wide = _log_run(aggregate=False)
    seed_cols = [c for c in wide.columns if c != "observed"]
    expected_arith = np.clip(np.expm1(wide[seed_cols].to_numpy(float)), 0.0, None).mean(axis=1)

    assert np.allclose(log_geom["normalised"], np.expm1(lin["normalised"]))
    assert np.allclose(log_arith["normalised"], expected_arith)
    assert np.all(log_arith["normalised"] > log_geom["normalised"])
    for q in ("q100", "q500", "q900"):
        assert np.allclose(np.expm1(lin[q]), log_arith[q])
        assert np.allclose(np.expm1(lin[q]), log_geom[q])
    # observed comes back in the original units the user gave
    assert np.allclose(log_arith["observed"], df_orig["value"])
    assert (log_arith["normalised"] >= 0).all()
    assert (log_geom["normalised"] >= 0).all()


def test_log_transform_default_is_bit_identical():
    plain = _run()
    explicit = _run(log_transform=False)
    pd.testing.assert_frame_equal(plain, explicit)


def test_log_transform_default_back_transform_is_geometric():
    """The default must stay the legacy expm1-of-the-mean inversion.

    Existing ``log_transform=True`` results were produced that way; changing
    the default to arithmetic (per-draw expm1 before averaging) would move
    every stored result without an opt-in.
    """
    default = _log_run(log_transform=True)
    geometric = _log_run(log_transform=True, back_transform="geometric")
    pd.testing.assert_frame_equal(default, geometric)


def test_cache_distinguishes_train_test_split_for_auto_smearing(tmp_path):
    """The cache key must include ``set``: the automatic Duan factor is fit on it."""
    n = 48
    w = np.tile([0.0, 1.0, 2.0], n // 3)
    z_pred = 0.5 + 0.2 * w
    residual = np.concatenate([np.full(24, 0.05), np.full(24, 0.6)])
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=n, freq="h"),
            "value": z_pred + residual,
            "w": w,
        }
    )
    # Same date/value/w in both frames; only the split labels differ, which
    # selects a different residual subset (and so a different phi).
    df_a = df.assign(set=["training"] * 24 + ["testing"] * 24)
    df_b = df.assign(set=["testing"] * 24 + ["training"] * 24)
    kw = dict(
        model=_LogModel(),
        covariates=["w"],
        n_samples=8,
        seed=3,
        n_cores=1,
        log_transform=True,
        back_transform="smearing",
        smearing_factor=None,
    )

    def _run_frame(frame: pd.DataFrame, cache: str | None) -> pd.DataFrame:
        return normalise(frame, cache=cache, **kw)

    cached_a = _run_frame(df_a, str(tmp_path))
    cached_b = _run_frame(df_b, str(tmp_path))
    direct_a = _run_frame(df_a, None)
    direct_b = _run_frame(df_b, None)

    pd.testing.assert_frame_equal(cached_a, direct_a)
    pd.testing.assert_frame_equal(cached_b, direct_b)
    assert not np.allclose(cached_a["normalised"], cached_b["normalised"])


def test_log_transform_aggregate_false_wide_table_inverts():
    lin = _log_run(aggregate=False)
    log = _log_run(aggregate=False, log_transform=True)
    seed_cols = [c for c in lin.columns if c != "observed"]
    assert set(seed_cols) == {c for c in log.columns if c != "observed"}
    for c in seed_cols:
        assert np.allclose(np.expm1(lin[c]), log[c])


def _gap_frames() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(0)
    n = 600
    df = pd.DataFrame(
        {
            "date": pd.date_range("2021-01-01", periods=n, freq="h"),
            "ws": rng.gamma(4.0, 1.2, n),
            "hour": np.arange(n) % 24,
        }
    )
    df["value"] = 60.0 - 5.0 * df["ws"] + rng.normal(0.0, 0.5, n)
    pool = df[["date", "ws"]].copy()
    lacking = rng.random(n) < 0.4
    pool.loc[lacking, "ws"] = np.nan
    return df, pool, lacking


def _gap_model(df: pd.DataFrame) -> object:
    pytest.importorskip("lightgbm")
    from normet.backends.lgb_backend import train_lgb

    return train_lgb(
        df,
        target="value",
        covariates=["ws", "hour"],
        model_config={"n_trials": 1, "cv_folds": 2, "nrounds": 40, "early_stopping_rounds": 8},
        seed=0,
        n_cores=1,
        native_nan=True,
    )


@pytest.mark.parametrize("own_pool", [False, True])
@pytest.mark.parametrize("extra", [{}, {"method": "mc"}, {"stratify_by": "month"}])
def test_pool_rows_with_gaps_the_model_never_met_are_not_drawn(own_pool: bool, extra: dict) -> None:
    df, pool, lacking = _gap_frames()
    model = _gap_model(df)
    kw = dict(covariates=["ws", "hour"], variables_resample=["ws"], n_samples=40, n_cores=1)

    def run(p: pd.DataFrame) -> np.ndarray:
        if own_pool:
            where: dict = {"resample_pools": {"met": p}}
        else:
            where = {"resample_df": p}
        return normalise(df, model, **where, **kw, **extra)["normalised"].to_numpy()

    np.testing.assert_allclose(run(pool), run(pool.loc[~lacking]), rtol=1e-12)


def test_gaps_that_the_record_shares_stay_in_the_pool() -> None:
    from normet.analysis._resampling import _drop_unseen_gaps

    df, pool, lacking = _gap_frames()
    gappy = df.copy()
    gappy.loc[3, "ws"] = np.nan
    assert _drop_unseen_gaps(pool, ["ws"], gappy, replace=True, label="p") is pool
    assert len(_drop_unseen_gaps(pool, ["ws"], df, replace=True, label="p")) == (~lacking).sum()
    with pytest.warns(UserWarning, match="replace=False"):
        assert _drop_unseen_gaps(pool, ["ws"], df, replace=False, label="p") is pool
    with pytest.raises(DataError, match="no row"):
        _drop_unseen_gaps(pool.assign(ws=np.nan), ["ws"], df, replace=True, label="p")


@pytest.mark.parametrize("fn", ["decom_met", "decom_emi"])
def test_decompose_leaves_out_pool_rows_with_gaps_the_model_never_met(fn: str) -> None:
    import normet.analysis.decomposition as dec

    df, pool, lacking = _gap_frames()
    pool["hour"] = df["hour"]
    model = _gap_model(df)

    def run(p: pd.DataFrame) -> pd.DataFrame:
        return getattr(dec, fn)(
            df,
            model=model,
            target="value",
            covariates=["ws", "hour"],
            resample_df=p,
            n_samples=40,
            n_cores=1,
        )

    pd.testing.assert_frame_equal(run(pool), run(pool.loc[~lacking]))
