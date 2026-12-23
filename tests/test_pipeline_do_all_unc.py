"""Tests for the ensemble uncertainty pipeline ``do_all_unc``.

Uses the LightGBM backend with a deliberately tiny model config so the
multi-model loop stays fast while still exercising the full assembly path
(per-seed normalise, weighting, quantile bands).
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pandas as pd
import pytest

needs_lgb = pytest.mark.skipif(
    importlib.util.find_spec("lightgbm") is None, reason="lightgbm not installed"
)

FEATURES = ["t2m", "blh", "u10", "v10"]
# Minimal LightGBM tuning so each of the n_models fits in well under a second.
FAST_LGB = {"n_trials": 1, "cv_folds": 2, "nrounds": 10, "early_stopping_rounds": 5}


@needs_lgb
def test_do_all_unc_returns_bands_and_weights(synthetic_aq):
    from normet.pipeline.do_all import do_all_unc

    out, mod_stats = do_all_unc(
        df=synthetic_aq.copy(),
        target="PM2.5",
        backend="lightgbm",
        covariates=FEATURES,
        variables_resample=["t2m", "blh", "u10", "v10"],
        split_method="ts",
        train_fraction=0.8,
        model_config=FAST_LGB,
        n_samples=5,
        n_models=3,
        confidence_level=0.9,
        n_cores=1,
        verbose=False,
    )

    # One normalised_<seed> column per model, plus the summary statistics.
    pred_cols = [c for c in out.columns if c.startswith("normalised_")]
    assert len(pred_cols) == 3
    assert {"observed", "mean", "std", "median", "lower_bound", "upper_bound", "weighted"} <= set(
        out.columns
    )

    # Bands must bracket the ensemble mean and never invert.
    assert (out["lower_bound"] <= out["upper_bound"]).all()
    assert len(out) > 0

    # Weighted combination stays within the per-row span of member predictions.
    row_min = out[pred_cols].min(axis=1)
    row_max = out[pred_cols].max(axis=1)
    assert (out["weighted"] >= row_min - 1e-9).all()
    assert (out["weighted"] <= row_max + 1e-9).all()

    # Metrics carry a per-seed weight that forms a valid distribution.
    assert not mod_stats.empty
    assert "weight" in mod_stats.columns
    # modStats emits several rows per seed (subsets), so weights repeat per seed;
    # the per-seed weights form a valid distribution summing to 1.
    per_seed_weight = mod_stats.drop_duplicates("seed").set_index("seed")["weight"]
    assert np.isclose(per_seed_weight.dropna().sum(), 1.0, atol=1e-6)


@needs_lgb
def test_do_all_unc_rmse_weighting(synthetic_aq):
    from normet.pipeline.do_all import do_all_unc

    out, _ = do_all_unc(
        df=synthetic_aq.copy(),
        target="PM2.5",
        backend="lightgbm",
        covariates=FEATURES,
        split_method="ts",
        train_fraction=0.8,
        model_config=FAST_LGB,
        n_samples=5,
        n_models=2,
        weighted_method="rmse",
        n_cores=1,
    )
    assert "weighted" in out.columns
    assert np.isfinite(out["weighted"]).all()


@needs_lgb
def test_do_all_unc_rejects_bad_weighted_method(synthetic_aq):
    from normet.pipeline.do_all import do_all_unc

    with pytest.raises(ValueError, match="weighted_method"):
        do_all_unc(
            df=synthetic_aq.copy(),
            target="PM2.5",
            backend="lightgbm",
            covariates=FEATURES,
            model_config=FAST_LGB,
            n_models=2,
            weighted_method="bogus",
        )


# ---------------------------------------------------------------------------
# log_transform: fit on log1p(value), report in the original units
# ---------------------------------------------------------------------------


def _multiplicative_aq(rng: np.random.Generator) -> pd.DataFrame:
    """A target with *multiplicative* noise spanning roughly 1 to 15.

    The level of the noise grows with the level of the signal, which is the
    regime a log-scale fit exists for: in log1p space the noise is roughly
    homoscedastic, so a log fit should beat a linear one on logRMSE.
    """
    n = 720
    dates = pd.date_range("2024-01-01", periods=n, freq="h")
    t2m = 10 + 8 * np.sin(2 * np.pi * np.arange(n) / (24 * 30)) + rng.normal(0, 1, n)
    blh = 800 + 400 * np.sin(2 * np.pi * np.arange(n) / 24) + rng.normal(0, 50, n)
    log_pm = 1.5 + 0.004 * (t2m - 10) + 0.0004 * (blh - 800) + rng.normal(0, 0.3, n)
    pm = np.expm1(log_pm) * np.exp(rng.normal(0, 0.5, n))
    return pd.DataFrame({"date": dates, "PM2.5": pm, "t2m": t2m, "blh": blh})


LOG_COMMON = dict(
    backend="lightgbm",
    covariates=["t2m", "blh"],
    split_method="ts",
    train_fraction=0.8,
    model_config=FAST_LGB,
    n_samples=5,
    n_cores=1,
)


@needs_lgb
def test_do_all_log_transform_original_scale_and_log_space_prep():
    from normet.pipeline.do_all import do_all

    df = _multiplicative_aq(np.random.default_rng(7))
    out_lin, _, dfp_lin = do_all(df, target="PM2.5", **LOG_COMMON)
    out_log, _, dfp_log = do_all(df, target="PM2.5", log_transform=True, **LOG_COMMON)

    # The prepared frame is the frame the model trained on: log1p of the
    # linear one, same rows, same split.
    assert np.allclose(dfp_log["value"], np.log1p(dfp_lin["value"]))
    assert (dfp_log["set"] == dfp_lin["set"]).all()

    # The result is in the original units: observed is exactly the input
    # target, and the back-transform keeps normalised non-negative.
    assert np.allclose(out_log["observed"], df.set_index("date")["PM2.5"].reindex(out_log.index))
    assert (out_log["normalised"] >= 0).all()


@needs_lgb
def test_do_all_log_transform_default_path_bit_identical():
    """An explicit log_transform=False must equal the legacy call exactly."""
    from normet.pipeline.do_all import do_all

    df = _multiplicative_aq(np.random.default_rng(7))
    out_default, _, dfp_default = do_all(df, target="PM2.5", **LOG_COMMON)
    out_explicit, _, dfp_explicit = do_all(df, target="PM2.5", log_transform=False, **LOG_COMMON)
    assert out_default.equals(out_explicit)
    assert dfp_default.equals(dfp_explicit)


@needs_lgb
def test_do_all_log_transform_log_fit_wins_on_logrmse():
    from normet.pipeline.do_all import do_all
    from normet.utils.metrics import Stats

    df = _multiplicative_aq(np.random.default_rng(7))
    out_lin, _, _ = do_all(df, target="PM2.5", **LOG_COMMON)
    out_log, _, _ = do_all(df, target="PM2.5", log_transform=True, **LOG_COMMON)
    s_lin = Stats(out_lin, mod="normalised", obs="observed", statistic=["logRMSE"])
    s_log = Stats(out_log, mod="normalised", obs="observed", statistic=["logRMSE"])
    assert s_log.loc[0, "logRMSE"] < s_lin.loc[0, "logRMSE"]


@needs_lgb
def test_do_all_unc_log_transform_original_scale():
    from normet.pipeline.do_all import do_all_unc

    df = _multiplicative_aq(np.random.default_rng(7))
    out, mod_stats = do_all_unc(
        df=df,
        target="PM2.5",
        n_models=3,
        log_transform=True,
        **LOG_COMMON,
    )
    assert np.allclose(out["observed"], df.set_index("date")["PM2.5"].reindex(out.index))
    for col in ("mean", "median", "lower_bound", "upper_bound", "weighted"):
        assert (out[col] >= 0).all()
    assert not mod_stats.empty


def test_a_config_is_not_overridden_by_the_functions_own_defaults(monkeypatch):
    """``do_all`` forwards every keyword; the ones left at their defaults must
    not clobber the config.

    Its parameters used to default to real values ("flaml", "random", 0.75,
    7654321), which ``resolve_config`` reads as explicit overrides. A caller
    who put ``backend="lightgbm", split_method="ts", train_fraction=0.6,
    seed=1`` in a ``SingleConfig`` silently got flaml on a random split.
    """
    d = importlib.import_module("normet.pipeline.do_all")

    seen: dict[str, dict] = {}

    def fake_prepare(df, **kw):
        seen["prepare"] = kw
        return df.assign(value=df["PM2.5"], set="training")

    def fake_build(**kw):
        seen["build"] = kw

        class _Model:
            backend = "flaml"
            feature_names_in_ = np.array(["t2m"])
            feature_importances_ = np.array([1.0])

        return pd.DataFrame(), _Model()

    def fake_normalise(**kw):
        seen["normalise"] = kw
        return pd.DataFrame({"normalised": [1.0]})

    monkeypatch.setattr(d, "prepare_data", fake_prepare)
    monkeypatch.setattr(d, "build_model", fake_build)
    monkeypatch.setattr(d, "normalise", fake_normalise)
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=8, freq="h"),
            "PM2.5": np.arange(8.0),
            "t2m": np.arange(8.0),
        }
    )
    cfg = d.SingleConfig(
        target="PM2.5",
        covariates=["t2m"],
        backend="lightgbm",
        split_method="ts",
        train_fraction=0.6,
        seed=1,
    )
    d.do_all(df, config=cfg)
    assert seen["build"]["backend"] == "lightgbm"
    assert seen["build"]["split_method"] == "ts"
    assert seen["build"]["train_fraction"] == 0.6
    assert seen["build"]["seed"] == 1
    # And the dataclass defaults still fill what the config leaves alone.
    assert seen["normalise"]["memory_save"] is False

    # An argument that *is* given still wins over the config.
    d.do_all(df, config=cfg, backend="flaml", split_method="random")
    assert seen["build"]["backend"] == "flaml"
    assert seen["build"]["split_method"] == "random"


def test_ensemble_weights_come_from_the_test_split(monkeypatch):
    """``modStats(subset=None)`` lists training first; the weights must not.

    Weighting on the first row put the ensemble on each member's
    resubstitution R2 -- in-sample skill on a temporal split.
    """
    d = importlib.import_module("normet.pipeline.do_all")

    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=4, freq="h"),
            "PM2.5": np.arange(4.0),
        }
    )

    # Rank each member by the order do_all_unc draws it in (the seeds are
    # arbitrary integers), so member 0 is the one the test split likes.
    rank: dict[int, int] = {}

    def fake_do_all(df, **kw):
        seed = int(kw["seed"])
        i = rank.setdefault(seed, len(rank))

        class _Model:
            pass

        m = _Model()
        m.seed = seed
        m.rank = i
        out = pd.DataFrame(
            {
                "observed": df["PM2.5"].to_numpy(),
                # Member 0 forecasts 1, member 1 forecasts 2.
                "normalised": np.full(len(df), 1.0 if i == 0 else 2.0),
            }
        )
        return out, m, df.assign(value=df["PM2.5"], set="training")

    def fake_mod_stats(df, model, subset=None, statistic=None):
        # The training row says the *opposite* of the test row, so the two
        # choices give unmistakably different weights.
        test_r2 = 1.0 if model.rank == 0 else 0.0
        return pd.DataFrame(
            {
                "set": ["training", "testing", "all"],
                "r2": [1.0 - test_r2, test_r2, 0.5],
            }
        )

    monkeypatch.setattr(d, "do_all", fake_do_all)
    monkeypatch.setattr(d, "modStats", fake_mod_stats)
    out, _ = d.do_all_unc(df, target="PM2.5", n_models=2, n_samples=2, n_cores=1)
    assert np.allclose(out["weighted"], 1.0)


def test_do_all_unc_chronos_shares_single_checkpoint(monkeypatch):
    """do_all_unc(..., backend='chronos-2') loads one checkpoint across all seeds.

    The legacy alias must dispatch to the single shared Chronos path, and the
    mod-stats row carries the canonical backend name.
    """
    import normet.foundation.estimator as est_mod
    from normet.pipeline.do_all import do_all_unc

    levels = [0.1, 0.5, 0.9]
    load_count = 0

    class _FakePipe:
        quantiles = levels

        def predict(self, inputs, prediction_length, **kwargs):
            out = []
            for item in inputs:
                hist = np.asarray(item["target"], dtype=float)
                med = np.full(prediction_length, float(np.nanmedian(hist)))
                out.append(np.stack([med - 1.0, med, med + 1.0])[None, ...])
            return out

    def _fake_load(name, dev, auto):
        nonlocal load_count
        load_count += 1
        return _FakePipe(), dev or "cpu"

    monkeypatch.setattr(est_mod, "_load_pipeline_on", _fake_load)
    monkeypatch.setattr(est_mod, "resolve_device", lambda req=None: req or "cpu")

    n = 72
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=n, freq="h"),
            "PM2.5": np.linspace(15.0, 25.0, n),
            "ws": np.linspace(1.0, 5.0, n),
        }
    )
    out, mod_stats = do_all_unc(
        df=df,
        target="PM2.5",
        backend="chronos-2",
        covariates=["ws"],
        n_samples=2,
        n_models=3,
        model_config={"context_length": 24, "prediction_length": 12, "device": "cpu"},
    )
    assert load_count == 1
    assert len([c for c in out.columns if c.startswith("normalised_")]) == 3
    assert set(mod_stats["backend"]) == {"chronos"}
    np.testing.assert_allclose(mod_stats["weight"].to_numpy(), [1 / 3, 1 / 3, 1 / 3], atol=1e-6)


@needs_lgb
def test_do_all_unc_defaults_to_the_block_bootstrap_with_t_bands(synthetic_aq):
    from scipy.stats import t as student_t

    from normet.pipeline.do_all import do_all_unc

    kw = dict(
        df=synthetic_aq.iloc[:400].copy(),
        target="PM2.5",
        backend="lightgbm",
        covariates=FEATURES,
        model_config={**FAST_LGB, "deterministic": True},
        n_samples=5,
        n_models=4,
        confidence_level=0.9,
        n_cores=1,
    )
    out, _ = do_all_unc(**kw)
    explicit, _ = do_all_unc(**kw, unc_method="block_bootstrap", ci_method="student_t")
    pd.testing.assert_frame_equal(out, explicit)
    half = student_t.ppf(0.95, df=3) * out["std"]
    np.testing.assert_allclose(out["upper_bound"] - out["mean"], half)

    former, _ = do_all_unc(**kw, unc_method="legacy", ci_method="quantile")
    pred = former[[c for c in former if c.startswith("normalised_")]]
    np.testing.assert_allclose(former["lower_bound"], pred.quantile(0.05, axis=1))
    width = out["upper_bound"] - out["lower_bound"]
    assert width.mean() > (former["upper_bound"] - former["lower_bound"]).mean()


@pytest.mark.parametrize(
    "option",
    [
        {"backend": "chronos-2"},
        {"backend": "world_model"},
        {"normalise_method": "dml"},
        {"cross_fit": True},
        {"covariates": None},
    ],
)
def test_do_all_unc_repeats_do_all_where_blocks_cannot_be_resampled(monkeypatch, option):
    d = importlib.import_module("normet.pipeline.do_all")
    calls = []

    def fake_do_all(df, **kw):
        calls.append(kw["seed"])
        out = pd.DataFrame({"observed": df["y"], "normalised": df["y"] + len(calls)})
        return out, object(), df

    monkeypatch.setattr(d, "do_all", fake_do_all)
    monkeypatch.setattr(d, "_stats_for_member", lambda *a, **k: None)
    df = pd.DataFrame({"y": np.arange(5.0), "w": 1.0})
    d.do_all_unc(df, target="y", n_models=2, n_samples=2, **{"covariates": ["w"], **option})
    assert len(calls) == 2
    with pytest.raises(ValueError, match="unc_method"):
        d.do_all_unc(df, target="y", covariates=["w"], n_models=2, unc_method="bogus")
