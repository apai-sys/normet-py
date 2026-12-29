"""Public engine contract, registration isolation and fixed-seed legacy oracles."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import FrozenInstanceError
from typing import Any

import numpy as np
import pandas as pd
import pytest

from normet.core.engine import (
    CounterfactualEngine,
    CounterfactualResult,
    EngineCapabilities,
    EngineFit,
    list_engines,
    register_engine,
    resolve_engine,
)
from normet.core.exceptions import ConfigError

SEED = 737
COVARIATES = ["ws", "temp", "hour"]
WEATHER = ["ws", "temp"]
LGB = dict(
    n_trials=1, cv_folds=2, nrounds=12, deterministic=True, cv_strategy="blocked", cv_embargo=2
)


def _record() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    t = np.arange(480)
    ws = rng.uniform(1, 6, t.size)
    temp = rng.normal(12, 3, t.size)
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=t.size, freq="h"),
            "NO2": 18 + 0.01 * t - 1.4 * ws + 0.2 * temp + rng.normal(size=t.size),
            "ws": ws,
            "temp": temp,
        }
    )


def _parity(result: CounterfactualResult, legacy: pd.DataFrame) -> None:
    assert isinstance(result, CounterfactualResult)
    assert result.species == ("NO2",)
    assert np.isfinite(legacy.drop(columns="observed").to_numpy()).any()
    pd.testing.assert_frame_equal(
        result.to_normet_frame(), legacy, check_exact=False, rtol=0, atol=1e-12
    )
    assert result.df.attrs == legacy.attrs


def test_lazy_builtins_in_fresh_interpreter() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from normet.core.engine import list_engines, resolve_engine
assert list_engines() == ("dml", "exogenous_iv", "icn", "shock_ssm", "tree", "world_model")
assert not any(m.endswith("._engine_adapter") for m in sys.modules)
for name in list_engines():
    resolve_engine(name)
heavy = {"torch", "chronos", "flaml", "lightgbm", "xarray", "netCDF4", "h5py", "PySide6"}
assert not heavy.intersection(sys.modules), heavy.intersection(sys.modules)
""",
        ],
        check=True,
    )


@pytest.mark.parametrize(
    ("name", "canonical"),
    [
        ("tree", "tree"),
        ("flaml", "tree"),
        ("lightgbm", "tree"),
        ("standard", "tree"),
        ("dml", "dml"),
        ("crossfit", "dml"),
        ("icn", "icn"),
        ("chronos", "icn"),
        ("chronos-2", "icn"),
        (" Chronos-3 ", "icn"),
        ("world_model", "world_model"),
    ],
)
def test_protocol(name: str, canonical: str) -> None:
    engine = resolve_engine(name)
    assert isinstance(engine, CounterfactualEngine)
    assert engine.name == canonical
    caps = engine.capabilities()
    assert isinstance(caps, EngineCapabilities)
    assert caps.supports_paired and caps.supports_quantiles
    assert caps.supports_multivariate == (canonical in {"icn", "world_model"})
    assert not (caps.supports_exogenous_iv or caps.supports_sparse_shocks or caps.is_differentiable)
    with pytest.raises(FrozenInstanceError):
        caps.supports_paired = False


def test_registration_is_lazy_and_atomic(monkeypatch: pytest.MonkeyPatch) -> None:
    from normet.core import engine as registry

    monkeypatch.setattr(registry, "_factories", registry._factories.copy())
    monkeypatch.setattr(registry, "_names", registry._names.copy())
    calls = []

    def factory() -> CounterfactualEngine:
        calls.append(True)
        return resolve_engine("tree")

    register_engine("external", factory, aliases=("Ex",))
    assert "external" in list_engines() and not calls
    assert resolve_engine("ex").name == "tree" and calls == [True]
    with pytest.raises(ConfigError, match="already registered"):
        register_engine("other", factory, aliases=("new", "ChroNos"))
    for name in ("other", "new", "unknown", " "):
        with pytest.raises(ConfigError):
            resolve_engine(name)


@pytest.mark.parametrize(
    ("name", "option"),
    [
        ("tree", "freeze_at"),
        ("dml", "pipeline"),
        ("crossfit", "cutoff_days"),
        ("icn", "conditional_k"),
        ("world_model", "stratify_by"),
    ],
)
def test_unsupported_options_fail_before_inference(name: str, option: str) -> None:
    engine = resolve_engine(name)
    with pytest.raises(ConfigError, match=option):
        engine.fit(_record(), "NO2", covariates=WEATHER, **{option: True})
    with pytest.raises(ConfigError, match=option):
        engine.intervene(EngineFit(_record(), object()), **{option: True})


def test_tree_matches_original_integrator_and_draws() -> None:
    pytest.importorskip("lightgbm")
    from normet.analysis.normalise import NormaliseConfig, _normalise_uncached
    from normet.model.train import build_model

    df = _record()
    train = dict(model_config=LGB, seed=SEED, split_method="ts", embargo=6, n_cores=1)
    prepared, model = build_model(df, "NO2", covariates=COVARIATES, backend="lightgbm", **train)
    engine = resolve_engine("lightgbm")
    fit = engine.fit(df, "NO2", covariates=COVARIATES, **train)
    pd.testing.assert_frame_equal(fit.df, prepared)
    for aggregate in (True, False):
        opts = dict(
            variables_resample=WEATHER,
            n_samples=7,
            method="mc",
            aggregate=aggregate,
            paired=aggregate,
            return_quantiles=[0.1, 0.9] if aggregate else None,
            seed=SEED,
            n_cores=1,
        )
        legacy = _normalise_uncached(
            prepared, model, NormaliseConfig(covariates=COVARIATES, **opts)
        )
        result = engine.intervene(fit, **opts)
        _parity(result, legacy)
        if aggregate:
            assert result.quantiles is not None
            assert {"q100", "q900"} <= set(result.quantiles)
        else:
            np.testing.assert_allclose(
                result.draws, legacy.drop(columns="observed").to_numpy().T, atol=1e-12, rtol=0
            )


@pytest.mark.parametrize("name", ["dml", "crossfit"])
def test_fold_parity(name: str) -> None:
    pytest.importorskip("lightgbm")
    from normet.analysis._dml import crossfit_normalise, dml_normalise

    df = _record()
    train = dict(backend="lightgbm", model_config=LGB, n_splits=3, embargo=5, seed=SEED, n_cores=1)
    opts = dict(variables_resample=WEATHER, paired="additive", method="mc", n_samples=5)
    original = dml_normalise if name == "dml" else crossfit_normalise
    legacy = original(df, "NO2", covariates=COVARIATES, **train, **opts)
    engine = resolve_engine(name)
    fit = engine.fit(df, "NO2", covariates=COVARIATES, **train)
    result = engine.intervene(fit, **opts)
    _parity(result, legacy.normalised)
    pd.testing.assert_frame_equal(result.metadata["fit"].oof_metrics, legacy.oof_metrics)


def test_world_parity() -> None:
    from normet.world_model import WorldModelConfig, fit_world_model

    df = _record()
    original = fit_world_model(df, ["NO2"], WEATHER, config=WorldModelConfig(seed=SEED))
    engine = resolve_engine("world_model")
    fit = engine.fit(df, "NO2", covariates=COVARIATES, seed=SEED)
    for method in ("exact", "mc"):
        opts = dict(method=method, n_samples=11, seed=SEED, paired=True, quantiles=[0.1, 0.9])
        legacy = original.normalise(df, **opts)
        result = engine.intervene(fit, **opts)
        _parity(result, legacy.to_normet_frame())
        pd.testing.assert_series_equal(
            pd.Series(result.separability_audit["gain"]),
            pd.Series(legacy.separability_gain),
            rtol=0,
            atol=1e-12,
        )
    with pytest.raises(ConfigError, match="together"):
        engine.intervene(fit, variables_resample=["ws"])


class _Weather:
    def forecast(
        self,
        target_history: np.ndarray,
        past: pd.DataFrame,
        future_met: pd.DataFrame,
        cols: list[str],
        target: str,
    ) -> np.ndarray:
        return np.nanmean(target_history) - 0.7 * future_met.ws.to_numpy(dtype=float)


def test_icn_parity() -> None:
    from normet.foundation import (
        ChronosEstimator,
        ICNDesign,
        normalise_in_context,
        to_indexed_frame,
    )

    df = _record()
    est = ChronosEstimator(met_covariates=WEATHER, device="cpu")
    options = dict(
        design=ICNDesign.v1(
            context_length=96, block_h=24, stride=24, min_context=48, n_resamples=3, seed=SEED
        ),
        pipeline=_Weather(),
    )
    legacy = normalise_in_context(
        est, to_indexed_frame(df), "NO2", met_features=WEATHER, schema="normet", **options
    )
    engine = resolve_engine("chronos-3")
    fit = engine.fit(df, "NO2", covariates=WEATHER, estimator=est, **options)
    result = engine.intervene(fit, variables_resample=WEATHER)
    _parity(result, legacy.to_normet_frame(include_factual=True))
    assert result.support_audit == legacy.diagnostics["support"]
    unpaired = engine.intervene(fit, variables_resample=WEATHER, paired=False)
    pd.testing.assert_frame_equal(unpaired.df, result.df.drop(columns="paired"))
    with pytest.raises(ConfigError, match="paired_mode"):
        engine.intervene(fit, paired="log_ratio")
    with pytest.raises(ConfigError, match="variables_resample"):
        engine.intervene(fit, variables_resample=["NO2"])


def test_tree_exact_integration_and_scale_guard() -> None:
    pytest.importorskip("lightgbm")
    from normet.analysis.normalise import NormaliseConfig, _normalise_uncached
    from normet.core.rust_accel import load_rust
    from normet.model.engines import engine_for

    engine = engine_for("lightgbm")
    fit = engine.fit(
        _record(),
        "NO2",
        covariates=COVARIATES,
        model_config=LGB,
        seed=SEED,
        n_cores=1,
        split_method="ts",
        embargo=6,
    )
    with pytest.raises(ConfigError, match="log_transform"):
        engine.intervene(fit, log_transform=True)
    if load_rust() is None:
        pytest.skip("Safe-Rust extension unavailable")
    opts = dict(variables_resample=WEATHER, seed=SEED, method="exact", paired=True, n_cores=1)
    legacy = _normalise_uncached(fit.df, fit.model, NormaliseConfig(covariates=COVARIATES, **opts))
    _parity(engine.intervene(fit, **opts), legacy)


def test_joint_species_selection_and_exact_quantile_guard() -> None:
    df = _record()
    df["NO"] = df.NO2 * 0.6 + df.temp
    df["NO_x"] = df.NO2 + df.NO
    engine = resolve_engine("world_model")
    fit = engine.fit(
        df,
        ["NO", "NO_x"],
        covariates=WEATHER,
        seed=SEED,
        model_config={"coordinate_order": "mix_then_warp"},
    )
    opts = dict(seed=SEED, method="mc", n_samples=10, paired=True, quantiles=[0.1, 0.9])
    result = engine.intervene(fit, **opts)
    expected = fit.model.normalise(df, **opts)
    for species in result.species:
        actual = result.to_normet_frame(species)
        pd.testing.assert_frame_equal(
            actual, expected.to_normet_frame(species), check_exact=False, atol=1e-12, rtol=0
        )
        assert actual.attrs == result.df.attrs
    with pytest.raises(KeyError):
        result.to_normet_frame("N")
    with pytest.raises(ConfigError, match="quantiles"):
        engine.intervene(fit, method="exact", return_quantiles=[0.5])


def test_world_model_rejects_unusable_options() -> None:
    import normet as nm

    df = _record()
    engine = resolve_engine("world_model")
    with pytest.raises(ConfigError, match="missing_sensor"):
        engine.fit(df, "NO2", covariates=["ws", "missing_sensor"])
    with pytest.raises(ConfigError, match="distinct"):
        engine.fit(df, ["NO2", "NO2"], covariates=WEATHER)
    fit = engine.fit(df, "NO2", covariates=WEATHER, seed=SEED)
    with pytest.raises(ConfigError, match="resample_df"):
        nm.decompose(df, fit.model, target="NO2", resample_df=df.iloc[:48])
    with pytest.raises(ConfigError, match="stratify_by"):
        nm.rolling(df, fit.model, target="NO2", stratify_by=np.array(["ws", "temp"]))
    for operation in (nm.ale, nm.pdp):
        with pytest.raises(ConfigError, match="Unknown target"):
            operation(df, fit.model, target="O3")
    with pytest.raises(ConfigError, match="horizon"):
        nm.pdp(df, fit.model, horizon=3)


def test_named_target_rolling_and_local_refitting() -> None:
    from normet.analysis.rolling import rolling, window_columns

    df = _record()
    fit = resolve_engine("world_model").fit(df, "NO2", covariates=WEATHER, seed=SEED)
    result = rolling(df, fit.model, target="NO2", window_days=5, rolling_every=5)
    windows = window_columns(result)
    assert len(windows) == 4
    expected = fit.model.normalise(df.iloc[:120], method="exact", paired=False)
    np.testing.assert_allclose(
        result[windows[0]].dropna(), expected.df.normalised, atol=1e-12, rtol=0
    )
    kw = dict(
        target="NO2",
        covariates=WEATHER,
        backend="world_model",
        window_days=5,
        rolling_every=5,
        refit_per_window=True,
        seed=SEED,
    )
    first = rolling(df, **kw)
    changed = df.copy()
    changed.loc[120:, ["NO2", "ws"]] += 500
    second = rolling(changed, **kw)
    pd.testing.assert_series_equal(first[windows[0]], second[windows[0]], check_exact=True)
    with pytest.raises(ConfigError, match="refit_per_window"):
        rolling(df, min_pool_rows=121, **kw)


def test_joint_backend_cannot_bypass_scm_training_cutoff() -> None:
    from normet.causal.deweathered import deweathered_scm

    df = _record()
    panel = pd.concat([df.assign(ID="site"), df.assign(ID="control")], ignore_index=True)
    with pytest.raises(ConfigError, match="pre_cutoff"):
        deweathered_scm(
            panel,
            treated_unit="site",
            outcome_col="NO2",
            cutoff_date="2024-01-12",
            deweather_method="standard",
            ml_backend="world_model",
            fit_period="pre_cutoff",
        )


def test_incompatible_backends_fail_before_training() -> None:
    from normet.model.engines import scalar_engine

    for name in ("tree", "dml", "crossfit"):
        with pytest.raises(ConfigError, match="backend"):
            resolve_engine(name).fit(_record(), "NO2", covariates=WEATHER, backend="icn")
    for name in ("dml", "crossfit"):
        with pytest.raises(ConfigError, match="Conflicting"):
            scalar_engine(name, "world_model")


def test_tree_refit_never_trains_on_the_full_record(monkeypatch: pytest.MonkeyPatch) -> None:
    from importlib import import_module

    module = import_module("normet.analysis.rolling")
    dates = []

    def build(df: pd.DataFrame, **kwargs: Any) -> tuple[pd.DataFrame, object]:
        dates.append(df.date.copy())
        return df, object()

    def predict(df: pd.DataFrame, **kwargs: Any) -> pd.DataFrame:
        return df.set_index("date")[["value"]].rename(columns={"value": "normalised"})

    monkeypatch.setattr(module, "build_model", build)
    monkeypatch.setattr(module, "normalise", predict)
    df = _record()
    opts = dict(
        target="NO2", covariates=WEATHER, window_days=5, rolling_every=5, refit_per_window=True
    )
    result = module.rolling(df, **opts)
    assert len(dates) == len(module.window_columns(result)) == 4
    for i, interval in enumerate(dates):
        pd.testing.assert_series_equal(interval, df.date.iloc[120 * i : 120 * (i + 1)])
    with pytest.raises(ConfigError, match="refit_per_window"):
        module.rolling(df, min_pool_rows=121, **opts)
