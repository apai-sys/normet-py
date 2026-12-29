"""Translate legacy regression backends and fitted model identities into engines."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pandas as pd

from ..backends import backend_registry
from ..core.engine import CounterfactualEngine, CounterfactualResult, has_engine, resolve_engine
from ..core.exceptions import ConfigError


def engine_for(backend: str | None = None, model: object | None = None) -> CounterfactualEngine:
    """Respect a fitted model's engine, including subclasses and archived models."""
    marker = getattr(type(model), "counterfactual_engine", None)
    if marker is not None:
        return resolve_engine(marker)
    if backend is None:
        return resolve_engine("tree")
    if not has_engine(backend) and backend_registry.has(backend.strip()):
        # Third-party regression backends use the fitted tree integration path.
        return resolve_engine("tree")
    return resolve_engine(backend)


def non_default_options(config: object, names: Iterable[str]) -> list[str]:
    """Compare optional tables, mappings and arrays to None by identity."""
    defaults = type(config)()
    changed = []
    for name in names:
        default, value = getattr(defaults, name), getattr(config, name)
        is_default = value is None if default is None else value == default
        if not is_default:
            changed.append(name)
    return changed


def resolve_n_samples(n_samples: int | None, backend: str | None) -> int:
    if n_samples is not None:
        return int(n_samples)
    return int(getattr(engine_for(backend), "default_samples", 300))


def scalar_engine(method: str, backend: str) -> CounterfactualEngine:
    """Resolve the historical method selector and the optional joint-weather backend."""
    engine = resolve_engine(method)
    backend_engine = engine_for(backend)
    if backend_engine.name == "tree":
        return backend_engine if engine.name == "tree" else engine
    if engine.name == "tree" or engine.name == backend_engine.name:
        return backend_engine
    raise ConfigError(f"Conflicting method {method!r} and backend {backend!r}.")


def run_scalar(
    engine: CounterfactualEngine,
    df: pd.DataFrame,
    target: str,
    *,
    covariates: list[str],
    variables_resample: list[str] | None,
    backend: str,
    model_config: dict[str, Any] | None,
    seed: int,
    n_samples: int,
    paired: bool | str,
    log_transform: bool,
    n_cores: int | None,
    verbose: bool = False,
    folds: dict[str, Any] | None = None,
    icn: dict[str, Any] | None = None,
) -> CounterfactualResult:
    """Translate legacy scalar requests once, preserving each engine's native defaults."""
    fit_options: dict[str, Any] = {"seed": seed, "model_config": model_config}
    intervention: dict[str, Any] = {"variables_resample": variables_resample}
    if icn and engine.name != "icn":
        raise ConfigError(f"ICN options are not available for {engine.name}.")
    if engine.name == "icn":
        fit_options = dict(icn or {})
        if fit_options.get("design") is None:
            fit_options.update(seed=seed, log_transform=log_transform)
        elif log_transform and not fit_options["design"].log_transform:
            raise ConfigError("log_transform conflicts with the explicit ICN design.")
    elif engine.name == "world_model":
        if log_transform:
            raise ConfigError("world_model does not support log_transform.")
        fit_options["variables_resample"] = variables_resample
        intervention.update(paired=paired, method="auto")
    else:
        if backend_registry.has(backend):
            fit_options["backend"] = backend
        fit_options.update(n_cores=n_cores, verbose=verbose, log_transform=log_transform)
        intervention.update(n_samples=n_samples, paired=paired)
        if engine.name == "dml":
            fit_options.update(folds or {})
        else:
            intervention.update(seed=seed, n_cores=n_cores, verbose=verbose)
    fit = engine.fit(df, target, covariates=covariates, **fit_options)
    return engine.intervene(fit, **intervention)


def fit_regression(
    df: pd.DataFrame,
    target: str,
    *,
    covariates: list[str] | None,
    backend: str,
    **options: Any,
) -> tuple[pd.DataFrame, object]:
    """Preserve the two-value build_model contract at regression call sites."""
    if not covariates:
        raise ConfigError("Regression requires non-empty covariates.")
    engine = engine_for(backend)
    if engine.name != "tree":
        raise ConfigError(f"{backend!r} cannot train a regression model.")
    if backend_registry.has(backend):
        options["backend"] = backend
    fit = engine.fit(df, target, covariates=covariates, **options)
    return fit.df, fit.model


def run_folds(method: str, df: pd.DataFrame, /, **options: Any) -> Any:
    """Expose the original fold result (models and OOF metrics) to legacy callers."""
    engine = resolve_engine(method)
    fit = engine.fit(df, **options)
    return engine.intervene(fit).metadata["fit"]
