"""Counterfactual engines and their registry. Factories are bound by the package root."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from inspect import signature
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from .exceptions import ConfigError

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd


@dataclass(frozen=True)
class EngineCapabilities:
    """Operations supported by an adapter, subject to the fitted model and design."""

    supports_exact_integration: bool = False
    supports_quantiles: bool = False
    supports_paired: bool = False
    supports_multivariate: bool = False
    supports_multisite: bool = False
    supports_exogenous_iv: bool = False
    supports_sparse_shocks: bool = False
    is_differentiable: bool = False


@dataclass(frozen=True)
class EngineFit:
    """A prepared frame and its model, or a deferred fold-local fitting specification."""

    df: pd.DataFrame
    model: Any
    species: tuple[str, ...] = ("value",)
    options: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class CounterfactualResult:
    """Concentration-scale estimates, optional uncertainty and engine diagnostics.

    Multiple species use species-prefixed columns. Raw draws, when requested,
    have one row per draw and one column per timestamp.
    """

    df: pd.DataFrame
    species: tuple[str, ...] = ("value",)
    quantiles: pd.DataFrame | None = None
    draws: np.ndarray | None = None
    support_audit: dict[str, Any] | None = None
    separability_audit: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.quantiles is None:
            cols = [c for c in self.df if isinstance(c, str) and re.search(r"(?:^|_)q\d+$", c)]
            if cols:
                self.quantiles = self.df[cols]

    def to_normet_frame(self, species: str | None = None) -> pd.DataFrame:
        """Return a copy in the legacy layout, optionally selecting one species."""
        if species is None:
            return self.df.copy()
        if species not in self.species:
            raise KeyError(f"Unknown species {species!r}.")
        if len(self.species) == 1:
            return self.df.copy()
        prefix = f"{species}_"
        # Pollutant names may share a prefix (e.g. NO and NO_x).
        longer = tuple(f"{s}_" for s in self.species if s.startswith(prefix))
        cols = [
            c
            for c in self.df
            if isinstance(c, str) and c.startswith(prefix) and not c.startswith(longer)
        ]
        return self.df[cols].rename(columns=lambda c: c[len(prefix) :])


@runtime_checkable
class CounterfactualEngine(Protocol):
    """Fit once, then evaluate a meteorological intervention on the prepared data."""

    @property
    def name(self) -> str: ...

    def capabilities(self) -> EngineCapabilities: ...

    def fit(
        self,
        df: pd.DataFrame,
        target: str | Sequence[str],
        *,
        covariates: Sequence[str],
        **options: Any,
    ) -> EngineFit: ...

    def intervene(self, fit: EngineFit, **options: Any) -> CounterfactualResult: ...


Factory = Callable[[], CounterfactualEngine]
_factories: dict[str, Factory] = {}
_names: set[str] = set()


def _key(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ConfigError("Engine names must be non-empty strings.")
    return name.strip().lower()


def register_engine(
    name: str, factory: Factory, aliases: Sequence[str] | Mapping[str, Factory] = ()
) -> None:
    """Register a lazy factory. An alias can supply a variant of the same engine."""
    if isinstance(aliases, str):
        aliases = (aliases,)
    pairs = aliases.items() if isinstance(aliases, Mapping) else ((a, factory) for a in aliases)
    entries: dict[str, Factory] = {}
    for label, make in ((name, factory), *pairs):
        key = _key(label)
        if key in entries or key in _factories:
            raise ConfigError(f"Engine or alias {key!r} already registered.")
        if not callable(make):
            raise ConfigError(f"Expected a factory for engine {key!r}.")
        entries[key] = make
    _factories.update(entries)
    _names.add(_key(name))


def has_engine(name: str) -> bool:
    """Check canonical names and aliases without constructing the adapter."""
    return _key(name) in _factories


def list_engines() -> tuple[str, ...]:
    """List canonical names without constructing adapters."""
    return tuple(sorted(_names))


def resolve_engine(name: str) -> CounterfactualEngine:
    """Create an independent adapter by canonical name or alias."""
    factory = _factories.get(_key(name))
    if factory is None:
        raise ConfigError(f"Unknown engine {name!r}. Available: {', '.join(list_engines())}.")
    engine = factory()
    if (
        not isinstance(engine, CounterfactualEngine)
        or not isinstance(engine.name, str)
        or not engine.name.strip()
        or not callable(engine.capabilities)
        or not callable(engine.fit)
        or not callable(engine.intervene)
        or not isinstance(engine.capabilities(), EngineCapabilities)
    ):
        raise ConfigError(f"Invalid CounterfactualEngine factory for {name!r}.")
    return engine


def engine_operation(engine: CounterfactualEngine, operation: str) -> Callable[..., Any]:
    """Require an optional operation, e.g. partial dependence or anomaly scoring."""
    fn = getattr(engine, operation, None)
    if not callable(fn):
        raise ConfigError(f"Engine {engine.name!r} does not support {operation}.")
    return fn


def check_options(
    name: str, options: Mapping[str, Any], allowed: Sequence[str] | Callable[..., Any]
) -> None:
    """Reject unknown options before starting a fit or loading optional dependencies."""
    keys = signature(allowed).parameters.keys() if callable(allowed) else allowed
    if unknown := sorted(set(options).difference(keys)):
        raise ConfigError(f"{name} does not support: {', '.join(unknown)}")
