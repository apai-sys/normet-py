"""Adapters for fitted regression and fold-local counterfactuals."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd

from ..backends import backend_registry
from ..core.engine import CounterfactualResult, EngineCapabilities, EngineFit, check_options
from ..core.exceptions import ConfigError
from ..model.train import build_model
from ._dml import crossfit_normalise, dml_normalise
from ._normalise_shared import NormaliseConfig, _resolve_normalise_config

_REGRESSION = EngineCapabilities(
    supports_exact_integration=True, supports_quantiles=True, supports_paired=True
)


def _validate_backend(options: dict[str, Any]) -> None:
    if "backend" in options:
        backend = options["backend"]
        if not isinstance(backend, str) or not backend_registry.has(backend):
            raise ConfigError(f"Unknown regression backend {backend!r}.")


@dataclass(frozen=True)
class TreeEngine:
    """Keep the exact, quadrature and MC integrators on the existing prediction path."""

    backend: str = "flaml"
    name = "tree"

    def capabilities(self) -> EngineCapabilities:
        return _REGRESSION

    def fit(
        self,
        df: pd.DataFrame,
        target: str | Sequence[str],
        *,
        covariates: Sequence[str],
        **options: Any,
    ) -> EngineFit:
        if not isinstance(target, str):
            raise ConfigError("tree requires a single target.")
        check_options(self.name, options, build_model)
        options.setdefault("backend", self.backend)
        _validate_backend(options)
        prepared, model = build_model(df, target, covariates=list(covariates), **options)
        return EngineFit(
            prepared,
            model,
            (target,),
            {"covariates": list(covariates), "log_transform": options.get("log_transform", False)},
        )

    def intervene(self, fit: EngineFit, **options: Any) -> CounterfactualResult:
        from .normalise import _tree_frame

        config = options.pop("config", None)
        check_options(self.name, options, NormaliseConfig)
        if config is not None and not isinstance(config, NormaliseConfig):
            raise ConfigError("config must be a NormaliseConfig.")
        if "log_transform" in fit.options:
            scale = fit.options["log_transform"]
            requested = options.get("log_transform", scale)
            if requested != scale or (config is not None and config.log_transform and not scale):
                raise ConfigError("log_transform must match the fitted target scale.")
        cfg = _resolve_normalise_config(config, **{**fit.options, **options})
        frame = _tree_frame(fit.df, fit.model, cfg)
        draws = None
        if not cfg.aggregate:
            raw = (
                frame.iloc[:, 1:]
                if frame.columns[0] == "observed"
                else frame.drop(columns="observed")
            )
            draws = raw.to_numpy(dtype=float).T
        return CounterfactualResult(
            frame, fit.species, draws=draws, metadata={str(k): v for k, v in frame.attrs.items()}
        )


@dataclass(frozen=True)
class DMLEngine:
    """Keep fitting and integration together inside each embargoed fold."""

    crossfit: bool = False
    name = "dml"

    def capabilities(self) -> EngineCapabilities:
        return _REGRESSION

    def fit(
        self,
        df: pd.DataFrame,
        target: str | Sequence[str],
        *,
        covariates: Sequence[str],
        **options: Any,
    ) -> EngineFit:
        if not isinstance(target, str):
            raise ConfigError("dml requires a single target.")
        # Never train a full-record surrogate. The fold-local algorithm needs the
        # intervention specification to construct its training and evaluation pools.
        fn = crossfit_normalise if self.crossfit else dml_normalise
        check_options(self.name, options, fn)
        _validate_backend(options)
        return EngineFit(df, None, (target,), dict(options, covariates=list(covariates)))

    def intervene(self, fit: EngineFit, **options: Any) -> CounterfactualResult:
        fn = crossfit_normalise if self.crossfit else dml_normalise
        check_options(self.name, options, fn)
        _validate_backend(options)
        if duplicate := set(options) & (set(fit.options) | {"target", "df"}):
            raise ConfigError(f"Duplicate fit options: {sorted(duplicate)}")
        result = fn(fit.df, fit.species[0], **fit.options, **options)
        return CounterfactualResult(result.normalised, fit.species, metadata={"fit": result})
