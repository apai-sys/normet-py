"""AutoML modeling backend protocol and global ``backend_registry``."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import pandas as pd

from ..utils._config import DEFAULT_SEED


@runtime_checkable
class Backend(Protocol):
    """Interface every normet backend satisfies (``name``, ``train``, ``save``, ``load``)."""

    name: str

    def train(
        self,
        df: pd.DataFrame,
        target: str = "value",
        covariates: list[str] | None = None,
        variables: list[str] | None = None,
        model_config: dict[str, Any] | None = None,
        seed: int = DEFAULT_SEED,
        verbose: bool = False,
        n_cores: int | None = None,
    ) -> object:
        """Train a model and return it with ``.backend`` set."""

    def save(self, model: object, path: str = ".", filename: str = "automl.joblib") -> str:
        """Persist a trained model to disk."""

    def load(self, path: str = ".", filename: str | None = None) -> object:
        """Load a previously saved model from disk."""


class BackendRegistry:
    """Global registry of available :class:`Backend` implementations."""

    def __init__(self) -> None:
        self._backends: dict[str, Backend] = {}

    def register(self, backend: Backend) -> None:
        """Register a :class:`Backend`-compatible object."""
        if not isinstance(backend, Backend):
            raise TypeError(
                f"Expected a Backend, got {type(backend).__name__}. "
                "Make sure the object has 'name', 'train', 'save', and 'load'."
            )
        self._backends[backend.name.lower()] = backend

    def get(self, name: str) -> Backend:
        """Look up a backend by case-insensitive name."""
        key = name.lower()
        if key not in self._backends:
            raise ValueError(
                f"Unknown backend '{name}'. Available: {', '.join(sorted(self._backends))}"
            )
        return self._backends[key]

    def has(self, name: str) -> bool:
        """Check whether a backend is registered."""
        return name.lower() in self._backends

    @property
    def available(self) -> list[str]:
        """Sorted list of registered backend names."""
        return sorted(self._backends)


backend_registry = BackendRegistry()

from .flaml_backend import backend as _flaml_backend  # noqa: E402
from .flaml_backend import load_flaml, save_flaml, train_flaml  # noqa: E402
from .lgb_backend import LgbModel, load_lgb, save_lgb, train_lgb  # noqa: E402
from .lgb_backend import backend as _lgb_backend  # noqa: E402

backend_registry.register(_flaml_backend)
backend_registry.register(_lgb_backend)

__all__ = [
    "Backend",
    "BackendRegistry",
    "backend_registry",
    "train_flaml",
    "save_flaml",
    "load_flaml",
    "train_lgb",
    "save_lgb",
    "load_lgb",
    "LgbModel",
]
