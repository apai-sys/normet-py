# src/normet/model/__init__.py
"""Model training, prediction, and persistence utilities.

This subpackage provides a unified interface for training, predicting,
saving, and loading models across registered AutoML backends (see
:data:`normet.backends.backend_registry`).
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

    from ..core.protocols import PredictableModel
    from .io import load_model, load_model_metadata, save_model
    from .predict import ml_predict
    from .train import build_model, train_model

__all__ = [
    "build_model",
    "train_model",
    "ml_predict",
    "load_model",
    "load_model_metadata",
    "save_model",
]


def __getattr__(name: str) -> Any:
    """Keep the default adapters importable without loading numerical libraries."""
    if name == "predict":
        return import_module(".predict", __name__)
    if name == "train":
        return import_module(".train", __name__)
    if name == "io":
        return import_module(".io", __name__)
    if name not in __all__:
        raise AttributeError(name)
    if name == "ml_predict":
        from . import predict

        value = predict.ml_predict
    elif name in {"build_model", "train_model"}:
        from . import train

        value = getattr(train, name)
    else:
        from . import io

        value = getattr(io, name)
    globals()[name] = value
    return value


def _default_predict(model: PredictableModel, data: pd.DataFrame, **kwargs: Any) -> np.ndarray:
    from .predict import ml_predict

    return ml_predict(model, data, **kwargs)


def _default_train(**kwargs: Any) -> object:
    from .train import train_model

    return train_model(**kwargs)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | {"predict", "train", "io"})
