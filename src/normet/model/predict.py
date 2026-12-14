"""Model prediction helpers: :func:`ml_predict` and :func:`ml_predict_dask`."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..backends import backend_registry
from ..core.exceptions import DataError
from ..utils._lazy import require
from ..utils.features import model_feature_names
from ..utils.logging import get_logger

log = get_logger(__name__)

#: Rows from which :func:`ml_predict` tries the Rust tree kernel (bit-identical for
#: LightGBM gbdt/dart); below it the one-off tree extraction would not pay off.
_RUST_PREDICT_MIN_ROWS = 2_000


def ml_predict(
    model: Any,
    newdata: pd.DataFrame,
    *,
    chunk_size: int | None = None,
    num_threads: int | None = None,
    strict_features: bool = False,
) -> np.ndarray:
    """Predict with a registered AutoML model, aligning features and chunking large inputs."""
    model_type = getattr(model, "backend", None)
    if not model_type or not backend_registry.has(model_type):
        raise TypeError(
            f"Unsupported model backend '{model_type}'. Expected one of: {', '.join(backend_registry.available)}"
        )

    try:
        feature_cols = model_feature_names(model)
    except Exception as e:
        log.debug("model_feature_names failed (%s); falling back to all columns in `newdata`.", e)
        if newdata.shape[1] == 0:
            raise ValueError("`newdata` has no columns to predict on.") from e
        X = newdata
    else:
        use_cols = [c for c in feature_cols if c in newdata.columns]
        if len(use_cols) != len(feature_cols):
            missing = [c for c in feature_cols if c not in newdata.columns]
            if missing and strict_features:
                raise DataError(f"Missing required model feature(s) in newdata: {missing}")
            if missing:
                log.warning("Missing features in newdata (excluded from prediction): %s", missing)
        if newdata.shape[1] == 0:
            raise ValueError("`newdata` has no columns to predict on.")
        if not use_cols:
            raise ValueError("No model features found in `newdata`.")
        X = newdata.loc[:, use_cols]

    n_rows = len(X)
    if n_rows == 0:
        return np.array([], dtype=float)
    pkw = (
        {"num_threads": max(1, int(num_threads))}
        if num_threads is not None and model_type == "lightgbm"
        else {}
    )

    if n_rows >= _RUST_PREDICT_MIN_ROWS and isinstance(X, pd.DataFrame):
        from ..core.rust_accel import rust_tree_predict

        fast = rust_tree_predict(
            model,
            X,
            lambda part: np.asarray(model.predict(part, **pkw), dtype=float).reshape(-1),
        )
        if fast is not None:
            return fast

    try:
        default_cs = max(1_000, (256 * 1024**2) // (max(1, X.shape[1]) * 8))
        cs = int(chunk_size) if chunk_size is not None else int(default_cs)
        if cs > 0 and n_rows > cs:
            parts = [
                np.asarray(
                    model.predict(
                        X.iloc[s : s + cs] if hasattr(X, "iloc") else X[s : s + cs], **pkw
                    ),
                    dtype=float,
                ).reshape(-1)
                for s in range(0, n_rows, cs)
            ]
            yhat = np.concatenate(parts, axis=0)
        else:
            yhat = model.predict(X, **pkw)
        return np.asarray(yhat, dtype=float).reshape(-1)
    except Exception:
        log.exception("Prediction failed.")
        raise


def ml_predict_dask(
    model: Any,
    ddf: Any,
    *,
    chunk_size: int | None = None,
    strict_features: bool = False,
) -> Any:
    """Predict lazily over a Dask DataFrame by forwarding each partition to :func:`ml_predict`."""
    require("dask.dataframe", hint="pip install dask[dataframe]")
    require("dask.array", hint="pip install dask[array]")

    def _one(part: pd.DataFrame) -> np.ndarray:
        return (
            np.empty(0, dtype=float)
            if len(part) == 0
            else ml_predict(model, part, chunk_size=chunk_size, strict_features=strict_features)
        )

    return ddf.map_partitions(
        lambda p: pd.Series(_one(p), index=p.index), meta=("yhat", "f8")
    ).to_dask_array(lengths=True)
