"""Model prediction helpers: :func:`ml_predict` and :func:`ml_predict_dask`."""

from __future__ import annotations

import warnings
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
    strict_features: bool = True,
) -> np.ndarray:
    """Predict with a registered AutoML model, aligning features and chunking large inputs.

    Columns are put in the model's feature order; extra columns in ``newdata`` are ignored.

    Parameters
    ----------
    model
        A model from :func:`normet.train_model` (``backend`` ``"flaml"`` or ``"lightgbm"``).
    newdata
        Rows to predict, holding every feature the model was trained on.
    chunk_size
        Rows per ``predict`` call; default keeps each chunk near 256 MiB.
    num_threads
        LightGBM threads (ignored by FLAML).
    strict_features
        If True (default), a model feature missing from ``newdata`` raises
        :class:`~normet.core.exceptions.DataError`. A model has no prediction without one
        of its inputs: the LightGBM wrapper would read the absent column as missing in every
        row, which it treats as 0 unless the model was trained with ``native_nan``. On
        synthetic hourly data (noise SD 3) dropping temperature or wind speed moved the
        mean prediction by -8 and +16. Set False only to reproduce that behaviour, with a
        warning; FLAML cannot predict without the column either way.

    Returns
    -------
    numpy.ndarray
        One prediction per row of ``newdata``.
    """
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
        if newdata.shape[1] == 0:
            raise ValueError("`newdata` has no columns to predict on.")
        use_cols = [c for c in feature_cols if c in newdata.columns]
        if len(use_cols) != len(feature_cols):
            missing = [c for c in feature_cols if c not in newdata.columns]
            if missing and strict_features:
                raise DataError(
                    f"newdata lacks model feature(s) {missing}; the model was trained on "
                    f"{list(feature_cols)}. Add the column(s): without them a prediction "
                    "is not defined (strict_features=False reads them as missing values)."
                )
            if missing:
                log.warning(
                    "newdata lacks model feature(s) %s. strict_features=False: the model "
                    "reads them as missing in every row (LightGBM treats that as 0 unless "
                    "trained with native_nan), so these predictions are not the model's "
                    "conditional mean.",
                    missing,
                )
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
    strict_features: bool = True,
) -> Any:
    """Predict lazily over a Dask DataFrame by forwarding each partition to :func:`ml_predict`.

    .. deprecated:: 0.3
        Use :func:`ml_predict` (which already performs memory-bounded chunked inference
        and Safe-Rust batch tree evaluation) or :func:`~normet.multisite_apply`.

    ``strict_features`` is passed on: by default a missing model feature raises
    :class:`~normet.core.exceptions.DataError` (see :func:`ml_predict`).
    """
    warnings.warn(
        "ml_predict_dask() is deprecated and scheduled for removal in a future release; "
        "use ml_predict() (chunked + Safe-Rust accelerated) or multisite_apply() instead.",
        DeprecationWarning,
        stacklevel=2,
    )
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
