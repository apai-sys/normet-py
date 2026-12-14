"""Model training helpers: :func:`build_model` and :func:`train_model`."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..backends import backend_registry
from ..utils._config import DEFAULT_SEED
from ..utils.logging import get_logger
from ..utils.prepare import log1p_target, prepare_data

log = get_logger(__name__)
__all__ = ["build_model", "train_model"]


def _clean_sample_weight(weights: np.ndarray, *, where: str) -> tuple[np.ndarray, int]:
    bad = ~np.isfinite(weights)
    n_bad = int(np.sum(bad))
    if n_bad:
        warnings.warn(
            f"{n_bad} non-finite `sample_weight` value(s) in the {where} were dropped (given weight 0).",
            UserWarning,
            stacklevel=3,
        )
        weights = np.where(bad, 0.0, weights)
    if np.any(weights < 0.0):
        raise ValueError("`sample_weight` must contain non-negative values.")
    return weights, n_bad


def _train_backend(_cache_key: str, *, be: Any, df: pd.DataFrame, **train_kw: Any) -> object:
    return be.train(df, **train_kw)


def build_model(
    df: pd.DataFrame,
    target: str,
    *,
    backend: str = "flaml",
    covariates: list[str] | None = None,
    split_method: str = "random",
    train_fraction: float = 0.75,
    model_config: dict[str, Any] | None = None,
    seed: int = DEFAULT_SEED,
    verbose: bool = False,
    drop_time_features: bool = False,
    n_cores: int | None = None,
    cache: str | Path | None = None,
    impute: str = "median",
    max_gap: int | None = 6,
    embargo: int = 0,
    circular_cols: Sequence[str] | None = None,
    deduplicate: str | None = None,
    strict_covariates: bool = False,
    log_transform: bool = False,
    sample_weight: str | np.ndarray | pd.Series | None = None,
    local_time: bool = False,
) -> tuple[pd.DataFrame, object]:
    """Prepare *df* and train a model with the selected registered AutoML backend.

    Parameters
    ----------
    covariates : list[str]
        Required, non-empty predictor names.
    split_method : str, default="random"
        Data split strategy.
    verbose : bool, default=False
        Verbose logging.
    """
    backend = (backend or "flaml").lower()
    backend_registry.get(backend)
    if not covariates:
        raise ValueError("`covariates` must be provided and non-empty.")

    variables = (
        [c for c in covariates if c not in {"date_unix", "day_julian", "weekday", "hour"}]
        if drop_time_features
        else list(covariates)
    )
    df_in, prep_covs, sw_forward = df, list(variables), sample_weight
    tmp_sw = "__normet_sample_weight__"
    if isinstance(sample_weight, str):
        if sample_weight not in df_in.columns:
            raise ValueError(f"sample_weight column {sample_weight!r} not found in DataFrame.")
        clean_col, n_bad = _clean_sample_weight(
            pd.to_numeric(df_in[sample_weight], errors="coerce").to_numpy(dtype=float),
            where=f"column {sample_weight!r}",
        )
        if n_bad:
            df_in = df_in.copy()
            df_in[sample_weight] = clean_col
        if sample_weight not in prep_covs:
            prep_covs.append(sample_weight)
    elif sample_weight is not None:
        raw_sw = np.asarray(sample_weight, dtype=float).reshape(-1)
        if len(raw_sw) != len(df_in):
            raise ValueError(
                f"sample_weight length ({len(raw_sw)}) must match input df ({len(df_in)})."
            )
        clean_sw, _ = _clean_sample_weight(raw_sw, where="array")
        df_in = df_in.copy()
        df_in[tmp_sw] = clean_sw
        prep_covs.append(tmp_sw)

    df_prep = prepare_data(
        df=df_in,
        target=target,
        covariates=prep_covs,
        split_method=split_method,
        train_fraction=train_fraction,
        seed=seed,
        impute=impute,
        max_gap=max_gap,
        embargo=embargo,
        circular_cols=circular_cols,
        deduplicate=deduplicate,
        strict_covariates=strict_covariates,
        local_time=local_time,
    )
    if tmp_sw in df_prep.columns:
        sw_forward = df_prep.pop(tmp_sw).to_numpy(dtype=float)

    variables = [c for c in variables if c in df_prep.columns]
    if not variables:
        raise ValueError(
            "None of the requested features remain after prepare_data(). Check `covariates` and your input columns."
        )
    if "value" in df_prep.columns:
        target_col = "value"
    elif target in df_prep.columns:
        target_col, df_prep = target, df_prep.copy()
        df_prep["value"] = df_prep[target]
    else:
        raise ValueError(
            f"Target column not found after prepare_data(); tried 'value' and '{target}'. Columns: {list(df_prep.columns)}"
        )

    if log_transform:
        df_prep = log1p_target(df_prep, target_col)
    model = train_model(
        df=df_prep,
        target=target_col,
        backend=backend,
        covariates=variables,
        model_config=model_config,
        seed=seed,
        verbose=verbose,
        n_cores=n_cores,
        cache=cache,
        sample_weight=sw_forward,
    )
    log.info("Model trained with backend=%s", backend)
    return df_prep, model


def train_model(
    df: pd.DataFrame,
    *,
    target: str = "value",
    backend: str = "flaml",
    covariates: list[str] | None = None,
    model_config: dict[str, Any] | None = None,
    seed: int = DEFAULT_SEED,
    verbose: bool = False,
    n_cores: int | None = None,
    cache: str | Path | None = None,
    sample_weight: str | np.ndarray | pd.Series | None = None,
) -> object:
    """Train a model on a prepared DataFrame via the registered backend (with optional joblib cache).

    Parameters
    ----------
    covariates : list[str]
        Required, non-empty, unique predictor names.
    model_config : dict, optional
        Backend-specific training options.
    verbose : bool, default=False
        Verbose logging.

    Raises
    ------
    ValueError
        If covariates are missing, empty, duplicated, or absent. Backend errors propagate unchanged.

    Notes
    -----
    Uses ``set == 'training'`` rows when a ``set`` column is present.
    """
    backend = (backend or "flaml").lower()
    be = backend_registry.get(backend)
    if not covariates:
        raise ValueError("`covariates` must be a non-empty list.")
    if len(covariates) != len(set(covariates)):
        raise ValueError("`covariates` contains duplicates.")
    missing = set(covariates + [target]) - set(df.columns)
    if missing:
        raise ValueError(f"Columns not found in df: {sorted(missing)}")

    train_kw: dict[str, Any] = dict(
        target=target,
        covariates=covariates,
        model_config=model_config,
        seed=seed,
        verbose=verbose,
        n_cores=n_cores,
    )
    if sample_weight is not None:
        train_kw["sample_weight"] = sample_weight
    if cache is None:
        return be.train(df, **train_kw)

    from ..utils.cache import (
        config_hash,
        dataframe_hash,
        dependency_versions,
        make_memory,
        package_version,
    )

    extra = [c for c in ("date", "set") if c in df.columns]
    if isinstance(sample_weight, str) and sample_weight in df.columns:
        extra.append(sample_weight)
        sw_key: Any = sample_weight
    elif sample_weight is not None:
        sw_key = dataframe_hash(
            pd.DataFrame({"sw": np.asarray(sample_weight, dtype=float).reshape(-1)})
        )
    else:
        sw_key = None

    key_cols = list(dict.fromkeys([*covariates, target, *extra]))
    cache_key = config_hash(
        package_version(),
        dependency_versions(),
        backend,
        target,
        list(covariates),
        model_config,
        seed,
        sw_key,
        dataframe_hash(df[key_cols]),
    )
    return make_memory(cache).cache(_train_backend, ignore=["be", "df"])(
        cache_key, be=be, df=df, **train_kw
    )
