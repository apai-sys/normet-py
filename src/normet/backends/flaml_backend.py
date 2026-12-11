"""FLAML AutoML backend: training, persistence, and the ``flaml`` registry entry."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..core.exceptions import ModelError
from ..utils._config import DEFAULT_SEED
from ..utils._lazy import require
from ..utils.logging import get_logger
from ._shared import (
    auto_train_threads,
    prepare_training_frame,
    resolve_model_file,
    resolve_sample_weight,
    save_joblib_model,
)

log = get_logger(__name__)

__all__ = ["train_flaml", "save_flaml", "load_flaml"]

_PASSTHROUGH = {
    "time_budget",
    "max_iter",
    "metric",
    "estimator_list",
    "task",
    "eval_method",
    "verbose",
    "n_jobs",
    "split_type",
    "n_splits",
    "groups",
    "custom_hp",
}
_BACKEND_ONLY_KEYS = {"save_model", "path", "filename", "cv_strategy", "cv_folds"}


def _import_flaml_automl() -> Any:
    """Dynamically import FLAML's AutoML class."""
    return require("flaml.automl:AutoML", hint="pip install flaml")


def save_flaml(model: Any, path: str | Path = ".", filename: str = "automl.joblib") -> str:
    """Save a FLAML AutoML model to *path*/*filename* via joblib."""
    return save_joblib_model(model, path, filename, "FLAML", log)


def load_flaml(path: str | Path = ".", filename: str | None = None) -> object:
    """Load a FLAML model saved with :func:`save_flaml` and tag ``backend='flaml'``."""
    joblib = require("joblib", hint="pip install joblib")
    target = resolve_model_file(path, filename, "FLAML")
    model = joblib.load(str(target))
    if getattr(model, "backend", None) != "flaml":
        try:
            model.backend = "flaml"
        except Exception as e:
            log.debug("Could not set .backend on loaded model: %s", e)
    log.info("Loaded FLAML model from %s", target)
    return model


def train_flaml(
    df: pd.DataFrame,
    target: str = "value",
    covariates: list[str] | None = None,
    variables: list[str] | None = None,
    model_config: dict[str, Any] | None = None,
    seed: int = DEFAULT_SEED,
    verbose: bool = False,
    n_cores: int | None = None,
    sample_weight: str | np.ndarray | pd.Series | None = None,
) -> object:
    """Train a model with FLAML AutoML and tag it with ``backend='flaml'``."""
    covariates, df_sub, df_train, train_mask = prepare_training_frame(
        df, target, covariates, variables
    )
    weights_vec = resolve_sample_weight(sample_weight, df, df_sub, train_mask)
    default_cfg: dict[str, Any] = {
        "max_iter": 30,
        "time_budget": -1,
        "metric": "r2",
        "estimator_list": ["lgbm"],
        "task": "regression",
        "eval_method": "auto",
        "save_model": False,
        "path": ".",
        "filename": "automl.joblib",
        "verbose": 3 if verbose else 0,
        "n_jobs": auto_train_threads(len(df_train), len(covariates), n_cores),
    }
    if model_config:
        if "time_budget" in model_config and "max_iter" not in model_config:
            default_cfg.pop("max_iter", None)
        default_cfg.update(model_config)
    ignored = set(model_config or {}) - _PASSTHROUGH - _BACKEND_ONLY_KEYS
    if ignored:
        log.warning(
            "FLAML backend ignoring unsupported model_config key(s): %s", ", ".join(sorted(ignored))
        )
    automl_kwargs = {k: default_cfg[k] for k in _PASSTHROUGH if k in default_cfg}
    X_tr, y_tr = df_train[covariates], df_train[target]
    cv_strategy = str((model_config or {}).get("cv_strategy", "auto")).lower()
    if cv_strategy not in {"auto", "random", "blocked", "time"}:
        raise ValueError(
            f"Unknown FLAML `cv_strategy` {cv_strategy!r}; expected 'auto', 'random', 'blocked', or 'time'."
        )
    if cv_strategy in {"blocked", "time"} and "split_type" not in (model_config or {}):
        if "date" in df_sub.columns and pd.api.types.is_datetime64_any_dtype(df_sub["date"]):
            sort_pos = np.argsort(df_sub["date"].to_numpy(), kind="stable")
            X_tr = X_tr.iloc[sort_pos].reset_index(drop=True)
            y_tr = y_tr.iloc[sort_pos].reset_index(drop=True)
            if weights_vec is not None:
                weights_vec = weights_vec[sort_pos]
        if cv_strategy == "blocked" and len(X_tr) >= 2:
            n_sp = max(
                2,
                min(
                    int(default_cfg.get("n_splits") or default_cfg.get("cv_folds") or 5), len(X_tr)
                ),
            )
            groups = np.empty(len(X_tr), dtype=np.int64)
            for gid, blk in enumerate(np.array_split(np.arange(len(X_tr)), n_sp)):
                groups[blk] = gid
            automl_kwargs.update(
                {"split_type": "group", "eval_method": "cv", "n_splits": n_sp, "groups": groups}
            )
        elif cv_strategy == "time":
            automl_kwargs["split_type"] = "time"
    if weights_vec is not None:
        automl_kwargs["sample_weight"] = weights_vec

    automl = _import_flaml_automl()()
    emit = log.info if verbose else log.debug
    emit(
        "Training FLAML AutoML: X shape=%s, target='%s' (n_jobs=%s)",
        X_tr.shape,
        target,
        automl_kwargs.get("n_jobs", "auto"),
    )

    flaml_logger = logging.getLogger("flaml.automl")
    prev_level = flaml_logger.level
    progress_handler: logging.Handler | None = None
    if verbose:

        class _FlamlProgressHandler(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                msg = record.getMessage().strip()
                if msg and (
                    "iteration" in msg or "best" in msg.lower() or "current" in msg.lower()
                ):
                    log.info("FLAML: %s", msg)

        progress_handler = _FlamlProgressHandler(level=logging.INFO)
        flaml_logger.addHandler(progress_handler)
        if flaml_logger.level == logging.NOTSET or flaml_logger.level > logging.INFO:
            flaml_logger.setLevel(logging.INFO)
    try:
        automl.fit(X_train=X_tr, y_train=y_tr, seed=seed, **automl_kwargs)
        if getattr(automl, "model", None) is None:
            # A wall-clock budget that ends before the first trial does (a slow or busy
            # machine) leaves FLAML with no model, and its predict() then returns a
            # bare None. The budget caps the search; it is no reason to return nothing:
            # fit the search's low-cost starting configuration once, untimed.
            log.warning(
                "FLAML trained no estimator within time_budget=%s s; fitting its starting configuration once, without a time limit.",
                automl_kwargs.get("time_budget"),
            )
            automl = _import_flaml_automl()()
            automl.fit(
                X_train=X_tr,
                y_train=y_tr,
                seed=seed,
                **{**automl_kwargs, "time_budget": -1, "max_iter": 1},
            )
    finally:
        if progress_handler is not None:
            flaml_logger.removeHandler(progress_handler)
            flaml_logger.setLevel(prev_level)
    if getattr(automl, "model", None) is None:
        raise ModelError("FLAML trained no estimator, even its starting configuration.")
    emit("FLAML best_estimator=%s | best_config=%s", automl.best_estimator, automl.best_config)
    if default_cfg.get("save_model", False):
        save_flaml(
            automl,
            path=default_cfg.get("path", "."),
            filename=default_cfg.get("filename", "automl.joblib"),
        )
    automl.backend = "flaml"
    return automl


class _FlamlBackend:
    """Backend-compatible wrapper around the FLAML functions."""

    name = "flaml"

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
        sample_weight: str | np.ndarray | pd.Series | None = None,
    ) -> object:
        return train_flaml(
            df,
            target=target,
            covariates=covariates,
            variables=variables,
            model_config=model_config,
            seed=seed,
            verbose=verbose,
            n_cores=n_cores,
            sample_weight=sample_weight,
        )

    def save(self, model: object, path: str = ".", filename: str = "automl.joblib") -> str:
        return save_flaml(model, path=path, filename=filename)

    def load(self, path: str = ".", filename: str | None = None) -> object:
        return load_flaml(path=path, filename=filename)


backend = _FlamlBackend()
