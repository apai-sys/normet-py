"""Shared internal helpers for AutoML/tree training backends."""

from __future__ import annotations

import logging
import os
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from ..utils._lazy import require


def auto_train_threads(n_rows: int, n_cols: int, n_cores: int | None) -> int:
    """Resolve effective tree-training thread count.

    When ``n_cores`` is explicitly positive, honour it verbatim. Otherwise size threads
    adaptively: on small-to-medium air-quality records (< 25k rows, e.g. 1-3 years hourly)
    OpenMP barrier synchronisation per leaf split dominates histogram work (causing a
    4-15x slowdown on macOS ARM64 libomp), so 1 thread is dramatically faster.
    """
    if n_cores is not None and int(n_cores) > 0:
        return int(n_cores)
    avail = max(1, (os.cpu_count() or 4) - 1)
    if n_rows < 25_000 and n_rows * max(1, n_cols) < 500_000:
        return 1
    if n_rows < 100_000:
        return max(1, min(4, avail))
    return max(1, min(8, avail))


def resolve_sample_weight(
    sample_weight: str | np.ndarray | pd.Series | None,
    df_full: pd.DataFrame,
    df_sub: pd.DataFrame,
    train_mask: np.ndarray | None,
) -> np.ndarray | None:
    """Resolve and validate finite non-negative sample weights aligned to *df_sub*."""
    if sample_weight is None:
        return None
    if isinstance(sample_weight, str):
        if sample_weight not in df_sub.columns:
            raise ValueError(f"sample_weight column {sample_weight!r} not found in DataFrame.")
        arr: npt.NDArray[np.float64] = pd.to_numeric(
            df_sub[sample_weight], errors="coerce"
        ).to_numpy(dtype=float)
    elif isinstance(sample_weight, pd.Series) and len(sample_weight) == len(df_full):
        if sample_weight.index.equals(df_full.index):
            arr = pd.to_numeric(sample_weight.loc[df_sub.index], errors="coerce").to_numpy(
                dtype=float
            )
        else:
            raw_s = pd.to_numeric(sample_weight, errors="coerce").to_numpy(dtype=float)
            arr = raw_s[train_mask] if train_mask is not None else raw_s
    else:
        raw = np.asarray(sample_weight, dtype=float).reshape(-1)
        if len(raw) == len(df_sub):
            arr = raw
        elif len(raw) == len(df_full) and train_mask is not None:
            arr = raw[train_mask]
        else:
            raise ValueError(
                f"sample_weight length ({len(raw)}) does not match training rows ({len(df_sub)}) "
                f"or input frame ({len(df_full)})."
            )
    if not np.all(np.isfinite(arr)):
        bad = ~np.isfinite(arr)
        warnings.warn(
            f"{int(np.sum(bad))} non-finite `sample_weight` value(s) were dropped (given weight 0).",
            UserWarning,
            stacklevel=2,
        )
        arr = np.where(bad, 0.0, arr)
    if np.any(arr < 0.0):
        raise ValueError("`sample_weight` must contain non-negative values.")
    return arr


def prepare_training_frame(
    df: pd.DataFrame,
    target: str,
    covariates: list[str] | None,
    variables: list[str] | None,
) -> tuple[list[str], pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Validate covariates/target and extract the training subset and boolean mask."""
    if variables is not None:
        warnings.warn(
            "`variables` is deprecated, use `covariates` instead.", DeprecationWarning, stacklevel=3
        )
        if covariates is None:
            covariates = variables
    if not covariates:
        raise ValueError("`covariates` must be a non-empty list.")
    if len(covariates) != len(set(covariates)):
        raise ValueError("`covariates` contains duplicates.")
    missing = set(covariates + [target]) - set(df.columns)
    if missing:
        raise ValueError(f"Columns not found in df: {sorted(missing)}")
    if "set" in df.columns:
        train_mask = (df["set"] == "training").to_numpy()
        df_sub = df.loc[train_mask]
        if df_sub.empty:
            train_mask, df_sub = np.ones(len(df), dtype=bool), df
    else:
        train_mask, df_sub = np.ones(len(df), dtype=bool), df
    df_train = df_sub[[target] + covariates]
    if df_train[covariates].shape[1] == 0:
        raise ValueError("No predictor columns available after preprocessing.")
    return covariates, df_sub, df_train, train_mask


def save_joblib_model(
    model: Any, path: str | Path, filename: str, label: str, logger: logging.Logger
) -> str:
    """Persist ``model`` via joblib, appending ``.joblib`` if ``filename`` has no suffix."""
    joblib = require("joblib", hint="pip install joblib")
    folder = Path(path)
    folder.mkdir(parents=True, exist_ok=True)
    if not Path(filename).suffix:
        filename = f"{filename}.joblib"
    model_path = folder / filename
    joblib.dump(model, str(model_path))
    logger.info("Saved %s model to %s", label, model_path)
    return str(model_path)


def resolve_model_file(path: str | Path, filename: str | None, label: str) -> Path:
    """Resolve a ``.joblib`` / ``.pkl`` file from a file path, directory, or newest candidate."""
    p = Path(path)
    if filename is None and p.is_file():
        if p.suffix.lower() not in {".joblib", ".pkl"}:
            raise FileNotFoundError(f"Unsupported model file (expect .joblib/.pkl): '{p.name}'")
        return p
    folder = p if p.is_dir() else p.parent
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: '{folder}'")
    if filename:
        target = folder / filename
        if not target.exists():
            raise FileNotFoundError(f"Specified model file not found: {target}")
        return target
    candidates = [
        f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in {".joblib", ".pkl"}
    ]
    if not candidates:
        raise FileNotFoundError(f"No {label} model files (.joblib/.pkl) found under '{folder}'.")
    return max(candidates, key=lambda f: f.stat().st_mtime)
