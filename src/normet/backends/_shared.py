"""Shared internal helpers for AutoML/tree training backends."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from ..utils._config import available_cores
from ..utils._lazy import require
from ..utils._omp import tree_threads


@lru_cache(maxsize=1)
def _apple_silicon_p_cores() -> int | None:
    """Return physical performance-core (P-core) count on Apple Silicon macOS, or ``None``."""
    platform: str = sys.platform  # a plain str: mypy on Linux calls the rest unreachable
    if platform != "darwin":
        return None
    for key in ("hw.perflevel0.physicalcpu", "hw.physicalcpu"):
        try:
            out = subprocess.run(
                ["sysctl", "-n", key],
                capture_output=True,
                text=True,
                timeout=1.0,
                check=False,
            )
            if out.returncode == 0 and (val := int(out.stdout.strip())) >= 1:
                return val
        except (OSError, ValueError, subprocess.TimeoutExpired):
            continue
    return None


def configure_openmp_passive_wait() -> None:
    """Default OpenMP worker pools to passive sleep so multiple runtimes do not spin-fight.

    On macOS/conda environments where LightGBM, XGBoost, scikit-learn, and PyTorch can
    each link an independent ``libomp``, LLVM OpenMP's default 200 ms active spin-wait
    (``KMP_BLOCKTIME=200``) causes idle threads from one library to starve active threads
    of the next. Using ``setdefault`` preserves any explicit caller environment settings.
    """
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    os.environ.setdefault("KMP_BLOCKTIME", "0")
    if sys.platform == "darwin":
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def _coarse_parallel_threads(n_cores: int | None) -> int:
    """Thread budget for coarse-grained tree ensembles (RF / ExtraTrees) or large GBDTs.

    Respects explicit ``n_cores``, scheduler/cgroup quotas via :func:`available_cores`,
    and caps to Apple Silicon P-cores on macOS so heterogeneous E-cores do not straggle.
    """
    if n_cores is not None and int(n_cores) > 0:
        return int(n_cores)
    alloc = available_cores()
    p_cores = _apple_silicon_p_cores()
    if p_cores is not None:
        return max(1, min(alloc, p_cores, 8))
    return max(1, min(max(1, alloc - 1), 8))


def auto_train_threads(
    n_rows: int,
    n_cols: int,
    n_cores: int | None,
    *,
    fine_grained_omp: bool = True,
) -> int:
    """Resolve effective tree-training thread count.

    When ``n_cores`` is explicitly positive, honour it verbatim. When
    ``fine_grained_omp=False`` (coarse-grained tree-level parallelism such as
    ``RandomForest`` or ``ExtraTrees``), allocate up to the P-core / scheduler budget
    regardless of row count. For fine-grained per-leaf histogram OpenMP learners
    (``LightGBM``), small-to-medium records (< 25k rows) on macOS suffer barrier and
    multi-``libomp`` contention, so 1 thread is faster.
    """
    if tree_threads(None) == 1:
        return 1
    if n_cores is not None and int(n_cores) > 0:
        return int(n_cores)
    coarse = _coarse_parallel_threads(None)
    if not fine_grained_omp:
        return coarse
    if n_rows < 25_000 and n_rows * max(1, n_cols) < 500_000:
        if sys.platform == "darwin":
            return 1
        else:
            return min(2, coarse)
    if n_rows < 100_000:
        return min(4, coarse)
    return coarse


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
) -> tuple[list[str], pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Validate covariates/target and extract the training subset and boolean mask."""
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


def _row_dates(df: pd.DataFrame) -> pd.DatetimeIndex | None:
    """Time stamps of the rows, or None if the frame has no complete set."""
    if "date" in df.columns and pd.api.types.is_datetime64_any_dtype(df["date"]):
        dates = pd.DatetimeIndex(df["date"])
    elif isinstance(df.index, pd.DatetimeIndex):
        dates = df.index
    else:
        return None
    if dates.hasnans:
        return None
    return dates if dates.tz is None else dates.tz_convert("UTC").tz_localize(None)


def _day_embargo(dates: pd.DatetimeIndex, n_splits: int) -> int:
    """Time steps in one day, at most a quarter of a fold so that short records keep their data."""
    stamps = np.unique(dates.to_numpy())
    if len(stamps) < 2:
        return 0
    steps = round(float(np.timedelta64(1, "D") / np.median(np.diff(stamps))))
    return min(steps, len(stamps) // (4 * n_splits))


def tuning_folds(
    df: pd.DataFrame, strategy: str, n_splits: int, embargo: int | None
) -> list[tuple[np.ndarray, np.ndarray]] | None:
    """Contiguous folds for the hyperparameter search, or None for random ones.

    Neighbouring hours are nearly copies of each other. Random folds put them on both sides,
    so the search rewards trees that memorise the hour and stops boosting late. ``"auto"`` means
    blocks where the rows carry dates. *embargo* is the number of time steps left out on each side
    of a block; by default one day, at most a quarter of a fold.
    """
    from ..utils.cv import blocked_time_cv

    if strategy == "random":
        return None
    dates = _row_dates(df)
    if strategy == "auto" and (dates is None or dates.nunique() < n_splits):
        return None
    if dates is None:  # asked for blocks: take the rows as ordered in time
        dates = pd.date_range("2000-01-01", periods=len(df), freq="h")
    if embargo is None:
        embargo = _day_embargo(dates, n_splits)
    return list(blocked_time_cv(pd.DataFrame({"date": dates}), n_splits=n_splits, embargo=embargo))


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
