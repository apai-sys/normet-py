"""Optional on-disk joblib caching and content-hashing helpers."""

from __future__ import annotations

import hashlib
import inspect
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from ._lazy import require
from .logging import get_logger

log = get_logger(__name__)

__all__ = [
    "make_memory",
    "dataframe_hash",
    "config_hash",
    "model_hash",
    "package_version",
    "dependency_versions",
    "callable_hash",
]
_RESULT_PACKAGES = ("lightgbm", "flaml", "xgboost", "scikit-learn", "numpy", "pandas", "scipy")


def package_version() -> str:
    """Return the installed ``normet`` version string for cache keys."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("normet")
    except PackageNotFoundError:
        return "unknown"


@lru_cache(maxsize=1)
def dependency_versions() -> tuple[tuple[str, str], ...]:
    """Return installed versions of numeric/model packages that affect cached outputs."""
    from importlib.metadata import PackageNotFoundError, version

    found = []
    for name in _RESULT_PACKAGES:
        try:
            found.append((name, version(name)))
        except PackageNotFoundError:
            continue
    return tuple(found)


def load_cloudpickle() -> Any:
    """Return cloudpickle; joblib carried its own copy before 1.6 and depends on it since."""
    try:
        import cloudpickle

        return cloudpickle
    except ImportError:
        from joblib.externals import cloudpickle

        return cloudpickle


def callable_hash(fn: Any) -> str:
    """Return a cross-process SHA-1 fingerprint of a callable and its captured state."""
    try:
        blob = load_cloudpickle().dumps(fn)
    except Exception:
        return config_hash("repr", repr(fn))
    try:
        source = inspect.getsource(fn)
    except (OSError, TypeError):
        source = ""
    digest = hashlib.sha1(blob)
    digest.update(b"\0")
    digest.update(source.encode("utf-8", "replace"))
    return digest.hexdigest()


def make_memory(
    location: str | Path = ".normet_cache", *, verbose: int = 0, bytes_limit: int | None = None
) -> Any:
    """Create a :class:`joblib.Memory` cache bound to *location* with optional size pruning."""
    joblib = require("joblib", hint="pip install joblib")
    p = Path(location)
    p.mkdir(parents=True, exist_ok=True)
    mem = joblib.Memory(location=str(p), verbose=verbose)
    if bytes_limit is not None:
        mem.reduce_size(bytes_limit=int(bytes_limit))
    log.info("normet cache directory: %s", p.resolve())
    return mem


def dataframe_hash(
    df: pd.DataFrame, *, cols: Sequence[str] | None = None, include_index: bool = True
) -> str:
    """Compute a stable SHA-1 content, schema, and dtype hash of ``df``."""
    sub = df[list(cols)] if cols else df
    row_hash = pd.util.hash_pandas_object(sub, index=include_index, encoding="utf8")
    digest = hashlib.sha1()
    digest.update("|".join(f"{name}:{dtype}" for name, dtype in sub.dtypes.items()).encode("utf-8"))
    digest.update(b"\x00")
    digest.update(row_hash.values.tobytes())  # type: ignore[union-attr]
    return digest.hexdigest()


def model_hash(model: Any) -> str:
    """Compute a pickle-based content hash of a trained model via ``joblib.hash``."""
    return str(require("joblib", hint="pip install joblib").hash(model))


def config_hash(*objs: Any) -> str:
    """Compute a SHA-1 hash of the ``repr`` of configuration objects."""
    return hashlib.sha1("||".join(repr(o) for o in objs).encode("utf-8")).hexdigest()
