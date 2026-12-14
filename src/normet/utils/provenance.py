"""Lightweight provenance containers (:class:`NormetRun`) and joblib+JSON archiving."""

from __future__ import annotations

import datetime as _dt
import json
import os
import platform
import socket
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from ._lazy import require
from .cache import config_hash, dataframe_hash
from .logging import get_logger

log = get_logger(__name__)
__all__ = ["NormetRun", "make_run", "save_run", "load_run"]


def _normet_version() -> str:
    try:
        from importlib.metadata import version

        return version("normet")
    except Exception:
        return "0.0.0+unknown"


@dataclass
class NormetRun:
    """Container bundling a result, optional model/prepared frame, and provenance metadata."""

    result: Any
    model: Any | None = None
    df_prep: pd.DataFrame | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        return f"<NormetRun kind={self.metadata.get('kind', 'run')} normet={self.metadata.get('normet_version', '?')} at={self.metadata.get('timestamp', '?')}>"


def make_run(
    result: Any,
    *,
    kind: str,
    config: dict[str, Any] | None = None,
    df: pd.DataFrame | None = None,
    df_prep: pd.DataFrame | None = None,
    model: Any | None = None,
    seed: int | None = None,
    extra: dict[str, Any] | None = None,
) -> NormetRun:
    """Build a :class:`NormetRun` with auto-filled environment, data, and config provenance."""
    meta: dict[str, Any] = {
        "kind": kind,
        "normet_version": _normet_version(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "host": socket.gethostname(),
        "user": os.environ.get("USER") or os.environ.get("USERNAME"),
        "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "seed": seed,
    }
    if df is not None:
        try:
            meta["data_hash"] = dataframe_hash(df)
            meta["data_shape"] = list(df.shape)
        except Exception as e:
            log.debug("data_hash failed: %s", e)
    if config is not None:
        meta["config"] = config
        try:
            meta["config_hash"] = config_hash(config)
        except Exception as e:
            log.debug("config_hash failed: %s", e)
    if extra:
        meta["extra"] = dict(extra)
    return NormetRun(result=result, model=model, df_prep=df_prep, metadata=meta)


def _coerce_json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, bool | int | float | str):
        return obj
    if isinstance(obj, list | tuple):
        return [_coerce_json_safe(v) for v in obj]
    if isinstance(obj, dict):
        return {str(k): _coerce_json_safe(v) for k, v in obj.items()}
    return repr(obj)


def save_run(run: NormetRun, path: str | Path, *, compress: int = 3) -> dict[str, str]:
    """Persist a :class:`NormetRun` as ``{path}.joblib`` + ``{path}.meta.json``."""
    joblib = require("joblib", hint="pip install joblib")
    p = Path(path)
    p = p.with_suffix("") if p.suffix == ".joblib" else p
    p.parent.mkdir(parents=True, exist_ok=True)
    art, meta = p.with_suffix(".joblib"), p.with_suffix(".meta.json")
    joblib.dump(run, str(art), compress=compress)
    meta.write_text(
        json.dumps(_coerce_json_safe(run.metadata), indent=2, sort_keys=True), encoding="utf-8"
    )
    log.info("Saved NormetRun → %s (+ %s)", art, meta.name)
    return {"artifact": str(art), "metadata": str(meta)}


def load_run(path: str | Path) -> NormetRun:
    """Load a :class:`NormetRun` previously saved via :func:`save_run`."""
    joblib = require("joblib", hint="pip install joblib")
    p = Path(path)
    art = p if p.suffix == ".joblib" else p.with_suffix(".joblib")
    if not art.exists():
        raise FileNotFoundError(f"NormetRun artifact not found: {art}")
    run = joblib.load(str(art))
    if not isinstance(run, NormetRun):
        raise TypeError(f"Loaded object is not a NormetRun: {type(run).__name__}")
    return run
