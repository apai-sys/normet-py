"""Lightweight provenance containers (:class:`NormetRun`) and joblib+JSON archiving."""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os
import platform
import socket
import sys
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, BinaryIO

import pandas as pd

from ..core.exceptions import DataError
from ._atomic import atomic_output, sha256_stream, staged_path, sync_file
from ._lazy import require
from .cache import config_hash, dataframe_hash, dependency_versions
from .logging import get_logger

log = get_logger(__name__)
__all__ = ["NormetRun", "make_run", "save_run", "load_run", "inspect_run"]


def _normet_version() -> str:
    try:
        from importlib.metadata import version

        return version("normet")
    except Exception:
        return "0.0.0+unknown"


@lru_cache(maxsize=1)
def source_fingerprint(root: Path | None = None) -> str:
    """Distinguish editable installs and local builds sharing a version."""
    root = root or Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.suffix in {".py", ".so", ".pyd", ".dylib"} and path.is_file():
            digest.update(path.relative_to(root).as_posix().encode())
            with path.open("rb") as f:
                digest.update(sha256_stream(f).encode())
    return digest.hexdigest()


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
        "dependencies": dict(dependency_versions()),
        "source_sha256": source_fingerprint(),
        "normet_version": _normet_version(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "host": socket.gethostname(),
        "user": os.environ.get("USER") or os.environ.get("USERNAME"),
        "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "seed": seed,
    }
    if isinstance(result, pd.DataFrame):
        meta["result_shape"] = list(result.shape)
        for key in (
            "normalise_integration",
            "chronos_run_spec",
            "expected_sites",
            "failed_sites",
            "empty_sites",
            "successful_sites",
            "reused_sites",
            "attempt_log",
        ):
            if key in result.attrs:
                meta[key] = result.attrs[key]
    if df_prep is not None:
        try:
            meta["prepared_hash"] = dataframe_hash(df_prep)
        except TypeError as exc:
            log.debug("prepared_hash failed: %s", exc)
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
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if obj is None or isinstance(obj, bool | int | float | str):
        return obj
    if isinstance(obj, list | tuple):
        return [_coerce_json_safe(v) for v in obj]
    if isinstance(obj, dict):
        return {str(k): _coerce_json_safe(v) for k, v in obj.items()}
    return repr(obj)


def _paths(path: str | Path) -> tuple[Path, Path]:
    p = Path(path)
    artifact = p if p.suffix == ".joblib" else p.with_suffix(".joblib")
    return artifact, artifact.with_suffix(".meta.json")


def _pending(meta: Path) -> Path:
    return meta.with_name("." + meta.name + ".pending.part")


def _archive_lock(meta: Path) -> Any:
    from filelock import FileLock

    return FileLock(str(meta.with_name("." + meta.name + ".lock.part")), timeout=60)


def _manifest_digest(record: dict[str, Any]) -> str:
    data = {k: v for k, v in record.items() if k != "manifest_sha256"}
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _recover(art: Path, meta: Path) -> None:
    """Finish or roll back an interrupted writer under the archive lock.

    The artifact rename is the commit point. The journal contains only
    previous metadata, never a path supplied by the archive.
    """
    pending = _pending(meta)
    if not pending.exists():
        return
    if art.exists() and meta.exists():
        try:
            current = json.loads(meta.read_text(encoding="utf-8"))
        except ValueError:
            current = None
        with art.open("rb") as f:
            if isinstance(current, dict) and current.get("artifact_sha256") == sha256_stream(f):
                pending.unlink()
                return
    if pending.stat().st_size:
        os.replace(pending, meta)
    else:
        meta.unlink(missing_ok=True)
        pending.unlink()


@contextmanager
def manifest_output(art: Path, meta: Path, metadata: dict[str, Any]) -> Iterator[Path]:
    """Publish a local data file with a checksummed, recoverable manifest."""
    with staged_path(art) as tmp, staged_path(meta) as side:
        yield tmp
        sync_file(tmp)
        with tmp.open("rb") as f:
            digest = sha256_stream(f)
        record = dict(
            metadata,
            archive_schema=1,
            artifact_sha256=digest,
            artifact_bytes=tmp.stat().st_size,
        )
        record = _coerce_json_safe(record)
        record["manifest_sha256"] = _manifest_digest(record)
        side.write_text(
            json.dumps(record, indent=2, sort_keys=True, allow_nan=False),
            encoding="utf-8",
        )
        sync_file(side)
        with _archive_lock(meta):
            _recover(art, meta)
            journal = _pending(meta)
            with atomic_output(journal) as backup:
                backup.write_bytes(meta.read_bytes() if meta.exists() else b"")
            try:
                os.replace(side, meta)
                os.replace(tmp, art)
            except BaseException:
                _recover(art, meta)
                raise
            journal.unlink()


def save_run(run: NormetRun, path: str | Path, *, compress: int = 3) -> dict[str, str]:
    """Stage the archive and checksum manifest before replacing either output."""
    joblib = require("joblib", hint="pip install joblib")
    art, meta = _paths(path)
    with manifest_output(art, meta, run.metadata) as tmp:
        joblib.dump(run, str(tmp), compress=compress)
    log.info("Saved NormetRun → %s (+ %s)", art, meta.name)
    return {"artifact": str(art), "metadata": str(meta)}


@contextmanager
def _verified_archive(art: Path, meta: Path) -> Iterator[tuple[BinaryIO, dict[str, Any]]]:
    if not art.parent.exists():
        raise FileNotFoundError(art)
    with ExitStack() as resources:
        # Lock only while opening the pair. An open descriptor continues to
        # point at the same generation even if another writer replaces it.
        with ExitStack() as publication:
            try:
                publication.enter_context(_archive_lock(meta))
            except OSError:
                if os.access(art.parent, os.W_OK) or _pending(meta).exists():
                    raise
            _recover(art, meta)
            f = resources.enter_context(art.open("rb"))
            try:
                record = json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else {}
            except ValueError as exc:
                raise DataError(f"Invalid NormetRun metadata: {meta}") from exc
        if not isinstance(record, dict):
            raise DataError(f"Invalid NormetRun metadata: {meta}")
        if {
            "archive_schema",
            "artifact_sha256",
            "manifest_sha256",
            "artifact_bytes",
        } & record.keys():
            if (
                record.get("archive_schema") != 1
                or record.get("manifest_sha256") != _manifest_digest(record)
                or record.get("artifact_bytes") != os.fstat(f.fileno()).st_size
                or record.get("artifact_sha256") != sha256_stream(f)
            ):
                raise DataError(f"NormetRun integrity check failed: {art}")
            f.seek(0)
        yield f, record


def inspect_run(path: str | Path) -> dict[str, Any]:
    """Read metadata and verify the artifact without unpickling it.

    A legacy archive without a checksum has integrity_verified=False.
    A matching checksum detects accidental corruption, not malicious edits.
    """
    p = Path(path)
    sidecar = Path(str(p) + ".provenance.json")
    table = (
        p.suffix.lower() in {".csv", ".txt", ".parquet", ".pq", ".feather", ".ft"} and p.is_file()
    )
    has_sidecar_file = p.is_file() and (table or sidecar.exists())
    pair = (p, sidecar) if has_sidecar_file else _paths(p)
    with _verified_archive(*pair) as (_, record):
        if table and "archive_schema" not in record:
            raise DataError("Missing table integrity manifest")
        return dict(record, integrity_verified="archive_schema" in record)


def load_run(path: str | Path, *, require_verified: bool = False) -> NormetRun:
    """Load a trusted local archive. Joblib may execute code during deserialization."""
    joblib = require("joblib", hint="pip install joblib")
    with _verified_archive(*_paths(path)) as (f, record):
        if require_verified and "archive_schema" not in record:
            raise DataError("Missing NormetRun integrity manifest")
        run = joblib.load(f)
    if not isinstance(run, NormetRun):
        raise TypeError(f"Loaded object is not a NormetRun: {type(run).__name__}")
    return run
