"""Save and load trained models via the registered AutoML backend."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..backends import backend_registry
from ..utils.features import model_feature_names
from ..utils.logging import get_logger

log = get_logger(__name__)
__all__ = ["load_model", "load_model_metadata", "save_model"]


def _metadata_path(model_file: Path) -> Path:
    return model_file.with_suffix(model_file.suffix + ".meta.json")


def _json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, bool | int | float | str):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple | set):
        return [_json_safe(v) for v in obj]
    if hasattr(obj, "tolist"):
        return _json_safe(obj.tolist())
    if hasattr(obj, "item"):
        return _json_safe(obj.item())
    return repr(obj)


def _model_candidates(folder: Path) -> list[Path]:
    return sorted(
        f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in {".joblib", ".pkl"}
    )


def _resolve_model_file(path: str | Path, filename: str | None) -> Path | None:
    p = Path(path)
    if p.is_file():
        return p
    folder = p if p.is_dir() else p.parent
    if not folder.exists():
        return None
    if filename:
        cand = folder / filename
        return cand if cand.exists() else None
    cands = _model_candidates(folder)
    return max(cands, key=lambda f: f.stat().st_mtime) if cands else None


def _discover_model_file(folder: Path, filename: str | None) -> Path | None:
    if filename and (folder / filename).is_file():
        return folder / filename
    cands = _model_candidates(folder)
    if len(cands) == 1:
        return cands[0]
    if not cands:
        return None
    raise ValueError(
        f"Several model files found in '{folder}': {', '.join(f.name for f in cands)}. Pass `filename=` to choose which one to load."
    )


def load_model_metadata(
    path: str | Path = ".", filename: str = "automl.joblib"
) -> dict[str, Any] | None:
    """Load the JSON metadata sidecar written beside a saved model, if present."""
    p = Path(path)
    if p.is_file() and str(p).endswith(".meta.json"):
        meta_file = p
    else:
        resolved = _resolve_model_file(p, None if p.is_file() else filename)
        if resolved is None:
            return None
        meta_file = _metadata_path(resolved)
    if not meta_file.is_file():
        return None
    try:
        raw = json.loads(meta_file.read_text(encoding="utf-8"))
        return dict(raw) if isinstance(raw, dict) else {"metadata": raw}
    except Exception as exc:
        log.warning("Could not parse model metadata file %s: %s", meta_file, exc)
        return None


def load_model(
    path: str | Path = ".",
    backend: str = "flaml",
    filename: str = "automl.joblib",
    *,
    return_metadata: bool = False,
) -> Any:
    """Load a previously saved model (optionally returning ``(model, metadata)``)."""
    be = backend_registry.get(backend)
    p, resolved = Path(path), None
    if p.is_file():
        filename_arg: str | None = None
    elif p.is_dir():
        resolved = _discover_model_file(p, filename)
        filename_arg = resolved.name if resolved is not None else filename
    else:
        filename_arg = filename
    model = be.load(path=str(path), filename=filename_arg)
    if return_metadata:
        return model, load_model_metadata(
            path=str(resolved) if resolved is not None else path, filename=filename
        )
    return model


def save_model(
    model: object,
    path: str | Path = ".",
    filename: str = "automl.joblib",
    *,
    metadata: Mapping[str, Any] | None = None,
) -> str:
    """Save a trained model via its registered backend, with optional JSON metadata sidecar."""
    model_backend = getattr(model, "backend", None)
    if model_backend is None:
        raise AttributeError("Model must have a 'backend' attribute matching a registered backend.")
    name = str(model_backend).lower()
    saved_path = backend_registry.get(name).save(model, path=str(path), filename=filename)
    if metadata is not None:
        from ..utils.cache import package_version

        try:
            feats: list[str] | None = model_feature_names(model)
        except Exception:
            feats = None
        meta_file = _metadata_path(Path(saved_path))
        meta_file.write_text(
            json.dumps(
                {
                    "normet_version": package_version(),
                    "backend": name,
                    "saved_at": datetime.now(timezone.utc).isoformat(),
                    "features": feats,
                    "metadata": _json_safe(dict(metadata)),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        log.info("Saved model metadata sidecar to %s", meta_file)
    return saved_path
