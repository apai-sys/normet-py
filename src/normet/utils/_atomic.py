"""Compatibility exports from :mod:`normet.core._atomic`."""

from ..core._atomic import (
    atomic_output,
    sha256_stream,
    staged_path,
    sync_file,
)

__all__ = ["atomic_output", "sha256_stream", "staged_path", "sync_file"]
