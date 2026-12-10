"""macOS multi-OpenMP runtime guard for PyTorch intra-op threading."""

from __future__ import annotations

import os
import sys
from typing import Any

from .logging import get_logger

log = get_logger(__name__)
THREADS_ENV = "NORMET_TORCH_THREADS"
_CAPPED = False


def _on_macos() -> bool:
    return sys.platform == "darwin"


def openmp_runtime_images() -> list[str]:
    """Return paths of OpenMP runtime images mapped into the current macOS process."""
    if not _on_macos():
        return []
    try:
        import ctypes

        dyld = ctypes.CDLL(None)
        dyld._dyld_image_count.restype = ctypes.c_uint32
        dyld._dyld_get_image_name.restype = ctypes.c_char_p
        dyld._dyld_get_image_name.argtypes = [ctypes.c_uint32]
        images: list[str] = []
        for idx in range(int(dyld._dyld_image_count())):
            if raw := dyld._dyld_get_image_name(idx):
                path = raw.decode("utf-8", "replace")
                if os.path.basename(path).startswith(("libomp", "lib_omp", "libiomp")):
                    images.append(path)
        return images
    except (OSError, AttributeError, ValueError):  # pragma: no cover
        return []


def _is_torch_runtime(path: str) -> bool:
    return "torch" in path.replace("\\", "/").split("/")


def _cap_torch_threads(torch: Any, foreign: list[str]) -> bool:
    """Cap PyTorch's intra-op thread pool when another OpenMP runtime is loaded on macOS."""
    global _CAPPED
    if _CAPPED or not _on_macos():
        return False
    if (requested := os.environ.get(THREADS_ENV)) is not None:
        try:
            threads = int(requested)
        except ValueError:
            log.warning("%s=%r is not an integer; ignored", THREADS_ENV, requested)
        else:
            if threads <= 0:
                return False
            torch.set_num_threads(threads)
            _CAPPED = True
            return True
    others = sorted({*foreign, *(p for p in openmp_runtime_images() if not _is_torch_runtime(p))})
    if not others:
        return False
    torch.set_num_threads(1)
    _CAPPED = True
    log.info(
        "More than one OpenMP runtime is loaded on macOS: %s. PyTorch's intra-op pool is "
        "capped at one thread so the two runtimes do not collide; set %s to choose the count, "
        "or 0 to leave torch alone.",
        ", ".join(os.path.basename(p) for p in others),
        THREADS_ENV,
    )
    return True


def import_torch() -> Any:
    """Import ``torch`` with the macOS multi-OpenMP thread guard applied."""
    foreign = [] if _CAPPED else [p for p in openmp_runtime_images() if not _is_torch_runtime(p)]
    import torch

    _cap_torch_threads(torch, foreign)
    return torch
