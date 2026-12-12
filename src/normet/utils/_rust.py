"""Optional Rust kernel loader and numpy pairwise-reduction chunk alignment."""

from __future__ import annotations

import functools
from typing import Any

import numpy as np

from ._lazy import require

_BUILD_HINT = "build rust/normet-python with maturin (see AGENTS.md), install the wheel, or use backend='python'"
NUMPY1_REDUCE_CHUNK = 8192
_PROBE_SUMS = {9989.011415038265: NUMPY1_REDUCE_CHUNK, 9989.011415038263: 0}


def rust_core() -> Any:
    """Return the ``normet_rust`` extension module or raise ``ImportError``.

    Resolves the copy ``tools/build_rust.py`` installs inside the package
    (``normet.normet_rust``) as well as an installed top-level ``normet_rust``,
    as :func:`normet.core.rust_accel.load_rust` does, so a source-tree build
    serves the explicit ``backend="rust"`` paths too.
    """
    from ..core.rust_accel import load_rust

    if (mod := load_rust()) is not None:
        return mod
    return require("normet_rust", hint=_BUILD_HINT)


@functools.cache
def numpy_reduce_chunk() -> int:
    """Detect the host numpy contiguous float64 pairwise reduction chunk length."""
    state = 7
    probe = np.empty(20_000)
    for i in range(probe.size):
        state = (16807 * state) % 2_147_483_647
        probe[i] = state / 2_147_483_647.0
    total = float(np.sum(probe))
    if total not in _PROBE_SUMS:
        raise RuntimeError(
            f"numpy {np.__version__} reduces a contiguous float64 sum in an order the "
            f"Rust kernels do not reproduce (probe sum {total!r}); use backend='python'"
        )
    return _PROBE_SUMS[total]


def reduce_chunk_kwargs() -> dict[str, int]:
    """Return ``{'reduce_chunk': chunk}`` when host numpy differs from numpy 1.x's 8192 chunk."""
    chunk = numpy_reduce_chunk()
    return {} if chunk == NUMPY1_REDUCE_CHUNK else {"reduce_chunk": chunk}


def call_reducing(kernel: Any, *args: Any) -> Any:
    """Invoke a summing Rust kernel with host-matched reduction chunking."""
    kwargs = reduce_chunk_kwargs()
    try:
        return kernel(*args, **kwargs)
    except TypeError as err:
        if kwargs and "reduce_chunk" in str(err):
            raise ImportError(
                "the installed normet_rust predates numpy 2 support (no `reduce_chunk`); "
                + _BUILD_HINT
            ) from err
        raise


def rust_available() -> bool:
    """Return True if the optional ``normet_rust`` extension can be imported."""
    try:
        rust_core()
    except ImportError:
        return False
    return True
