# src/normet/utils/_rust.py
"""Optional Rust kernels, imported only when a caller opts in.

``normet_rust`` is the PyO3 extension built from ``rust/normet-python``
(``normet-core`` holds the pure kernels shared with the R package). It is
opt-in: ``import normet`` never imports it, and the default
``theil_sen(..., backend="python")`` never touches it, so a missing wheel
costs nothing until a caller asks for the Rust backend.
"""

from __future__ import annotations

import functools
from typing import Any

import numpy as np

from ._lazy import require

_BUILD_HINT = (
    "build rust/normet-python with maturin (see AGENTS.md), install the wheel, "
    "or use backend='python'"
)


def rust_core() -> Any:
    """Return the ``normet_rust`` extension module or raise a clear ImportError.

    The error names the build step because the extension is not on PyPI yet:
    it ships from ``rust/normet-python`` via ``maturin build``.
    """
    return require("normet_rust", hint=_BUILD_HINT)


#: numpy 1.x's reduction buffer (``NPY_BUFSIZE``), the kernels' default chunk.
NUMPY1_REDUCE_CHUNK = 8192

# ``np.sum`` of the probe array below under the two reduction orders seen so
# far: numpy 1.26.4 sums a contiguous float64 array in 8192-term chunks and
# adds the chunk totals in order; numpy 2.4.6 runs one pairwise tree over the
# whole array. The two differ in the last bit for this array.
_PROBE_SUMS = {9989.011415038265: NUMPY1_REDUCE_CHUNK, 9989.011415038263: 0}


@functools.cache
def numpy_reduce_chunk() -> int:
    """The chunk length the installed numpy reduces a contiguous sum in.

    The Rust kernels reproduce numpy's pairwise summation so their scores
    match the Python path bit for bit, but numpy changed how it reduces a
    long contiguous array between 1.26 (8192-term buffer chunks) and 2.4 (a
    single tree). Only sums of more than 8192 terms are affected -- a CRPS
    row with that many distinct forecast values, a trajectory pair with that
    many valid steps -- but there the two backends would part by an ulp.
    One ``np.sum`` over a fixed 20 000-term array tells the orders apart, so
    the kernels are told which one to follow (``0`` means one tree).

    Raises
    ------
    RuntimeError
        If numpy reduces in an order neither kernel path reproduces; the
        Python backend is then the only bit-exact one.
    """
    state = 7
    probe = np.empty(20_000)
    for i in range(probe.size):
        state = (16807 * state) % 2_147_483_647
        probe[i] = state / 2_147_483_647.0
    total = float(np.sum(probe))
    try:
        return _PROBE_SUMS[total]
    except KeyError:
        raise RuntimeError(
            f"numpy {np.__version__} reduces a contiguous float64 sum in an order the "
            f"Rust kernels do not reproduce (probe sum {total!r}); use backend='python'"
        ) from None


def reduce_chunk_kwargs() -> dict[str, int]:
    """Keyword arguments that make a summing kernel follow the host numpy.

    Empty on numpy 1.x, whose chunk is every kernel's default, so an
    extension built before ``reduce_chunk`` existed keeps working there.
    """
    chunk = numpy_reduce_chunk()
    return {} if chunk == NUMPY1_REDUCE_CHUNK else {"reduce_chunk": chunk}


def call_reducing(kernel: Any, *args: Any) -> Any:
    """Call a summing kernel with the host numpy's reduction chunk.

    An extension built before the ``reduce_chunk`` keyword cannot follow
    numpy 2's order; it is named as stale rather than left to return
    numbers an ulp away from the Python backend.
    """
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
    """Whether the optional extension can be imported (for tests and reports)."""
    try:
        rust_core()
    except ImportError:
        return False
    return True
