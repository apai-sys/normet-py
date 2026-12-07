"""The numpy reduction-order probe the Rust kernels follow.

numpy 1.26 sums a long contiguous float64 array in 8192-term buffer chunks;
numpy 2.4 runs one pairwise tree over it. The kernels reproduce whichever
order ``numpy_reduce_chunk`` reports. These tests need no extension: they pin
the probe against the installed numpy with a pure-Python port of the tree.
"""

from __future__ import annotations

import numpy as np
import pytest

from normet.utils import _rust
from normet.utils._rust import (
    NUMPY1_REDUCE_CHUNK,
    call_reducing,
    numpy_reduce_chunk,
    reduce_chunk_kwargs,
)


def _tree(a: list[float]) -> float:
    """numpy's pairwise summation over one buffer (``pairwise_sum_tree``)."""
    n = len(a)
    if n < 8:
        res = 0.0
        for v in a:
            res += v
        return res
    if n <= 128:
        r = list(a[:8])
        i, end = 8, n - n % 8
        while i < end:
            for k in range(8):
                r[k] += a[i + k]
            i += 8
        res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]))
        while i < n:
            res += a[i]
            i += 1
        return res
    n2 = n // 2
    n2 -= n2 % 8
    return _tree(a[:n2]) + _tree(a[n2:])


def _chunked(a: list[float], chunk: int) -> float:
    if chunk == 0 or len(a) <= chunk:
        return _tree(a)
    total = 0.0
    for s in range(0, len(a), chunk):
        total += _tree(a[s : s + chunk])
    return total


def test_the_probe_names_an_order_the_kernels_know() -> None:
    assert numpy_reduce_chunk() in (NUMPY1_REDUCE_CHUNK, 0)


@pytest.mark.parametrize("n", [8193, 9002, 20_000])
def test_the_reported_order_reproduces_np_sum(n: int) -> None:
    """Every sum and mean matches the reported order bit for bit."""
    chunk = numpy_reduce_chunk()
    rng = np.random.default_rng(n)
    for _ in range(10):
        x = rng.normal(size=n)
        expected = _chunked(x.tolist(), chunk)
        assert float(np.sum(x)) == expected
        assert float(np.mean(x)) == expected / n


def test_the_probe_constants_are_the_two_orders() -> None:
    """The two probe sums are the chunked and the single-tree sums of the probe."""
    state, probe = 7, []
    for _ in range(20_000):
        state = (16807 * state) % 2_147_483_647
        probe.append(state / 2_147_483_647.0)
    assert _chunked(probe, NUMPY1_REDUCE_CHUNK) == 9989.011415038265
    assert _tree(probe) == 9989.011415038263
    assert set(_rust._PROBE_SUMS.values()) == {NUMPY1_REDUCE_CHUNK, 0}


def test_numpy1_passes_no_keyword(monkeypatch: pytest.MonkeyPatch) -> None:
    """On numpy 1.x the kernels' default applies, so older extensions still work."""
    monkeypatch.setattr(_rust, "numpy_reduce_chunk", lambda: NUMPY1_REDUCE_CHUNK)
    assert reduce_chunk_kwargs() == {}
    assert call_reducing(lambda a, b: a + b, 1, 2) == 3


def test_numpy2_passes_the_single_tree(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_rust, "numpy_reduce_chunk", lambda: 0)
    seen: dict[str, int] = {}

    def kernel(a: int, *, reduce_chunk: int) -> int:
        seen["chunk"] = reduce_chunk
        return a

    assert call_reducing(kernel, 5) == 5
    assert seen == {"chunk": 0}


def test_a_stale_extension_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    """An extension without ``reduce_chunk`` cannot follow numpy 2: say so."""
    monkeypatch.setattr(_rust, "numpy_reduce_chunk", lambda: 0)

    def old_kernel(a: int) -> int:
        return a

    with pytest.raises(ImportError, match="predates numpy 2"):
        call_reducing(old_kernel, 1)


def test_an_unknown_order_refuses_the_rust_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    numpy_reduce_chunk.cache_clear()
    monkeypatch.setattr(_rust, "_PROBE_SUMS", {})
    try:
        with pytest.raises(RuntimeError, match="backend='python'"):
            numpy_reduce_chunk()
    finally:
        numpy_reduce_chunk.cache_clear()
