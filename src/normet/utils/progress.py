"""Context-scoped progress reporting for long-running normet operations."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_listener: ContextVar[Callable[[float], None] | None] = ContextVar(
    "normet_progress_listener", default=None
)
_span: ContextVar[tuple[float, float]] = ContextVar("normet_progress_span", default=(0.0, 1.0))


@contextmanager
def listening(listener: Callable[[float], None]) -> Iterator[None]:
    """Attach *listener* to receive progress fractions in ``[0, 1]`` within this block."""
    token, span = _listener.set(listener), _span.set((0.0, 1.0))
    try:
        yield
    finally:
        _span.reset(span)
        _listener.reset(token)


@contextmanager
def part(index: int, count: int) -> Iterator[None]:
    """Scope progress reporting to slice ``index`` of ``count`` equal parts."""
    lo, hi = _span.get()
    w = (hi - lo) / max(count, 1)
    token = _span.set((lo + w * index, lo + w * (index + 1)))
    try:
        yield
    finally:
        _span.reset(token)


def report(done: int, total: int) -> None:
    """Report ``done`` of ``total`` steps to the active progress listener, if any."""
    listener = _listener.get()
    if listener is not None and total > 0:
        lo, hi = _span.get()
        listener(lo + (hi - lo) * min(max(done / total, 0.0), 1.0))
