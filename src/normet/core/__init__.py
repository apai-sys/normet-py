"""Core primitives, including the standard-library research graph."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .hac import newey_west_se_mean, newey_west_se_slope

__all__ = ["newey_west_se_mean", "newey_west_se_slope"]


def __getattr__(name: str) -> Any:
    """Load numerical HAC helpers only when requested."""
    if name == "hac":
        from importlib import import_module

        return import_module(".hac", __name__)
    if name not in __all__:
        raise AttributeError(name)
    from . import hac

    value = getattr(hac, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | {"hac"})
