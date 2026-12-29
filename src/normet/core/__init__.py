"""Core primitives, including the standard-library research graph."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .dataset import AtmosphericDataset
    from .hac import newey_west_se_mean, newey_west_se_slope
    from .specs import (
        CausalMetSchema,
        DMLEngineSpec,
        EngineSpec,
        ICNEngineSpec,
        ReferenceClimateSpec,
        TreeEngineSpec,
        WorldModelEngineSpec,
    )

__all__ = [
    "newey_west_se_mean",
    "newey_west_se_slope",
    "CausalMetSchema",
    "ReferenceClimateSpec",
    "EngineSpec",
    "TreeEngineSpec",
    "DMLEngineSpec",
    "ICNEngineSpec",
    "WorldModelEngineSpec",
    "AtmosphericDataset",
]


def __getattr__(name: str) -> Any:
    """Keep the standard-library kernels independent of numerical imports."""
    if name in ("hac", "newey_west_se_mean", "newey_west_se_slope"):
        module = import_module(".hac", __name__)
    elif name == "AtmosphericDataset":
        module = import_module(".dataset", __name__)
    elif name == "specs" or name in __all__:
        module = import_module(".specs", __name__)
    else:
        raise AttributeError(name)
    value = module if name in ("hac", "specs") else getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | {"hac", "specs"})
