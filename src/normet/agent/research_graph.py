"""Compatibility exports from :mod:`normet.core.research_graph`."""

from typing import Any

from ..core import research_graph as _impl
from ..core.research_graph import (
    AutonomyBudget,
    AutonomyLevel,
    HypothesisNode,
    NodeStatus,
    ResearchGraph,
    default_deweather_graph,
)


def __getattr__(name: str) -> Any:
    return getattr(_impl, name)


__all__ = [
    "AutonomyBudget",
    "AutonomyLevel",
    "HypothesisNode",
    "NodeStatus",
    "ResearchGraph",
    "default_deweather_graph",
]
