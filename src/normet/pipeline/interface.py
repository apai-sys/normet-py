# src/normet/pipeline/interface.py
"""Generic :func:`run_workflow` dispatcher over the ``single``/``unc``/``rolling`` pipelines."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Literal

import pandas as pd

from ..analysis.rolling import rolling
from .do_all import do_all, do_all_unc

Backend = str
SplitMethod = Literal["random", "ts", "month_ts", "season_ts"]
Mode = Literal["single", "unc", "rolling"]

_REGISTRY: Mapping[Mode, Callable[..., Any]] = {
    "single": do_all,
    "unc": do_all_unc,
    "rolling": rolling,
}


def run_workflow(mode: Mode, df: pd.DataFrame, config: Any) -> Any:
    """Run a ``single``, ``unc``, or ``rolling`` workflow with its config dataclass."""
    if mode not in _REGISTRY:
        raise ValueError(f"Unknown mode '{mode}'. Available: {list(_REGISTRY)}")
    return _REGISTRY[mode](df=df, config=config)
