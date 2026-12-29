"""Single- and multi-site pipelines that chain prepare/train/normalise steps."""

from ..analysis.rolling import RollingConfig
from .autopilot import AutopilotBranchRecord, AutopilotConfig, AutopilotResult, run_autopilot
from .do_all import (
    CHRONOS_BACKEND,
    SingleConfig,
    UncConfig,
    do_all,
    do_all_unc,
    is_chronos_backend,
)
from .multisite import decompose_multisite, do_all_multisite, embed_multisite, multisite_apply

__all__ = [
    "AutopilotBranchRecord",
    "AutopilotConfig",
    "AutopilotResult",
    "run_autopilot",
    "CHRONOS_BACKEND",
    "is_chronos_backend",
    "do_all",
    "do_all_unc",
    "multisite_apply",
    "do_all_multisite",
    "decompose_multisite",
    "embed_multisite",
    "SingleConfig",
    "UncConfig",
    "RollingConfig",
]
