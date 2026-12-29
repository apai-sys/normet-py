"""Seed, CPU-allocation, worker-pool, and dataclass config resolution helpers."""

from __future__ import annotations

import os
import warnings
from dataclasses import fields, replace
from pathlib import Path
from typing import Any, TypeVar

from ..core.constants import DEFAULT_SEED as DEFAULT_SEED

T = TypeVar("T")
_SCHEDULER_VARS = (
    "SLURM_CPUS_PER_TASK",
    "SLURM_CPUS_ON_NODE",
    "NSLOTS",
    "PBS_NUM_PPN",
    "NCPUS",
    "LSB_DJOB_NUMPROC",
)


def _cgroup_cores() -> int | None:
    """Cores implied by the cgroup CPU quota, or ``None`` if unquotaed."""

    def ratio(quota: float, period: float) -> int | None:
        return max(1, int(quota // period)) if quota > 0 and period > 0 else None

    try:
        parts = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if (
            len(parts) == 2
            and parts[0] != "max"
            and (out := ratio(float(parts[0]), float(parts[1]))) is not None
        ):
            return out
    except (OSError, ValueError):
        pass
    q_path, p_path = (
        Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"),
        Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us"),
    )
    if q_path.exists() and p_path.exists():
        try:
            return ratio(float(q_path.read_text().split()[0]), float(p_path.read_text().split()[0]))
        except (OSError, ValueError, IndexError):
            pass
    return None


def available_cores() -> int:
    """Return usable CPU cores bounded by affinity, scheduler env vars, cgroup quota, and CPU count."""
    limits: list[int] = []
    try:
        limits.append(len(os.sched_getaffinity(0)))  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        pass
    for var in _SCHEDULER_VARS:
        try:
            if (val := int(os.environ.get(var, ""))) >= 1:
                limits.append(val)
        except ValueError:
            pass
    if (quota := _cgroup_cores()) is not None:
        limits.append(quota)
    if total := os.cpu_count():
        limits.append(total)
    return max(1, min(limits)) if limits else 1


def default_workers() -> int:
    """Default worker-pool size: ``max(1, available_cores() - 1)``."""
    return max(1, available_cores() - 1)


def resolve_workers(n_cores: int | None) -> int:
    """Worker count for a parallel section: explicit value (>=1), else default."""
    return default_workers() if n_cores is None else max(1, int(n_cores))


def dispatch_batch_size(n_tasks: int, n_workers: int) -> int:
    """Tasks per dispatch batch for a process pool (one batch per worker)."""
    return max(1, -(-int(n_tasks) // max(1, int(n_workers))))


def resolve_config(cls: type[T], config: T | None = None, **kwargs: Any) -> T:
    """Build a new dataclass config from an optional base instance and keyword overrides."""
    known = {f.name for f in fields(cls)}  # type: ignore[arg-type]
    if unknown := set(kwargs) - known:
        warnings.warn(
            f"Unknown config field(s): {sorted(unknown)}. Known fields: {sorted(known)}",
            UserWarning,
            stacklevel=3,
        )
    if config is None:
        return cls(**{k: v for k, v in kwargs.items() if k in known})
    return replace(config, **{k: v for k, v in kwargs.items() if k in known and v is not None})  # type: ignore[type-var]
