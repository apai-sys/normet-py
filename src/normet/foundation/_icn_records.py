"""ICN design and result records shared by aggregation and archive codecs."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, TypeVar

import numpy as np
import pandas as pd

_T = TypeVar("_T")


@dataclass
class ICNDesign:
    """In-context normalisation design axes (pool, windowing, aggregation, pairing)."""

    pool: str = "record_trajectory"
    gap_h: int = 0
    block_h: int = 168
    stride: int = 168
    direction: str = "forward"
    context_length: int = 2048
    aggregate: str = "trimmed"
    lead_tau: float = 0.0
    n_resamples: int = 20
    seed: int = 0
    min_context: int | None = None
    support_min_frac: float = 0.5
    log_transform: bool = False
    surprise_tau: float = 0.0
    paired_mode: str = "auto"
    point_estimate: str = "median"
    gap_covariates: str = "require"
    climatology_empty_policy: str = "fallback"
    task_mode: str = "historical_deweather"
    freeze_at: str | None = None

    def __post_init__(self) -> None:
        checks = (
            (
                "pool",
                ("record_pointwise", "record_trajectory", "climatology"),
                "record_pointwise|record_trajectory|climatology",
            ),
            ("direction", ("forward", "reverse", "bidirectional"), "forward|reverse|bidirectional"),
            ("aggregate", ("mean", "median", "trimmed"), "mean|median|trimmed"),
            (
                "paired_mode",
                ("auto", "additive", "ratio", "log_ratio", "rank"),
                "auto|additive|ratio|log_ratio|rank",
            ),
            ("point_estimate", ("median", "quantile_mean"), "median|quantile_mean"),
            ("gap_covariates", ("require", "impute_past_mean"), "require|impute_past_mean"),
            ("climatology_empty_policy", ("fallback", "skip", "raise"), "fallback|skip|raise"),
            (
                "task_mode",
                ("historical_deweather", "origin_forecast", "pre_intervention_frozen"),
                "historical_deweather|origin_forecast|pre_intervention_frozen",
            ),
        )
        for attr, allowed, label in checks:
            if (val := getattr(self, attr)) not in allowed:
                raise ValueError(f"{attr} must be {label}, got {val!r}")
        if isinstance(self.gap_h, bool) or int(self.gap_h) < 0:
            raise ValueError(f"gap_h must be a non-negative integer, got {self.gap_h!r}")
        for pos_attr in ("block_h", "stride", "context_length", "n_resamples"):
            pos_val = getattr(self, pos_attr)
            if isinstance(pos_val, bool) or int(pos_val) <= 0:
                raise ValueError(f"{pos_attr} must be a positive integer, got {pos_val!r}")
        if (
            self.task_mode in ("origin_forecast", "pre_intervention_frozen")
            and self.direction != "forward"
        ):
            raise ValueError(
                f"ICNDesign(task_mode={self.task_mode!r}) requires direction='forward', got {self.direction!r}"
            )
        if self.task_mode == "pre_intervention_frozen" and self.freeze_at is None:
            raise ValueError("ICNDesign(task_mode='pre_intervention_frozen') requires freeze_at")
        if self.freeze_at is not None and self.task_mode != "pre_intervention_frozen":
            warnings.warn(
                f"freeze_at={self.freeze_at!r} has no effect with task_mode={self.task_mode!r}: "
                "contexts still include observations after it. Set "
                "task_mode='pre_intervention_frozen' to stop them at freeze_at.",
                UserWarning,
                stacklevel=3,
            )
        if self.min_context is not None and self.min_context <= 0:
            raise ValueError(f"min_context must be positive or None, got {self.min_context}")
        if not 0.0 <= self.support_min_frac <= 1.0:
            raise ValueError(f"support_min_frac must be in [0, 1], got {self.support_min_frac}")
        if float(self.surprise_tau) < 0.0:
            raise ValueError(f"surprise_tau must be >= 0, got {self.surprise_tau}")

    @classmethod
    def v1(cls, **overrides: Any) -> ICNDesign:
        """Frozen ICN-v1 preset (2026-11-16), with optional field overrides."""
        params: dict[str, Any] = {
            "pool": "record_trajectory",
            "gap_h": 0,
            "block_h": 336,
            "stride": 168,
            "direction": "bidirectional",
            "context_length": 2048,
            "aggregate": "trimmed",
            "lead_tau": 0.0,
            "n_resamples": 5,
            "seed": 0,
            "min_context": None,
            "support_min_frac": 0.5,
            "log_transform": False,
        }
        params.update(overrides)
        return cls(**params)


@dataclass
class _DirResult:
    """Per-orientation raw ICN draw accumulator."""

    level_draws: dict[int, list[tuple[float, int]]]
    paired_draws: dict[int, list[tuple[float, int]]]
    anchor_count: dict[int, int]
    anchor_values: dict[int, list[float]]
    mc_vars: dict[int, list[float]]
    low_support: list[tuple[int, float]]
    #: Per hour one ``(draws, fan levels)`` block per anchor, in the order of ``level_draws``.
    quantile_draws: dict[int, list[np.ndarray]]
    paired_quantile_draws: dict[int, list[np.ndarray]]
    factual_errors: dict[int, list[float]]
    factual_draws: dict[int, list[tuple[float, int]]]
    n_anchors_candidate: int = 0
    n_anchors_used: int = 0
    n_anchors_skipped: int = 0
    skip_reasons: dict[str, int] = field(default_factory=dict)
    observed_support_scores: list[dict[str, Any]] = field(default_factory=list)
    sampled_draws_meta: list[dict[str, Any]] = field(default_factory=list)
    gap_imputations: int = 0
    fan_levels: tuple[float, ...] = ()


@dataclass
class ICNResult:
    """Outputs of an ICN run (level, paired, weather effect, spread, coverage, quantiles, diagnostics)."""

    level: pd.Series
    paired: pd.Series
    weather_effect: pd.Series
    spread_by_source: pd.DataFrame
    hour_contrib: pd.Series
    diagnostics: dict[str, Any] = field(default_factory=dict)
    observed: pd.Series | None = None
    quantiles: pd.DataFrame | None = None
    paired_quantiles: pd.DataFrame | None = None
    factual: pd.Series | None = None
    conditional_quantiles: pd.DataFrame | None = None
    paired_conditional_quantiles: pd.DataFrame | None = None

    @property
    def df(self) -> pd.DataFrame:
        """Return the standard result frame, with the same checks as ``to_normet_frame()``."""
        return self.to_normet_frame()

    def to_normet_frame(self, *, include_factual: bool = False) -> pd.DataFrame:
        """The result in the column layout every backend shares.

        ``normalised`` and ``qNNN`` hold the level and its quantiles, ``paired`` and
        ``paired_qNNN`` the event-preserving estimate and its quantiles.
        """
        if self.observed is None:
            raise ValueError("ICNResult has no `observed` series to build a normet frame")
        idx = self.observed.index
        out = pd.DataFrame(
            {"observed": self.observed.to_numpy(), "normalised": self.level.to_numpy()},
            index=pd.Index(idx, name="date"),
        )
        if self.quantiles is not None:
            for col in self.quantiles.columns:
                out[col] = self.quantiles[col].reindex(idx).to_numpy()
        out["paired"] = self.paired.to_numpy()
        if self.paired_quantiles is not None:
            for col in self.paired_quantiles.columns:
                out[f"paired_{col}"] = self.paired_quantiles[col].reindex(idx).to_numpy()
        if include_factual and self.factual is not None:
            out["factual"] = self.factual.reindex(idx).to_numpy()
        return out
