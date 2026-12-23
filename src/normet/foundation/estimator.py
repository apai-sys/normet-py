"""Chronos estimator for zero-shot de-weathering and counterfactual inference."""

from __future__ import annotations

import importlib.util
import inspect
import json
import logging
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .calibration import QuantileCalibration, calibrate_quantiles

log = logging.getLogger(__name__)

DEFAULT_MODEL = "amazon/chronos-3-small"
FINETUNE_MODEL = "amazon/chronos-2"
CHRONOS_BACKEND = "chronos"
CHRONOS_BACKEND_ALIASES = ("chronos-2", "chronos-3")
CHRONOS_DEFAULT_SAMPLES = 8

_CHRONOS3_RAW_PREDICT_KWARGS: dict[str, Any] = {
    "clip_nonnegative": False,
    "snap_integers": False,
    "nan_context_fallback": None,
}
_CHRONOS3_AGG_OVERRIDE_KWARGS: dict[str, Any] = {
    "symmetric_averaging": False,
    "context_upsampling": False,
    "trend_differencing": False,
}
_CALENDAR_ENCODERS: dict[str, Any] = {
    "hour_sin": lambda i: np.sin(2 * np.pi * i.hour / 24.0),
    "hour_cos": lambda i: np.cos(2 * np.pi * i.hour / 24.0),
    "dow_sin": lambda i: np.sin(2 * np.pi * i.dayofweek / 7.0),
    "dow_cos": lambda i: np.cos(2 * np.pi * i.dayofweek / 7.0),
    "doy_sin": lambda i: np.sin(2 * np.pi * i.dayofyear / 365.25),
    "doy_cos": lambda i: np.cos(2 * np.pi * i.dayofyear / 365.25),
}


def is_chronos_backend(backend: str | None) -> bool:
    """Whether *backend* selects the zero-shot Chronos path (canonical or alias)."""
    return str(backend or "").strip().lower() in (CHRONOS_BACKEND, *CHRONOS_BACKEND_ALIASES)


def resolve_n_samples(n_samples: int | None, backend: str | None) -> int:
    """Fill in the Monte-Carlo sample count for *backend* when left unset."""
    if n_samples is not None:
        return int(n_samples)
    return CHRONOS_DEFAULT_SAMPLES if is_chronos_backend(backend) else 300


def _import_foundation() -> tuple[Any, Any]:
    """Return ``(torch, BaseChronosPipeline)`` or raise an actionable ImportError."""
    import os
    import sys

    if sys.platform == "darwin":
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    try:
        from ..utils._omp import import_torch

        torch = import_torch()
        from chronos import BaseChronosPipeline
    except ImportError as err:  # pragma: no cover
        raise ImportError(
            "Chronos foundation dependencies not installed. "
            "Install with `pip install 'normet[foundation]'` (chronos-forecasting>=3.0 and torch>=2.7)."
        ) from err
    return torch, BaseChronosPipeline


def _is_auto_device(requested: str | None) -> bool:
    return requested is None or (isinstance(requested, str) and requested.strip().lower() == "auto")


def resolve_device(requested: str | None = None) -> str:
    """Pick a torch device, preferring CUDA, then MPS, then CPU when ``requested`` is None or ``'auto'``."""
    if not _is_auto_device(requested):
        assert requested is not None
        return requested
    torch, _ = _import_foundation()
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    return "mps" if (mps is not None and mps.is_available()) else "cpu"


def _pipeline_family(pipe: Any) -> str:
    """Return ``"chronos-3"`` or ``"chronos-2"`` for a loaded pipeline or class."""
    mro = pipe.__mro__ if isinstance(pipe, type) else type(pipe).__mro__
    for cls in mro if pipe is not None else ():
        if cls.__name__ == "Chronos3Pipeline":
            return "chronos-3"
    return "chronos-2"


def _install_chronos_mps_shims() -> None:
    """Offload Chronos-3's 1-D float64 / int64-scatter_reduce helpers to CPU when inputs live on MPS.

    Upstream ``chronos.chronos3`` runs its transformer backbone in ``float32``, which MPS
    serves natively, but four small 1-D preprocessing helpers invoke kernels or CPU-default
    indices MPS rejects:
    - ``text_layers.context_scale_features`` converts window lengths to ``torch.float64``;
    - ``trend._linear`` casts ``context`` to ``float64`` for a least-squares R^2 check;
    - ``trend._running_total`` allocates CPU ``torch.arange`` indices alongside ``context``;
    - ``model._first_observed_position`` calls ``scatter_reduce(..., reduce="amin")`` on ``int64``.
    Evaluating those tiny 1-D reductions on CPU preserves exact upstream semantics while
    keeping every encoder/decoder pass on Apple Silicon's Metal GPU.
    """
    try:
        import chronos.chronos3.model as cm
        import chronos.chronos3.text_layers as tl
        import chronos.chronos3.trend as tr
    except ImportError:
        return
    if getattr(cm, "_normet_mps_shimmed", False):
        return

    orig_csf = tl.context_scale_features
    orig_lin = tr._linear
    orig_rt = tr._running_total
    orig_fop = cm._first_observed_position

    def _mps_safe_csf(context: Any, scale: Any) -> Any:
        if getattr(getattr(context, "device", None), "type", None) == "mps":
            return orig_csf(context.cpu(), scale.cpu()).to(context.device)
        return orig_csf(context, scale)

    def _mps_safe_linear(context: Any, min_r2: float) -> Any:
        if getattr(getattr(context, "device", None), "type", None) == "mps":
            return orig_lin(context.cpu(), min_r2).to(context.device)
        return orig_lin(context, min_r2)

    def _mps_safe_running_total(context: Any) -> Any:
        if getattr(getattr(context, "device", None), "type", None) == "mps":
            return orig_rt(context.cpu()).to(context.device)
        return orig_rt(context)

    def _mps_safe_fop(
        patched_context_mask: Any,
        position_ids: Any,
        group_ids: Any,
        skip_unobserved: bool = False,
    ) -> Any:
        if getattr(getattr(position_ids, "device", None), "type", None) == "mps":
            return orig_fop(
                patched_context_mask.cpu(),
                position_ids.cpu(),
                group_ids.cpu(),
                skip_unobserved,
            ).to(position_ids.device)
        return orig_fop(patched_context_mask, position_ids, group_ids, skip_unobserved)

    tl.context_scale_features = _mps_safe_csf
    tr._linear = _mps_safe_linear
    tr._running_total = _mps_safe_running_total
    cm._first_observed_position = _mps_safe_fop
    cm._normet_mps_shimmed = True  # type: ignore[attr-defined]


def _load_pipeline_on(model_name: str, device: str, auto: bool) -> tuple[Any, str]:
    """Load a Chronos pipeline (or LoRA adapter dir), falling back to CPU when ``auto`` fails."""
    _, pipeline_cls = _import_foundation()
    path = Path(model_name)
    if path.is_dir() and (path / "adapter_config.json").is_file():
        from chronos import Chronos2Pipeline

        pipeline_cls = Chronos2Pipeline
    if str(device).startswith("mps"):
        _install_chronos_mps_shims()
    try:
        pipe = pipeline_cls.from_pretrained(model_name, device_map=device)
    except Exception:
        if not auto or device == "cpu":
            raise
        log.warning(
            "Could not load %s on the auto-selected device %r; falling back to the CPU. "
            "Pass device= explicitly to see the original error.",
            model_name,
            device,
            exc_info=True,
        )
        return pipeline_cls.from_pretrained(model_name, device_map="cpu"), "cpu"
    return pipe, device


class InsufficientContextError(ValueError):
    """Raised when the conditioning window holds too little observed data to project from."""


class IrregularIndexError(ValueError):
    """Raised when the frame's timestamps are not uniformly spaced."""


def to_regular_index(df: pd.DataFrame, freq: str = "h") -> pd.DataFrame:
    """Reindex onto a gap-free grid, leaving missing rows as NaN.

    The grid starts at the first timestamp. Rows whose stamps fall between its
    points are dropped, with a warning that counts them.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("to_regular_index requires a DatetimeIndex")
    out = df.reindex(pd.date_range(df.index.min(), df.index.max(), freq=freq))
    n_off = int((~df.index.isin(out.index) & ~pd.isna(df.index)).sum())
    if n_off:
        warnings.warn(
            f"{n_off} of {len(df)} rows are not on the {freq!r} grid that starts at "
            f"{df.index.min()} and were dropped; round or resample the timestamps first.",
            UserWarning,
            stacklevel=2,
        )
    out.index.name = df.index.name
    return out


def to_indexed_frame(df: pd.DataFrame, freq: str = "h") -> pd.DataFrame:
    """Put a normet-shaped frame on the gap-free DatetimeIndex Chronos needs."""
    out = df.copy()
    if "date" in out.columns:
        out = out.set_index("date")
    if not isinstance(out.index, pd.DatetimeIndex):
        out.index = pd.to_datetime(out.index)
    out = out.sort_index().drop(columns=[c for c in ("set",) if c in out.columns])
    return to_regular_index(out, freq=freq)


def add_calendar_covariates(df: pd.DataFrame) -> pd.DataFrame:
    """Return ``df`` with the six cyclical calendar covariates appended."""
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("add_calendar_covariates requires a DatetimeIndex")
    out = df.copy()
    for name, fn in _CALENDAR_ENCODERS.items():
        out[name] = fn(out.index).astype(np.float32)
    return out


def _is_categorical(s: pd.Series) -> bool:
    """True for a covariate the pipeline encodes as a category rather than a number."""
    return not pd.api.types.is_numeric_dtype(s)


def _as_category_values(s: pd.Series) -> np.ndarray:
    """Categorical covariate values as an object array with NaN preserved."""
    return np.asarray(s.astype(object).to_numpy(), dtype=object)


def _qname(q: float) -> str:
    """Format a quantile level as ``qNNN`` matching ``normet.analysis.normalise``."""
    if not (0.0 <= float(q) <= 1.0):
        raise ValueError(f"Quantile must be in [0,1]: got {q}")
    return f"q{int(round(float(q) * 1000)):03d}"


def to_normet_frame(
    df: pd.DataFrame,
    *,
    point_col: str,
    observed_col: str = "observed",
    quantile_cols: Mapping[float, str] | None = None,
) -> pd.DataFrame:
    """Rename a foundation-model result onto the ``observed/normalised/qNNN`` schema."""
    missing = [c for c in (observed_col, point_col) if c not in df.columns]
    if missing:
        raise KeyError(f"columns absent from frame: {missing}")
    out = pd.DataFrame(
        {"observed": df[observed_col].to_numpy(), "normalised": df[point_col].to_numpy()},
        index=pd.Index(df.index, name="date"),
    )
    for q, col in (quantile_cols or {}).items():
        if col not in df.columns:
            raise KeyError(f"quantile column {col!r} absent from frame")
        out[_qname(q)] = df[col].to_numpy()
    return out


@dataclass
class CounterfactualResult:
    """Container for probabilistic counterfactual evaluation results."""

    observed: pd.Series
    counterfactual_p50: pd.Series
    counterfactual_p10: pd.Series
    counterfactual_p90: pd.Series
    absolute_impact_p50: pd.Series
    relative_impact_pct_p50: pd.Series
    pre_intervention_bias_pct: float
    summary: dict[str, Any] = field(default_factory=dict)
    calibration: QuantileCalibration | None = None

    def to_dataframe(self) -> pd.DataFrame:
        """Convert counterfactual time series to a unified DataFrame."""
        return pd.DataFrame(
            {
                "observed": self.observed,
                "counterfactual_p50": self.counterfactual_p50,
                "counterfactual_p10": self.counterfactual_p10,
                "counterfactual_p90": self.counterfactual_p90,
                "impact_p50": self.absolute_impact_p50,
                "impact_pct_p50": self.relative_impact_pct_p50,
            },
            index=self.observed.index,
        )

    def to_normet_frame(self) -> pd.DataFrame:
        """Return the projection on :func:`normet.normalise`'s schema."""
        return to_normet_frame(
            self.to_dataframe(),
            point_col="counterfactual_p50",
            quantile_cols={0.1: "counterfactual_p10", 0.9: "counterfactual_p90"},
        )

    def to_scm_frame(self) -> pd.DataFrame:
        """Return the projection on :func:`normet.run_scm`'s panel-effect schema."""
        idx = self.observed.index
        return pd.DataFrame(
            {
                "observed": self.observed.to_numpy(),
                "synthetic": self.counterfactual_p50.reindex(idx).to_numpy(),
                "effect": self.absolute_impact_p50.reindex(idx).to_numpy(),
                "lower": self.counterfactual_p10.reindex(idx).to_numpy(),
                "upper": self.counterfactual_p90.reindex(idx).to_numpy(),
            },
            index=pd.Index(idx, name="date"),
        )


def _prepare_roll_cov(
    context: pd.DataFrame, cols: Sequence[str], past_only_cols: Sequence[str]
) -> pd.DataFrame:
    cov_hist = context[[*cols, *past_only_cols]].copy()
    for c in past_only_cols:
        if not _is_categorical(cov_hist[c]):
            cov_hist[c] = cov_hist[c].astype(np.float32)
    return cov_hist


def _append_step_cov(
    cov_hist: pd.DataFrame, future: pd.DataFrame, cols: Sequence[str], past_only_cols: Sequence[str]
) -> pd.DataFrame:
    if not past_only_cols:
        return pd.concat([cov_hist, future[list(cols)]])
    step_cov = future[list(cols)].copy()
    for c in past_only_cols:
        step_cov[c] = (
            pd.Series([None] * len(future), index=future.index, dtype=object)
            if _is_categorical(cov_hist[c])
            else np.full(len(future), np.nan, dtype=np.float32)
        )
    return pd.concat([cov_hist, step_cov[[*cols, *past_only_cols]]])


class ChronosEstimator:
    """Covariate-conditioned Chronos estimator for de-weathering and counterfactuals."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        prediction_length: int = 168,
        context_length: int = 2048,
        met_covariates: Sequence[str] | None = None,
        use_calendar: bool = True,
        device: str | None = None,
        batch_size: int = 32,
        min_context_coverage: float = 0.25,
        past_only_covariates: Sequence[str] | None = None,
    ) -> None:
        if "chronos-t5" in model_name or "chronos-bolt" in model_name:
            raise ValueError(
                f"{model_name!r} is a Chronos-1/Bolt checkpoint and does not accept "
                f"covariates; meteorological conditioning would be silently dropped. Use {DEFAULT_MODEL!r}."
            )
        self.model_name = model_name
        self.prediction_length = int(prediction_length)
        self.context_length = int(context_length)
        self.met_covariates = list(met_covariates) if met_covariates is not None else None
        self.past_only_covariates = (
            list(past_only_covariates) if past_only_covariates is not None else None
        )
        self.use_calendar = bool(use_calendar)
        self.device = device
        self.batch_size = max(1, int(batch_size))
        self.min_context_coverage = float(min_context_coverage)
        self._pipeline: Any = None
        self._quantiles: np.ndarray | None = None
        self.target_col: str | None = None
        self.feature_cols: list[str] = []

    def _load_pipeline(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline
        auto = _is_auto_device(self.device)
        self.device = resolve_device(self.device)
        log.info("Loading %s on %s", self.model_name, self.device)
        self._pipeline, self.device = _load_pipeline_on(self.model_name, self.device, auto)
        self._quantiles = np.asarray(self._pipeline.quantiles, dtype=float)
        return self._pipeline

    @property
    def quantile_levels(self) -> np.ndarray:
        """Native quantile levels emitted by the checkpoint (21 or 103)."""
        self._load_pipeline()
        assert self._quantiles is not None
        return self._quantiles

    def _q_index(self, q: float) -> int:
        return int(np.argmin(np.abs(self.quantile_levels - q)))

    def _resolve_covariates(
        self, df: pd.DataFrame, target: str | Sequence[str], *, exclude: Sequence[str] = ()
    ) -> list[str]:
        targets = {target} if isinstance(target, str) else set(target)
        excluded = set(self.past_only_covariates or ()) | set(exclude)
        if self.met_covariates is not None:
            cols = list(dict.fromkeys(self.met_covariates))
            missing = [c for c in cols if c not in df.columns]
            if missing:
                raise KeyError(f"covariate columns absent from frame: {missing}")
            bad_targets = [c for c in cols if c in targets]
            if bad_targets:
                raise ValueError(
                    f"target column(s) cannot be known-future covariates: {bad_targets}"
                )
        else:
            cols = [
                c
                for c in df.columns
                if c not in targets
                and c not in excluded
                and c not in _CALENDAR_ENCODERS
                and (pd.api.types.is_numeric_dtype(df[c]) or _is_categorical(df[c]))
            ]
        return (
            cols
            + [
                c
                for c in _CALENDAR_ENCODERS
                if c in df.columns and c not in cols and c not in targets
            ]
            if self.use_calendar
            else cols
        )

    def _resolve_past_only_covariates(
        self,
        df: pd.DataFrame,
        target: str | Sequence[str],
        future_cols: Sequence[str],
        past_only: Sequence[str] | None = None,
    ) -> list[str]:
        raw = list(past_only) if past_only is not None else list(self.past_only_covariates or ())
        if not raw:
            return []
        cols = list(dict.fromkeys(raw))
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise KeyError(f"past-only covariate columns absent from frame: {missing}")
        targets = {target} if isinstance(target, str) else set(target)
        bad_targets = [c for c in cols if c in targets]
        if bad_targets:
            raise ValueError(f"target columns cannot be past-only covariates: {bad_targets}")
        overlap = [c for c in cols if c in set(future_cols)]
        if overlap:
            raise ValueError(f"covariate(s) cannot be both known-future and past-only: {overlap}")
        return cols

    def _resolve_cols(
        self,
        df: pd.DataFrame,
        target: str | Sequence[str],
        covariates: Sequence[str] | None = None,
        past_only_covariates: Sequence[str] | None = None,
    ) -> tuple[list[str], list[str]]:
        if covariates is not None:
            cols = list(dict.fromkeys(covariates))
            missing = [c for c in cols if c not in df.columns]
            if missing:
                raise KeyError(f"covariate columns absent from frame: {missing}")
            targets = {target} if isinstance(target, str) else set(target)
            bad_targets = [c for c in cols if c in targets]
            if bad_targets:
                raise ValueError(
                    f"target column(s) cannot be known-future covariates: {bad_targets}"
                )
        else:
            cols = self._resolve_covariates(df, target, exclude=past_only_covariates or ())
        return cols, self._resolve_past_only_covariates(df, target, cols, past_only_covariates)

    @staticmethod
    def _clean(a: np.ndarray, fill: float) -> np.ndarray:
        return np.nan_to_num(np.asarray(a, dtype=np.float32), nan=fill, posinf=fill, neginf=fill)

    def _make_input(
        self,
        target_hist: np.ndarray,
        past: pd.DataFrame,
        future: pd.DataFrame,
        cols: Sequence[str],
        past_only_cols: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Build one ``predict`` input dict with cleaned numeric and raw object categorical covariates."""
        all_past = list(dict.fromkeys([*cols, *past_only_cols]))
        numeric = [c for c in all_past if not _is_categorical(past[c])]
        fills = {
            c: float(np.nanmean(past[c])) if np.isfinite(past[c]).any() else 0.0 for c in numeric
        }
        past_cov = {
            c: _as_category_values(past[c])
            if _is_categorical(past[c])
            else self._clean(past[c].to_numpy(), fills[c])
            for c in all_past
        }
        future_cov = {
            c: _as_category_values(future[c])
            if _is_categorical(past[c])
            else self._clean(future[c].to_numpy(), fills[c])
            for c in cols
        }
        return {
            "target": np.asarray(target_hist, dtype=np.float32),
            "past_covariates": past_cov,
            "future_covariates": future_cov,
        }

    @staticmethod
    def _check_index(index: pd.Index) -> None:
        """Reject a non-uniform, unsorted, or duplicate DatetimeIndex."""
        if not isinstance(index, pd.DatetimeIndex) or len(index) < 3:
            return
        if not bool(index.is_monotonic_increasing):
            raise IrregularIndexError(
                "time index is not increasing (the record is out of order); sort it "
                "with df = df.sort_index() first -- Chronos reads position as time."
            )
        steps = np.diff(index.to_numpy("datetime64[ns]").astype("int64"))
        if len(np.unique(steps)) > 1:
            try:
                calendar = pd.infer_freq(index)
            except ValueError:  # pragma: no cover
                calendar = None
            if calendar is not None:
                return
            gaps, worst = (
                int((steps != steps.min()).sum()),
                pd.Timedelta(int(steps.max())).total_seconds() / 3600.0,
            )
            raise IrregularIndexError(
                f"time index is not uniformly spaced ({gaps} irregular steps, largest {worst:.0f} h); "
                "Chronos reads position as time, so gaps shift the series against its calendar covariates. "
                "Pass the frame through normet.foundation.estimator.to_regular_index first."
            )
        if not bool(np.all(steps > 0)):
            raise IrregularIndexError(
                "time index has duplicate timestamps; Chronos reads position as time, so a repeated hour is read as the next hour."
            )

    @staticmethod
    def _context_coverage(target_hist: np.ndarray) -> float:
        return float(np.isfinite(target_hist).mean()) if len(target_hist) else 0.0

    def _check_context(self, target_hist: np.ndarray) -> None:
        finite = self._context_coverage(target_hist)
        if finite < self.min_context_coverage:
            raise InsufficientContextError(
                f"context target is only {100 * finite:.1f}% finite (minimum {100 * self.min_context_coverage:.0f}%); "
                "projecting from it would return a forecast scaled to missing data"
            )

    def _no_context_error(self, what: str) -> InsufficientContextError:
        return InsufficientContextError(
            f"no {what} block has {100 * self.min_context_coverage:.0f}% of its "
            f"{self.context_length}-h context observed; nothing can be projected"
        )

    def _blocks_without_context(
        self,
        target: np.ndarray,
        spans: Sequence[tuple[int, int]],
        what: str,
        *,
        raise_if_all: bool = True,
    ) -> set[tuple[int, int]]:
        skipped = {
            (s, e)
            for s, e in spans
            if self._context_coverage(target[max(0, s - self.context_length) : s])
            < self.min_context_coverage
        }
        if raise_if_all and skipped and len(skipped) == len(spans):
            raise self._no_context_error(what)
        if skipped:
            log.warning(
                "%d of %d %s blocks (%d rows) have less than %.0f%% of their %d-h context "
                "observed and are left NaN rather than projected from missing data.",
                len(skipped),
                len(spans),
                what,
                sum(e - s for s, e in skipped),
                100 * self.min_context_coverage,
                self.context_length,
            )
        return skipped

    def _forecast_block(
        self,
        target_hist: np.ndarray,
        past: pd.DataFrame,
        future: pd.DataFrame,
        cols: Sequence[str],
        past_only_cols: Sequence[str] = (),
    ) -> np.ndarray:
        if past_only_cols:
            return self._forecast_blocks(
                [(target_hist, past, future)], cols, len(future), past_only_cols=past_only_cols
            )[0]
        return self._forecast_blocks([(target_hist, past, future)], cols, len(future))[0]

    def _forecast_blocks(
        self,
        items: Sequence[tuple[np.ndarray, pd.DataFrame, pd.DataFrame]],
        cols: Sequence[str],
        horizon: int,
        past_only_cols: Sequence[str] = (),
        cross_learning: bool = False,
    ) -> np.ndarray:
        """Batched forward passes returning ``(len(items), n_quantiles, horizon)``."""
        inputs = []
        for hist, past, future in items:
            self._check_context(hist)
            inputs.append(self._make_input(hist, past, future, cols, past_only_cols=past_only_cols))
        raw = (
            self._predict_raw(inputs, horizon, cross_learning=True)
            if cross_learning
            else self._predict_raw(inputs, horizon)
        )
        if len(raw) != len(items):
            raise RuntimeError(f"pipeline returned {len(raw)} forecasts for {len(items)} inputs")
        return np.stack([block[0] for block in raw])

    def _predict_raw(
        self,
        inputs: Sequence[dict[str, Any]],
        horizon: int,
        cross_learning: bool = False,
        **predict_kwargs: Any,
    ) -> list[np.ndarray]:
        """Single dispatch point for ``pipeline.predict`` returning ``(n_variates, n_quantiles, horizon)`` blocks."""
        pipe = self._load_pipeline()
        if _pipeline_family(pipe) == "chronos-3":
            for key, value in _CHRONOS3_RAW_PREDICT_KWARGS.items():
                predict_kwargs.setdefault(key, value)
        out: list[np.ndarray] = []
        for s in range(0, len(inputs), self.batch_size):
            chunk = list(inputs[s : s + self.batch_size])
            preds = (
                pipe.predict(
                    chunk,
                    prediction_length=horizon,
                    cross_learning=cross_learning,
                    **predict_kwargs,
                )
                if predict_kwargs
                else pipe.predict(chunk, prediction_length=horizon, cross_learning=cross_learning)
            )
            out.extend(np.asarray(pred) for pred in preds)
        return out

    def aggregation_capabilities(self) -> dict[str, Any]:
        """Inspect the actual loaded checkpoint/pipeline for native aggregate forecast support."""
        pipe = self._load_pipeline()
        family = _pipeline_family(pipe)
        pipe_cls = type(pipe).__name__
        params: Mapping[str, Any]
        try:
            params = inspect.signature(pipe.predict).parameters
        except (TypeError, ValueError):
            params = {}
        has_agg_param = "aggregation" in params
        has_agg_indices = "aggregation_indices" in params

        inner = getattr(pipe, "model", None)
        if inner is not None:
            if hasattr(inner, "aggregation_head"):
                has_head = inner.aggregation_head is not None
            elif hasattr(getattr(inner, "config", None), "use_aggregation_head"):
                has_head = bool(inner.config.use_aggregation_head)
            else:
                has_head = has_agg_param
        else:
            has_head = has_agg_param

        max_native_horizon: int | None = None
        raw_mpl = getattr(pipe, "model_prediction_length", None)
        if isinstance(raw_mpl, (int, np.integer)) and int(raw_mpl) > 0:
            max_native_horizon = int(raw_mpl)
        else:
            max_patches = getattr(pipe, "max_output_patches", None)
            patch_size = getattr(pipe, "model_output_patch_size", None)
            if (
                isinstance(max_patches, (int, np.integer))
                and isinstance(patch_size, (int, np.integer))
                and int(max_patches) > 0
                and int(patch_size) > 0
            ):
                max_native_horizon = int(max_patches) * int(patch_size)
            elif inner is not None and getattr(inner, "chronos_config", None) is not None:
                cc = inner.chronos_config
                mp = getattr(cc, "max_output_patches", None)
                ps = getattr(cc, "output_patch_size", None)
                if (
                    isinstance(mp, (int, np.integer))
                    and isinstance(ps, (int, np.integer))
                    and int(mp) > 0
                    and int(ps) > 0
                ):
                    max_native_horizon = int(mp) * int(ps)

        supported = bool(has_agg_param and has_head)
        reason: str | None = None
        if not has_agg_param:
            reason = (
                f"Loaded pipeline {pipe_cls} (family={family!r}) does not expose an "
                "`aggregation` parameter on predict(); native aggregation requires a "
                "Chronos-3 checkpoint with an aggregation head."
            )
        elif not has_head:
            reason = (
                f"Loaded checkpoint {self.model_name!r} ({pipe_cls}) has no aggregation head "
                "(use_aggregation_head=False)."
            )

        return {
            "supported": supported,
            "family": family,
            "pipeline_class": pipe_cls,
            "has_aggregation_param": has_agg_param,
            "has_aggregation_indices_param": has_agg_indices,
            "has_aggregation_head": has_head,
            "max_native_horizon": max_native_horizon,
            "supported_aggregations": ("max", "mean") if supported else (),
            "complete_window_only": True,
            "reason": reason,
        }

    def _check_aggregation_support(
        self,
        aggregation: str,
        horizon: int,
        *,
        require_complete_window: bool = True,
        aggregation_indices: Sequence[int] | None = None,
        has_text: bool = False,
    ) -> dict[str, Any]:
        """Validate native aggregate forecast arguments against the loaded weights."""
        from .forecast_replay import validate_aggregate_target

        validate_aggregate_target(aggregation, require_complete_window=require_complete_window)
        if has_text:
            raise ValueError(
                "Native Chronos aggregate forecasting does not support text conditioning."
            )
        h = int(horizon)
        if h < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")
        caps = self.aggregation_capabilities()
        if not caps["supported"]:
            raise ValueError(
                f"Checkpoint {self.model_name!r} does not support native aggregate forecasting: "
                f"{caps['reason']}"
            )
        limit = caps["max_native_horizon"]
        if limit is not None and h > int(limit):
            raise ValueError(
                f"Requested aggregate prediction_length={h} exceeds loaded checkpoint native "
                f"limit ({limit}); native aggregation cannot unroll past one forward pass."
            )
        if aggregation_indices is not None:
            if not caps["has_aggregation_indices_param"]:
                raise ValueError(
                    f"Loaded pipeline {caps['pipeline_class']} does not support "
                    "`aggregation_indices` for lead-offset aggregate windows."
                )
            idx_arr = np.asarray(list(aggregation_indices), dtype=int)
            if idx_arr.ndim != 1 or idx_arr.size == 0:
                raise ValueError("aggregation_indices must be a non-empty 1-D integer sequence")
            if (
                len(np.unique(idx_arr)) != len(idx_arr)
                or int(idx_arr.min()) < 0
                or int(idx_arr.max()) >= h
            ):
                raise ValueError(
                    f"aggregation_indices must be unique integers in [0, {h}), got {aggregation_indices!r}"
                )
            sorted_idx = np.sort(idx_arr)
            if not bool(np.array_equal(sorted_idx, np.arange(sorted_idx[0], sorted_idx[-1] + 1))):
                raise ValueError(
                    "v1 aggregate forecasting supports only contiguous complete windows; "
                    f"non-contiguous aggregation_indices={aggregation_indices!r} is unsupported."
                )
        return caps

    def _forecast_aggregate_blocks(
        self,
        items: Sequence[tuple[np.ndarray, pd.DataFrame, pd.DataFrame]],
        cols: Sequence[str],
        horizon: int,
        *,
        past_only_cols: Sequence[str] = (),
        aggregation: str = "max",
        aggregation_indices: Sequence[int] | None = None,
        cross_learning: bool = False,
    ) -> np.ndarray:
        """Batched native aggregate forward passes returning ``(len(items), n_quantiles)``."""
        from .forecast_replay import validate_aggregate_target

        agg = validate_aggregate_target(aggregation, require_complete_window=True)
        h = int(horizon)
        self._check_aggregation_support(
            agg,
            h,
            require_complete_window=True,
            aggregation_indices=aggregation_indices,
        )
        pipe = self._load_pipeline()
        params: Mapping[str, Any]
        try:
            params = inspect.signature(pipe.predict).parameters
        except (TypeError, ValueError):
            params = {}

        inputs = []
        for hist, past, future in items:
            if len(future) != h:
                raise ValueError(
                    f"Complete-window aggregate forecast requires exactly {h} future steps, "
                    f"got {len(future)}."
                )
            self._check_context(hist)
            inputs.append(self._make_input(hist, past, future, cols, past_only_cols=past_only_cols))

        raw_agg = "max" if agg == "max" else "sum"
        n_agg_steps = len(aggregation_indices) if aggregation_indices is not None else h
        scale = 1.0 if agg == "max" else (1.0 / float(n_agg_steps))
        predict_kwargs: dict[str, Any] = {"aggregation": raw_agg}
        if aggregation_indices is not None:
            predict_kwargs["aggregation_indices"] = [int(i) for i in aggregation_indices]
        for key, value in _CHRONOS3_AGG_OVERRIDE_KWARGS.items():
            if key in params:
                predict_kwargs[key] = value

        raw = self._predict_raw(inputs, h, cross_learning=cross_learning, **predict_kwargs)
        if len(raw) != len(items):
            raise RuntimeError(f"pipeline returned {len(raw)} forecasts for {len(items)} inputs")
        blocks: list[np.ndarray] = []
        for pred in raw:
            arr = np.asarray(pred, dtype=float)
            if arr.ndim != 3 or arr.shape[-1] != 1:
                raise RuntimeError(
                    f"Native aggregation expected output shape (n_variates, n_quantiles, 1), "
                    f"got {arr.shape}; verify that the loaded pipeline honors `aggregation=`."
                )
            blocks.append(np.maximum.accumulate(arr[0, :, 0] * scale))
        return np.stack(blocks, axis=0)

    def _forecast_aggregate_block(
        self,
        target_hist: np.ndarray,
        past: pd.DataFrame,
        future: pd.DataFrame,
        cols: Sequence[str],
        *,
        past_only_cols: Sequence[str] = (),
        aggregation: str = "max",
        aggregation_indices: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Single-item native aggregate forecast returning shape ``(n_quantiles,)``."""
        return self._forecast_aggregate_blocks(
            [(target_hist, past, future)],
            cols,
            len(future),
            past_only_cols=past_only_cols,
            aggregation=aggregation,
            aggregation_indices=aggregation_indices,
        )[0]

    def _predict_single_mv(
        self,
        stacked: np.ndarray,
        past: pd.DataFrame,
        future: pd.DataFrame,
        cols: Sequence[str],
        past_only_cols: Sequence[str],
        horizon: int,
        n_targets: int,
        **predict_kwargs: Any,
    ) -> np.ndarray:
        for row in stacked:
            self._check_context(row)
        raw = self._predict_raw(
            [self._make_input(stacked, past, future, cols, past_only_cols=past_only_cols)],
            horizon,
            **predict_kwargs,
        )
        if len(raw) != 1:
            raise RuntimeError(f"pipeline returned {len(raw)} forecasts for 1 input")
        block = np.asarray(raw[0], dtype=float)
        if block.shape[0] != n_targets:
            raise RuntimeError(
                f"pipeline returned {block.shape[0]} variates for {n_targets} targets"
            )
        return block

    def fit(self, X: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray) -> ChronosEstimator:
        """Record column metadata (Chronos is zero-shot)."""
        if isinstance(y, pd.Series) and isinstance(y.name, str):
            self.target_col = y.name
        if isinstance(X, pd.DataFrame):
            self.feature_cols = list(X.columns)
        return self

    def _window(
        self, df: pd.DataFrame, anchor: pd.Timestamp, horizon: int
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        past, future = (
            df.loc[df.index < anchor].iloc[-self.context_length :],
            df.loc[df.index >= anchor].iloc[:horizon],
        )
        if past.empty or future.empty:
            raise ValueError("anchor leaves no context or no forecast window")
        return past, future

    def _quantile_frame(
        self, block: np.ndarray, index: pd.Index, quantiles: Sequence[float]
    ) -> pd.DataFrame:
        return pd.DataFrame({f"q{q}": block[self._q_index(q)] for q in quantiles}, index=index)

    @staticmethod
    def _validate_mv_targets(
        df: pd.DataFrame, targets: Sequence[str], caller: str, single: str
    ) -> list[str]:
        target_list = list(targets)
        if len(target_list) < 2:
            raise ValueError(
                f"{caller} needs at least two targets; use {single} for a single series"
            )
        missing = [t for t in target_list if t not in df.columns]
        if missing:
            raise KeyError(f"target columns absent from frame: {missing}")
        return target_list

    def predict_quantiles(
        self,
        df: pd.DataFrame,
        target: str,
        anchor: pd.Timestamp | str,
        horizon: int | None = None,
        quantiles: Sequence[float] = (0.1, 0.5, 0.9),
        covariates: Sequence[str] | None = None,
        past_only_covariates: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """Probabilistic forecast from ``anchor``, conditioned on observed covariates."""
        self._check_index(df.index)
        cols, past_only_cols = self._resolve_cols(df, target, covariates, past_only_covariates)
        past, future = self._window(
            df, pd.Timestamp(anchor), int(horizon or self.prediction_length)
        )
        block = self._forecast_block(
            past[target].to_numpy(), past, future, cols, past_only_cols=past_only_cols
        )
        return self._quantile_frame(block, future.index, quantiles)

    def predict_aggregate_quantiles(
        self,
        df: pd.DataFrame,
        target: str,
        anchor: pd.Timestamp | str,
        *,
        horizon: int = 24,
        aggregation: str = "max",
        quantiles: Sequence[float] = (0.1, 0.5, 0.9),
        covariates: Sequence[str] | None = None,
        past_only_covariates: Sequence[str] | None = None,
        require_complete_window: bool = True,
        vintage_df: Any | None = None,
        issue_time: pd.Timestamp | str | None = None,
        weather_source: str = "unknown",
        calibration: QuantileCalibration | None = None,
        return_members: bool = False,
    ) -> pd.DataFrame:
        """Native complete-window aggregate forecast (``'max'`` or ``'mean'``) with vintage replay.

        Parameters
        ----------
        df
            Regularly spaced time-indexed DataFrame containing historical ``target``
            and covariates.
        target
            Target column name.
        anchor
            Start timestamp of the ``horizon``-step target window to aggregate.
        horizon
            Length of the complete target window (e.g., ``24`` for daily peak/mean).
        aggregation
            ``"max"`` (native Chronos-3 max head) or ``"mean"`` (native Chronos-3
            sum head divided by ``horizon``). Complete windows only in v1.
        issue_time
            Forecast origin timestamp (defaults to ``anchor``). Must satisfy
            ``issue_time <= anchor``; only observations strictly before ``issue_time``
            and weather vintages with ``available_time <= issue_time`` are visible.
        vintage_df
            Optional :class:`VintageForecastTable` or DataFrame recording
            ``issue_time``, ``available_time``, ``valid_time``, ``lead_hours``,
            and ``member``. Replaces future known covariates strictly from arrived
            vintages (``available_time <= issue_time``).
        weather_source
            Explicit weather provenance tag (``"operational_forecast"``,
            ``"era5_reanalysis"``, ``"historical_obs"``, etc.).
        calibration
            Optional :class:`QuantileCalibration` applied to native aggregate blocks.
        return_members
            When ``vintage_df`` has multiple ensemble members, return individual
            member rows in addition to the ``"ensemble_mixture"`` row.
        """
        from ._quantile_math import eval_quantile_function, mixture_quantiles
        from .forecast_replay import (
            VintageForecastTable,
            _index_step_hours,
            normalize_weather_source,
            validate_aggregate_target,
        )

        if target not in df.columns:
            raise KeyError(f"target column absent from frame: {target!r}")
        self._check_index(df.index)
        h = int(horizon)
        agg = validate_aggregate_target(
            aggregation, require_complete_window=require_complete_window
        )
        w_src = normalize_weather_source(weather_source)
        cols, past_only_cols = self._resolve_cols(df, target, covariates, past_only_covariates)

        anchor_ts = pd.Timestamp(anchor)
        origin_ts = pd.Timestamp(issue_time) if issue_time is not None else anchor_ts
        if origin_ts > anchor_ts:
            raise ValueError(
                f"issue_time ({origin_ts}) cannot be after anchor ({anchor_ts}); "
                "origin must not leak observations inside the forecast window."
            )

        past = df.loc[df.index < origin_ts].iloc[-self.context_length :]
        if past.empty:
            raise ValueError(f"issue_time {origin_ts} leaves no historical context before origin")
        pre_gap = df.loc[(df.index >= origin_ts) & (df.index < anchor_ts)]
        target_win = df.loc[df.index >= anchor_ts].iloc[:h]
        if len(target_win) < h:
            raise ValueError(
                f"Incomplete target window for {agg!r} forecast: requested {h} steps from "
                f"{anchor_ts}, found {len(target_win)}."
            )
        future_base = pd.concat([pre_gap, target_win]) if not pre_gap.empty else target_win.copy()
        # Explicitly blank future target so nothing downstream can read it
        future_base = future_base.copy()
        future_base[target] = np.nan
        gap_steps = len(pre_gap)
        total_h = len(future_base)
        agg_indices = list(range(gap_steps, total_h)) if gap_steps > 0 else None

        self._check_aggregation_support(
            agg,
            total_h,
            require_complete_window=require_complete_window,
            aggregation_indices=agg_indices,
        )

        avail_ts: pd.Timestamp = origin_ts
        met_issue_ts: pd.Timestamp | None = None
        member_items: list[tuple[Any, pd.DataFrame]] = []
        if vintage_df is not None:
            vtab = VintageForecastTable.coerce(
                vintage_df, weather_source=None if w_src == "unknown" else w_src
            )
            resolved = vtab.resolve_window(
                origin_ts,
                future_base.index,
                covariates=cols,
                require_complete_window=True,
                strict=True,
                require_all_non_calendar=True,
            )
            assert resolved is not None
            w_src = resolved.weather_source
            if resolved.met_available_time is not None:
                avail_ts = resolved.met_available_time
            met_issue_ts = resolved.met_issue_time
            for mem_id in resolved.members:
                fut_m = future_base.copy()
                mf = resolved.member_frames[mem_id]
                for c in mf.columns:
                    fut_m[c] = mf[c].to_numpy()
                member_items.append((mem_id, fut_m))
        else:
            # Verify complete known-future numeric covariates when no vintage table is used
            for c in cols:
                if not _is_categorical(future_base[c]):
                    vals = future_base[c].to_numpy(dtype=float)
                    if not bool(np.isfinite(vals).all()):
                        raise ValueError(
                            f"Incomplete future covariate {c!r} in complete-window aggregate "
                            f"forecast [{future_base.index[0]} .. {future_base.index[-1]}]."
                        )
            member_items.append(("det", future_base))

        target_hist = past[target].to_numpy(dtype=np.float32)
        raw_blocks = self._forecast_aggregate_blocks(
            [(target_hist, past, fut_m) for _, fut_m in member_items],
            cols,
            total_h,
            past_only_cols=past_only_cols,
            aggregation=agg,
            aggregation_indices=agg_indices,
        )

        q_out = np.asarray([float(q) for q in quantiles], dtype=float)
        native_levels = np.asarray(self.quantile_levels, dtype=float)

        def _read_out(vec: np.ndarray) -> np.ndarray:
            blk = np.asarray(vec, dtype=float)[:, None]
            if calibration is not None:
                blk = np.maximum.accumulate(calibration.rescale_block(blk, self._q_index), axis=0)
            return np.asarray(eval_quantile_function(blk, native_levels, q_out)[:, 0])

        step_h = _index_step_hours(df.index)
        lead_start_h = float((target_win.index[0] - origin_ts).total_seconds() / 3600.0)
        lead_end_h = lead_start_h + float(h) * step_h

        def _row_dict(member_label: str, n_mem: int, q_vec: np.ndarray) -> dict[str, Any]:
            rec: dict[str, Any] = {
                "issue_time": origin_ts,
                "available_time": avail_ts,
                "met_issue_time": met_issue_ts if met_issue_ts is not None else origin_ts,
                "valid_start": pd.Timestamp(target_win.index[0]),
                "valid_end": pd.Timestamp(target_win.index[-1]),
                "horizon": h,
                "lead_start_hours": lead_start_h,
                "lead_hours": lead_end_h,
                "aggregation": agg,
                "member": member_label,
                "n_members": int(n_mem),
                "weather_source": w_src,
            }
            for q_lvl, q_val in zip(quantiles, q_vec, strict=True):
                rec[f"q{q_lvl}"] = float(q_val)
            return rec

        rows: list[dict[str, Any]] = []
        if len(member_items) == 1:
            rows.append(_row_dict(str(member_items[0][0]), 1, _read_out(raw_blocks[0])))
        else:
            # The backtest fits its thresholds to the pooled law, whose width includes the
            # spread between members, so pool first and rescale the pool.
            if calibration is None:
                mix_q = mixture_quantiles(raw_blocks[:, :, None], native_levels, q_out)[:, 0]
            else:
                pooled = mixture_quantiles(raw_blocks[:, :, None], native_levels, native_levels)
                mix_q = _read_out(pooled[:, 0])
            rows.append(_row_dict("ensemble_mixture", len(member_items), mix_q))
            if return_members:
                for (mem_id, _), blk in zip(member_items, raw_blocks, strict=True):
                    rows.append(_row_dict(str(mem_id), 1, _read_out(blk)))
        return pd.DataFrame(rows)

    def predict_quantiles_multivariate(
        self,
        df: pd.DataFrame,
        targets: Sequence[str],
        anchor: pd.Timestamp | str,
        horizon: int | None = None,
        quantiles: Sequence[float] = (0.1, 0.5, 0.9),
        covariates: Sequence[str] | None = None,
        past_only_covariates: Sequence[str] | None = None,
    ) -> dict[str, pd.DataFrame]:
        """Forecast several target series sharing a frame in one joint multivariate task."""
        target_list = self._validate_mv_targets(
            df, targets, "predict_quantiles_multivariate", "predict_quantiles"
        )
        self._check_index(df.index)
        h = int(horizon or self.prediction_length)
        cols, past_only_cols = self._resolve_cols(df, target_list, covariates, past_only_covariates)
        past, future = self._window(df, pd.Timestamp(anchor), h)
        stacked = np.stack([past[t].to_numpy(dtype=np.float32) for t in target_list])
        block = self._predict_single_mv(
            stacked, past, future, cols, past_only_cols, h, len(target_list)
        )
        return {
            name: self._quantile_frame(block[i], future.index, quantiles)
            for i, name in enumerate(target_list)
        }

    def predict_quantiles_multisite(
        self,
        frames: Mapping[str, pd.DataFrame],
        target: str,
        anchor: pd.Timestamp | str,
        horizon: int | None = None,
        quantiles: Sequence[float] = (0.1, 0.5, 0.9),
        covariates: Sequence[str] | None = None,
        cross_learning: bool = True,
        past_only_covariates: Sequence[str] | None = None,
    ) -> dict[str, pd.DataFrame]:
        """Forecast the same target at several sites in one batched call."""
        if not frames:
            raise ValueError("frames is empty; nothing to forecast")
        names, at, h = list(frames), pd.Timestamp(anchor), int(horizon or self.prediction_length)
        cols, past_only_cols = self._resolve_cols(
            frames[names[0]], target, covariates, past_only_covariates
        )
        items, indices = [], []
        for name in names:
            df = frames[name]
            if target not in df.columns:
                raise KeyError(f"site {name!r} has no column {target!r}")
            self._check_index(df.index)
            past, future = self._window(df, at, h)
            missing = [c for c in [*cols, *past_only_cols] if c not in df.columns]
            if missing:
                raise KeyError(f"site {name!r} is missing covariates {missing}")
            hist = past[target].to_numpy(dtype=np.float32)
            self._check_context(hist)
            items.append(self._make_input(hist, past, future, cols, past_only_cols=past_only_cols))
            indices.append(future.index)
        raw = self._predict_raw(items, h, cross_learning=cross_learning)
        if len(raw) != len(names):
            raise RuntimeError(f"pipeline returned {len(raw)} forecasts for {len(names)} sites")
        return {
            name: self._quantile_frame(raw[i][0], indices[i], quantiles)
            for i, name in enumerate(names)
        }

    def _pipeline_for_finetune(self, model_name: str) -> Any:
        if self.model_name == model_name and self._pipeline is not None:
            pipe = self._pipeline
        else:
            auto = _is_auto_device(self.device)
            self.device = resolve_device(self.device)
            pipe, self.device = _load_pipeline_on(model_name, self.device, auto)
            if self.model_name == model_name:
                self._pipeline, self._quantiles = pipe, np.asarray(pipe.quantiles, dtype=float)
        if _pipeline_family(pipe) == "chronos-3":
            raise ValueError(
                f"{model_name!r} is a Chronos-3 checkpoint; Chronos3Pipeline.fit() is not implemented, "
                f"so it cannot be fine-tuned. Pass a Chronos-2 checkpoint through model_name (for example {FINETUNE_MODEL!r})."
            )
        if not hasattr(pipe, "fit"):
            raise ValueError(
                f"{model_name!r} loaded a {type(pipe).__name__}, which has no fit(); only "
                f"a Chronos-2 checkpoint can be fine-tuned. Pass one through model_name (for example {FINETUNE_MODEL!r})."
            )
        return pipe

    def _validate_finetune_frames(
        self, seq: Sequence[pd.DataFrame], target: str, all_covs: Sequence[str], label: str
    ) -> None:
        for f in seq:
            if target not in f.columns:
                raise KeyError(f"target column absent from {label}: {target!r}")
            self._check_index(f.index)
            missing = [c for c in all_covs if c not in f.columns]
            if missing:
                raise KeyError(f"covariate columns absent from {label}: {missing}")

    def finetune(
        self,
        df: pd.DataFrame,
        target: str,
        *,
        mode: str = "lora",
        model_name: str | None = None,
        prediction_length: int | None = None,
        covariates: Sequence[str] | None = None,
        past_only_covariates: Sequence[str] | None = None,
        validation_df: pd.DataFrame | None = None,
        learning_rate: float | None = None,
        num_steps: int = 1000,
        batch_size: int = 32,
        output_dir: str | Path | None = None,
        lora_config: Mapping[str, Any] | None = None,
        min_past: int | None = None,
        callbacks: Sequence[Any] | None = None,
        **trainer_kwargs: Any,
    ) -> ChronosEstimator:
        """Adapt the checkpoint to one site's record and return a new estimator."""
        return self.finetune_multisite(
            [df],
            target,
            mode=mode,
            model_name=model_name,
            prediction_length=prediction_length,
            covariates=covariates,
            past_only_covariates=past_only_covariates,
            validation_frames=[validation_df] if validation_df is not None else None,
            learning_rate=learning_rate,
            num_steps=num_steps,
            batch_size=batch_size,
            output_dir=output_dir,
            lora_config=lora_config,
            min_past=min_past,
            callbacks=callbacks,
            **trainer_kwargs,
        )

    def finetune_multisite(
        self,
        frames: Mapping[str, pd.DataFrame] | Sequence[pd.DataFrame],
        target: str,
        *,
        mode: str = "lora",
        model_name: str | None = None,
        prediction_length: int | None = None,
        covariates: Sequence[str] | None = None,
        past_only_covariates: Sequence[str] | None = None,
        validation_frames: Mapping[str, pd.DataFrame] | Sequence[pd.DataFrame] | None = None,
        learning_rate: float | None = None,
        num_steps: int = 1000,
        batch_size: int = 32,
        output_dir: str | Path | None = None,
        lora_config: Mapping[str, Any] | None = None,
        min_past: int | None = None,
        callbacks: Sequence[Any] | None = None,
        **trainer_kwargs: Any,
    ) -> ChronosEstimator:
        """Adapt the checkpoint jointly across several site frames and return a new estimator."""
        target_model = model_name or FINETUNE_MODEL
        if mode not in ("lora", "full"):
            raise ValueError(f"mode must be 'lora' or 'full', got {mode!r}")
        if min_past is not None and int(min_past) < 1:
            raise ValueError(f"min_past must be >= 1, got {min_past}")
        seq = list(frames.values()) if isinstance(frames, Mapping) else list(frames)
        if not seq:
            raise ValueError("frames is empty; nothing to fine-tune on")
        for f in seq:
            if target not in f.columns:
                raise KeyError(f"target column absent from frame: {target!r}")
        if mode == "lora" and importlib.util.find_spec("peft") is None:
            raise ImportError(
                "mode='lora' requires peft. Install it with `pip install peft`, or "
                "pass mode='full' if you meant to update every parameter."
            )
        horizon = int(prediction_length or self.prediction_length)
        cols, past_only_cols = self._resolve_cols(seq[0], target, covariates, past_only_covariates)
        all_covs = [*cols, *past_only_cols]
        self._validate_finetune_frames(seq, target, all_covs, "frame")
        inputs = self._training_inputs_many(
            seq, target, cols, horizon, past_only_cols=past_only_cols
        )
        validation: list[Any] | None = None
        if validation_frames is not None:
            val_seq = (
                list(validation_frames.values())
                if isinstance(validation_frames, Mapping)
                else list(validation_frames)
            )
            if not val_seq:
                raise ValueError("validation_frames is empty")
            self._validate_finetune_frames(val_seq, target, all_covs, "validation frame")
            validation = self._training_inputs_many(
                val_seq, target, cols, horizon, past_only_cols=past_only_cols
            )

        lr = (1e-5 if mode == "lora" else 1e-6) if learning_rate is None else learning_rate
        log.info(
            "Fine-tuning %s (%s) on %d series (%d rows) for horizon %d, %d steps at lr %g",
            target_model,
            mode,
            len(seq),
            sum(len(f) for f in seq),
            horizon,
            num_steps,
            lr,
        )
        fit_kwargs: dict[str, Any] = dict(trainer_kwargs)
        if min_past is not None:
            fit_kwargs["min_past"] = int(min_past)
        if callbacks is not None:
            fit_kwargs["callbacks"] = list(callbacks)
        tuned = self._pipeline_for_finetune(target_model).fit(
            inputs,
            prediction_length=horizon,
            validation_inputs=validation,
            finetune_mode=mode,
            lora_config=dict(lora_config) if lora_config is not None else None,
            context_length=self.context_length,
            learning_rate=lr,
            num_steps=num_steps,
            batch_size=batch_size,
            output_dir=output_dir,
            **fit_kwargs,
        )
        out = ChronosEstimator(
            model_name=target_model,
            prediction_length=self.prediction_length,
            context_length=self.context_length,
            met_covariates=cols,
            use_calendar=self.use_calendar,
            device=self.device,
            batch_size=self.batch_size,
            min_context_coverage=self.min_context_coverage,
            past_only_covariates=past_only_cols or None,
        )
        out._pipeline, out._quantiles, out.target_col, out.feature_cols = (
            tuned,
            np.asarray(tuned.quantiles, dtype=float),
            target,
            list(cols),
        )
        return out

    def save(self, path: str | Path) -> Path:
        """Persist the loaded/fine-tuned Chronos pipeline and ``normet_estimator.json`` metadata."""
        if self._pipeline is None:
            raise RuntimeError("No Chronos pipeline is loaded to save. Load or finetune() first.")
        dest = Path(path)
        dest.mkdir(parents=True, exist_ok=True)
        self._pipeline.save_pretrained(dest)
        meta = {
            "schema_version": 1,
            "model_name": self.model_name,
            "prediction_length": self.prediction_length,
            "context_length": self.context_length,
            "met_covariates": self.met_covariates,
            "past_only_covariates": self.past_only_covariates,
            "use_calendar": self.use_calendar,
            "batch_size": self.batch_size,
            "min_context_coverage": self.min_context_coverage,
            "target_col": self.target_col,
            "feature_cols": self.feature_cols,
        }
        (dest / "normet_estimator.json").write_text(
            json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8"
        )
        return dest

    @classmethod
    def load(cls, path: str | Path, *, device: str | None = None) -> ChronosEstimator:
        """Load a saved :class:`ChronosEstimator` directory or PEFT LoRA adapter."""
        src = Path(path)
        if not src.exists():
            raise FileNotFoundError(f"Saved Chronos estimator directory not found: {src}")
        meta_path = src / "normet_estimator.json"
        meta: dict[str, Any] = (
            json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        )
        pipeline, landed = _load_pipeline_on(
            str(src), resolve_device(device), _is_auto_device(device)
        )
        est = cls(
            model_name=str(meta.get("model_name", src)),
            prediction_length=int(meta.get("prediction_length", 168)),
            context_length=int(meta.get("context_length", 2048)),
            met_covariates=meta.get("met_covariates"),
            use_calendar=bool(meta.get("use_calendar", True)),
            device=landed,
            batch_size=int(meta.get("batch_size", 32)),
            min_context_coverage=float(meta.get("min_context_coverage", 0.25)),
            past_only_covariates=meta.get("past_only_covariates"),
        )
        est._pipeline, est._quantiles = pipeline, np.asarray(pipeline.quantiles, dtype=float)
        est.target_col, est.feature_cols = (
            meta.get("target_col"),
            list(meta.get("feature_cols") or []),
        )
        return est

    def _training_inputs(
        self,
        df: pd.DataFrame,
        target: str,
        cols: Sequence[str],
        horizon: int,
        past_only_cols: Sequence[str] = (),
    ) -> list[Any]:
        return self._training_inputs_many(
            [df], target, cols, horizon, past_only_cols=past_only_cols
        )

    def _training_inputs_many(
        self,
        frames: Sequence[pd.DataFrame],
        target: str,
        cols: Sequence[str],
        horizon: int,
        past_only_cols: Sequence[str] = (),
    ) -> list[Any]:
        from chronos.chronos2 import preprocess

        all_cols = list(dict.fromkeys([*cols, *past_only_cols]))
        items = [
            {
                "target": frame[target].to_numpy(np.float32),
                "past_covariates": {
                    c: _as_category_values(frame[c])
                    if _is_categorical(frame[c])
                    else frame[c].to_numpy(np.float32)
                    for c in all_cols
                },
            }
            for frame in frames
        ]
        return list(
            preprocess.from_list_of_dicts(
                items, prediction_length=horizon, known_covariates_names=list(cols)
            )
        )

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Rolling covariate-conditioned median point prediction over a whole frame."""
        self._check_index(X.index)
        target = self.target_col or "value"
        if target not in X.columns:
            raise KeyError(f"target column {target!r} not in frame")
        cols, past_only_cols = self._resolve_cols(X, target)
        obs = X[target].to_numpy(dtype=np.float32)
        out = obs.astype(np.float32).copy()
        i50, step = self._q_index(0.5), self.prediction_length
        spans = [(s, min(s + step, len(X))) for s in range(self.context_length, len(X), step)]
        skipped = self._blocks_without_context(obs, spans, "prediction")
        for s, e in skipped:
            out[s:e] = np.nan
        active = [sp for sp in spans if sp not in skipped]
        for group in (
            [sp for sp in active if sp[1] - sp[0] == step],
            [sp for sp in active if sp[1] - sp[0] != step],
        ):
            if not group:
                continue
            items = [
                (
                    X.iloc[max(0, s - self.context_length) : s][target].to_numpy(),
                    X.iloc[max(0, s - self.context_length) : s],
                    X.iloc[s:e],
                )
                for s, e in group
            ]
            h_g = group[0][1] - group[0][0]
            blocks = (
                self._forecast_blocks(items, cols, h_g, past_only_cols=past_only_cols)
                if past_only_cols
                else self._forecast_blocks(items, cols, h_g)
            )
            for (s, e), block in zip(group, blocks, strict=True):
                out[s:e] = block[i50]
        return out

    def deweather(
        self,
        df: pd.DataFrame,
        target: str,
        met_features: Sequence[str] | None = None,
        n_samples: int = 20,
        quantiles: Sequence[float] = (0.1, 0.5, 0.9),
        random_state: int | None = None,
        schema: str = "chronos",
        *,
        intervene: str = "future_only",
        head: str = "backcast",
        point_estimate: str = "mean",
        burn_in: int | None = None,
        min_context: int | None = None,
    ) -> pd.DataFrame:
        """Meteorological normalisation by marginalising over resampled weather.

        The estimand is ``DW_t = E_{W'}[ E[Y_t | C_t, W_t = W'] ]``, the
        definition the ML backends use. The record is split into blocks of
        ``prediction_length`` rows. Chronos is conditioned on each block's
        observed context, which carries the target and its real meteorology. The
        block's own meteorology is then redrawn ``n_samples`` times, hour by hour,
        from the record.

        Parameters
        ----------
        intervene
            ``"future_only"`` (the default) redraws only the block's meteorology.
            The context keeps its real ``(y, met)`` pairs, and those pairs are
            where a zero-shot Chronos learns the met effect.

            ``"past_future"`` also redraws the context's meteorology. That hides
            the effect from the model, which then extrapolates the observed
            history. On an additive synthetic series this left a correlation of
            0.58 with the driver, against 0.04 for ``"future_only"``. It was the
            behaviour before 2026-12, and is kept only for comparison.
        burn_in
            Hours before each block that are also given the redrawn weather, then
            discarded; the context ends that many hours early. ``None`` (the
            default) takes 24 h, or a quarter of ``context_length`` if that is
            shorter. ``0`` turns the burn-in off.

            A concentration that responds to accumulated weather, such as a
            stagnation build-up, starts each block from the state the *real*
            recent weather left. The estimand needs that recent weather redrawn
            too. On a synthetic series that responds to a 12 h moving average
            of the driver, the hourly RMSE fell from 4.99 to 2.18 with a 24 h
            burn-in, and the 30-day error's spread fell from 1.17 to 0.50. With
            an instantaneous response the cost is the longer horizon: about 2%
            on the hourly RMSE.
        min_context
            The shortest history a forward block may start from. ``None`` (the
            default) means one week, 168 rows, or ``context_length`` if that is
            shorter. Pass ``context_length`` for the former behaviour. Rows after
            the first ``min_context`` are projected forwards from whatever
            history they have, and only the rows before it are left to ``head``.

            Forward projection keeps the response's causal direction, which a
            backcast reverses. On a series that responds to a 12 h moving
            average of its driver, rows 168-1024 had an RMSE of 9.58 when
            backcast and 2.13 when projected forwards from their short history.
            Rows after 1024 scored 1.94, against 2.18 before. With an
            instantaneous response the forward head matched or beat the
            backcast: 5.98 against 6.24.
        head
            The first ``min_context`` rows (one week by default) have no
            full history to condition on.

            * ``"backcast"`` (the default) projects them backwards, on the
              time-reversed record, from the rows that follow. ICN's reverse pass
              does the same. Reversal turns a response's lags into leads, so
              where the concentration builds up over hours the backcast rows are
              poorer than the forward ones (RMSE about twice as large on the
              synthetic series above), though still better than copying the
              observations.
            * ``"observed"`` copies the observations, the former behaviour. Those
              rows are then not de-weathered at all.
            * ``"nan"`` leaves them missing.
        point_estimate
            ``"mean"`` (the default) sets ``normalised`` to ``dew_mean``, the
            expectation over the weather draws. It integrates each draw's quantile
            grid, with exponential tails beyond the outer knots.

            ``"median"`` sets it to ``dew_p50``, the median of the mixture. For a
            right-skewed pollutant that sits below the mean, so it does not match
            the ML backends.

        Returns
        -------
        A frame with these columns:

        * ``observed``;
        * ``dew_mean``;
        * ``dew_pNN`` for each requested quantile. These are quantiles of the
          weather mixture ``(1/K) sum_k F_k``, the predictive law of ``Y`` once
          the weather is integrated out. They are not the average of each draw's
          quantiles, which is narrower.

        With ``schema="normet"``, the frame is renamed onto
        ``observed/normalised/qNNN``. ``attrs["seeded_rows"]`` counts the leading
        rows that hold copied observations rather than projections.
        """
        if schema not in ("chronos", "normet"):
            raise ValueError(f"schema must be 'chronos' or 'normet', got {schema!r}")
        if intervene not in ("future_only", "past_future"):
            raise ValueError(f"intervene must be 'future_only' or 'past_future', got {intervene!r}")
        if intervene == "past_future":
            warnings.warn(
                "intervene='past_future' in ChronosEstimator.deweather() is deprecated and will "
                "be removed in 1.0.0 because "
                "resampling historical context meteorology destroys in-context weather conditioning; "
                "use intervene='future_only' (the default) or normalise_in_context().",
                DeprecationWarning,
                stacklevel=2,
            )
        if head not in ("backcast", "observed", "nan"):
            raise ValueError(f"head must be 'backcast', 'observed' or 'nan', got {head!r}")
        if burn_in is None:
            burn = min(24, self.context_length // 4)
        elif isinstance(burn_in, bool) or not 0 <= int(burn_in) < self.context_length:
            raise ValueError(
                f"burn_in must be None or between 0 and context_length - 1, got {burn_in!r}"
            )
        else:
            burn = int(burn_in)
        if point_estimate not in ("mean", "median"):
            raise ValueError(f"point_estimate must be 'mean' or 'median', got {point_estimate!r}")
        from ._quantile_math import mixture_quantiles, quantile_grid_mean

        self._check_index(df.index)
        rng = np.random.default_rng(random_state)
        cols = self._resolve_covariates(df, target)
        if met_features is not None:
            met = list(dict.fromkeys(met_features))
            if target in met:
                raise ValueError(f"target column {target!r} cannot be in met_features")
            missing_met = [c for c in met if c not in df.columns]
            if missing_met:
                raise KeyError(f"met_features absent from frame: {missing_met}")
        else:
            met = [c for c in cols if c not in _CALENDAR_ENCODERS]
        n, ctx, step = len(df), self.context_length, self.prediction_length
        levels = np.asarray(self.quantile_levels, dtype=float)
        q_arr = np.asarray([float(q) for q in quantiles], dtype=float)
        if np.any((q_arr <= 0.0) | (q_arr >= 1.0)):
            raise ValueError(f"quantiles must lie strictly in (0, 1), got {tuple(quantiles)!r}")

        def _dew_col_name(q: float) -> str:
            pct = float(q) * 100.0
            rounded = round(pct)
            return f"dew_p{int(rounded)}" if abs(pct - rounded) <= 1e-9 else f"dew_p{pct:g}"

        col_names = [_dew_col_name(float(q)) for q in q_arr]
        if len(set(col_names)) != len(col_names):
            raise ValueError(f"quantiles map to duplicate column names: {tuple(quantiles)!r}")
        need_extra_p50 = point_estimate == "median" and not np.any(np.abs(q_arr - 0.5) <= 1e-9)
        q_eval = np.append(q_arr, 0.5) if need_extra_p50 else q_arr
        p50_idx = len(q_eval) - 1 if need_extra_p50 else int(np.argmin(np.abs(q_arr - 0.5)))

        obs = df[target].to_numpy()
        mean_out = np.full(n, np.nan)
        q_out = np.full((len(q_eval), n), np.nan)
        if min_context is not None and not 1 <= int(min_context) <= ctx:
            raise ValueError(
                f"min_context must be between 1 and context_length, got {min_context!r}"
            )
        start = min(168, ctx) if min_context is None else int(min_context)
        head_n = min(start, n)
        if head == "observed":
            mean_out[:head_n], q_out[:, :head_n] = obs[:head_n], obs[:head_n]

        fwd = [(s, min(s + step, n)) for s in range(start, n, step) if s >= 1]
        bwd_start = max(1, n - head_n)
        bwd = (
            [(s, min(s + step, n)) for s in range(bwd_start, n, step)]
            if (head == "backcast" and n >= 2 and bwd_start < n)
            else []
        )

        def cut_of(s: int) -> int:
            return min(s, max(1, s - burn))

        def skipped_of(target: np.ndarray, spans: list[tuple[int, int]], what: str) -> set:
            shifted = self._blocks_without_context(
                target, [(cut_of(s), e) for s, e in spans], what, raise_if_all=False
            )
            return {(s, e) for s, e in spans if (cut_of(s), e) in shifted}

        skip_f = skipped_of(obs, fwd, "de-weathering")
        skip_b = skipped_of(obs[::-1], bwd, "backcast de-weathering")
        if (fwd or bwd) and len(skip_f) + len(skip_b) == len(fwd) + len(bwd):
            raise self._no_context_error("de-weathering")
        met_vals = df[met].to_numpy() if met else None
        eff_samples = n_samples if met else 1

        def project(
            frame: pd.DataFrame, spans: list[tuple[int, int]], skipped: set, flip: bool
        ) -> None:
            for s, e in spans:
                if (s, e) in skipped:
                    continue
                cut = cut_of(s)
                past, future = frame.iloc[max(0, cut - ctx) : cut], frame.iloc[cut:e]
                hist = past[target].to_numpy()
                draws = []
                for done in range(0, eff_samples, self.batch_size):
                    items = []
                    for _ in range(min(self.batch_size, eff_samples - done)):
                        if met_vals is None:
                            items.append((hist, past, future))
                            continue
                        sp, sf = past, future.copy()
                        if intervene == "past_future":
                            idx = rng.integers(0, n, size=len(past) + len(future))
                            sp = past.copy()
                            sp[met], sf[met] = (
                                met_vals[idx[: len(past)]],
                                met_vals[idx[len(past) :]],
                            )
                        else:
                            sf[met] = met_vals[rng.integers(0, n, size=len(future))]
                        items.append((hist, sp, sf))
                    draws.append(self._forecast_blocks(items, cols, e - cut))
                # (K, levels, h); the burn-in hours are dropped
                burn_eff = s - cut
                assert burn_eff >= 0, (
                    f"Invalid negative burn_in offset {burn_eff} (s={s}, cut={cut})"
                )
                blk = np.concatenate(draws, axis=0).astype(np.float64)[..., burn_eff:]
                rows = (n - 1 - np.arange(s, e)) if flip else np.arange(s, e)
                if blk.shape[-1] != len(rows):
                    raise RuntimeError(
                        f"Forecast horizon mismatch: got {blk.shape[-1]} steps for {len(rows)} target rows."
                    )
                mean_out[rows] = quantile_grid_mean(blk, levels).mean(axis=0)
                q_out[:, rows] = mixture_quantiles(blk, levels, q_eval)

        project(df, fwd, skip_f, flip=False)
        if bwd:
            project(df.iloc[::-1], bwd, skip_b, flip=True)

        out = pd.DataFrame(
            {
                "observed": obs,
                "dew_mean": mean_out,
                **{col_names[i]: q_out[i] for i in range(len(q_arr))},
            },
            index=df.index,
        )
        seeded = head_n if head == "observed" else 0
        if schema == "chronos":
            out.attrs["seeded_rows"] = seeded
            return out
        work_out = out.assign(_dew_p50_internal=q_out[p50_idx]) if need_extra_p50 else out
        pt_col = (
            "dew_mean"
            if point_estimate == "mean"
            else ("_dew_p50_internal" if need_extra_p50 else col_names[p50_idx])
        )
        res = to_normet_frame(
            work_out,
            point_col=pt_col,
            quantile_cols={q: col_names[i] for i, q in enumerate(quantiles)},
        )
        res.attrs["seeded_rows"] = seeded
        return res

    def covariate_sensitivity(
        self,
        df: pd.DataFrame,
        target: str,
        anchor: pd.Timestamp | str,
        horizon: int | None = None,
        met_features: Sequence[str] | None = None,
        random_state: int | None = None,
    ) -> dict[str, float]:
        """Diagnose whether the forecast responds to future meteorology perturbations."""
        rng = np.random.default_rng(random_state)
        cols = self._resolve_covariates(df, target)
        if met_features is not None:
            met = list(dict.fromkeys(met_features))
            if target in met:
                raise ValueError(f"target column {target!r} cannot be in met_features")
            missing_met = [c for c in met if c not in df.columns]
            if missing_met:
                raise KeyError(f"met_features absent from frame: {missing_met}")
        else:
            met = [c for c in cols if c not in _CALENDAR_ENCODERS]
        at, h = pd.Timestamp(anchor), int(horizon or self.prediction_length)
        past, future = (
            df.loc[df.index < at].iloc[-self.context_length :],
            df.loc[df.index >= at].iloc[:h],
        )
        shuffled = future.copy()
        for c in met:
            shuffled[c] = rng.permutation(future[c].to_numpy())
        hist = past[target].to_numpy()
        blocks = self._forecast_blocks(
            [(hist, past, future), (hist, past, shuffled)], cols, len(future)
        )
        base, alt = blocks[0][self._q_index(0.5)], blocks[1][self._q_index(0.5)]
        delta, denom = np.abs(base - alt), float(np.mean(np.abs(base))) or 1.0
        return {
            "mean_abs_shift": float(delta.mean()),
            "max_abs_shift": float(delta.max()),
            "pct_of_prediction": float(100.0 * delta.mean() / denom),
        }

    def _prepare_cf_split(
        self,
        df: pd.DataFrame,
        target: str | Sequence[str],
        intervention_date: str | pd.Timestamp,
        features: Sequence[str] | None,
        quantiles: Sequence[float],
        validation_hours: int,
        max_horizon: int | None,
        past_only_covariates: Sequence[str] | None,
        rollout: str,
    ) -> tuple[pd.Timestamp, tuple[float, ...], list[str], list[str], pd.DataFrame, pd.DataFrame]:
        if rollout not in ("median", "quantile", "paths"):
            raise ValueError(f"rollout must be 'median', 'quantile' or 'paths', got {rollout!r}")
        if rollout == "paths" and not isinstance(target, str):
            raise ValueError("rollout='paths' is single-target; use 'quantile' or 'median' here.")
        self._check_index(df.index)
        interv, qs = pd.to_datetime(intervention_date), tuple(sorted(float(q) for q in quantiles))
        if len(qs) < 3 or 0.5 not in qs:
            raise ValueError(
                f"`quantiles` must name at least three levels with the median 0.5 among them, e.g. (0.1, 0.5, 0.9); got {tuple(quantiles)!r}."
            )
        cols, past_only_cols = self._resolve_cols(df, target, features, past_only_covariates)
        pre, post = df.loc[df.index < interv], df.loc[df.index >= interv]
        if post.empty:
            raise ValueError("no post-intervention data after intervention_date")
        if len(pre) < self.context_length + validation_hours:
            raise ValueError(
                f"need at least {self.context_length + validation_hours} pre-intervention hours, got {len(pre)}"
            )
        if max_horizon is not None:
            post = post.iloc[: int(max_horizon)]
        return interv, qs, cols, past_only_cols, pre, post

    @staticmethod
    def _build_cf_result(
        full_obs: pd.Series,
        post_obs: pd.Series,
        val_obs: np.ndarray,
        val_p50: np.ndarray,
        proj: dict[float, np.ndarray],
        qs: tuple[float, ...],
        interv: pd.Timestamp,
        validation_hours: int,
        calibration: QuantileCalibration | None = None,
        extra_summary: dict[str, Any] | None = None,
    ) -> CounterfactualResult:
        ok = np.isfinite(val_obs)
        bias_pct = (
            float(100.0 * np.mean(val_p50[ok] - val_obs[ok]) / max(abs(np.mean(val_obs[ok])), 1e-6))
            if ok.any()
            else float("nan")
        )
        p50 = pd.Series(proj[0.5], index=post_obs.index)
        p10, p90 = (
            pd.Series(proj[qs[0]], index=post_obs.index),
            pd.Series(proj[qs[-1]], index=post_obs.index),
        )
        impact = post_obs - p50
        impact_pct = 100.0 * impact / p50.where(p50.abs() > 1e-6)
        obs_v = post_obs.to_numpy(dtype=float)
        p50_v = p50.to_numpy(dtype=float)
        p10_v = p10.to_numpy(dtype=float)
        p90_v = p90.to_numpy(dtype=float)
        valid_pt = np.isfinite(obs_v) & np.isfinite(p50_v)
        if np.any(valid_pt):
            mean_obs = float(np.mean(obs_v[valid_pt]))
            mean_bau = float(np.mean(p50_v[valid_pt]))
            net_imp = float(np.mean(obs_v[valid_pt] - p50_v[valid_pt]))
            net_imp_pct = float(100.0 * net_imp / max(abs(mean_bau), 1e-6))
            r_obs: float = round(mean_obs, 3)
            r_bau: float = round(mean_bau, 3)
            r_imp: float = round(net_imp, 3)
            r_pct: float = round(net_imp_pct, 3)
        else:
            r_obs = r_imp = r_pct = float("nan")
            r_bau = (
                round(float(np.nanmean(p50_v)), 3) if np.any(np.isfinite(p50_v)) else float("nan")
            )
        valid_band = np.isfinite(obs_v) & np.isfinite(p10_v) & np.isfinite(p90_v)
        frac_out = (
            round(
                float(
                    np.mean(
                        (obs_v[valid_band] < p10_v[valid_band])
                        | (obs_v[valid_band] > p90_v[valid_band])
                    )
                ),
                3,
            )
            if np.any(valid_band)
            else float("nan")
        )
        summary: dict[str, Any] = {
            "intervention_date": str(interv),
            "post_intervention_hours": int(len(post_obs)),
            "valid_post_hours": int(valid_pt.sum()),
            "mean_observed": r_obs,
            "mean_counterfactual_bau": r_bau,
            "net_impact": r_imp,
            "net_impact_pct": r_pct,
            "pre_intervention_bias_pct": round(bias_pct, 3),
            "fraction_outside_interval": frac_out,
            "validation_hours": int(validation_hours),
        }
        if extra_summary:
            summary.update(extra_summary)
        if calibration is not None:
            summary.update({"calibrated": True, "calibration": str(calibration)})
        return CounterfactualResult(
            observed=full_obs,
            counterfactual_p50=p50,
            counterfactual_p10=p10,
            counterfactual_p90=p90,
            absolute_impact_p50=impact,
            relative_impact_pct_p50=impact_pct,
            pre_intervention_bias_pct=bias_pct,
            summary=summary,
            calibration=calibration,
        )

    def counterfactual(
        self,
        df: pd.DataFrame,
        target: str,
        intervention_date: str | pd.Timestamp,
        features: Sequence[str] | None = None,
        quantiles: Sequence[float] = (0.1, 0.5, 0.9),
        validation_hours: int = 720,
        max_horizon: int | None = None,
        calibrated: bool = False,
        *,
        past_only_covariates: Sequence[str] | None = None,
        rollout: str = "median",
        n_paths: int = 16,
        random_state: int | None = 0,
    ) -> CounterfactualResult:
        """Business-as-usual counterfactual projection across an intervention.

        ``rollout`` sets how blocks beyond the first ``prediction_length`` are
        projected.

        * ``"median"`` appends each block's median to the context. The point
          path is the median path. Every later block's band, however, is
          conditional on that path, so it leaves out the earlier blocks'
          uncertainty and is too narrow over a long horizon.
        * ``"paths"`` projects ``n_paths`` Monte-Carlo paths. Each path appends
          a draw from its own predictive law: one quantile level per block,
          held for the whole block, so the draw is comonotone within it. The
          band at each block is the mixture of the paths' laws, so the
          uncertainty propagates. This costs about ``n_paths`` times
          ``"median"``. With ``calibrated=True`` the one-block calibration is
          applied to each step before the draw, which is the horizon it was
          fitted at.
        * ``"quantile"`` asks the pipeline for the whole horizon in one call.
        """
        interv, qs, cols, past_only_cols, pre, post = self._prepare_cf_split(
            df,
            target,
            intervention_date,
            features,
            quantiles,
            validation_hours,
            max_horizon,
            past_only_covariates,
            rollout,
        )
        calibration: QuantileCalibration | None = None
        if calibrated:
            cal_est: Any = self
            if past_only_covariates is not None:
                base_est = self

                class _PastOnlyAdapter:
                    def __init__(self, po: list[str]) -> None:
                        self._po, self.prediction_length, self.context_length = (
                            po,
                            base_est.prediction_length,
                            base_est.context_length,
                        )

                    def predict_quantiles(
                        self,
                        frame: pd.DataFrame,
                        tgt: str,
                        anchor: pd.Timestamp | str,
                        *,
                        horizon: int | None = None,
                        quantiles: Sequence[float] = (0.1, 0.5, 0.9),
                        covariates: Sequence[str] | None = None,
                    ) -> pd.DataFrame:
                        return base_est.predict_quantiles(
                            frame,
                            tgt,
                            anchor,
                            horizon=horizon,
                            quantiles=quantiles,
                            covariates=covariates,
                            past_only_covariates=self._po,
                        )

                cal_est = _PastOnlyAdapter(past_only_cols)
            calibration = calibrate_quantiles(
                cal_est, pre, target, interv, quantiles=quantiles, covariates=cols
            ).calibration

        val, val_ctx = pre.iloc[-validation_hours:], pre.iloc[:-validation_hours]
        q50, i_q = {0.5: self._q_index(0.5)}, {q: self._q_index(q) for q in qs}
        if rollout == "quantile":
            val_p50 = self._project_native(
                val_ctx, val, target, cols, past_only_cols, q50, calibration
            )[0.5]
            proj = self._project_native(pre, post, target, cols, past_only_cols, i_q, calibration)
        elif rollout == "paths":
            rng = np.random.default_rng(random_state)
            val_p50 = self._roll_paths(
                val_ctx, val, target, cols, (0.5,), calibration, past_only_cols, n_paths, rng
            )[0.5]
            proj = self._roll_paths(
                pre, post, target, cols, qs, calibration, past_only_cols, n_paths, rng
            )
        else:
            val_p50 = self._roll_forward(
                val_ctx, val, target, cols, q50, calibration, past_only_cols=past_only_cols
            )[0.5]
            proj = self._roll_forward(
                pre, post, target, cols, i_q, calibration, past_only_cols=past_only_cols
            )
        res = self._build_cf_result(
            df[target],
            post[target],
            val[target].to_numpy(dtype=float),
            val_p50,
            proj,
            qs,
            interv,
            validation_hours,
            calibration=calibration,
            extra_summary=(
                None
                if rollout == "median"
                else {
                    "rollout": rollout,
                    **({"n_paths": int(n_paths)} if rollout == "paths" else {}),
                }
            ),
        )
        log.info(
            "counterfactual %s: effect %.2f%% against a pre-intervention bias of %.2f%%",
            interv.date(),
            res.summary["net_impact_pct"],
            res.pre_intervention_bias_pct,
        )
        return res

    def counterfactual_multivariate(
        self,
        df: pd.DataFrame,
        targets: Sequence[str],
        intervention_date: str | pd.Timestamp,
        features: Sequence[str] | None = None,
        quantiles: Sequence[float] = (0.1, 0.5, 0.9),
        validation_hours: int = 720,
        max_horizon: int | None = None,
        *,
        past_only_covariates: Sequence[str] | None = None,
        rollout: str = "quantile",
    ) -> dict[str, CounterfactualResult]:
        """Joint multivariate counterfactual BAU projection across correlated species."""
        target_list = self._validate_mv_targets(
            df, targets, "counterfactual_multivariate", "counterfactual()"
        )
        interv, qs, cols, past_only_cols, pre, post = self._prepare_cf_split(
            df,
            target_list,
            intervention_date,
            features,
            quantiles,
            validation_hours,
            max_horizon,
            past_only_covariates,
            rollout,
        )
        val, val_ctx = pre.iloc[-validation_hours:], pre.iloc[:-validation_hours]
        q50, i_q = {0.5: self._q_index(0.5)}, {q: self._q_index(q) for q in qs}
        if rollout == "quantile":
            val_p50_list = self._project_native_multivariate(
                val_ctx, val, target_list, cols, past_only_cols, q50
            )
            proj_list = self._project_native_multivariate(
                pre, post, target_list, cols, past_only_cols, i_q
            )
        else:
            val_p50_list = self._roll_forward_multivariate(
                val_ctx, val, target_list, cols, q50, past_only_cols=past_only_cols
            )
            proj_list = self._roll_forward_multivariate(
                pre, post, target_list, cols, i_q, past_only_cols=past_only_cols
            )
        extra = {"rollout": rollout, "multivariate_targets": list(target_list)}
        return {
            tgt: self._build_cf_result(
                df[tgt],
                post[tgt],
                val[tgt].to_numpy(dtype=float),
                val_p50_list[i][0.5],
                proj_list[i],
                qs,
                interv,
                validation_hours,
                extra_summary=extra,
            )
            for i, tgt in enumerate(target_list)
        }

    def _project_native_multivariate(
        self,
        context: pd.DataFrame,
        horizon_frame: pd.DataFrame,
        targets: Sequence[str],
        cols: Sequence[str],
        past_only_cols: Sequence[str],
        q_index: dict[float, int],
    ) -> list[dict[float, np.ndarray]]:
        self._check_index(context.index)
        self._check_index(horizon_frame.index)
        past = context.iloc[-self.context_length :]
        stacked = np.stack([past[t].to_numpy(dtype=np.float32) for t in targets])
        block = self._predict_single_mv(
            stacked,
            past,
            horizon_frame,
            cols,
            past_only_cols,
            len(horizon_frame),
            len(targets),
            limit_prediction_length=False,
        )
        return [{q: block[i, qi].copy() for q, qi in q_index.items()} for i in range(len(targets))]

    def _roll_forward_multivariate(
        self,
        context: pd.DataFrame,
        horizon_frame: pd.DataFrame,
        targets: Sequence[str],
        cols: Sequence[str],
        q_index: dict[float, int],
        past_only_cols: Sequence[str] = (),
    ) -> list[dict[float, np.ndarray]]:
        self._check_index(context.index)
        self._check_index(horizon_frame.index)
        hist = np.stack([context[t].to_numpy(dtype=np.float32) for t in targets])
        cov_hist = _prepare_roll_cov(context, cols, past_only_cols)
        out = [{q: np.zeros(len(horizon_frame)) for q in q_index} for _ in targets]
        step, i50 = self.prediction_length, self._q_index(0.5)
        for s in range(0, len(horizon_frame), step):
            e = min(s + step, len(horizon_frame))
            future = horizon_frame.iloc[s:e]
            block = self._predict_single_mv(
                hist[:, -self.context_length :],
                cov_hist.iloc[-self.context_length :],
                future,
                cols,
                past_only_cols,
                len(future),
                len(targets),
            )
            for i in range(len(targets)):
                for q, qi in q_index.items():
                    out[i][q][s:e] = block[i, qi]
            hist = np.concatenate([hist, np.asarray(block[:, i50, :], dtype=np.float32)], axis=1)
            cov_hist = _append_step_cov(cov_hist, future, cols, past_only_cols)
        return out

    def _project_native(
        self,
        context: pd.DataFrame,
        horizon_frame: pd.DataFrame,
        target: str,
        cols: Sequence[str],
        past_only_cols: Sequence[str],
        q_index: dict[float, int],
        calibration: QuantileCalibration | None = None,
    ) -> dict[float, np.ndarray]:
        self._check_index(context.index)
        self._check_index(horizon_frame.index)
        past = context.iloc[-self.context_length :]
        hist = past[target].to_numpy(dtype=np.float32)
        self._check_context(hist)
        raw = self._predict_raw(
            [self._make_input(hist, past, horizon_frame, cols, past_only_cols=past_only_cols)],
            len(horizon_frame),
            limit_prediction_length=False,
        )
        if len(raw) != 1:
            raise RuntimeError(f"pipeline returned {len(raw)} forecasts for 1 input")
        block = np.asarray(raw[0][0], dtype=float)
        if calibration is not None:
            block = calibration.rescale_block(block, self._q_index)
        return {q: block[qi].copy() for q, qi in q_index.items()}

    def _roll_forward(
        self,
        context: pd.DataFrame,
        horizon_frame: pd.DataFrame,
        target: str,
        cols: Sequence[str],
        q_index: dict[float, int],
        calibration: QuantileCalibration | None = None,
        past_only_cols: Sequence[str] = (),
    ) -> dict[float, np.ndarray]:
        self._check_index(context.index)
        self._check_index(horizon_frame.index)
        hist = context[target].to_numpy(dtype=np.float32)
        cov_hist = _prepare_roll_cov(context, cols, past_only_cols)
        out = {q: np.zeros(len(horizon_frame)) for q in q_index}
        for s in range(0, len(horizon_frame), self.prediction_length):
            e = min(s + self.prediction_length, len(horizon_frame))
            future = horizon_frame.iloc[s:e]
            block = self._forecast_block(
                hist[-self.context_length :],
                cov_hist.iloc[-self.context_length :],
                future,
                cols,
                past_only_cols=past_only_cols,
            )
            if calibration is not None:
                block = calibration.rescale_block(block, self._q_index)
            for q, qi in q_index.items():
                out[q][s:e] = block[qi]
            hist = np.concatenate([hist, block[q_index[0.5]].astype(np.float32)])
            cov_hist = _append_step_cov(cov_hist, future, cols, past_only_cols)
        return out

    def _roll_paths(
        self,
        context: pd.DataFrame,
        horizon_frame: pd.DataFrame,
        target: str,
        cols: Sequence[str],
        levels_out: Sequence[float],
        calibration: QuantileCalibration | None,
        past_only_cols: Sequence[str],
        n_paths: int,
        rng: np.random.Generator,
    ) -> dict[float, np.ndarray]:
        """Monte-Carlo sample-path rollout. The band at each block is the mixture over the paths."""
        from ._quantile_math import eval_quantile_function, mixture_quantiles

        if int(n_paths) < 2:
            raise ValueError(f"n_paths must be at least 2, got {n_paths}")
        self._check_index(context.index)
        self._check_index(horizon_frame.index)
        levels = np.asarray(self.quantile_levels, dtype=float)
        q_out = np.asarray([float(q) for q in levels_out], dtype=float)
        hist0 = context[target].to_numpy(dtype=np.float32)
        hists = [hist0.copy() for _ in range(int(n_paths))]
        cov_hist = _prepare_roll_cov(context, cols, past_only_cols)
        out = {float(q): np.zeros(len(horizon_frame)) for q in q_out}
        for s in range(0, len(horizon_frame), self.prediction_length):
            e = min(s + self.prediction_length, len(horizon_frame))
            future = horizon_frame.iloc[s:e]
            past_cov = cov_hist.iloc[-self.context_length :]
            items = [(h[-self.context_length :], past_cov, future) for h in hists]
            parts = []
            for b0 in range(0, len(items), self.batch_size):
                chunk = items[b0 : b0 + self.batch_size]
                parts.append(
                    self._forecast_blocks(chunk, cols, e - s, past_only_cols=past_only_cols)
                    if past_only_cols
                    else self._forecast_blocks(chunk, cols, e - s)
                )
            blk = np.concatenate(parts, axis=0).astype(np.float64)
            if calibration is not None:
                blk = np.stack([calibration.rescale_block(b, self._q_index) for b in blk])
            mix = mixture_quantiles(blk, levels, q_out)
            for i, q in enumerate(q_out):
                out[float(q)][s:e] = mix[i]
            u = rng.uniform(0.0, 1.0, size=len(hists))
            for k in range(len(hists)):
                draw = eval_quantile_function(blk[k], levels, u[k : k + 1])[0]
                hists[k] = np.concatenate([hists[k], draw.astype(np.float32)])
            cov_hist = _append_step_cov(cov_hist, future, cols, past_only_cols)
        return out

    # -- thin delegates to in_context and operators --------------------------

    def normalise_in_context(
        self,
        df: pd.DataFrame,
        target: str,
        design: Any = None,
        pipeline: Any = None,
        met_features: list[str] | None = None,
        schema: str = "chronos",
        pool: Any = None,
        quantiles: Sequence[float] | None = None,
        past_only_covariates: Sequence[str] | None = None,
    ) -> Any:
        """In-context normalisation (ICN) via :func:`normet.foundation.in_context.normalise_in_context`."""
        from .in_context import normalise_in_context as _nic

        return _nic(
            self,
            df,
            target,
            design=design,
            pipeline=pipeline,
            met_features=met_features,
            schema=schema,
            pool=pool,
            quantiles=quantiles,
            past_only_covariates=past_only_covariates,
        )

    def normalise_in_context_multivariate(
        self,
        df: pd.DataFrame,
        targets: Sequence[str],
        design: Any = None,
        pipeline: Any = None,
        met_features: list[str] | None = None,
        schema: str = "chronos",
        pool: Any = None,
        quantiles: Sequence[float] | None = None,
        past_only_covariates: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Jointly normalise co-varying targets via Chronos multivariate inference."""
        from .in_context import normalise_in_context_multivariate as _nic_mv

        return _nic_mv(
            self,
            df,
            targets,
            design=design,
            pipeline=pipeline,
            met_features=met_features,
            schema=schema,
            pool=pool,
            quantiles=quantiles,
            past_only_covariates=past_only_covariates,
        )

    def normalise_in_context_multisite(
        self,
        frames: Mapping[str, pd.DataFrame],
        target: str,
        design: Any = None,
        pipeline: Any = None,
        met_features: list[str] | None = None,
        schema: str = "chronos",
        pool: Any = None,
        quantiles: Sequence[float] | None = None,
        cross_learning: bool = True,
        past_only_covariates: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Normalise a multi-site network jointly via Chronos cross-learning."""
        from .in_context import normalise_in_context_multisite as _nic_ms

        return _nic_ms(
            self,
            frames,
            target,
            design=design,
            pipeline=pipeline,
            met_features=met_features,
            schema=schema,
            pool=pool,
            quantiles=quantiles,
            cross_learning=cross_learning,
            past_only_covariates=past_only_covariates,
        )

    def synthetic_control(
        self,
        df: pd.DataFrame,
        *,
        date_col: str = "date",
        unit_col: str = "ID",
        outcome_col: str = "value",
        treated_unit: str,
        cutoff_date: str | pd.Timestamp,
        donors: Sequence[str] | None = None,
        met_df: pd.DataFrame | None = None,
        met_covariates: Sequence[str] | None = None,
        past_only_covariates: Sequence[str] | None = None,
        quantiles: Sequence[float] = (0.1, 0.5, 0.9),
        validation_steps: int | None = None,
        max_horizon: int | None = None,
        calibrated: bool = False,
        rollout: str = "quantile",
        freq: str | None = None,
    ) -> CounterfactualResult:
        """Zero-shot covariate-conditioned synthetic control (:func:`chronos_scm`)."""
        from .operators import chronos_scm as _chronos_scm

        return _chronos_scm(
            self,
            df,
            date_col=date_col,
            unit_col=unit_col,
            outcome_col=outcome_col,
            treated_unit=treated_unit,
            cutoff_date=cutoff_date,
            donors=donors,
            met_df=met_df,
            met_covariates=met_covariates,
            past_only_covariates=past_only_covariates,
            quantiles=quantiles,
            validation_steps=validation_steps,
            max_horizon=max_horizon,
            calibrated=calibrated,
            rollout=rollout,
            freq=freq,
        )

    def anomaly_scores(
        self,
        df: pd.DataFrame,
        target: str,
        *,
        covariates: Sequence[str] | None = None,
        past_only_covariates: Sequence[str] | None = None,
        stride: int | None = None,
        interval: tuple[float, float] = (0.1, 0.9),
        calibration: QuantileCalibration | Any | None = None,
        adaptive: bool = False,
        aci_gamma: float = 0.05,
        aci_window: int = 336,
    ) -> pd.DataFrame:
        """Meteorology-conditioned probabilistic anomaly scores (:func:`chronos_anomaly_scores`)."""
        from .operators import chronos_anomaly_scores as _scores

        return _scores(
            self,
            df,
            target,
            covariates=covariates,
            past_only_covariates=past_only_covariates,
            stride=stride,
            interval=interval,
            calibration=calibration,
            adaptive=adaptive,
            aci_gamma=aci_gamma,
            aci_window=aci_window,
        )

    def detect_events(
        self,
        df: pd.DataFrame,
        target: str,
        *,
        alpha: float = 0.05,
        min_length: int = 1,
        direction: str = "both",
        covariates: Sequence[str] | None = None,
        past_only_covariates: Sequence[str] | None = None,
        stride: int | None = None,
        interval: tuple[float, float] = (0.1, 0.9),
        calibration: QuantileCalibration | Any | None = None,
        adaptive: bool = False,
        aci_gamma: float = 0.05,
        aci_window: int = 336,
    ) -> pd.DataFrame:
        """Weather-conditioned emission/anomaly event intervals (:func:`detect_chronos_events`)."""
        from .operators import detect_chronos_events as _detect

        return _detect(
            self,
            df,
            target,
            alpha=alpha,
            min_length=min_length,
            direction=direction,
            covariates=covariates,
            past_only_covariates=past_only_covariates,
            stride=stride,
            interval=interval,
            calibration=calibration,
            adaptive=adaptive,
            aci_gamma=aci_gamma,
            aci_window=aci_window,
        )

    def attention_attribution(
        self,
        df: pd.DataFrame,
        target: str,
        anchor: pd.Timestamp | str,
        *,
        horizon: int | None = None,
        covariates: Sequence[str] | None = None,
        past_only_covariates: Sequence[str] | None = None,
        layers: str | int | Sequence[int] = "all",
    ) -> dict[str, Any]:
        """White-box group and temporal attention weights (:func:`chronos_attention_attribution`)."""
        from .operators import chronos_attention_attribution as _attr

        return _attr(
            self,
            df,
            target,
            anchor,
            horizon=horizon,
            covariates=covariates,
            past_only_covariates=past_only_covariates,
            layers=layers,
        )

    def pdp(
        self,
        df: pd.DataFrame,
        target: str,
        *,
        var_list: Sequence[str] | None = None,
        grid_points: int = 25,
        quantile_range: tuple[float, float] = (0.01, 0.99),
        n_anchors: int = 8,
        horizon: int | None = None,
        quantiles: Sequence[float] = (0.1, 0.5, 0.9),
        past_only_covariates: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """Future-only in-context Partial Dependence (:func:`chronos_pdp`)."""
        from .operators import chronos_pdp as _pdp

        return _pdp(
            self,
            df,
            target,
            var_list=var_list,
            grid_points=grid_points,
            quantile_range=quantile_range,
            n_anchors=n_anchors,
            horizon=horizon,
            quantiles=quantiles,
            past_only_covariates=past_only_covariates,
        )

    def impute(
        self,
        df: pd.DataFrame,
        target: str,
        *,
        covariates: Sequence[str] | None = None,
        past_only_covariates: Sequence[str] | None = None,
        direction: str = "bidirectional",
        quantiles: Sequence[float] = (0.1, 0.5, 0.9),
        max_gap: int | None = None,
        calibration: QuantileCalibration | Any | None = None,
    ) -> pd.DataFrame:
        """Covariate-conditioned bidirectional gap imputation (:func:`chronos_impute`)."""
        from .operators import chronos_impute as _impute

        return _impute(
            self,
            df,
            target,
            covariates=covariates,
            past_only_covariates=past_only_covariates,
            direction=direction,
            quantiles=quantiles,
            max_gap=max_gap,
            calibration=calibration,
        )

    def backtest(
        self,
        df: pd.DataFrame,
        target: str,
        *,
        covariates: Sequence[str] | None = None,
        past_only_covariates: Sequence[str] | None = None,
        horizon: int | None = None,
        stride: int | None = None,
        quantiles: Sequence[float] | None = None,
        intervals: Sequence[float] = (0.5, 0.8, 0.9),
        calibrate: bool = False,
        calibration_frac: float = 0.5,
        target_aggregation: str | None = None,
        require_complete_window: bool = True,
        lead_offsets: Sequence[int] | None = None,
        vintage_df: Any | None = None,
        weather_source: str = "unknown",
        thresholds: Sequence[float] | None = None,
        site: str | None = None,
        stratify_by: Sequence[str] | None = None,
        pollution_bins: Sequence[float] | None = None,
        track_resources: bool = False,
    ) -> dict[str, Any]:
        """Rolling probabilistic verification and calibration (:func:`chronos_backtest`)."""
        from .operators import chronos_backtest as _bt

        return _bt(
            self,
            df,
            target,
            covariates=covariates,
            past_only_covariates=past_only_covariates,
            horizon=horizon,
            stride=stride,
            quantiles=quantiles,
            intervals=intervals,
            calibrate=calibrate,
            calibration_frac=calibration_frac,
            target_aggregation=target_aggregation,
            require_complete_window=require_complete_window,
            lead_offsets=lead_offsets,
            vintage_df=vintage_df,
            weather_source=weather_source,
            thresholds=thresholds,
            site=site,
            stratify_by=stratify_by,
            pollution_bins=pollution_bins,
            track_resources=track_resources,
        )


Chronos2Estimator = ChronosEstimator
