"""Chronos estimator for zero-shot de-weathering and counterfactual inference."""

from __future__ import annotations

import logging
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..core.exceptions import IrregularIndexError as IrregularIndexError
from ..utils.prepare import _CALENDAR_ENCODERS as _CALENDAR_ENCODERS
from ..utils.prepare import add_calendar_covariates as add_calendar_covariates
from . import _est_aggregate, _est_counterfactual, _est_finetune
from ._est_counterfactual import (
    CounterfactualResult as CounterfactualResult,
)
from ._est_counterfactual import (
    _append_step_cov as _append_step_cov,
)
from ._est_counterfactual import (
    _prepare_roll_cov as _prepare_roll_cov,
)
from .calibration import QuantileCalibration

log = logging.getLogger(__name__)

DEFAULT_MODEL = "amazon/chronos-3-small"
FINETUNE_MODEL = "amazon/chronos-2"
CHRONOS_BACKEND = "chronos"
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


def is_chronos_backend(backend: str | None) -> bool:
    """Whether *backend* selects the zero-shot Chronos path."""
    return str(backend or "").strip().lower() == CHRONOS_BACKEND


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


class ChronosEstimator:
    """Covariate-conditioned Chronos estimator for de-weathering and counterfactuals."""

    counterfactual_engine = "icn"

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
        """Inspect whether the loaded Chronos checkpoint supports native window aggregation."""
        return _est_aggregate.aggregation_capabilities(self)

    def _check_aggregation_support(
        self,
        aggregation: str,
        horizon: int,
        *,
        require_complete_window: bool = True,
        aggregation_indices: Sequence[int] | None = None,
        has_text: bool = False,
    ) -> dict[str, Any]:
        return _est_aggregate.check_aggregation_support(
            self,
            aggregation,
            horizon,
            require_complete_window=require_complete_window,
            aggregation_indices=aggregation_indices,
            has_text=has_text,
        )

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
        return _est_aggregate.forecast_aggregate_blocks(
            self,
            items,
            cols,
            horizon,
            past_only_cols=past_only_cols,
            aggregation=aggregation,
            aggregation_indices=aggregation_indices,
            cross_learning=cross_learning,
        )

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
        """Predict quantiles of the complete-window aggregate (max/mean) over ``[anchor, anchor+horizon)``."""
        return _est_aggregate.predict_aggregate_quantiles(
            self,
            df,
            target,
            anchor,
            horizon=horizon,
            aggregation=aggregation,
            quantiles=quantiles,
            covariates=covariates,
            past_only_covariates=past_only_covariates,
            require_complete_window=require_complete_window,
            vintage_df=vintage_df,
            issue_time=issue_time,
            weather_source=weather_source,
            calibration=calibration,
            return_members=return_members,
        )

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
        return _est_finetune.pipeline_for_finetune(self, model_name)

    def _validate_finetune_frames(
        self, seq: Sequence[pd.DataFrame], target: str, all_covs: Sequence[str], label: str
    ) -> None:
        _est_finetune.validate_finetune_frames(self, seq, target, all_covs, label)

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
        """Fine-tune a Chronos-2 checkpoint on a single-site time series (LoRA or full)."""
        return _est_finetune.finetune(
            self,
            df,
            target,
            mode=mode,
            model_name=model_name,
            prediction_length=prediction_length,
            covariates=covariates,
            past_only_covariates=past_only_covariates,
            validation_df=validation_df,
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
        """Fine-tune a Chronos-2 checkpoint jointly across multiple monitoring sites."""
        return _est_finetune.finetune_multisite(
            self,
            frames,
            target,
            mode=mode,
            model_name=model_name,
            prediction_length=prediction_length,
            covariates=covariates,
            past_only_covariates=past_only_covariates,
            validation_frames=validation_frames,
            learning_rate=learning_rate,
            num_steps=num_steps,
            batch_size=batch_size,
            output_dir=output_dir,
            lora_config=lora_config,
            min_past=min_past,
            callbacks=callbacks,
            **trainer_kwargs,
        )

    def save(self, path: str | Path) -> Path:
        """Persist a fine-tuned pipeline and its normet metadata to *path*."""
        return _est_finetune.save(self, path)

    @classmethod
    def load(cls, path: str | Path, *, device: str | None = None) -> ChronosEstimator:
        """Reload a :class:`ChronosEstimator` saved with :meth:`save`."""
        return _est_finetune.load(cls, path, device=device)

    def _training_inputs(
        self,
        df: pd.DataFrame,
        target: str,
        cols: Sequence[str],
        horizon: int,
        past_only_cols: Sequence[str] = (),
    ) -> list[Any]:
        return _est_finetune.training_inputs(self, df, target, cols, horizon, past_only_cols)

    def _training_inputs_many(
        self,
        frames: Sequence[pd.DataFrame],
        target: str,
        cols: Sequence[str],
        horizon: int,
        past_only_cols: Sequence[str] = (),
    ) -> list[Any]:
        return _est_finetune.training_inputs_many(
            self, frames, target, cols, horizon, past_only_cols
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
        head: str = "backcast",
        point_estimate: str = "mean",
        burn_in: int | None = None,
        min_context: int | None = None,
    ) -> pd.DataFrame:
        """Zero-shot meteorological normalisation by future-only weather resampling."""
        return _est_counterfactual.deweather(
            self,
            df,
            target,
            met_features=met_features,
            n_samples=n_samples,
            quantiles=quantiles,
            random_state=random_state,
            schema=schema,
            head=head,
            point_estimate=point_estimate,
            burn_in=burn_in,
            min_context=min_context,
        )

    def covariate_sensitivity(
        self,
        df: pd.DataFrame,
        target: str,
        anchor: pd.Timestamp | str,
        horizon: int | None = None,
        met_features: Sequence[str] | None = None,
        random_state: int | None = None,
    ) -> dict[str, float]:
        """Measure how much a forecast moves when future meteorology is permuted."""
        return _est_counterfactual.covariate_sensitivity(
            self,
            df,
            target,
            anchor,
            horizon=horizon,
            met_features=met_features,
            random_state=random_state,
        )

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
        return _est_counterfactual.prepare_cf_split(
            self,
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
        return _est_counterfactual.build_cf_result(
            full_obs,
            post_obs,
            val_obs,
            val_p50,
            proj,
            qs,
            interv,
            validation_hours,
            calibration=calibration,
            extra_summary=extra_summary,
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
        """Project a no-intervention counterfactual forward from ``intervention_date``."""
        return _est_counterfactual.counterfactual(
            self,
            df,
            target,
            intervention_date,
            features=features,
            quantiles=quantiles,
            validation_hours=validation_hours,
            max_horizon=max_horizon,
            calibrated=calibrated,
            past_only_covariates=past_only_covariates,
            rollout=rollout,
            n_paths=n_paths,
            random_state=random_state,
        )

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
        """Joint multi-pollutant counterfactual projection across *targets*."""
        return _est_counterfactual.counterfactual_multivariate(
            self,
            df,
            targets,
            intervention_date,
            features=features,
            quantiles=quantiles,
            validation_hours=validation_hours,
            max_horizon=max_horizon,
            past_only_covariates=past_only_covariates,
            rollout=rollout,
        )

    def _project_native_multivariate(
        self,
        context: pd.DataFrame,
        horizon_frame: pd.DataFrame,
        targets: Sequence[str],
        cols: Sequence[str],
        past_only_cols: Sequence[str],
        q_index: dict[float, int],
    ) -> list[dict[float, np.ndarray]]:
        return _est_counterfactual.project_native_multivariate(
            self, context, horizon_frame, targets, cols, past_only_cols, q_index
        )

    def _roll_forward_multivariate(
        self,
        context: pd.DataFrame,
        horizon_frame: pd.DataFrame,
        targets: Sequence[str],
        cols: Sequence[str],
        q_index: dict[float, int],
        past_only_cols: Sequence[str] = (),
    ) -> list[dict[float, np.ndarray]]:
        return _est_counterfactual.roll_forward_multivariate(
            self, context, horizon_frame, targets, cols, q_index, past_only_cols=past_only_cols
        )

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
        return _est_counterfactual.project_native(
            self, context, horizon_frame, target, cols, past_only_cols, q_index, calibration
        )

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
        return _est_counterfactual.roll_forward(
            self,
            context,
            horizon_frame,
            target,
            cols,
            q_index,
            calibration=calibration,
            past_only_cols=past_only_cols,
        )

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
        return _est_counterfactual.roll_paths(
            self,
            context,
            horizon_frame,
            target,
            cols,
            levels_out,
            calibration,
            past_only_cols,
            n_paths,
            rng,
        )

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
