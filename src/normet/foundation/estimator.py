"""Chronos estimator for zero-shot de-weathering and counterfactual inference.

Implements :class:`ChronosEstimator` (kept available as ``Chronos2Estimator``
for callers written before the Chronos-3 family existed), a covariate-conditioned wrapper around the Chronos-2 and Chronos-3
time-series foundation models that conforms to the normet estimator API:

  - ``predict``            rolling covariate-conditioned point prediction (backend contract)
  - ``predict_quantiles``  native probabilistic forecast (Chronos-2 emits 21 quantile
                           levels, Chronos-3 103; both are read through the same index)
  - ``deweather``          meteorological normalisation by marginalising the covariate channel
  - ``counterfactual``     business-as-usual projection across an intervention, with a
                           pre-intervention hold-out that reports its own bias

The default checkpoint is ``amazon/chronos-3-small``: on the DeWeatherBench
Tier-1 dev stage-1 set (48 series, frozen ICN-v1 design) it cut paired RMSE by
a median 2.58 points against Chronos-2 (46/48 series) and lifted weather
removal by 4.47 points (45/48), at a similar per-call cost. ``amazon/chronos-2``
remains a supported ``model_name`` and is the family fine-tuning adapts, because
``Chronos3Pipeline.fit`` raises NotImplementedError as shipped.

Meteorology enters through the ``past_covariates`` / ``future_covariates``
channels. That is not optional book-keeping: on a 168 h hold-out at London
N. Kensington (2019-03-01, a placebo window with no intervention) Chronos-2
scores RMSE 8.15 ug/m3 with covariates and 47.67 ug/m3 without them. A univariate
call is a forecast, not a de-weathering, and this class refuses to pretend otherwise.
"""

from __future__ import annotations

import importlib.util
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .calibration import QuantileCalibration, calibrate_quantiles

log = logging.getLogger(__name__)

DEFAULT_MODEL = "amazon/chronos-3-small"
"""Checkpoint loaded when ``model_name`` is not given.

Chronos-3-small is the measured sweet spot of the family on the DeWeatherBench
Tier-1 dev stage-1 set (48 series, frozen ICN-v1 design): paired NRMSE 23.12 %
against Chronos-2's 26.67 % and WRF 34.55 % against 24.43 %, at a comparable
per-call cost. Chronos-3-base is statistically tied with it on the paired
estimator at roughly twice the cost, and Chronos-3-tiny trades a little bias
for speed, so small is the default.
"""

FINETUNE_MODEL = "amazon/chronos-2"
"""Checkpoint fine-tuning adapts unless the caller names another one.

``Chronos3Pipeline.fit`` raises NotImplementedError as shipped, so fine-tuning
must start from a Chronos-2 checkpoint even though the de-weathering default is
Chronos-3. The estimator's ``finetune`` / ``finetune_multisite`` methods take a
``model_name`` argument to override this.
"""

#: ``backend`` value that switches the pipelines onto the zero-shot path.
#:
#: Deliberately *not* registered in ``normet.backends.backend_registry``: that
#: registry's contract is train/save/load, and the Chronos estimators do none
#: of the three. The value is model-agnostic; ``model_name`` picks the
#: checkpoint.
CHRONOS_BACKEND = "chronos"

#: Backend spellings kept working from scripts written before the rename.
#:
#: ``"chronos-2"`` was the old canonical value; ``"chronos-3"`` was the
#: natural spelling users tried. Both select exactly the same zero-shot path,
#: so rejecting them would break callers for no behavioural difference.
CHRONOS_BACKEND_ALIASES = ("chronos-2", "chronos-3")


def is_chronos_backend(backend: str | None) -> bool:
    """Whether *backend* selects the zero-shot Chronos path (canonical or alias)."""
    return str(backend or "").strip().lower() in (CHRONOS_BACKEND, *CHRONOS_BACKEND_ALIASES)


#: Monte-Carlo weather resamples for the zero-shot path.
#:
#: The AutoML default of 300 is a tree-ensemble budget. Here each sample is a
#: full context-length forward pass, so 300 would run for days on a CPU.
CHRONOS_DEFAULT_SAMPLES = 8


def resolve_n_samples(n_samples: int | None, backend: str | None) -> int:
    """Fill in the Monte-Carlo sample count for *backend* when left unset."""
    if n_samples is not None:
        return int(n_samples)
    return CHRONOS_DEFAULT_SAMPLES if is_chronos_backend(backend) else 300


def _import_foundation() -> tuple[Any, Any]:
    """Return ``(torch, BaseChronosPipeline)`` or explain which extra is missing.

    ``BaseChronosPipeline.from_pretrained`` dispatches on the checkpoint's
    ``chronos_pipeline_class`` config field, so one loader serves the Chronos-2
    and Chronos-3 families without a model-name list to keep in sync.
    """
    import os
    import sys

    if sys.platform == "darwin":
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    try:
        # Through the helper, not ``import torch``: it caps torch's intra-op pool
        # when a second OpenMP runtime (LightGBM's, scikit-learn's) is already
        # loaded, without which a forward pass can segfault on macOS.
        from ..utils._omp import import_torch

        torch = import_torch()
        from chronos import BaseChronosPipeline
    except ImportError as err:  # pragma: no cover - depends on optional extra
        raise ImportError(
            "Chronos foundation dependencies not installed. "
            "Install with `pip install 'normet[foundation]'` "
            "(chronos-forecasting>=3.0 and torch>=2.7)."
        ) from err
    return torch, BaseChronosPipeline


def resolve_device(requested: str | None = None) -> str:
    """Pick a torch device, preferring an accelerator over the CPU.

    ``None`` means "choose for me": CUDA, then Apple Silicon's Metal backend
    (MPS), then the CPU. MPS matters because it is the difference between a
    usable and an unusable run on a Mac laptop -- de-weathering spends one full
    forward pass per Monte-Carlo sample -- and the earlier
    ``"cuda" if is_available() else "cpu"`` check never selected it, silently
    putting every Mac on the CPU path.

    An explicit string is returned unchanged, including a device this build of
    torch cannot serve: surfacing torch's own error beats second-guessing a
    caller who asked for something specific.
    """
    if requested is not None:
        return requested
    torch, _ = _import_foundation()

    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def _load_pipeline_on(model_name: str, device: str, auto: bool) -> tuple[Any, str]:
    """Load a Chronos pipeline, returning it with the device it actually landed on.

    ``model_name`` may name either family — a Chronos-2 checkpoint, a
    Chronos-3 checkpoint, or a directory written by :meth:`ChronosEstimator.save`.
    The generic loader reads the checkpoint's ``chronos_pipeline_class`` config
    field and instantiates that pipeline, so the dispatch is upstream's, not a
    name pattern maintained here. A LoRA adapter directory is the exception: it
    carries ``adapter_config.json`` and no ``config.json``, so the generic
    loader cannot recognise it; ``Chronos2Pipeline.from_pretrained`` checks for
    the adapter first and wraps the base model in PEFT (the only family ``fit``
    supports).

    An auto-picked accelerator is a guess, and MPS is the one that goes wrong:
    it can refuse a dtype or an op that CUDA and the CPU both accept, usually at
    load time. Chronos-3 is the exception that loads and then fails: the
    checkpoint keeps float64 tensors, and MPS raises ``Cannot convert a MPS
    Tensor to float64 dtype`` only at the first forward pass. That case is
    detected here and moved to the CPU, so the automatic path stays usable and
    the failure is not deferred into a Monte-Carlo run. Falling back is right
    when *we* chose the device; when the caller named one, the error is the
    answer they asked for.
    """
    _, pipeline_cls = _import_foundation()

    path = Path(model_name)
    if path.is_dir() and (path / "adapter_config.json").is_file():
        from chronos import Chronos2Pipeline

        pipeline_cls = Chronos2Pipeline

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
    if device == "mps" and _pipeline_family(pipe) == "chronos-3":
        if not auto:
            raise ValueError(
                "Chronos-3 keeps float64 tensors that MPS cannot serve, and its first "
                "forecast raises 'Cannot convert a MPS Tensor to float64 dtype'. Use "
                "device='cpu' or 'cuda' for a Chronos-3 checkpoint."
            )
        log.warning(
            "Chronos-3 cannot run on MPS (float64 tensors); loading %s on the CPU instead. "
            "Pass device='cpu' to silence this.",
            model_name,
        )
        return pipeline_cls.from_pretrained(model_name, device_map="cpu"), "cpu"
    return pipe, device


#: ``predict`` defaults that make a Chronos-3 forecast as raw as a Chronos-2 one.
#:
#: Chronos-3 ships with ``clip_nonnegative`` and ``snap_integers`` on and a
#: zero fallback for all-missing contexts. The estimator never applied those on
#: Chronos-2, so they are switched off here and the forecast stays the model's
#: quantile output. ``symmetric_averaging`` keeps its default: it is the
#: checkpoint's own recipe (a mirrored second pass averaged with the first) and
#: part of what the model is, not a post-processing choice.
_CHRONOS3_RAW_PREDICT_KWARGS: dict[str, Any] = {
    "clip_nonnegative": False,
    "snap_integers": False,
    "nan_context_fallback": None,
}


def _pipeline_family(pipe: Any) -> str:
    """Return ``"chronos-3"`` or ``"chronos-2"`` for a loaded pipeline.

    Detected from the class name rather than an ``isinstance`` import so a
    test fake with the same name exercises the same branch, and so ``chronos``
    stays a lazy import. The pipeline class names are a stable public API.
    """
    # A class object is accepted as well as an instance, so the test fakes can
    # pass either without a separate code path.
    mro = pipe.__mro__ if isinstance(pipe, type) else type(pipe).__mro__
    for cls in mro if pipe is not None else ():
        if cls.__name__ == "Chronos3Pipeline":
            return "chronos-3"
    return "chronos-2"


class InsufficientContextError(ValueError):
    """Raised when the conditioning window holds too little observed data to project from."""


class IrregularIndexError(ValueError):
    """Raised when the frame's timestamps are not uniformly spaced."""


#: Calendar covariates are known into the future by construction, so they are
#: always safe to pass as ``future_covariates``. Encoded as sin/cos pairs so the
#: model sees a continuous cycle rather than an integer discontinuity at midnight
#: / Sunday / New Year.
_CALENDAR_ENCODERS: dict[str, Any] = {
    "hour_sin": lambda i: np.sin(2 * np.pi * i.hour / 24.0),
    "hour_cos": lambda i: np.cos(2 * np.pi * i.hour / 24.0),
    "dow_sin": lambda i: np.sin(2 * np.pi * i.dayofweek / 7.0),
    "dow_cos": lambda i: np.cos(2 * np.pi * i.dayofweek / 7.0),
    "doy_sin": lambda i: np.sin(2 * np.pi * i.dayofyear / 365.25),
    "doy_cos": lambda i: np.cos(2 * np.pi * i.dayofyear / 365.25),
}


def to_regular_index(df: pd.DataFrame, freq: str = "h") -> pd.DataFrame:
    """Reindex onto a gap-free grid, leaving the target missing where it was missing.

    Pipelines that *drop* incomplete rows rather than keeping them as NaN produce a
    frame whose row count no longer equals its time span. The Chronos models read a series as
    uniformly spaced, so those rows get treated as consecutive: the diurnal cycle is
    compressed against the calendar covariates and the projection inflates. Reindexing
    restores the correspondence; the target's gaps stay NaN, which the model masks.

    The covariates' restored rows are NaN too. The model's input builder replaces
    a missing numeric covariate with the mean of the conditioning window (a
    categorical one keeps its own missing slot), so a few isolated gutters are
    harmless; a long gap there is a level the model never saw, and a caller who
    cares should interpolate before projecting.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("to_regular_index requires a DatetimeIndex")
    full = pd.date_range(df.index.min(), df.index.max(), freq=freq)
    out = df.reindex(full)
    out.index.name = df.index.name
    return out


def to_indexed_frame(df: pd.DataFrame, freq: str = "h") -> pd.DataFrame:
    """Put a normet-shaped frame on the gap-free DatetimeIndex Chronos needs.

    :func:`normet.prepare_data` returns a ``date`` column, a ``value`` target and
    a ``set`` label, and it *drops* rows with missing covariates. The Chronos models read
    position as time, so those dropped hours are read as if they never happened
    and the series slides against its own calendar covariates. This moves ``date``
    to the index, rebuilds the grid via :func:`to_regular_index` so the holes come
    back as NaN for the model to mask, and drops ``set`` -- a train/test label
    means nothing zero-shot and would otherwise be picked up as a covariate.

    Safe to call on a frame that is already indexed; only the pieces that apply
    are done.
    """
    out = df.copy()
    if "date" in out.columns:
        out = out.set_index("date")
    if not isinstance(out.index, pd.DatetimeIndex):
        out.index = pd.to_datetime(out.index)
    out = out.sort_index()
    out = out.drop(columns=[c for c in ("set",) if c in out.columns])
    return to_regular_index(out, freq=freq)


def add_calendar_covariates(df: pd.DataFrame) -> pd.DataFrame:
    """Return ``df`` with the six cyclical calendar covariates appended.

    Parameters
    ----------
    df : pandas.DataFrame
        Frame with a :class:`~pandas.DatetimeIndex`.

    Returns
    -------
    pandas.DataFrame
        Copy of ``df`` with ``hour_sin``/``hour_cos``/``dow_sin``/``dow_cos``/
        ``doy_sin``/``doy_cos`` added.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("add_calendar_covariates requires a DatetimeIndex")
    out = df.copy()
    for name, fn in _CALENDAR_ENCODERS.items():
        out[name] = fn(out.index).astype(np.float32)
    return out


def _is_categorical(s: pd.Series) -> bool:
    """True for a covariate the pipeline encodes as a category rather than a number.

    Anything pandas does not call numeric -- ``object``, ``category``,
    ``string`` -- is a category. Booleans fall on the numeric side, which is
    what we want: they already carry the ordering an encoder would have to
    rediscover, and upstream reads them as numeric too.
    """
    return not pd.api.types.is_numeric_dtype(s)


def _as_category_values(s: pd.Series) -> np.ndarray:
    """Categorical covariate values as an object array, NaN preserved.

    ``preprocess._stack_covariate`` concatenates these across the batch and asks
    numpy whether the result is numeric; an object array of strings is what makes
    it choose ``category`` dtype. Categories are not fixed here on purpose --
    upstream derives them from the past window and maps the future onto them, so
    a level that appears only in the forecast window is handled as unseen rather
    than silently renumbering the rest.
    """
    return np.asarray(s.astype(object).to_numpy(), dtype=object)


def _qname(q: float) -> str:
    """Format a quantile level the way ``normet.analysis.normalise`` does.

    Duplicated rather than imported so that ``normet.foundation`` does not pull
    in the AutoML backend registry just to name a column;
    ``test_quantile_column_names_match_normalise`` pins the two together.
    """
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
    """Rename a foundation-model result onto the schema :func:`normet.normalise` emits.

    ``normalise`` returns a frame indexed by ``date`` carrying ``observed`` and
    ``normalised``, plus one ``qNNN`` column per requested quantile. Everything
    downstream keys off that shape rather than off a type: :func:`normet.reporting.report`
    dispatches its automatic plot on ``{"observed", "normalised"}`` being present
    and picks the outermost ``qNNN`` columns as the shaded band, and
    :func:`normet.normalise_plot` defaults to the same two names. The pipeline calls
    its median ``dew_p50`` / ``counterfactual_p50``, so its output misses that
    dispatch entirely until it is renamed -- which is all this function does.

    Parameters
    ----------
    df : pandas.DataFrame
        Datetime-indexed foundation-model output.
    point_col : str
        Column holding the point estimate. Becomes ``normalised``.
    observed_col : str, default ``"observed"``
        Column holding the observations.
    quantile_cols : mapping of float to str, optional
        ``{level: column}`` pairs to carry across, renamed by level
        (``0.1`` becomes ``q100``).

    Returns
    -------
    pandas.DataFrame
        Indexed by ``date``, with ``observed``, ``normalised``, and one ``qNNN``
        column per entry in *quantile_cols*.

    Examples
    --------
    >>> dew = est.deweather(df, "value")                      # doctest: +SKIP
    >>> normalise_plot(to_normet_frame(dew, point_col="dew_p50"))   # doctest: +SKIP
    """
    missing = [c for c in (observed_col, point_col) if c not in df.columns]
    if missing:
        raise KeyError(f"columns absent from frame: {missing}")
    out = pd.DataFrame(
        {
            "observed": df[observed_col].to_numpy(),
            "normalised": df[point_col].to_numpy(),
        },
        index=pd.Index(df.index, name="date"),
    )
    for q, col in (quantile_cols or {}).items():
        if col not in df.columns:
            raise KeyError(f"quantile column {col!r} absent from frame")
        out[_qname(q)] = df[col].to_numpy()
    return out


@dataclass
class CounterfactualResult:
    """Container for probabilistic counterfactual evaluation results.

    ``pre_intervention_bias_pct`` is the estimator's own error on a hold-out
    window immediately before the intervention, projected under identical
    conditions. It is the placebo check: an unbiased counterfactual should score
    near zero there, and any intervention effect smaller than this bias is not
    separable from counterfactual error.

    ``calibration`` carries the quantile calibration when the counterfactual
    ran with ``calibrated=True``: the fit, its cross-validated coverage table
    and the levels it could not bring onto target. ``None`` on the default
    path, where the band is the model's own.
    """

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
        """Return the projection on :func:`normet.normalise`'s schema.

        The business-as-usual median takes the ``normalised`` slot, so a
        counterfactual plots and reports through the same path as a de-weathered
        series -- observed against the projection, p10/p90 as the band. The frame
        spans the whole record and the projection columns are empty before the
        intervention, which renders as observed history running into the
        observed-versus-counterfactual comparison.
        """
        return to_normet_frame(
            self.to_dataframe(),
            point_col="counterfactual_p50",
            quantile_cols={0.1: "counterfactual_p10", 0.9: "counterfactual_p90"},
        )

    def to_scm_frame(self) -> pd.DataFrame:
        """Return the projection on :func:`normet.run_scm`'s panel-effect schema.

        Aligns ``observed``, ``synthetic`` (``counterfactual_p50``), ``effect``
        (``observed - synthetic``), and the ``lower`` / ``upper`` band edges
        onto :attr:`observed`'s index (named ``"date"``).
        """
        return pd.DataFrame(
            {
                "observed": self.observed.to_numpy(),
                "synthetic": self.counterfactual_p50.reindex(self.observed.index).to_numpy(),
                "effect": self.absolute_impact_p50.reindex(self.observed.index).to_numpy(),
                "lower": self.counterfactual_p10.reindex(self.observed.index).to_numpy(),
                "upper": self.counterfactual_p90.reindex(self.observed.index).to_numpy(),
            },
            index=pd.Index(self.observed.index, name="date"),
        )


class ChronosEstimator:
    """Covariate-conditioned Chronos estimator for de-weathering and counterfactuals.

    Parameters
    ----------
    model_name : str, default ``"amazon/chronos-3-small"``
        Hugging Face identifier. Both the Chronos-2 and Chronos-3 families are
        patch-based with instance normalisation; the earlier ``chronos-t5-*``
        line tokenises values into discrete bins and saturates outside the
        range seen in context, which is the same failure mode that makes tree
        ensembles unusable for extrapolation. Pointing this at a
        ``chronos-t5`` checkpoint therefore disables covariate support and is
        rejected. Chronos-3 checkpoints emit 103 native quantile levels
        (Chronos-2 emits 21), read through the same nearest-level index.
    context_length : int, default 2048
        Hours of history conditioned on. Both checkpoints accept far more
        (8192 h for Chronos-2, 32768 h for Chronos-3); the pipeline default of
        2048 h is what this class uses unless overridden.
    prediction_length : int, default 168
        Default horizon (hours) for a single forward pass, and the stride used
        when rolling across a long series.
    met_covariates : sequence of str, optional
        Meteorological columns passed through the covariate channel. When
        omitted, every numeric column other than the target is used.
    use_calendar : bool, default True
        Include the six cyclical calendar covariates when the frame carries
        them; add them with :func:`add_calendar_covariates` (or
        :func:`to_indexed_frame` followed by it) before forecasting. They are
        not materialised here: the estimator reads column names, not a frame.
    device : str, optional
        ``"cuda"``/``"cpu"``. Auto-detected when omitted.
    batch_size : int, default 32
        How many resampled draws :meth:`deweather` packs into a single forward
        pass. Measured on an L40S this is worth ~3x from 8 draws upward; on a
        single-threaded CPU it is worth nothing, because the samples are
        compute-bound rather than dispatch-bound. Memory scales with it, so
        lower it if a long context and many covariates exhaust the device.
    min_context_coverage : float, default 0.25
        Minimum fraction of the conditioning window that must carry observed
        target values. Chronos masks missing values rather than failing, so a
        station whose record is empty across the context returns a plausible-looking
        forecast scaled to nothing. Below this fraction the single-anchor methods
        (:meth:`predict_quantiles`, :meth:`covariate_sensitivity`,
        :meth:`counterfactual`) raise :class:`InsufficientContextError`, while the
        rolling ones (:meth:`predict`, :meth:`deweather`) leave that block NaN
        with a warning and raise only if no block qualifies -- so a long record
        gap no longer calls for lowering this to 0, which lets every gap through.
    past_only_covariates : sequence of str, optional
        Columns passed only through ``past_covariates`` (never through
        ``future_covariates``), for predictors observed historically whose future
        values are unavailable or would leak post-intervention outcomes (such as
        co-pollutants, traffic counts, or lagged transport indicators).
    """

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
                "covariates; meteorological conditioning would be silently dropped. "
                f"Use {DEFAULT_MODEL!r}."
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

    # ------------------------------------------------------------------ setup

    def _load_pipeline(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline
        auto = self.device is None
        self.device = resolve_device(self.device)
        log.info("Loading %s on %s", self.model_name, self.device)
        self._pipeline, self.device = _load_pipeline_on(self.model_name, self.device, auto)
        self._quantiles = np.asarray(self._pipeline.quantiles, dtype=float)
        return self._pipeline

    @property
    def quantile_levels(self) -> np.ndarray:
        """The quantile levels the checkpoint emits natively (21 or 103)."""
        self._load_pipeline()
        assert self._quantiles is not None
        return self._quantiles

    def _q_index(self, q: float) -> int:
        return int(np.argmin(np.abs(self.quantile_levels - q)))

    def _resolve_covariates(
        self,
        df: pd.DataFrame,
        target: str | Sequence[str],
        *,
        exclude: Sequence[str] = (),
    ) -> list[str]:
        """Covariate columns for ``target``, which may name several variates."""
        targets = {target} if isinstance(target, str) else set(target)
        excluded = set(self.past_only_covariates or ()) | set(exclude)
        if self.met_covariates is not None:
            missing = [c for c in self.met_covariates if c not in df.columns]
            if missing:
                raise KeyError(f"covariate columns absent from frame: {missing}")
            cols = list(self.met_covariates)
        else:
            cols = [
                c
                for c in df.columns
                if c not in targets
                and c not in excluded
                and c not in _CALENDAR_ENCODERS
                and (pd.api.types.is_numeric_dtype(df[c]) or _is_categorical(df[c]))
            ]
        if self.use_calendar:
            cols = cols + [c for c in _CALENDAR_ENCODERS if c in df.columns]
        return cols

    def _resolve_past_only_covariates(
        self,
        df: pd.DataFrame,
        target: str | Sequence[str],
        future_cols: Sequence[str],
        past_only: Sequence[str] | None = None,
    ) -> list[str]:
        """Validate and return past-only covariate names for ``target``."""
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

    # ------------------------------------------------------- low-level predict

    @staticmethod
    def _clean(a: np.ndarray, fill: float) -> np.ndarray:
        """Covariates must be finite; the target may contain NaN (Chronos masks it)."""
        out = np.asarray(a, dtype=np.float32)
        return np.nan_to_num(out, nan=fill, posinf=fill, neginf=fill)

    def _make_input(
        self,
        target_hist: np.ndarray,
        past: pd.DataFrame,
        future: pd.DataFrame,
        cols: Sequence[str],
        past_only_cols: Sequence[str] = (),
    ) -> dict[str, Any]:
        """One ``predict`` input dict: numeric covariates cleaned, categoricals left alone.

        Chronos encodes categorical covariates itself -- ``predict`` routes a
        list of dicts through ``preprocess.from_list_of_dicts``, which reads a
        non-numeric column as a pandas ``category``, target-encodes it against
        the observed target, and maps the future values onto the categories seen
        in the past. Handing it an object array is therefore the whole
        integration; one-hotting first would spend a covariate slot per level and
        throw away the ordering the encoder recovers.

        NaN is passed through rather than filled, because the encoder gives it
        its own category slot -- a station with no recorded site type is a fact
        about the station, not a value to impute.

        Columns listed in ``past_only_cols`` are placed in ``past_covariates``
        only, leaving ``future_covariates`` restricted to ``cols`` (as the pipeline
        requires: ``future_covariates`` must be a subset of ``past_covariates``).
        """
        all_past = list(dict.fromkeys([*cols, *past_only_cols]))
        numeric = [c for c in all_past if not _is_categorical(past[c])]
        categorical = [c for c in all_past if _is_categorical(past[c])]
        fills = {
            c: float(np.nanmean(past[c])) if np.isfinite(past[c]).any() else 0.0 for c in numeric
        }
        past_cov: dict[str, np.ndarray] = {
            c: self._clean(past[c].to_numpy(), fills[c]) for c in numeric
        }
        future_numeric = [c for c in cols if not _is_categorical(past[c])]
        future_categorical = [c for c in cols if _is_categorical(past[c])]
        future_cov: dict[str, np.ndarray] = {
            c: self._clean(future[c].to_numpy(), fills[c]) for c in future_numeric
        }
        for c in categorical:
            past_cov[c] = _as_category_values(past[c])
        for c in future_categorical:
            future_cov[c] = _as_category_values(future[c])
        return {
            "target": np.asarray(target_hist, dtype=np.float32),
            "past_covariates": past_cov,
            "future_covariates": future_cov,
        }

    @staticmethod
    def _check_index(index: pd.Index) -> None:
        """Reject a non-uniform time index rather than silently distorting the series.

        Chronos has no notion of timestamps -- it reads position as time. A frame
        whose rows skip missing hours is therefore read as if those hours never
        existed, which shifts every subsequent point earlier relative to its own
        calendar covariates. Measured on the UK network, feeding gap-dropped frames
        instead of reindexed ones raised the projected business-as-usual level by
        roughly 40% and turned a well-behaved counterfactual into a drifting one.
        """
        if not isinstance(index, pd.DatetimeIndex) or len(index) < 3:
            return
        if not bool(index.is_monotonic_increasing):
            # Every caller reads "the rows before anchor" positionally
            # (``.iloc[-context:]``); on a descending index that window is the
            # record's oldest rows, and the frame is projected backwards.
            raise IrregularIndexError(
                "time index is not increasing (the record is out of order); sort it "
                "with df = df.sort_index() first -- Chronos reads position as time."
            )
        steps = np.diff(index.to_numpy("datetime64[ns]").astype("int64"))
        if len(np.unique(steps)) > 1:
            # A calendar frequency (month-end, quarter, year) is regular in
            # position even though its steps differ in nanoseconds; the model's
            # horizon counts steps, so those are as uniform as an hourly index.
            try:
                calendar = pd.infer_freq(index)
            except ValueError:  # pragma: no cover - len >= 3 guards this
                calendar = None
            if calendar is not None:
                return
            gaps = int((steps != steps.min()).sum())
            worst = pd.Timedelta(int(steps.max())).total_seconds() / 3600.0
            raise IrregularIndexError(
                f"time index is not uniformly spaced ({gaps} irregular steps, largest "
                f"{worst:.0f} h); Chronos reads position as time, so gaps shift the "
                "series against its calendar covariates. Pass the frame through "
                "normet.foundation.estimator.to_regular_index first."
            )
        if not bool(np.all(steps > 0)):
            raise IrregularIndexError(
                "time index has duplicate timestamps; Chronos reads position as "
                "time, so a repeated hour is read as the next hour."
            )

    @staticmethod
    def _context_coverage(target_hist: np.ndarray) -> float:
        """Fraction of a conditioning window that carries an observed target."""
        return float(np.isfinite(target_hist).mean()) if len(target_hist) else 0.0

    def _check_context(self, target_hist: np.ndarray) -> None:
        """Refuse to project from a context that is mostly missing.

        Chronos masks NaNs in the target, so a context window that is empty or
        nearly so does not raise — it returns a forecast scaled to nothing. In one
        real case (Belfast Centre, whose record has a gap spanning the whole
        conditioning window) that produced a business-as-usual level of
        0.25 ug/m3 against an observed 26 ug/m3, i.e. an apparent +10,000%
        "effect". Silence is the dangerous failure here, so it is made loud.
        """
        finite = self._context_coverage(target_hist)
        if finite < self.min_context_coverage:
            raise InsufficientContextError(
                f"context target is only {100 * finite:.1f}% finite "
                f"(minimum {100 * self.min_context_coverage:.0f}%); "
                "projecting from it would return a forecast scaled to missing data"
            )

    def _blocks_without_context(
        self, target: np.ndarray, spans: Sequence[tuple[int, int]], what: str
    ) -> set[tuple[int, int]]:
        """The rolling blocks whose context is too sparse to project from.

        :meth:`predict` and :meth:`deweather` leave these blocks NaN instead of
        refusing the whole call: one long record gap used to abort a multi-year
        run, and the only way through was ``min_context_coverage=0`` -- which let
        every gap through as a forecast scaled to nothing. Each skipped block is
        counted in a warning; if none can be projected the call still refuses.
        """
        skipped = {
            (s, e)
            for s, e in spans
            if self._context_coverage(target[max(0, s - self.context_length) : s])
            < self.min_context_coverage
        }
        if skipped and len(skipped) == len(spans):
            raise InsufficientContextError(
                f"no {what} block has {100 * self.min_context_coverage:.0f}% of its "
                f"{self.context_length}-h context observed; nothing can be projected"
            )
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
        """One forward pass. Returns ``(n_quantiles, horizon)``."""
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
        """Forward passes for several ``(history, past, future)`` triples.

        The pipeline's ``predict`` takes a list of inputs sharing a horizon and a
        covariate schema, which is exactly what the resampled draws inside
        :meth:`deweather` are. Sending them together rather than one at a time is
        worth ~3x on a GPU and nothing on a single-threaded CPU, and leaves the
        numbers alone to float32 rounding (~1e-5) since ``predict`` is
        deterministic. Batches are capped at :attr:`batch_size`.

        Returns ``(len(items), n_quantiles, horizon)``.
        """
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
        """Every ``pipeline.predict`` call in this class goes through here.

        Returns one array per input, each ``(n_variates, n_quantiles, horizon)``
        -- the shape both pipeline families emit, kept whole so the multivariate
        paths can read variates past the first.

        Chronos-3 checkpoints default to clipping negatives, snapping to
        integers and filling an all-missing context with zeros; none of that
        existed on the Chronos-2 path, so those defaults are switched off here
        (:data:`_CHRONOS3_RAW_PREDICT_KWARGS`) and the output stays the model's
        own quantiles. A caller-supplied keyword wins.

        ``cross_learning`` puts every task in a batch into one group, so the
        model may share information across them. Two consequences follow from
        it being a *batch* property, and both are the caller's to manage:
        results depend on :attr:`batch_size`, and only tasks that land in the
        same chunk actually see each other. Upstream reports a group size of
        about 100 in the Chronos-2 technical report; far above that the group
        drifts from what the model saw in pretraining.
        """
        pipe = self._load_pipeline()
        if _pipeline_family(pipe) == "chronos-3":
            for key, value in _CHRONOS3_RAW_PREDICT_KWARGS.items():
                predict_kwargs.setdefault(key, value)
        out: list[np.ndarray] = []
        for s in range(0, len(inputs), self.batch_size):
            if predict_kwargs:
                preds = pipe.predict(
                    list(inputs[s : s + self.batch_size]),
                    prediction_length=horizon,
                    cross_learning=cross_learning,
                    **predict_kwargs,
                )
            else:
                preds = pipe.predict(
                    list(inputs[s : s + self.batch_size]),
                    prediction_length=horizon,
                    cross_learning=cross_learning,
                )
            out.extend(np.asarray(pred) for pred in preds)
        return out

    # ------------------------------------------------------------ public API

    def fit(self, X: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray) -> ChronosEstimator:
        """Record column metadata. The Chronos estimator is zero-shot: nothing is trained."""
        if isinstance(y, pd.Series) and isinstance(y.name, str):
            self.target_col = y.name
        if isinstance(X, pd.DataFrame):
            self.feature_cols = list(X.columns)
        return self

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
        """Probabilistic forecast from ``anchor``, conditioned on observed covariates.

        Parameters
        ----------
        df : pandas.DataFrame
            Datetime-indexed frame holding ``target`` and the covariate columns.
        target : str
            Target column name.
        anchor : Timestamp or str
            Forecast origin. History strictly before it is used as context;
            covariates from it onward are supplied as known-future values.
        horizon : int, optional
            Hours to predict. Defaults to :attr:`prediction_length`.
        quantiles : sequence of float
            Levels to return. Snapped to the nearest natively emitted level.
        covariates : sequence of str, optional
            Overrides the resolved covariate set for this call.
        past_only_covariates : sequence of str, optional
            Overrides :attr:`past_only_covariates` for this call.

        Returns
        -------
        pandas.DataFrame
            Indexed by forecast timestamp, one column per requested quantile
            (``q0.1``, ``q0.5``, ...).
        """
        self._check_index(df.index)
        anchor = pd.Timestamp(anchor)
        cols = (
            list(covariates)
            if covariates is not None
            else self._resolve_covariates(df, target, exclude=past_only_covariates or ())
        )
        past_only_cols = self._resolve_past_only_covariates(df, target, cols, past_only_covariates)
        horizon = int(horizon or self.prediction_length)

        past = df.loc[df.index < anchor].iloc[-self.context_length :]
        future = df.loc[df.index >= anchor].iloc[:horizon]
        if past.empty or future.empty:
            raise ValueError("anchor leaves no context or no forecast window")

        block = self._forecast_block(
            past[target].to_numpy(), past, future, cols, past_only_cols=past_only_cols
        )
        return pd.DataFrame(
            {f"q{q}": block[self._q_index(q)] for q in quantiles},
            index=future.index,
        )

    def _window(
        self, df: pd.DataFrame, anchor: pd.Timestamp, horizon: int
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Context and forecast windows around ``anchor``, sized by this estimator."""
        past = df.loc[df.index < anchor].iloc[-self.context_length :]
        future = df.loc[df.index >= anchor].iloc[:horizon]
        if past.empty or future.empty:
            raise ValueError("anchor leaves no context or no forecast window")
        return past, future

    def _quantile_frame(
        self, block: np.ndarray, index: pd.Index, quantiles: Sequence[float]
    ) -> pd.DataFrame:
        """One variate's ``(n_quantiles, horizon)`` block as a labelled frame."""
        return pd.DataFrame({f"q{q}": block[self._q_index(q)] for q in quantiles}, index=index)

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
        """Forecast several target series that share a frame, as one joint task.

        Chronos accepts a 2-D target of shape ``(n_variates, history)`` and
        attends across the variates, so the species measured at one site --
        or a site and its neighbours, once they are columns of one frame --
        are predicted together rather than one at a time. What this buys over
        looping is the cross-variate structure: NO2 and NOx at the same kerbside
        rise and fall together, and a joint call can use one to inform the other.

        The variates must share an index and a horizon, which is the same
        requirement :meth:`predict_quantiles` places on a single series.
        Covariates are shared across the variates -- they are properties of the
        site and its weather, not of the species.

        One upstream detail worth knowing: target encoding of categorical
        covariates is only defined against a single target, so on this path
        upstream falls back to ordinal encoding. A categorical covariate still
        reaches the model; it is simply encoded less informatively than it would
        be in a univariate call.

        Parameters
        ----------
        df : pandas.DataFrame
            Datetime-indexed frame holding every column in ``targets`` and the
            covariates.
        targets : sequence of str
            Target column names, in the order the variates should be stacked.
        anchor : Timestamp or str
            Forecast origin, as in :meth:`predict_quantiles`.
        horizon : int, optional
            Hours to predict. Defaults to :attr:`prediction_length`.
        quantiles : sequence of float
            Levels to return. Snapped to the nearest natively emitted level.
        covariates : sequence of str, optional
            Overrides the resolved covariate set for this call.
        past_only_covariates : sequence of str, optional
            Overrides :attr:`past_only_covariates` for this call.

        Returns
        -------
        dict of str to pandas.DataFrame
            One frame per target, keyed by column name, each shaped like the
            return of :meth:`predict_quantiles`.
        """
        targets = list(targets)
        if len(targets) < 2:
            raise ValueError(
                "predict_quantiles_multivariate needs at least two targets; "
                "use predict_quantiles for a single series"
            )
        missing = [t for t in targets if t not in df.columns]
        if missing:
            raise KeyError(f"target columns absent from frame: {missing}")

        self._check_index(df.index)
        at = pd.Timestamp(anchor)
        horizon = int(horizon or self.prediction_length)
        cols = (
            list(covariates)
            if covariates is not None
            else self._resolve_covariates(df, targets, exclude=past_only_covariates or ())
        )
        past_only_cols = self._resolve_past_only_covariates(df, targets, cols, past_only_covariates)
        past, future = self._window(df, at, horizon)

        stacked = np.stack([past[t].to_numpy(dtype=np.float32) for t in targets])
        for row in stacked:
            self._check_context(row)
        item = self._make_input(stacked, past, future, cols, past_only_cols=past_only_cols)

        block = self._predict_raw([item], horizon)[0]
        if block.shape[0] != len(targets):
            raise RuntimeError(
                f"pipeline returned {block.shape[0]} variates for {len(targets)} targets"
            )
        return {
            name: self._quantile_frame(block[i], future.index, quantiles)
            for i, name in enumerate(targets)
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
        """Forecast the same target at several sites in one call.

        Each site keeps its own frame, its own history and its own covariates --
        they are separate tasks, not variates of one task, so their records may
        differ in length and need not be aligned. What ``cross_learning=True``
        adds is that the model treats the batch as one group and may carry
        structure between the sites: upstream reports it helps most where an
        individual series has little history, which is exactly a newly
        commissioned station sitting next to twenty established ones.

        It is not a free improvement. Upstream is explicit that cross-learning
        does not always help and has to be tested per use case, and because the
        sharing happens within a batch, the answer for a site depends on which
        other sites were in the call and on :attr:`batch_size`. That is why it
        is a parameter and why ``cross_learning=False`` -- which reproduces a
        per-site loop, up to batching -- is one keyword away.

        Parameters
        ----------
        frames : mapping of str to pandas.DataFrame
            One datetime-indexed frame per site, keyed by site name.
        target : str
            Target column name, the same in every frame.
        anchor : Timestamp or str
            Forecast origin, applied to every site.
        horizon : int, optional
            Hours to predict. Defaults to :attr:`prediction_length`.
        quantiles : sequence of float
            Levels to return. Snapped to the nearest natively emitted level.
        covariates : sequence of str, optional
            Overrides the resolved covariate set. Resolved once from the first
            frame otherwise, because the batch shares one covariate schema.
        cross_learning : bool, default True
            Whether the sites are predicted jointly.
        past_only_covariates : sequence of str, optional
            Overrides :attr:`past_only_covariates` for this call.

        Returns
        -------
        dict of str to pandas.DataFrame
            One frame per site, keyed as ``frames`` was.
        """
        if not frames:
            raise ValueError("frames is empty; nothing to forecast")
        names = list(frames)
        at = pd.Timestamp(anchor)
        horizon = int(horizon or self.prediction_length)

        first = frames[names[0]]
        cols = (
            list(covariates)
            if covariates is not None
            else self._resolve_covariates(first, target, exclude=past_only_covariates or ())
        )
        past_only_cols = self._resolve_past_only_covariates(
            first, target, cols, past_only_covariates
        )

        items: list[dict[str, Any]] = []
        indices: list[pd.Index] = []
        for name in names:
            df = frames[name]
            if target not in df.columns:
                raise KeyError(f"site {name!r} has no column {target!r}")
            self._check_index(df.index)
            past, future = self._window(df, at, horizon)
            missing = [c for c in [*cols, *past_only_cols] if c not in df.columns]
            if missing:
                raise KeyError(f"site {name!r} is missing covariates {missing}")
            hist = past[target].to_numpy(dtype=np.float32)
            self._check_context(hist)
            items.append(self._make_input(hist, past, future, cols, past_only_cols=past_only_cols))
            indices.append(future.index)

        raw = self._predict_raw(items, horizon, cross_learning=cross_learning)
        if len(raw) != len(names):
            raise RuntimeError(f"pipeline returned {len(raw)} forecasts for {len(names)} sites")
        return {
            name: self._quantile_frame(raw[i][0], indices[i], quantiles)
            for i, name in enumerate(names)
        }

    def _pipeline_for_finetune(self, model_name: str) -> Any:
        """Load (or reuse) the checkpoint fine-tuning will adapt.

        ``Chronos3Pipeline.fit`` raises NotImplementedError as shipped, so a
        Chronos-3 checkpoint is refused here with the checkpoint to use instead
        rather than a bare upstream error. Reusing an already-loaded pipeline
        when the names match avoids a second copy of the weights; a different
        checkpoint is loaded alongside, leaving this estimator untouched.
        """
        if self.model_name == model_name and self._pipeline is not None:
            pipe = self._pipeline
        else:
            auto = self.device is None
            self.device = resolve_device(self.device)
            pipe, self.device = _load_pipeline_on(model_name, self.device, auto)
            if self.model_name == model_name:
                self._pipeline = pipe
                self._quantiles = np.asarray(pipe.quantiles, dtype=float)
        if _pipeline_family(pipe) == "chronos-3":
            raise ValueError(
                f"{model_name!r} is a Chronos-3 checkpoint; Chronos3Pipeline.fit() is "
                "not implemented, so it cannot be fine-tuned. Pass a Chronos-2 checkpoint "
                f"through model_name (for example {FINETUNE_MODEL!r})."
            )
        if not hasattr(pipe, "fit"):
            raise ValueError(
                f"{model_name!r} loaded a {type(pipe).__name__}, which has no fit(); only "
                "a Chronos-2 checkpoint can be fine-tuned. Pass one through model_name "
                f"(for example {FINETUNE_MODEL!r})."
            )
        return pipe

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
        """Adapt the checkpoint to one site's own record and return a new estimator.

        Everything else in this class is zero-shot: the pretrained weights are
        read and never written. This is the one method that trains, and it is
        deliberately not :meth:`fit`. ``fit`` is on the sklearn-shaped path that
        :func:`normet.do_all` walks, where a call costs nothing and is made
        freely; silently turning that into a thousand optimiser steps on a GPU
        would be a trap. Fine-tuning is something you ask for by name.

        The estimator returned is a new one wrapping a fine-tuned copy of the
        pipeline -- ``self`` is left on the pretrained weights, so a fine-tune
        can be compared against the baseline it came from without reloading.

        Parameters
        ----------
        df : pandas.DataFrame
            Datetime-indexed frame holding ``target`` and the covariates. The
            whole record is handed over as one series; the trainer samples its
            own windows from it, so no windowing is needed here.
        target : str
            Target column name.
        mode : {"lora", "full"}, default "lora"
            ``"lora"`` trains low-rank adapters and leaves the base weights
            alone; ``"full"`` updates every parameter. LoRA is the default
            because a single station's record is small next to a 119M-parameter
            model, which is the setting full fine-tuning overfits.
        model_name : str, optional
            Checkpoint to adapt. Defaults to :data:`FINETUNE_MODEL`
            (``amazon/chronos-2``): ``Chronos3Pipeline.fit`` raises
            NotImplementedError as shipped, so Chronos-3 checkpoints cannot be
            fine-tuned. The returned estimator runs ``model_name``, not
            necessarily this estimator's own checkpoint.
        prediction_length : int, optional
            Horizon to fine-tune for. Defaults to :attr:`prediction_length`, so
            the adapted model is trained for the horizon it will be asked about.
        covariates : sequence of str, optional
            Overrides the resolved covariate set.
        past_only_covariates : sequence of str, optional
            Overrides :attr:`past_only_covariates` for this training run.
        validation_df : pandas.DataFrame, optional
            Held-out frame for model selection. Same columns as ``df``.
        learning_rate : float, optional
            Defaults to upstream's recommendation for the mode: 1e-5 for LoRA,
            1e-6 for full.
        num_steps : int, default 1000
            Optimiser steps.
        batch_size : int, default 32
            Series per step, counting covariates. Upstream's default is 256,
            lowered here because normet's inputs carry a covariate per
            meteorological variable and the effective batch is correspondingly
            larger.
        output_dir : path-like, optional
            Where the HuggingFace ``Trainer`` writes checkpoints.
        lora_config : mapping, optional
            Overrides for ``peft.LoraConfig``. Ignored when ``mode="full"``.
        min_past : int, optional
            Minimum observed history steps required per training window.
            Forwarded to upstream ``pipe.fit`` when provided.
        callbacks : sequence, optional
            HuggingFace ``TrainerCallback`` instances forwarded to upstream
            ``pipe.fit`` when provided.
        **trainer_kwargs
            Forwarded to ``TrainingArguments``.

        Returns
        -------
        ChronosEstimator
            A new estimator holding the fine-tuned pipeline, configured
            identically to this one.

        Raises
        ------
        ImportError
            If ``mode="lora"`` and ``peft`` is not installed. Upstream warns and
            silently falls back to full fine-tuning in that case, which is a
            different and far more expensive thing than what was asked for.
        """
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
        """Adapt the checkpoint jointly across several site frames and return a new estimator.

        Domain-adaptive fine-tuning (DAFT) across multiple stations shares the
        common meteorological response without overfitting a single site's
        short record. The original estimator is left on its pretrained weights.

        ``model_name`` selects the checkpoint to adapt (default
        :data:`FINETUNE_MODEL`, ``amazon/chronos-2``). Chronos-3 checkpoints
        cannot be fine-tuned as shipped; see :meth:`finetune`.
        """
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
        first = seq[0]
        cols = (
            list(covariates)
            if covariates is not None
            else self._resolve_covariates(first, target, exclude=past_only_covariates or ())
        )
        past_only_cols = self._resolve_past_only_covariates(
            first, target, cols, past_only_covariates
        )
        all_covs = [*cols, *past_only_cols]
        for f in seq:
            self._check_index(f.index)
            missing = [c for c in all_covs if c not in f.columns]
            if missing:
                raise KeyError(f"covariate columns absent from frame: {missing}")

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
            for f in val_seq:
                if target not in f.columns:
                    raise KeyError(f"target column absent from validation frame: {target!r}")
                self._check_index(f.index)
                missing = [c for c in all_covs if c not in f.columns]
                if missing:
                    raise KeyError(f"covariate columns absent from validation frame: {missing}")
            validation = self._training_inputs_many(
                val_seq, target, cols, horizon, past_only_cols=past_only_cols
            )

        if learning_rate is None:
            learning_rate = 1e-5 if mode == "lora" else 1e-6

        total_rows = sum(len(f) for f in seq)
        log.info(
            "Fine-tuning %s (%s) on %d series (%d rows) for horizon %d, %d steps at lr %g",
            target_model,
            mode,
            len(seq),
            total_rows,
            horizon,
            num_steps,
            learning_rate,
        )
        fit_kwargs: dict[str, Any] = dict(trainer_kwargs)
        if min_past is not None:
            fit_kwargs["min_past"] = int(min_past)
        if callbacks is not None:
            fit_kwargs["callbacks"] = list(callbacks)
        pipe = self._pipeline_for_finetune(target_model)
        tuned = pipe.fit(
            inputs,
            prediction_length=horizon,
            validation_inputs=validation,
            finetune_mode=mode,
            lora_config=dict(lora_config) if lora_config is not None else None,
            context_length=self.context_length,
            learning_rate=learning_rate,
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
        out._pipeline = tuned
        out._quantiles = np.asarray(tuned.quantiles, dtype=float)
        out.target_col = target
        out.feature_cols = list(cols)
        return out

    def save(self, path: str | Path) -> Path:
        """Persist the loaded or fine-tuned Chronos pipeline and estimator metadata.

        Saves the HuggingFace / PEFT model directory via ``save_pretrained``
        alongside a ``normet_estimator.json`` sidecar so :meth:`load` restores
        both the weights (full checkpoint or LoRA adapter) and the covariate /
        window configuration.
        """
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
        meta: dict[str, Any] = {}
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))

        auto = device is None
        resolved = resolve_device(device)
        pipeline, landed = _load_pipeline_on(str(src), resolved, auto)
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
        est._pipeline = pipeline
        est._quantiles = np.asarray(pipeline.quantiles, dtype=float)
        est.target_col = meta.get("target_col")
        est.feature_cols = list(meta.get("feature_cols") or [])
        return est

    def _training_inputs(
        self,
        df: pd.DataFrame,
        target: str,
        cols: Sequence[str],
        horizon: int,
        past_only_cols: Sequence[str] = (),
    ) -> list[Any]:
        """Prepare one series for ``Chronos2Pipeline.fit``.

        Built through upstream's ``from_list_of_dicts`` rather than handed over
        as a plain dict, because only that route takes
        ``known_covariates_names``. It matters: normet's covariates are
        meteorology, which is known across the forecast window -- that is what
        makes de-weathering possible at all -- and a training run that treated
        them as past-only would adapt the model to a problem it will never be
        asked to solve.
        """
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
        """Prepare one or more series for ``Chronos2Pipeline.fit``."""
        from chronos.chronos2 import preprocess

        all_cols = list(dict.fromkeys([*cols, *past_only_cols]))
        items = []
        for frame in frames:
            past = {
                c: (
                    _as_category_values(frame[c])
                    if _is_categorical(frame[c])
                    else frame[c].to_numpy(np.float32)
                )
                for c in all_cols
            }
            items.append({"target": frame[target].to_numpy(np.float32), "past_covariates": past})
        return list(
            preprocess.from_list_of_dicts(
                items,
                prediction_length=horizon,
                known_covariates_names=list(cols),
            )
        )

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Rolling covariate-conditioned point prediction over a whole frame.

        Implements the normet backend contract so a Chronos estimator can stand in for a
        tree backend. ``X`` must be datetime-indexed and carry the target column
        recorded by :meth:`fit` (or named ``value``); the first
        :attr:`context_length` rows are seeded with the observed values, as they
        have no history to condition on. A block whose context has less than
        :attr:`min_context_coverage` of its target observed is left NaN (with a
        warning); :class:`InsufficientContextError` only if no block qualifies.

        Returns
        -------
        numpy.ndarray
            Median prediction, aligned with ``X``'s rows.
        """
        self._check_index(X.index)
        target = self.target_col or "value"
        if target not in X.columns:
            raise KeyError(f"target column {target!r} not in frame")
        cols = self._resolve_covariates(X, target)
        past_only_cols = self._resolve_past_only_covariates(X, target, cols)
        obs = X[target].to_numpy(dtype=np.float32)
        out = obs.astype(np.float32).copy()

        i50 = self._q_index(0.5)
        step = self.prediction_length
        # Each block conditions on observed history rather than on the previous
        # block's output, so the blocks are independent and can be batched. Only
        # the last one can be short, and a batch has to share one horizon, so it
        # is sent on its own.
        spans = [(s, min(s + step, len(X))) for s in range(self.context_length, len(X), step)]
        skipped = self._blocks_without_context(obs, spans, "prediction")
        for s, e in skipped:
            out[s:e] = np.nan
        spans = [sp for sp in spans if sp not in skipped]
        full = [sp for sp in spans if sp[1] - sp[0] == step]
        short = [sp for sp in spans if sp[1] - sp[0] != step]
        for group in (full, short):
            if not group:
                continue
            items = []
            for s, e in group:
                past = X.iloc[max(0, s - self.context_length) : s]
                items.append((past[target].to_numpy(), past, X.iloc[s:e]))
            if past_only_cols:
                blocks = self._forecast_blocks(
                    items, cols, group[0][1] - group[0][0], past_only_cols=past_only_cols
                )
            else:
                blocks = self._forecast_blocks(items, cols, group[0][1] - group[0][0])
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
    ) -> pd.DataFrame:
        """Meteorological normalisation by marginalising over resampled weather.

        Follows the same Monte Carlo logic as :func:`normet.normalise`: whole
        timestamps are drawn from the observed record so the joint structure of
        the meteorology is preserved, the drawn values replace the meteorological
        covariates while calendar covariates stay at their actual values, and the
        predictions are averaged. The expectation over weather is what
        ``dew_p50`` reports.

        One property is worth stating plainly rather than hiding: the target
        history conditioning each block is the *observed* series, which embeds
        the weather that actually occurred. Normalisation therefore acts on the
        covariate channel only, and the residual anchoring grows as
        :attr:`prediction_length` shrinks. :meth:`covariate_sensitivity`
        quantifies how much of a given configuration's prediction is driven by
        meteorology rather than by that anchoring.

        A second, subtler property: each draw resamples the meteorological
        covariates in the *context* as well as the horizon (``swap_past[met]``
        above), while the target history stays observed. The model therefore
        conditions on observed concentrations paired with *random* past weather,
        which breaks the concentration--weather correspondence it needs to learn
        the meteorological response. A 2026-10 pilot found this costs accuracy
        (daily NRMSE 61 % vs 28 % when only the future is intervened). The
        future-only variant is not yet exposed here; this note documents the
        current behaviour, which is preserved bit-for-bit.

        The quantile columns are easy to misread: ``dew_pNN`` is the average,
        over the resampled weather, of the model's own ``NN``-th *predictive*
        quantile. They carry the forecast's uncertainty averaged over weather --
        not the spread of the de-weathered estimate across draws, and not a
        confidence band for ``dew_p50``.

        The first :attr:`context_length` rows are seeded with the observed
        values, which have no history to condition on. A later block whose
        context has less than :attr:`min_context_coverage` of its target
        observed -- a long record gap -- is left NaN with a warning rather than
        projected from missing data; :class:`InsufficientContextError` is
        raised only if no block qualifies.

        Parameters
        ----------
        schema : {"chronos", "normet"}, default ``"chronos"``
            ``"chronos"`` keeps this class's own names (``dew_p10`` ...), which
            carry the quantile level explicitly. ``"normet"`` renames the median
            to ``normalised`` and the levels to ``qNNN`` via
            :func:`to_normet_frame`, so the result drops straight into
            :func:`normet.normalise_plot` and :func:`normet.generate_html_report`.

        Returns
        -------
        pandas.DataFrame
            Indexed by the frame's timestamps, with ``observed`` and one column
            per quantile -- named ``dew_pNN`` or ``qNNN`` per *schema*.
        """
        if schema not in ("chronos", "normet"):
            raise ValueError(f"schema must be 'chronos' or 'normet', got {schema!r}")
        self._check_index(df.index)
        rng = np.random.default_rng(random_state)
        cols = self._resolve_covariates(df, target)
        met = (
            list(met_features)
            if met_features is not None
            else [c for c in cols if c not in _CALENDAR_ENCODERS]
        )

        i_q = {q: self._q_index(q) for q in quantiles}
        acc = {q: np.zeros(len(df), dtype=np.float64) for q in quantiles}
        seeded = slice(0, min(self.context_length, len(df)))
        for q in quantiles:
            acc[q][seeded] = df[target].to_numpy()[seeded]

        step = self.prediction_length
        spans = [(s, min(s + step, len(df))) for s in range(self.context_length, len(df), step)]
        # Decided from the observed target alone, which every draw shares, so every
        # call on the same frame skips the same blocks and draws the same weather
        # for the rest -- decompositions differencing two calls stay paired.
        skipped = self._blocks_without_context(df[target].to_numpy(), spans, "de-weathering")
        for s, e in spans:
            if (s, e) in skipped:
                for q in quantiles:
                    acc[q][s:e] = np.nan
                continue
            past = df.iloc[max(0, s - self.context_length) : s]
            future = df.iloc[s:e]
            hist = past[target].to_numpy()
            total = {q: np.zeros(e - s, dtype=np.float64) for q in quantiles}
            # Draws reach the pipeline batch_size at a time. Drawing them in the
            # same order as a per-sample loop keeps a given random_state on the
            # same weather; holding only one batch of resampled frames keeps
            # memory flat in n_samples.
            eff_samples = 1 if not met else n_samples
            for done in range(0, eff_samples, self.batch_size):
                items = []
                for _ in range(min(self.batch_size, eff_samples - done)):
                    if met:
                        idx = rng.integers(0, len(df), size=len(past) + len(future))
                        swap_past = past.copy()
                        swap_future = future.copy()
                        swap_past[met] = df[met].to_numpy()[idx[: len(past)]]
                        swap_future[met] = df[met].to_numpy()[idx[len(past) :]]
                        items.append((hist, swap_past, swap_future))
                    else:
                        items.append((hist, past, future))
                blocks = self._forecast_blocks(items, cols, e - s)
                for q in quantiles:
                    total[q] += blocks[:, i_q[q], :].sum(axis=0)
            for q in quantiles:
                acc[q][s:e] = total[q] / eff_samples

        out = pd.DataFrame({"observed": df[target].to_numpy()}, index=df.index)
        for q in quantiles:
            out[f"dew_p{int(q * 100)}"] = acc[q]
        if schema == "chronos":
            return out
        median = min(quantiles, key=lambda q: abs(q - 0.5))
        return to_normet_frame(
            out,
            point_col=f"dew_p{int(median * 100)}",
            quantile_cols={q: f"dew_p{int(q * 100)}" for q in quantiles},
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
        """In-context normalisation (ICN) -- the future-only analogue of :meth:`deweather`.

        ``deweather`` resamples weather from the observed record and intervenes on
        the past **and** the future; that configuration absorbs short emission
        events (the "past+future" cell of the 2x2 frame). ICN instead intervenes
        on the **future only** (D1) and draws the counterfactual weather from a
        configurable pool (D2), so a short event present in the observed past but
        absent from the counterfactual weather survives. The orchestration, design
        axes, meteorology pool and result container live in
        :mod:`normet.foundation.in_context`; this method is a thin delegate so the
        two normalisers share the same covariate resolution and (when no
        ``pipeline`` is supplied) the same zero-shot Chronos-2 weights.

        Parameters match :func:`normet.foundation.in_context.normalise_in_context`;
        ``design`` defaults to future-only intervention on record trajectories and
        ``pipeline`` defaults to the Chronos-2 adapter (loading the checkpoint on
        first use). Unit tests inject a torch-free fake pipeline, so this path is
        exercised in CI without a model.

        Returns
        -------
        normet.foundation.in_context.ICNResult
            Level and paired estimates plus the anchor / Monte-Carlo spread split.
        """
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

    def covariate_sensitivity(
        self,
        df: pd.DataFrame,
        target: str,
        anchor: pd.Timestamp | str,
        horizon: int | None = None,
        met_features: Sequence[str] | None = None,
        random_state: int | None = None,
    ) -> dict[str, float]:
        """Diagnose whether the forecast responds to meteorology at all.

        Re-runs one forecast with the future meteorology randomly permuted. A
        model that is really doing autoregression will return an almost
        unchanged median, in which case any "de-weathered" series it produces is
        meaningless. Reported as the mean absolute median shift, both absolute
        and as a percentage of the prediction mean.
        """
        rng = np.random.default_rng(random_state)
        anchor = pd.Timestamp(anchor)
        cols = self._resolve_covariates(df, target)
        met = (
            list(met_features)
            if met_features is not None
            else [c for c in cols if c not in _CALENDAR_ENCODERS]
        )
        horizon = int(horizon or self.prediction_length)

        past = df.loc[df.index < anchor].iloc[-self.context_length :]
        future = df.loc[df.index >= anchor].iloc[:horizon]
        i50 = self._q_index(0.5)

        shuffled = future.copy()
        for c in met:
            shuffled[c] = rng.permutation(future[c].to_numpy())
        hist = past[target].to_numpy()
        blocks = self._forecast_blocks(
            [(hist, past, future), (hist, past, shuffled)], cols, len(future)
        )
        base, alt = blocks[0][i50], blocks[1][i50]

        delta = np.abs(base - alt)
        denom = float(np.mean(np.abs(base))) or 1.0
        return {
            "mean_abs_shift": float(delta.mean()),
            "max_abs_shift": float(delta.max()),
            "pct_of_prediction": float(100.0 * delta.mean() / denom),
        }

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
    ) -> CounterfactualResult:
        """Business-as-usual projection across an intervention.

        The counterfactual is conditioned on pre-intervention history only and
        driven forward with the meteorology that actually occurred, so it answers
        "what would concentrations have been under the observed weather had the
        intervention not happened". Post-intervention observations are never fed
        back as context — doing so would leak the intervention into its own
        counterfactual — so long horizons either roll forward on the model's own
        median (``rollout="median"``) or use the model's native multi-patch /
        quantile-branching horizon rollout (``rollout="quantile"``).

        Before projecting, the same machinery is run on ``validation_hours`` of
        pre-intervention data held out from the context. The resulting
        ``pre_intervention_bias_pct`` is reported alongside the effect and bounds
        what size of effect is separable from counterfactual error.

        Parameters
        ----------
        intervention_date : str or Timestamp
            Start of the intervention. Choose it early enough to exclude
            anticipation effects; a pre-trend check on the hold-out is the way to
            confirm the cut is clean.
        quantiles : sequence of float, default ``(0.1, 0.5, 0.9)``
            The projection's levels: at least three, with the median 0.5 in
            them (the roll-forward walks on the median). The smallest and
            largest become ``counterfactual_p10`` / ``counterfactual_p90`` --
            the attribute names are the default's levels, so pass the default
            when those names are to be read literally.
        validation_hours : int, default 720
            Length of the pre-intervention hold-out (default 30 days).
        max_horizon : int, optional
            Truncate the projection after this many hours. Counterfactual skill
            decays with horizon; use this to keep claims inside the range where
            the hold-out shows the projection is trustworthy.
        calibrated : bool, default False
            Take the band through :func:`~normet.foundation.calibration.calibrate_quantiles`
            before projecting: the fit and its hold-out both end at
            ``intervention_date``, so the correction is measured under the same
            conditioning the projection is made under, and the placebo run goes
            through the same fit. The median -- and with it
            ``pre_intervention_bias_pct`` and the roll-forward itself -- is a
            centre quantity the correction never touches; what changes is the
            band (``counterfactual_p10`` / ``counterfactual_p90`` and
            ``fraction_outside_interval``). The fit rides along on the result
            (``calibration``) with its cross-validated coverage table, and a
            :class:`~normet.core.exceptions.CalibrationWarning` names the level it
            could not bring onto target.
        past_only_covariates : sequence of str, optional
            Historical covariates included only before ``intervention_date``.
            In ``rollout="median"``, post-intervention values are masked as NaN
            rather than fed back so future observations never leak into the BAU
            projection.
        rollout : {"median", "quantile"}, default "median"
            ``"median"`` steps block-by-block feeding the predicted median back
            as pseudo-history (unchanged default). ``"quantile"`` invokes
            the model's native multi-patch projection (and built-in quantile
            unrolling beyond ``model_prediction_length``) in one call, avoiding
            uncertainty collapse over multi-block horizons.
        """
        if rollout not in ("median", "quantile"):
            raise ValueError(f"rollout must be 'median' or 'quantile', got {rollout!r}")
        self._check_index(df.index)
        interv = pd.to_datetime(intervention_date)
        qs = tuple(sorted(float(q) for q in quantiles))
        if len(qs) < 3 or 0.5 not in qs:
            raise ValueError(
                "`quantiles` must name at least three levels with the median 0.5 "
                f"among them, e.g. (0.1, 0.5, 0.9); got {tuple(quantiles)!r}."
            )
        cols = (
            list(features)
            if features is not None
            else self._resolve_covariates(df, target, exclude=past_only_covariates or ())
        )
        past_only_cols = self._resolve_past_only_covariates(df, target, cols, past_only_covariates)

        pre = df.loc[df.index < interv]
        post = df.loc[df.index >= interv]
        if post.empty:
            raise ValueError("no post-intervention data after intervention_date")
        if len(pre) < self.context_length + validation_hours:
            raise ValueError(
                f"need at least {self.context_length + validation_hours} pre-intervention hours, got {len(pre)}"
            )
        if max_horizon is not None:
            post = post.iloc[: int(max_horizon)]

        # --- the calibration, when asked for: fit and hold-out both end at the
        # intervention, the same conditioning the projection is made under.
        calibration: QuantileCalibration | None = None
        if calibrated:
            cal_est: Any = self
            if past_only_covariates is not None:
                base_est = self

                class _PastOnlyAdapter:
                    def __init__(self, po: list[str]) -> None:
                        self._po = po
                        self.prediction_length = base_est.prediction_length
                        self.context_length = base_est.context_length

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

        # --- placebo: project the pre-intervention hold-out under identical rules
        val = pre.iloc[-validation_hours:]
        val_ctx = pre.iloc[:-validation_hours]
        if rollout == "quantile":
            val_p50 = self._project_native(
                val_ctx, val, target, cols, past_only_cols, {0.5: self._q_index(0.5)}, calibration
            )[0.5]
        else:
            val_p50 = self._roll_forward(
                val_ctx,
                val,
                target,
                cols,
                {0.5: self._q_index(0.5)},
                calibration,
                past_only_cols=past_only_cols,
            )[0.5]
        val_obs = val[target].to_numpy(dtype=float)
        ok = np.isfinite(val_obs)
        # The denominator is the level's magnitude: a negative-valued target
        # (temperature, an anomaly, a flux) otherwise made a near-perfect
        # placebo read as millions of per cent of bias.
        bias_pct = (
            float(100.0 * np.mean(val_p50[ok] - val_obs[ok]) / max(abs(np.mean(val_obs[ok])), 1e-6))
            if ok.any()
            else float("nan")
        )

        # --- the counterfactual itself
        i_q = {q: self._q_index(q) for q in qs}
        if rollout == "quantile":
            proj = self._project_native(pre, post, target, cols, past_only_cols, i_q, calibration)
        else:
            proj = self._roll_forward(
                pre, post, target, cols, i_q, calibration, past_only_cols=past_only_cols
            )

        p50 = pd.Series(proj[0.5], index=post.index)
        p10 = pd.Series(proj[qs[0]], index=post.index)
        p90 = pd.Series(proj[qs[-1]], index=post.index)

        obs_post = post[target]
        impact = obs_post - p50
        impact_pct = 100.0 * impact / p50.where(p50.abs() > 1e-6)

        mean_obs = float(np.nanmean(obs_post))
        mean_bau = float(np.nanmean(p50))
        outside = float(np.nanmean((obs_post < p10) | (obs_post > p90)))

        summary = {
            "intervention_date": str(interv),
            "post_intervention_hours": int(len(post)),
            "mean_observed": round(mean_obs, 3),
            "mean_counterfactual_bau": round(mean_bau, 3),
            "net_impact": round(mean_obs - mean_bau, 3),
            "net_impact_pct": round(100.0 * (mean_obs - mean_bau) / max(abs(mean_bau), 1e-6), 3),
            "pre_intervention_bias_pct": round(bias_pct, 3),
            "fraction_outside_interval": round(outside, 3),
            "validation_hours": int(validation_hours),
        }
        if rollout != "median":
            summary["rollout"] = rollout
        if calibration is not None:
            summary["calibrated"] = True
            summary["calibration"] = str(calibration)
        log.info(
            "counterfactual %s: effect %.2f%% against a pre-intervention bias of %.2f%%",
            interv.date(),
            summary["net_impact_pct"],
            bias_pct,
        )

        return CounterfactualResult(
            observed=df[target],
            counterfactual_p50=p50,
            counterfactual_p10=p10,
            counterfactual_p90=p90,
            absolute_impact_p50=impact,
            relative_impact_pct_p50=impact_pct,
            pre_intervention_bias_pct=bias_pct,
            summary=summary,
            calibration=calibration,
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
        """Joint multivariate counterfactual BAU projection across correlated species.

        Stacks ``targets`` as a 2-D ``(n_variates, T)`` history so the model
        attends across species via group self-attention while projecting across
        ``intervention_date`` conditioned on shared weather and optional
        pre-cutoff ``past_only_covariates``. Returns one :class:`CounterfactualResult`
        per target.
        """
        target_list = list(targets)
        if len(target_list) < 2:
            raise ValueError(
                "counterfactual_multivariate needs at least two targets; "
                "use counterfactual() for a single series"
            )
        missing = [t for t in target_list if t not in df.columns]
        if missing:
            raise KeyError(f"target columns absent from frame: {missing}")
        if rollout not in ("median", "quantile"):
            raise ValueError(f"rollout must be 'median' or 'quantile', got {rollout!r}")
        self._check_index(df.index)
        interv = pd.to_datetime(intervention_date)
        qs = tuple(sorted(float(q) for q in quantiles))
        if len(qs) < 3 or 0.5 not in qs:
            raise ValueError(
                "`quantiles` must name at least three levels with the median 0.5 "
                f"among them, e.g. (0.1, 0.5, 0.9); got {tuple(quantiles)!r}."
            )

        cols = (
            list(features)
            if features is not None
            else self._resolve_covariates(df, target_list, exclude=past_only_covariates or ())
        )
        past_only_cols = self._resolve_past_only_covariates(
            df, target_list, cols, past_only_covariates
        )

        pre = df.loc[df.index < interv]
        post = df.loc[df.index >= interv]
        if post.empty:
            raise ValueError("no post-intervention data after intervention_date")
        if len(pre) < self.context_length + validation_hours:
            raise ValueError(
                f"need at least {self.context_length + validation_hours} pre-intervention hours, got {len(pre)}"
            )
        if max_horizon is not None:
            post = post.iloc[: int(max_horizon)]

        val = pre.iloc[-validation_hours:]
        val_ctx = pre.iloc[:-validation_hours]
        i50 = self._q_index(0.5)
        if rollout == "quantile":
            val_p50_list = self._project_native_multivariate(
                val_ctx, val, target_list, cols, past_only_cols, {0.5: i50}
            )
        else:
            val_p50_list = self._roll_forward_multivariate(
                val_ctx, val, target_list, cols, {0.5: i50}, past_only_cols=past_only_cols
            )

        i_q = {q: self._q_index(q) for q in qs}
        if rollout == "quantile":
            proj_list = self._project_native_multivariate(
                pre, post, target_list, cols, past_only_cols, i_q
            )
        else:
            proj_list = self._roll_forward_multivariate(
                pre, post, target_list, cols, i_q, past_only_cols=past_only_cols
            )

        results: dict[str, CounterfactualResult] = {}
        for idx_t, tgt in enumerate(target_list):
            val_obs = val[tgt].to_numpy(dtype=float)
            ok = np.isfinite(val_obs)
            val_p50 = val_p50_list[idx_t][0.5]
            bias_pct = (
                float(
                    100.0
                    * np.mean(val_p50[ok] - val_obs[ok])
                    / max(abs(np.mean(val_obs[ok])), 1e-6)
                )
                if ok.any()
                else float("nan")
            )

            proj = proj_list[idx_t]
            p50 = pd.Series(proj[0.5], index=post.index)
            p10 = pd.Series(proj[qs[0]], index=post.index)
            p90 = pd.Series(proj[qs[-1]], index=post.index)
            obs_post = post[tgt]
            impact = obs_post - p50
            impact_pct = 100.0 * impact / p50.where(p50.abs() > 1e-6)

            mean_obs = float(np.nanmean(obs_post))
            mean_bau = float(np.nanmean(p50))
            outside = float(np.nanmean((obs_post < p10) | (obs_post > p90)))
            summary = {
                "intervention_date": str(interv),
                "post_intervention_hours": int(len(post)),
                "mean_observed": round(mean_obs, 3),
                "mean_counterfactual_bau": round(mean_bau, 3),
                "net_impact": round(mean_obs - mean_bau, 3),
                "net_impact_pct": round(
                    100.0 * (mean_obs - mean_bau) / max(abs(mean_bau), 1e-6), 3
                ),
                "pre_intervention_bias_pct": round(bias_pct, 3),
                "fraction_outside_interval": round(outside, 3),
                "validation_hours": int(validation_hours),
                "rollout": rollout,
                "multivariate_targets": list(target_list),
            }
            results[tgt] = CounterfactualResult(
                observed=df[tgt],
                counterfactual_p50=p50,
                counterfactual_p10=p10,
                counterfactual_p90=p90,
                absolute_impact_p50=impact,
                relative_impact_pct_p50=impact_pct,
                pre_intervention_bias_pct=bias_pct,
                summary=summary,
            )
        return results

    def _project_native_multivariate(
        self,
        context: pd.DataFrame,
        horizon_frame: pd.DataFrame,
        targets: Sequence[str],
        cols: Sequence[str],
        past_only_cols: Sequence[str],
        q_index: dict[float, int],
    ) -> list[dict[float, np.ndarray]]:
        """Joint native multi-patch / quantile-unrolled projection for several targets."""
        self._check_index(context.index)
        self._check_index(horizon_frame.index)
        past = context.iloc[-self.context_length :]
        stacked = np.stack([past[t].to_numpy(dtype=np.float32) for t in targets])
        for row in stacked:
            self._check_context(row)
        item = self._make_input(stacked, past, horizon_frame, cols, past_only_cols=past_only_cols)
        raw = self._predict_raw([item], len(horizon_frame), limit_prediction_length=False)
        if len(raw) != 1:
            raise RuntimeError(f"pipeline returned {len(raw)} forecasts for 1 input")
        block = np.asarray(raw[0], dtype=float)
        if block.shape[0] != len(targets):
            raise RuntimeError(
                f"pipeline returned {block.shape[0]} variates for {len(targets)} targets"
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
        """Block-by-block joint rollout feeding multi-target medians back together."""
        self._check_index(context.index)
        self._check_index(horizon_frame.index)
        hist = np.stack([context[t].to_numpy(dtype=np.float32) for t in targets])
        all_cov_cols = [*cols, *past_only_cols]
        cov_hist = context[all_cov_cols].copy()
        for c in past_only_cols:
            if not _is_categorical(cov_hist[c]):
                cov_hist[c] = cov_hist[c].astype(np.float32)
        out = [{q: np.zeros(len(horizon_frame)) for q in q_index} for _ in targets]

        step = self.prediction_length
        i50 = self._q_index(0.5)
        for s in range(0, len(horizon_frame), step):
            e = min(s + step, len(horizon_frame))
            future = horizon_frame.iloc[s:e]
            past_cov = cov_hist.iloc[-self.context_length :]
            sub_hist = hist[:, -self.context_length :]
            for row in sub_hist:
                self._check_context(row)
            item = self._make_input(sub_hist, past_cov, future, cols, past_only_cols=past_only_cols)
            raw = self._predict_raw([item], len(future))
            if len(raw) != 1:
                raise RuntimeError(f"pipeline returned {len(raw)} forecasts for 1 input")
            block = np.asarray(raw[0], dtype=float)
            if block.shape[0] != len(targets):
                raise RuntimeError(
                    f"pipeline returned {block.shape[0]} variates for {len(targets)} targets"
                )
            for i in range(len(targets)):
                for q, qi in q_index.items():
                    out[i][q][s:e] = block[i, qi]
            step_med = np.asarray(block[:, i50, :], dtype=np.float32)
            hist = np.concatenate([hist, step_med], axis=1)
            if past_only_cols:
                step_cov = pd.DataFrame(index=future.index)
                for c in cols:
                    step_cov[c] = future[c]
                for c in past_only_cols:
                    if _is_categorical(cov_hist[c]):
                        step_cov[c] = pd.Series(
                            [None] * len(future), index=future.index, dtype=object
                        )
                    else:
                        step_cov[c] = np.full(len(future), np.nan, dtype=np.float32)
                cov_hist = pd.concat([cov_hist, step_cov[all_cov_cols]])
            else:
                cov_hist = pd.concat([cov_hist, future[list(cols)]])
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
        """Project across ``horizon_frame`` in one Chronos call.

        Uses the model's native multi-patch horizon (up to 1024 steps in one
        forward pass) and its built-in 9-path quantile-branching unroller beyond
        that, avoiding the uncertainty collapse caused by rolling forward only
        the median point forecast.
        """
        self._check_index(context.index)
        self._check_index(horizon_frame.index)
        past = context.iloc[-self.context_length :]
        hist = past[target].to_numpy(dtype=np.float32)
        self._check_context(hist)
        item = self._make_input(hist, past, horizon_frame, cols, past_only_cols=past_only_cols)
        raw = self._predict_raw([item], len(horizon_frame), limit_prediction_length=False)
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
        """Project across ``horizon_frame`` without ever seeing its observations.

        Blocks longer than :attr:`prediction_length` are rolled forward on the
        model's own median, which is what makes the projection independent of the
        post-intervention record — and also why its error compounds with horizon.

        ``calibration`` takes each raw block's band through the fitted
        correction before the rows are read; the roll-forward feedback is the
        median row, which the correction never touches, so a calibrated run
        walks the identical median trajectory and differs only in its band.
        """
        self._check_index(context.index)
        self._check_index(horizon_frame.index)
        hist = context[target].to_numpy(dtype=np.float32)
        all_cov_cols = [*cols, *past_only_cols]
        cov_hist = context[all_cov_cols].copy()
        for c in past_only_cols:
            if not _is_categorical(cov_hist[c]):
                cov_hist[c] = cov_hist[c].astype(np.float32)
        out = {q: np.zeros(len(horizon_frame)) for q in q_index}

        step = self.prediction_length
        for s in range(0, len(horizon_frame), step):
            e = min(s + step, len(horizon_frame))
            future = horizon_frame.iloc[s:e]
            past_cov = cov_hist.iloc[-self.context_length :]
            block = self._forecast_block(
                hist[-self.context_length :],
                past_cov,
                future,
                cols,
                past_only_cols=past_only_cols,
            )
            if calibration is not None:
                block = calibration.rescale_block(block, self._q_index)
            for q, qi in q_index.items():
                out[q][s:e] = block[qi]
            # roll the model's own median forward as pseudo-history; mask any
            # past-only columns as missing so post-intervention values never leak.
            hist = np.concatenate([hist, block[q_index[0.5]].astype(np.float32)])
            if past_only_cols:
                step_cov = future[list(cols)].copy()
                for c in past_only_cols:
                    if _is_categorical(cov_hist[c]):
                        step_cov[c] = pd.Series(
                            [None] * len(future), index=future.index, dtype=object
                        )
                    else:
                        step_cov[c] = np.full(len(future), np.nan, dtype=np.float32)
                cov_hist = pd.concat([cov_hist, step_cov[all_cov_cols]])
            else:
                cov_hist = pd.concat([cov_hist, future[list(cols)]])
        return out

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
        )


#: Name kept for callers written before the Chronos-3 family existed. The class
#: now serves both families; ``model_name`` selects the checkpoint.
Chronos2Estimator = ChronosEstimator
