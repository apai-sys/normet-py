"""Chronos backend plumbing for the main window.

The AutoML backends (flaml, lightgbm) *train* a model and then hand it to
:func:`normet.normalise`. Chronos is zero-shot: there is nothing to fit, no
train/test split, no hyperparameter budget and no feature importance, and the
de-weathering runs through :meth:`ChronosEstimator.deweather` rather than
:func:`normet.normalise`. Rather than bend either side, the window branches on
the backend and calls into here.

Everything in this module is import-safe without the ``foundation`` extra:
:func:`chronos_availability` reports whether the extra is present so the window
can grey the option out instead of raising when it is picked.
"""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
from typing import Any

import pandas as pd

log = logging.getLogger(__name__)

#: Value shown in the backend combo box. Model-agnostic; the checkpoint is the
#: estimator's ``model_name`` (Chronos-3-small by default).
BACKEND = "chronos"


def normalize_backend(value: object) -> str:
    """Map a historical zero-shot backend spelling onto :data:`BACKEND`.

    Sessions and scripts written before the rename carry ``"chronos-2"``, and
    ``"chronos-3"`` was the natural spelling users tried. The combo box only
    holds the canonical value, and ``setCurrentText`` with an absent item
    silently does nothing, so restoring one of those would otherwise leave the
    previous backend selected.
    """
    name = str(value or "").strip().lower()
    if name in (BACKEND, "chronos-2", "chronos-3"):
        return BACKEND
    return str(value)


def finetune_checkpoint() -> str:
    """The checkpoint fine-tuning adapts unless the page names another one."""
    from normet.foundation import FINETUNE_MODEL

    return FINETUNE_MODEL


#: Quantile levels requested from the model when the "quantiles" box is ticked.
#: Chronos-2 emits 21 levels natively, Chronos-3 103, and the estimator picks
#: the nearest to each of these.
QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)

#: Monte-Carlo resamples of the meteorology per de-weathering block.
#:
#: :meth:`ChronosEstimator.deweather` defaults to 20, which is the wrong order
#: of magnitude behind a GUI: every sample is a full 2048-context forward pass,
#: so a 150-day hourly record (10 blocks) costs 200 of them -- close to two
#: hours on CPU, with no progress to show for it. Eight keeps the expectation
#: over weather stable enough to plot at roughly a third of that. The window
#: exposes this through the existing "Samples" spin box, so anyone with a GPU
#: or the patience for a tighter estimate can raise it.
DEFAULT_SAMPLES = 8


def chronos_availability() -> tuple[bool, str]:
    """Return ``(available, reason)`` for the Chronos backend."""
    missing = [p for p in ("chronos", "torch") if importlib.util.find_spec(p) is None]
    if missing:
        return False, (
            f"Chronos needs the 'foundation' extra ({', '.join(missing)} not installed).\n"
            "Install with:  pip install normet[foundation]"
        )
    return True, ""


def to_indexed_frame(df_prep: pd.DataFrame) -> pd.DataFrame:
    """Re-exported from :mod:`normet.foundation` so the window has one import site."""
    from normet.foundation import to_indexed_frame as _to_indexed_frame

    return _to_indexed_frame(df_prep)


def load_estimator(
    df_raw: pd.DataFrame,
    target: str,
    covariates: list[str],
    met_features: list[str],
    device: str | None = None,
) -> tuple[pd.DataFrame, Any]:
    """Prepare the data and bring up a Chronos estimator. Runs on a worker thread.

    Downloads roughly 500 MB of weights the first time a checkpoint is used,
    which is the reason this must not run on the GUI thread.
    """
    from normet import prepare_data
    from normet.foundation import ChronosEstimator

    df_prep = prepare_data(df_raw, target, covariates, split_method="random")

    estimator = ChronosEstimator(met_covariates=met_features, device=device)
    log.info("Loading Chronos checkpoint %s ...", estimator.model_name)
    estimator._load_pipeline()
    log.info(
        "Chronos ready on %s (context %d h, horizon %d h, %d native quantile levels)",
        estimator.device,
        estimator.context_length,
        estimator.prediction_length,
        len(estimator.quantile_levels),
    )

    # Fail here, at "Load model", rather than deep inside the de-weathering run.
    indexed = to_indexed_frame(df_prep)
    estimator._check_index(indexed.index)

    return df_prep, estimator


def sensitivity(estimator: Any, df_prep: pd.DataFrame, met_features: list[str]) -> dict[str, float]:
    """Run the covariate-sensitivity diagnostic over the most recent horizon.

    This is the honest quality check for a zero-shot de-weathering: if the
    forecast barely moves when the future meteorology is shuffled, the model is
    autoregressing and the "normalised" series it produces means nothing. It
    stands in for the parity plot and feature importances the AutoML backends
    show, neither of which exists here.
    """
    indexed = to_indexed_frame(df_prep)
    horizon = estimator.prediction_length
    if len(indexed) <= estimator.context_length + horizon:
        raise ValueError(
            f"need more than {estimator.context_length + horizon} rows to run the "
            f"diagnostic (have {len(indexed)}); shorten the context or load a longer record"
        )
    anchor = indexed.index[-horizon]
    return estimator.covariate_sensitivity(
        indexed, "value", anchor=anchor, horizon=horizon, met_features=met_features, random_state=0
    )


def deweather(
    estimator: Any,
    df_prep: pd.DataFrame,
    met_features: list[str],
    with_quantiles: bool,
    n_samples: int = DEFAULT_SAMPLES,
    *,
    method: str = "deweather",
    estimate: str = "level",
    log_transform: bool = False,
    surprise_tau: float = 0.0,
    save_bank: str | Path | None = None,
    bank_path: str | Path | None = None,
    paired_mode: str = "auto",
    point_estimate: str = "median",
    debias: bool = False,
) -> pd.DataFrame:
    """De-weather on normet's schema so the existing plot and report paths apply.

    ``n_samples`` is the dominant cost here -- see :data:`DEFAULT_SAMPLES`.
    ``method="icn"`` routes through In-Context Normalisation (ICN-v1) and
    supports ``estimate="level"|"paired"``, ``log_transform=True`` and
    ``surprise_tau > 0`` (anchor-error gating). ``paired_mode`` /
    ``point_estimate`` reach :class:`ICNDesign` as overrides of the frozen v1
    preset, so ``"auto"`` / ``"median"`` keep the frozen design's own
    resolution. ``debias=True`` applies :func:`debias_icn_residuals` to the
    result before it is reshaped: an out-of-fold residual corrector is fitted
    on the factual residuals and the action contrast it finds is removed from
    ``level`` / ``paired`` / ``factual`` -- a CPU pass, no second model run.
    ``save_bank`` writes the raw
    draws of that run; ``bank_path`` re-aggregates such a file instead of
    running the model (GPU once, CPU afterwards). On the bank path a
    ``surprise_tau > 0`` re-weights the stored draws; 0 keeps the bank's own.
    """
    indexed = to_indexed_frame(df_prep)
    quantiles = QUANTILES if with_quantiles else (0.5,)
    method_norm = str(method).lower()
    if (save_bank is not None or bank_path is not None) and method_norm != "icn":
        raise ValueError("save_bank/bank_path require method='icn'")
    if method_norm == "icn":
        estimate_norm = str(estimate).lower()
        if estimate_norm not in ("level", "paired"):
            raise ValueError(f"estimate must be 'level' or 'paired', got {estimate!r}")
        from normet.foundation import ICNDesign, add_calendar_covariates

        bh = int(estimator.prediction_length)
        design = ICNDesign.v1(
            context_length=int(estimator.context_length),
            block_h=bh,
            stride=max(1, bh // 2),
            n_resamples=int(n_samples),
            seed=0,
            log_transform=bool(log_transform),
            surprise_tau=float(surprise_tau),
            paired_mode=str(paired_mode),
            point_estimate=str(point_estimate),
        )
        df_icn = add_calendar_covariates(indexed)
        if bank_path is not None and str(bank_path):
            from normet.foundation import ICNDrawBank

            # The bank stores the draws, not the aggregate: the spin box must
            # re-weight them here. 0 keeps the bank's stored surprise_tau
            # (the spin shows its default, not the bank's design).
            tau = float(surprise_tau)
            res = ICNDrawBank.load(bank_path).aggregate(
                schema="normet", surprise_tau=tau if tau > 0.0 else None
            )
        elif save_bank is not None and str(save_bank):
            from normet.foundation import build_icn_draw_bank

            bank = build_icn_draw_bank(
                estimator,
                df_icn,
                "value",
                design=design,
                met_features=met_features,
                schema="normet",
                quantiles=quantiles,
            )
            bank.save(Path(save_bank))
            res = bank.aggregate(schema="normet")
        else:
            res = estimator.normalise_in_context(
                df_icn,
                "value",
                design=design,
                met_features=met_features,
                quantiles=quantiles,
            )
        if debias:
            from normet.foundation import debias_icn_residuals

            res = debias_icn_residuals(res, df_icn, met_cols=list(met_features))
        out = res.to_normet_frame(estimate=estimate_norm)
        out.index.name = "date"
        return out
    if method_norm != "deweather":
        raise ValueError(f"method must be 'deweather' or 'icn', got {method!r}")

    out = estimator.deweather(
        indexed,
        "value",
        met_features=met_features,
        n_samples=n_samples,
        quantiles=quantiles,
        random_state=0,
        schema="normet",
    )
    out.index.name = "date"
    return out


def save_estimator(estimator: Any, path: str | Path) -> Path:
    """Persist a loaded or fine-tuned Chronos estimator directory for GUI sessions."""
    return Path(estimator.save(path))


def load_saved_estimator(path: str | Path, device: str | None = None) -> Any:
    """Reload a saved Chronos checkpoint or LoRA adapter directory."""
    from normet.foundation import ChronosEstimator

    return ChronosEstimator.load(path, device=device)


def load_saved_session(
    df_raw: pd.DataFrame,
    target: str,
    covariates: list[str],
    path: str | Path,
    device: str | None = None,
) -> tuple[pd.DataFrame, Any]:
    """Prepare *df_raw* and reload a saved Chronos checkpoint/LoRA folder."""
    from normet import prepare_data

    from ._constants import TIME_VARS

    df_prep = prepare_data(df_raw, target, covariates, split_method="random")
    estimator = load_saved_estimator(path, device=device)
    if not getattr(estimator, "met_covariates", None):
        estimator.met_covariates = [c for c in covariates if c not in TIME_VARS]
    indexed = to_indexed_frame(df_prep)
    estimator._check_index(indexed.index)
    return df_prep, estimator


def verdict_for(shift: dict[str, float]) -> tuple[str, str]:
    """Traffic-light verdict from the covariate-sensitivity numbers."""
    pct = shift["pct_of_prediction"]
    if pct >= 5.0:
        return (
            "ok",
            f"Meteorology drives the forecast — shuffling it moves the median by "
            f"{shift['mean_abs_shift']:.2f} ({pct:.1f}% of the prediction). "
            "De-weathering is meaningful here.",
        )
    if pct >= 1.0:
        return (
            "warn",
            f"Weak meteorological response — shuffling the weather moves the median by only "
            f"{shift['mean_abs_shift']:.2f} ({pct:.1f}%). The normalised series is mostly "
            "carried by the target's own history; treat it cautiously.",
        )
    return (
        "error",
        f"No meteorological response — shuffling the weather changes the median by "
        f"{shift['mean_abs_shift']:.3f} ({pct:.2f}%). The model is autoregressing, so a "
        "'de-weathered' series from it would be meaningless. Check the met columns.",
    )


def finetune(
    estimator: Any,
    df_prep: pd.DataFrame,
    mode: str,
    num_steps: int,
    model_name: str | None = None,
) -> Any:
    """Adapt the checkpoint to this site's record; a new estimator. Runs on a worker thread.

    ``Chronos3Pipeline.fit`` is not implemented, so ``model_name`` defaults to
    ``amazon/chronos-2`` even when the loaded de-weathering checkpoint is
    Chronos-3-small; the returned estimator runs the Chronos-2 fine-tune. Pass
    another Chronos-2 checkpoint id to adapt a different base. Upstream saves a
    full copy of the tuned model (about 500 MB) under the current folder unless
    told where; here that copy goes to a temporary folder and is deleted, the
    tuned weights living in the estimator returned, for the session.
    """
    import tempfile

    indexed = to_indexed_frame(df_prep)
    # Only name the checkpoint when asked: an estimator or stand-in whose
    # finetune predates model_name keeps working with the four-argument call.
    extra = {"model_name": model_name} if model_name else {}
    with tempfile.TemporaryDirectory(prefix="normet-finetune-") as out:
        return estimator.finetune(
            indexed,
            "value",
            mode=mode,
            num_steps=num_steps,
            output_dir=out,
            **extra,
        )


def can_lora() -> bool:
    """Whether LoRA fine-tuning is installed (``peft``); full fine-tuning needs only torch."""
    import importlib.util

    return importlib.util.find_spec("peft") is not None


def donor_similarity(
    df: pd.DataFrame,
    date_col: str,
    unit_col: str,
    outcome_col: str,
    treated: str,
    cutoff: str,
    device: str | None = None,
) -> pd.DataFrame:
    """Every other unit ranked by how its series behaves like the treated unit's,
    from Chronos embeddings of the record before *cutoff* alone. Runs on a worker.

    The post-intervention record is left out on purpose: a donor chosen for
    resembling the treated unit after the intervention would carry the effect
    into the counterfactual. Similarity is the cosine of the two 768-D
    embeddings (:func:`normet.embed_multisite`): how alike the dynamics are,
    not the levels -- a donor is still weighted by the synthetic control fit.
    """
    import numpy as np

    from normet import embed_multisite

    d = df[[date_col, unit_col, outcome_col]].copy()
    d[date_col] = pd.to_datetime(d[date_col])
    d[unit_col] = d[unit_col].astype(str)
    pre = d[d[date_col] < pd.Timestamp(cutoff)]
    n = int(pre[date_col].nunique())
    if n < 8:
        raise ValueError(f"only {n} time points before the cutoff: too short to compare units by")
    if treated not in set(pre[unit_col]):
        raise ValueError(f"the treated unit {treated!r} has no data before the cutoff")
    # The context is the pre-period's own length, so a short weekly or monthly
    # panel is not judged as mostly missing against a 2048-point window.
    vecs = embed_multisite(
        pre, unit_col, outcome_col, date_col=date_col, context_length=min(2048, n), device=device
    )
    t = np.asarray(vecs[treated], dtype=float)
    rows = []
    for unit, v in vecs.items():
        if unit == treated:
            continue
        v = np.asarray(v, dtype=float)
        rows.append((unit, float(t @ v / (np.linalg.norm(t) * np.linalg.norm(v)))))
    out = pd.DataFrame(rows, columns=[unit_col, "similarity"])
    return out.sort_values("similarity", ascending=False).reset_index(drop=True)
