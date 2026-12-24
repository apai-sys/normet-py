"""Chronos foundation-model backend plumbing for the main window and SCM Studio."""

from __future__ import annotations

import importlib.util
import logging
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

log = logging.getLogger(__name__)
BACKEND, QUANTILES, DEFAULT_SAMPLES = "chronos", (0.1, 0.25, 0.5, 0.75, 0.9), 8


def normalize_backend(value: object) -> str:
    """Map legacy Chronos backend spellings onto ``"chronos"``."""
    return (
        BACKEND
        if str(value or "").strip().lower() in (BACKEND, "chronos-2", "chronos-3")
        else str(value)
    )


def finetune_checkpoint() -> str:
    from normet.foundation import FINETUNE_MODEL

    return FINETUNE_MODEL


def chronos_availability() -> tuple[bool, str]:
    """Return ``(available, reason)`` for the optional foundation extra."""
    if missing := [p for p in ("chronos", "torch") if importlib.util.find_spec(p) is None]:
        return (
            False,
            f"Chronos needs the 'foundation' extra ({', '.join(missing)} not installed).\nInstall with:  pip install normet[foundation]",
        )
    return True, ""


def to_indexed_frame(df_prep: pd.DataFrame) -> pd.DataFrame:
    from normet.foundation import to_indexed_frame as _to_indexed_frame

    return _to_indexed_frame(df_prep)


def is_chronos_model(model: Any) -> bool:
    """Whether *model* is a Chronos estimator rather than a fitted flaml or lightgbm model."""
    return hasattr(model, "context_length")


def load_estimator(
    df_raw: pd.DataFrame,
    target: str,
    covariates: list[str],
    met_features: list[str],
    device: str | None = None,
) -> tuple[pd.DataFrame, Any]:
    """Prepare *df_raw* and load a Chronos estimator on a worker thread."""
    from normet import prepare_data
    from normet.foundation import ChronosEstimator

    df_prep = prepare_data(df_raw, target, covariates, split_method="random")
    est = ChronosEstimator(met_covariates=met_features, device=device)
    log.info("Loading Chronos checkpoint %s ...", est.model_name)
    est._load_pipeline()
    log.info(
        "Chronos ready on %s (context %d h, horizon %d h, %d native quantile levels)",
        est.device,
        est.context_length,
        est.prediction_length,
        len(est.quantile_levels),
    )
    est._check_index(to_indexed_frame(df_prep).index)
    return df_prep, est


def sensitivity(estimator: Any, df_prep: pd.DataFrame, met_features: list[str]) -> dict[str, float]:
    """Run covariate-sensitivity diagnostic over the most recent horizon."""
    indexed, horizon = to_indexed_frame(df_prep), estimator.prediction_length
    if len(indexed) <= estimator.context_length + horizon:
        raise ValueError(
            f"need more than {estimator.context_length + horizon} rows to run the diagnostic (have {len(indexed)}); shorten the context or load a longer record"
        )
    return estimator.covariate_sensitivity(
        indexed,
        "value",
        anchor=indexed.index[-horizon],
        horizon=horizon,
        met_features=met_features,
        random_state=0,
    )


def _check_bank(bank: Any, observed: pd.Series, path: str | Path) -> None:
    """Refuse a draw bank made from another record than the one the window holds."""
    import numpy as np

    same = len(bank.index) == len(observed) and bool(
        (pd.DatetimeIndex(bank.index) == pd.DatetimeIndex(observed.index)).all()
    )
    if not same or not np.allclose(
        np.asarray(bank.observed, dtype=float),
        observed.to_numpy(dtype=float),
        rtol=1e-6,
        equal_nan=True,
    ):
        raise ValueError(
            f"the draw bank {Path(path).name} was made from another record (its times or its target's values differ from the table's): load the table it was made from, or run the normalisation again"
        )


def deweather(
    estimator: Any,
    df_prep: pd.DataFrame,
    met_features: list[str],
    with_quantiles: bool,
    n_samples: int = DEFAULT_SAMPLES,
    *,
    method: str = "icn",
    estimate: str = "level",
    log_transform: bool = False,
    surprise_tau: float = 0.0,
    save_bank: str | Path | None = None,
    bank_path: str | Path | None = None,
    paired_mode: str = "auto",
    point_estimate: str = "median",
    debias: bool = False,
    resample_df: pd.DataFrame | None = None,
    task_mode: str = "historical_deweather",
    freeze_at: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """De-weather via Chronos rolling deweathering or In-Context Normalisation (ICN)."""
    from normet.foundation import (
        MetPool,
        add_calendar_covariates,
        resolve_chronos_run_spec,
    )

    indexed, quantiles = to_indexed_frame(df_prep), (QUANTILES if with_quantiles else (0.5,))
    method_norm = str(method).lower()
    if (save_bank is not None or bank_path is not None) and method_norm != "icn":
        raise ValueError("save_bank/bank_path require method='icn'")
    if method_norm not in ("deweather", "icn"):
        raise ValueError(f"method must be 'deweather' or 'icn', got {method!r}")

    mcfg: dict[str, Any] = {}
    if method_norm == "icn":
        bh = int(estimator.prediction_length)
        mcfg = {
            "context_length": int(estimator.context_length),
            "block_h": bh,
            "stride": max(1, bh // 2),
            "surprise_tau": float(surprise_tau),
            "paired_mode": str(paired_mode),
            "point_estimate": str(point_estimate),
        }
    spec, _ = resolve_chronos_run_spec(
        method=method_norm,
        task_mode=task_mode,
        estimate=estimate,
        model_config=mcfg,
        covariates=met_features,
        variables_resample=met_features,
        n_samples=int(n_samples),
        seed=0,
        log_transform=bool(log_transform),
        quantiles=quantiles,
        resample_df=resample_df,
        estimator=estimator,
        freeze_at=freeze_at,
        debias=debias if method_norm == "icn" else False,
    )

    if spec.method == "icn":
        df_icn = add_calendar_covariates(indexed)
        pool_arg = (
            MetPool.from_frame(to_indexed_frame(resample_df), met_features)
            if resample_df is not None
            else None
        )
        if bank_path is not None and str(bank_path):
            from normet.foundation import ICNDrawBank

            tau = float(surprise_tau)
            bank = ICNDrawBank.load(bank_path)
            _check_bank(bank, indexed["value"], bank_path)
            res = bank.aggregate(schema="normet", surprise_tau=tau if tau > 0.0 else None)
        elif save_bank is not None and str(save_bank):
            from normet.foundation import build_icn_draw_bank

            bank = build_icn_draw_bank(
                estimator,
                df_icn,
                "value",
                design=spec.design,
                met_features=met_features,
                schema="normet",
                pool=pool_arg,
                quantiles=spec.quantiles,
            )
            res = bank.aggregate(schema="normet")
            bank.save(
                Path(save_bank),
                metadata={
                    "chronos_run_spec": spec.to_manifest_dict(
                        estimator=estimator,
                        target="value",
                        diagnostics=res.diagnostics,
                        pool_frame=pool_arg.df if pool_arg is not None else None,
                        calendar_added=True,
                    )
                },
            )
        else:
            res = estimator.normalise_in_context(
                df_icn,
                "value",
                design=spec.design,
                met_features=met_features,
                pool=pool_arg,
                quantiles=spec.quantiles,
            )
        if spec.debias:
            from normet.foundation import debias_icn_residuals

            res = debias_icn_residuals(res, df_icn, met_cols=list(met_features), pool=pool_arg)
        out = res.to_normet_frame(estimate=spec.estimate)
        diags = getattr(res, "diagnostics", None)
        if diags is not None:
            out.attrs["icn_diagnostics"] = diags
        out.attrs["chronos_run_spec"] = spec.to_manifest_dict(
            estimator=estimator,
            target="value",
            diagnostics=diags,
            pool_frame=pool_arg.df if pool_arg is not None else None,
            calendar_added=True,
        )
    else:
        out = estimator.deweather(
            indexed,
            "value",
            met_features=met_features,
            n_samples=spec.n_samples,
            quantiles=spec.quantiles or quantiles,
            random_state=0,
            schema="normet",
            head=spec.head,
            point_estimate=spec.point_estimate,
            burn_in=spec.burn_in,
            min_context=spec.min_context,
        )
        out.attrs["chronos_run_spec"] = spec.to_manifest_dict(
            estimator=estimator, target="value", calendar_added=False
        )
    out.index.name = "date"
    return out


def save_estimator(estimator: Any, path: str | Path) -> Path:
    return Path(estimator.save(path))


def load_saved_estimator(path: str | Path, device: str | None = None) -> Any:
    from normet.foundation import ChronosEstimator

    return ChronosEstimator.load(path, device=device)


def load_saved_session(
    df_raw: pd.DataFrame,
    target: str,
    covariates: list[str],
    path: str | Path,
    device: str | None = None,
) -> tuple[pd.DataFrame, Any]:
    from normet import prepare_data

    from ._constants import TIME_VARS

    df_prep = prepare_data(df_raw, target, covariates, split_method="random")
    est = load_saved_estimator(path, device=device)
    if not getattr(est, "met_covariates", None):
        est.met_covariates = [c for c in covariates if c not in TIME_VARS]
    est._check_index(to_indexed_frame(df_prep).index)
    return df_prep, est


def verdict_for(shift: dict[str, float]) -> tuple[str, str]:
    pct, mag = shift["pct_of_prediction"], shift["mean_abs_shift"]
    if pct >= 5.0:
        return (
            "ok",
            f"Meteorology drives the forecast — shuffling it moves the median by {mag:.2f} ({pct:.1f}% of the prediction). De-weathering is meaningful here.",
        )
    if pct >= 1.0:
        return (
            "warn",
            f"Weak meteorological response — shuffling the weather moves the median by only {mag:.2f} ({pct:.1f}%). The normalised series is mostly carried by the target's own history; treat it cautiously.",
        )
    return (
        "error",
        f"No meteorological response — shuffling the weather changes the median by {mag:.3f} ({pct:.2f}%). The model is autoregressing, so a 'de-weathered' series from it would be meaningless. Check the met columns.",
    )


def finetune(
    estimator: Any, df_prep: pd.DataFrame, mode: str, num_steps: int, model_name: str | None = None
) -> Any:
    with tempfile.TemporaryDirectory(prefix="normet-finetune-") as out:
        return estimator.finetune(
            to_indexed_frame(df_prep),
            "value",
            mode=mode,
            num_steps=num_steps,
            output_dir=out,
            **({"model_name": model_name} if model_name else {}),
        )


def can_lora() -> bool:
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
    """Rank donor units by pre-cutoff Chronos embedding cosine similarity to *treated*."""
    import numpy as np

    from normet import embed_multisite

    d = df[[date_col, unit_col, outcome_col]].copy()
    d[date_col], d[unit_col] = pd.to_datetime(d[date_col]), d[unit_col].astype(str)
    pre = d[d[date_col] < pd.Timestamp(cutoff)]
    if (n := int(pre[date_col].nunique())) < 8:
        raise ValueError(f"only {n} time points before the cutoff: too short to compare units by")
    if treated not in set(pre[unit_col]):
        raise ValueError(f"the treated unit {treated!r} has no data before the cutoff")
    vecs = embed_multisite(
        pre, unit_col, outcome_col, date_col=date_col, context_length=min(2048, n), device=device
    )
    t = np.asarray(vecs[treated], dtype=float)
    rows = [
        (
            u,
            float(
                t @ (v := np.asarray(vec, dtype=float)) / (np.linalg.norm(t) * np.linalg.norm(v))
            ),
        )
        for u, vec in vecs.items()
        if u != treated
    ]
    return (
        pd.DataFrame(rows, columns=[unit_col, "similarity"])
        .sort_values("similarity", ascending=False)
        .reset_index(drop=True)
    )
