# src/normet/causal/run_scm.py
"""Validate inputs and dispatch a single synthetic-control run to a backend."""

from __future__ import annotations

import warnings
from typing import Any

import pandas as pd

from ..core.exceptions import ExperimentalWarning
from ..utils.logging import get_logger
from ._common import _resolve_std_backend

log = get_logger(__name__)

__all__ = ["run_scm"]


def run_scm(
    *,
    df: pd.DataFrame,
    date_col: str,
    unit_col: str,
    outcome_col: str,
    treated_unit: str,
    cutoff_date: str,
    donors: list[str] | None,
    scm_backend: str = "scm",
    **kwargs: Any,
) -> pd.DataFrame:
    """Validate inputs and dispatch a single synthetic-control fit to ``scm_backend``.

    Primary canonical panel kernels (:data:`normet.causal.PRIMARY_BACKENDS`):
    ``"ascm"`` (de-meaned Ridge ASCM, Ben-Michael et al. 2021), ``"sdid"``
    (Synthetic DiD, Arkhangelsky et al. 2021), ``"abadie"`` (classic simplex SCM),
    ``"mcnnm"`` (Nuclear-Norm Matrix Completion, Athey et al. 2021), ``"scm"``
    (held-out cross-sectional LOO-ridge + simplex residual SCM), and ``"did"``.
    Also accepts two-stage wrappers (``"deweathered"``, ``"transport"``) and
    optional/experimental backends (``"chronos"``, ``"jepa"``, ``"bayes"``,
    ``"robust"``); ``"mlscm"`` is deprecated.
    """
    missing_cols = [c for c in (date_col, unit_col, outcome_col) if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in df: {missing_cols}")
    if not treated_unit:
        raise ValueError("`treated_unit` must be a non-empty string.")

    scm_backend = (scm_backend or "scm").lower()
    all_units = list(pd.unique(df[unit_col]))
    if treated_unit not in all_units:
        raise ValueError(f"Treated unit '{treated_unit}' not present in `{unit_col}`.")

    donor_pool = [
        u for u in dict.fromkeys(donors if donors is not None else all_units) if u != treated_unit
    ]
    if not donor_pool:
        raise ValueError("No donors available after excluding the treated unit.")

    try:
        cutoff_ts = pd.to_datetime(cutoff_date)
    except Exception as e:
        raise ValueError("`cutoff_date` must be parseable to a date.") from e
    cutoff_str = (
        cutoff_ts.strftime("%Y-%m-%d")
        if cutoff_ts == cutoff_ts.normalize()
        else cutoff_ts.isoformat()
    )

    common: dict[str, Any] = {
        "df": df,
        "date_col": date_col,
        "unit_col": unit_col,
        "outcome_col": outcome_col,
        "treated_unit": treated_unit,
        "cutoff_date": cutoff_str,
        "donors": donor_pool,
    }

    std_fn = _resolve_std_backend(scm_backend)
    if std_fn is not None:
        log.info(
            "Running synthetic control | scm_backend=%s | treated=%s | donors=%d | cutoff=%s",
            scm_backend,
            treated_unit,
            len(donor_pool),
            cutoff_str,
        )
        return std_fn(**common, **kwargs)["synthetic"]

    if scm_backend == "mlscm":
        from ..causal.mlscm import mlscm

        kw = dict(kwargs)
        ml_backend = (kw.pop("backend", "flaml") or "flaml").lower()
        log.info(
            "Running synthetic control | scm_backend=%s (backend=%s) | treated=%s | donors=%d | cutoff=%s",
            scm_backend,
            ml_backend,
            treated_unit,
            len(donor_pool),
            cutoff_str,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ExperimentalWarning)
            return mlscm(**common, backend=ml_backend, **kw)

    if scm_backend == "bayes":
        from ..causal.bayesian_scm import bayesian_scm

        log.info(
            "Running synthetic control | scm_backend=%s | treated=%s | donors=%d | cutoff=%s",
            scm_backend,
            treated_unit,
            len(donor_pool),
            cutoff_str,
        )
        return bayesian_scm(**common, **kwargs)["synthetic"]

    if scm_backend in {"deweathered", "transport"}:
        from .deweathered import deweathered_scm, transport_adjusted_scm

        log.info(
            "Running synthetic control | scm_backend=%s | treated=%s | donors=%d | cutoff=%s",
            scm_backend,
            treated_unit,
            len(donor_pool),
            cutoff_str,
        )
        if scm_backend == "transport" and "spillover_exposure" not in kwargs:
            raise ValueError(
                "scm_backend='transport' needs spillover_exposure (a wide exposure frame or the name of a column in df)."
            )
        fn = deweathered_scm if scm_backend == "deweathered" else transport_adjusted_scm
        return fn(**common, **kwargs).synthetic

    if scm_backend == "jepa":
        from .latent_scm import jepa_scm

        kw = dict(kwargs)
        kw.setdefault("inference", "hac")  # only the synthetic frame is returned
        met_cols = kw.pop("met_cols", None)
        if met_cols is None:
            raise ValueError(
                "scm_backend='jepa' needs met_cols: the meteorological columns its donor ranking and deweathering read."
            )
        met_names = [str(c) for c in met_cols]
        absent = [c for c in met_names if c not in df.columns]
        if absent:
            raise ValueError(f"met_cols not in df: {absent}")
        log.info(
            "Running synthetic control | scm_backend=%s | treated=%s | donors=%d | cutoff=%s",
            scm_backend,
            treated_unit,
            len(donor_pool),
            cutoff_str,
        )
        return jepa_scm(
            df,
            date_col=date_col,
            unit_col=unit_col,
            outcome_col=outcome_col,
            met_cols=met_names,
            treated_unit=treated_unit,
            cutoff_date=cutoff_str,
            donors=donor_pool,
            **kw,
        ).synthetic

    if scm_backend == "chronos":
        from ..foundation import ChronosEstimator, chronos_scm

        kw = dict(kwargs)
        est = kw.pop("estimator", None)
        if est is None:
            mc = dict(kw.pop("model_config", None) or {})
            model_path = mc.pop("model_path", kw.pop("model_path", None))
            for k in ("device", "context_length", "prediction_length"):
                val = kw.pop(k, None)
                if val is not None:
                    mc[k] = val
            est = (
                ChronosEstimator.load(model_path, device=mc.get("device"))
                if model_path is not None
                else ChronosEstimator(**mc)
            )
        else:
            for k in (
                "model_config",
                "model_path",
                "device",
                "context_length",
                "prediction_length",
            ):
                kw.pop(k, None)
        log.info(
            "Running synthetic control | scm_backend=%s | treated=%s | donors=%d | cutoff=%s",
            scm_backend,
            treated_unit,
            len(donor_pool),
            cutoff_str,
        )
        return chronos_scm(
            est,
            df,
            date_col=date_col,
            unit_col=unit_col,
            outcome_col=outcome_col,
            treated_unit=treated_unit,
            cutoff_date=cutoff_date,
            donors=donor_pool,
            **kw,
        ).to_scm_frame()

    raise ValueError(f"Unsupported scm_backend: {scm_backend}")
