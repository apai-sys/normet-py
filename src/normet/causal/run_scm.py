# src/normet/causal/run_scm.py
"""Validate inputs and dispatch a single synthetic-control run to a backend."""

from __future__ import annotations

import warnings
from typing import Any

import pandas as pd

from ..core.engine import engine_operation, resolve_engine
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
    treated_unit: Any,
    cutoff_date: str,
    donors: list[Any] | None,
    scm_backend: str = "ascm",
    **kwargs: Any,
) -> pd.DataFrame:
    """Validate inputs and dispatch a single synthetic-control fit to ``scm_backend``.

    Primary canonical panel kernels (:data:`normet.causal.PRIMARY_BACKENDS`):
    ``"ascm"`` (de-meaned Ridge ASCM, Ben-Michael et al. 2021; default), ``"sdid"``
    (Synthetic DiD, Arkhangelsky et al. 2021), ``"mcnnm"`` (Nuclear-Norm Matrix
    Completion, Athey et al. 2021), and ``"did"`` (parallel-trends benchmark).
    Also accepts two-stage wrappers (``"deweathered"``, ``"transport"``) and
    optional backends (``"chronos"``, ``"bayes"``, ``"robust"``). Classical simplex
    SCM is ``"ascm"`` with ``ridge_lambda=np.inf, demean=False``.
    """
    missing_cols = [c for c in (date_col, unit_col, outcome_col) if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in df: {missing_cols}")
    if (
        treated_unit is None
        or isinstance(treated_unit, bool)
        or (isinstance(treated_unit, str) and not treated_unit.strip())
    ):
        raise ValueError("`treated_unit` must be a non-empty unit identifier.")

    scm_backend = (scm_backend or "ascm").lower()
    all_units = list(pd.unique(df[unit_col].dropna()))
    if treated_unit not in all_units:
        raise ValueError(f"Treated unit '{treated_unit}' not present in `{unit_col}`.")

    try:
        cutoff_ts = pd.to_datetime(cutoff_date)
    except Exception as e:
        raise ValueError("`cutoff_date` must be parseable to a date.") from e
    cutoff_str = (
        cutoff_ts.strftime("%Y-%m-%d")
        if cutoff_ts == cutoff_ts.normalize()
        else cutoff_ts.isoformat()
    )

    design_meta: dict[str, Any] | None = None
    run_kwargs = dict(kwargs)
    if scm_backend == "auto":
        from .prediagnostics import recommend_scm_design

        design_kw: dict[str, Any] = {}
        for d_opt in (
            "lat_col",
            "lon_col",
            "min_distance_km",
            "max_distance_km",
            "exclude_sectors",
            "endpoints",
            "max_exposure_frac",
            "min_complete_pre_rows",
            "max_complete_case_loss",
        ):
            if d_opt in run_kwargs:
                design_kw[d_opt] = run_kwargs.pop(d_opt)

        rec = recommend_scm_design(
            df,
            date_col=date_col,
            unit_col=unit_col,
            outcome_col=outcome_col,
            treated_unit=treated_unit,
            cutoff_date=cutoff_str,
            donors=donors,
            spillover_exposure=run_kwargs.get("spillover_exposure"),
            **design_kw,
        )
        scm_backend = rec.backend
        donors = list(rec.donors)
        for k_def, v_def in rec.backend_kwargs.items():
            run_kwargs.setdefault(k_def, v_def)
        design_meta = rec.to_dict()
        log.info(
            "Auto-selected SCM design | backend=%s | donors=%d | reason=%s",
            scm_backend,
            len(donors),
            rec.reason,
        )

    if scm_backend == "harmonic":
        from ..core.time_align import _align_timestamp
        from .harmonic import HarmonicCounterfactual

        if run_kwargs.pop("spillover_exposure", None) is not None:
            warnings.warn(
                "spillover_exposure is ignored when scm_backend='harmonic' (single-unit ITS has no donors).",
                UserWarning,
                stacklevel=2,
            )
        work_h = df.loc[df[unit_col] == treated_unit].copy()
        work_h[date_col] = pd.to_datetime(work_h[date_col], errors="coerce")
        work_h = work_h.loc[work_h[date_col].notna()]
        s_tr = pd.to_numeric(
            work_h.groupby(date_col)[outcome_col].mean().sort_index(), errors="coerce"
        )
        if s_tr.empty:
            raise ValueError(f"Treated unit '{treated_unit}' has no dated observations.")
        cut_aligned = _align_timestamp(cutoff_str, pd.Series(s_tr.index))
        pre_idx = s_tr.index[s_tr.index < cut_aligned]
        if len(pre_idx) < 3:
            raise ValueError(
                f"Need at least 3 pre-cutoff observations for scm_backend='harmonic', got {len(pre_idx)}."
            )
        hc = HarmonicCounterfactual(
            n_harmonics=int(run_kwargs.pop("n_harmonics", 4)),
            alpha_ridge=run_kwargs.pop("alpha_ridge", "auto"),
            include_trend=bool(run_kwargs.pop("include_trend", True)),
        )
        if bool((s_tr.index >= cut_aligned).any()):
            out_h = hc.evaluate_intervention(
                s_tr,
                train_end_date=pre_idx[-1],
                intervention_start_date=cut_aligned,
                **run_kwargs,
            ).to_scm_frame()
        else:
            hc.fit(s_tr.loc[pre_idx])
            bau = hc.predict(pd.DatetimeIndex(s_tr.index), t0_timestamp=s_tr.index[0])
            obs_v = s_tr.to_numpy(dtype=float)
            syn_v = bau.to_numpy(dtype=float)
            out_h = pd.DataFrame(
                {"observed": obs_v, "synthetic": syn_v, "effect": obs_v - syn_v},
                index=pd.Index(s_tr.index, name="date"),
            )
        if design_meta is not None:
            out_h.attrs["scm_design"] = design_meta
        return out_h

    donor_pool = [
        u for u in dict.fromkeys(donors if donors is not None else all_units) if u != treated_unit
    ]
    if not donor_pool:
        raise ValueError("No donors available after excluding the treated unit.")

    common: dict[str, Any] = {
        "df": df,
        "date_col": date_col,
        "unit_col": unit_col,
        "outcome_col": outcome_col,
        "treated_unit": treated_unit,
        "cutoff_date": cutoff_str,
        "donors": donor_pool,
    }

    def _with_meta(frame: pd.DataFrame) -> pd.DataFrame:
        if design_meta is not None:
            frame.attrs["scm_design"] = design_meta
        return frame

    std_fn = _resolve_std_backend(scm_backend)
    if std_fn is not None:
        log.info(
            "Running synthetic control | scm_backend=%s | treated=%s | donors=%d | cutoff=%s",
            scm_backend,
            treated_unit,
            len(donor_pool),
            cutoff_str,
        )
        return _with_meta(std_fn(**common, **run_kwargs)["synthetic"])

    if scm_backend == "bayes":
        from ..causal.bayesian_scm import bayesian_scm

        log.info(
            "Running synthetic control | scm_backend=%s | treated=%s | donors=%d | cutoff=%s",
            scm_backend,
            treated_unit,
            len(donor_pool),
            cutoff_str,
        )
        return _with_meta(bayesian_scm(**common, **run_kwargs)["synthetic"])

    if scm_backend in {"deweathered", "transport"}:
        from .deweathered import deweathered_scm, transport_adjusted_scm

        log.info(
            "Running synthetic control | scm_backend=%s | treated=%s | donors=%d | cutoff=%s",
            scm_backend,
            treated_unit,
            len(donor_pool),
            cutoff_str,
        )
        if scm_backend == "transport" and "spillover_exposure" not in run_kwargs:
            raise ValueError(
                "scm_backend='transport' needs spillover_exposure (a wide exposure frame or the name of a column in df)."
            )
        fn = deweathered_scm if scm_backend == "deweathered" else transport_adjusted_scm
        return _with_meta(fn(**common, **run_kwargs).synthetic)

    if scm_backend == "chronos":
        engine = resolve_engine("chronos")
        chronos_scm = engine_operation(engine, "scm")

        kw = dict(run_kwargs)
        est = kw.pop("estimator", None)
        if est is None:
            mc = dict(kw.pop("model_config", None) or {})
            model_path = mc.pop("model_path", kw.pop("model_path", None))
            for k in ("device", "context_length", "prediction_length"):
                val = kw.pop(k, None)
                if val is not None:
                    mc[k] = val
            est = engine_operation(engine, "estimator")(model_path, **mc)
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
        return _with_meta(
            chronos_scm(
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
        )

    raise ValueError(f"Unsupported scm_backend: {scm_backend}")
