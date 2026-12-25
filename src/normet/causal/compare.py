# src/normet/causal/compare.py
"""One-call multi-estimator synthetic-control sensitivity table."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..utils.logging import get_logger
from .run_scm import run_scm

log = get_logger(__name__)

__all__ = ["compare_scm_estimators"]

_DEFAULT_ESTIMATORS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("ascm", {}),
    ("sdid", {}),
    ("mcnnm", {}),
    ("did", {}),
)


def _metrics(r: pd.DataFrame, cutoff: pd.Timestamp) -> dict[str, float]:
    idx = pd.DatetimeIndex(r.index)
    eff = r["effect"].to_numpy(dtype=float)
    syn = r["synthetic"].to_numpy(dtype=float)
    fin = np.isfinite(eff) & np.isfinite(syn)
    pre_m = np.asarray(idx < cutoff) & fin
    post_m = np.asarray(idx >= cutoff) & fin
    pre_eff = eff[pre_m]
    if "effect_holdout" in r.columns:
        held = r["effect_holdout"].to_numpy(dtype=float)
        obs_ok = (
            np.isfinite(r["observed"].to_numpy(dtype=float))
            if "observed" in r.columns
            else np.ones(len(r), dtype=bool)
        )
        held_m = np.asarray(idx < cutoff) & np.isfinite(held) & obs_ok
        if bool(held_m.any()):
            pre_eff = held[held_m]
    pre_rmse = float(np.sqrt(np.mean(pre_eff**2))) if pre_eff.size else float("nan")
    post_rmse = float(np.sqrt(np.mean(eff[post_m] ** 2))) if bool(post_m.any()) else float("nan")
    syn_post = float(np.mean(syn[post_m])) if bool(post_m.any()) else float("nan")
    att = float(np.mean(eff[post_m])) if bool(post_m.any()) else float("nan")
    return {
        "pre_rmse": pre_rmse,
        "post_att": att,
        "post_pct_change": 100.0 * att / syn_post
        if (np.isfinite(syn_post) and abs(syn_post) > 1e-12)
        else float("nan"),
        "rmspe_ratio": post_rmse / max(pre_rmse, 1e-12)
        if (np.isfinite(post_rmse) and np.isfinite(pre_rmse))
        else float("nan"),
    }


def compare_scm_estimators(
    df: pd.DataFrame,
    *,
    date_col: str,
    unit_col: str,
    outcome_col: str,
    treated_unit: str,
    cutoff_date: str,
    donors: list[str] | None = None,
    estimators: Sequence[str | tuple[str, dict[str, Any]]] | None = None,
    backdate: str | None = None,
) -> pd.DataFrame:
    """Fit several SCM estimators and tabulate pre-fit error, ATT and RMSPE ratio.

    ``estimators`` items are a backend name or ``(backend, kwargs)``; the default is
    the four canonical panel estimators ``ascm``, ``sdid``, ``mcnnm`` and ``did``.
    When an estimator returns held-out pre-period errors in an ``effect_holdout``
    column (e.g. ``("mcnnm", {"pre_holdout": True})``), ``pre_rmse`` and
    ``rmspe_ratio`` are computed from those held-out residuals rather than the
    in-sample pre-period fit (falling back to ``effect`` if no finite held-out
    residuals are available). With ``backdate`` (an earlier date), each estimator
    is refitted on the pre-cutoff panel alone with that date as a placebo cutoff
    and ``backdate_att`` / ``backdate_rmse`` are added. Failed estimators are
    logged and reported with ``error`` set.
    """
    specs: list[tuple[str, dict[str, Any]]] = (
        list(_DEFAULT_ESTIMATORS)
        if estimators is None
        else [(e, {}) if isinstance(e, str) else (e[0], dict(e[1])) for e in estimators]
    )
    cutoff = pd.to_datetime(cutoff_date)
    rows: list[dict[str, Any]] = []
    for backend, kw in specs:
        row: dict[str, Any] = {"backend": backend}
        try:
            r = run_scm(
                df=df,
                date_col=date_col,
                unit_col=unit_col,
                outcome_col=outcome_col,
                treated_unit=treated_unit,
                cutoff_date=cutoff_date,
                donors=donors,
                scm_backend=backend,
                **kw,
            )
            row.update(_metrics(r, cutoff))
            if backdate is not None:
                bd = pd.to_datetime(backdate)
                pre_df = df[pd.to_datetime(df[date_col]) < cutoff]
                kw_bd = {k: v for k, v in kw.items() if k != "pre_holdout"}
                rb = run_scm(
                    df=pre_df,
                    date_col=date_col,
                    unit_col=unit_col,
                    outcome_col=outcome_col,
                    treated_unit=treated_unit,
                    cutoff_date=backdate,
                    donors=donors,
                    scm_backend=backend,
                    **kw_bd,
                )
                post_b = rb.loc[pd.DatetimeIndex(rb.index) >= bd, "effect"].to_numpy(dtype=float)
                post_b_fin = post_b[np.isfinite(post_b)]
                row["backdate_att"] = (
                    float(np.mean(post_b_fin)) if post_b_fin.size else float("nan")
                )
                row["backdate_rmse"] = (
                    float(np.sqrt(np.mean(post_b_fin**2))) if post_b_fin.size else float("nan")
                )
        except Exception as exc:
            log.warning("compare_scm_estimators: %s failed: %s", backend, exc)
            row["error"] = str(exc)
        rows.append(row)
    return pd.DataFrame(rows).set_index("backend")
