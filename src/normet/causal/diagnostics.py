# src/normet/causal/diagnostics.py
"""Diagnostic summaries and leave-one-donor-out weight stability for SCM fits."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..utils.logging import get_logger
from ._common import _extract_synthetic_df
from .prediagnostics import pre_trend_test

log = get_logger(__name__)

__all__ = ["scm_diagnostics", "loo_weight_stability"]


def _pre_period_fit(synthetic_df: pd.DataFrame, cutoff_ts: pd.Timestamp) -> dict[str, float]:
    """Pre-period observed-vs-synthetic fit metrics.

    Uses paired held-out pre-period residuals (``effect_holdout``) when present
    and finite, falling back to in-sample ``observed - synthetic`` otherwise.
    """
    empty = {
        "pre_n": 0,
        "pre_rmse": np.nan,
        "pre_mae": np.nan,
        "pre_mape": np.nan,
        "pre_r2": np.nan,
    }
    pre = synthetic_df[synthetic_df.index < cutoff_ts]
    if pre.empty:
        return empty
    obs_raw = pre["observed"].to_numpy(dtype=float)
    obs: np.ndarray | None = None
    err: np.ndarray | None = None
    if "effect_holdout" in pre.columns:
        held = pre["effect_holdout"].to_numpy(dtype=float)
        held_mask = np.isfinite(obs_raw) & np.isfinite(held)
        if bool(held_mask.any()):
            obs = obs_raw[held_mask]
            err = held[held_mask]
    if obs is None or err is None:
        syn = pre["synthetic"].to_numpy(dtype=float)
        mask = np.isfinite(obs_raw) & np.isfinite(syn)
        obs, syn = obs_raw[mask], syn[mask]
        if obs.size == 0:
            return empty
        err = obs - syn
    ss_tot = float(np.sum((obs - obs.mean()) ** 2))
    denom = np.abs(obs)
    valid = denom > 1e-12
    return {
        "pre_n": int(obs.size),
        "pre_rmse": float(np.sqrt(np.mean(err**2))),
        "pre_mae": float(np.mean(np.abs(err))),
        "pre_mape": float(np.mean(np.abs(err[valid]) / denom[valid])) if valid.any() else np.nan,
        "pre_r2": 1.0 - float(np.sum(err**2)) / ss_tot if ss_tot > 0 else np.nan,
    }


def _post_period_effect(synthetic_df: pd.DataFrame, cutoff_ts: pd.Timestamp) -> dict[str, float]:
    empty = {"post_n": 0, "att": np.nan, "att_cum": np.nan, "post_rmse": np.nan}
    post = synthetic_df[synthetic_df.index >= cutoff_ts]
    if post.empty:
        return empty
    eff = post["effect"].to_numpy(dtype=float)
    eff = eff[np.isfinite(eff)]
    if eff.size == 0:
        return empty
    return {
        "post_n": int(eff.size),
        "att": float(np.mean(eff)),
        "att_cum": float(np.sum(eff)),
        "post_rmse": float(np.sqrt(np.mean(eff**2))),
    }


def _weight_concentration(weights: pd.Series | None, top_k: int = 5) -> dict[str, Any]:
    """Herfindahl index, effective N, and top-k donor share (handling NaN and signed/extrapolating weights)."""
    if weights is None or len(weights) == 0:
        return {
            "hhi": np.nan,
            "effective_n_donors": np.nan,
            "top_donors": [],
            "top_donor_share": np.nan,
            "n_donors": 0,
        }
    w_raw = pd.Series(weights, dtype=float)
    if bool(w_raw.isna().all()):
        return {
            "hhi": np.nan,
            "effective_n_donors": np.nan,
            "top_donors": [],
            "top_donor_share": np.nan,
            "n_donors": int(len(w_raw)),
        }
    w = w_raw.fillna(0.0)
    l1 = float(w.abs().sum())
    if l1 <= 1e-12:
        return {
            "hhi": np.nan,
            "effective_n_donors": np.nan,
            "top_donors": [],
            "top_donor_share": 0.0,
            "n_donors": int(len(w)),
        }
    has_negative = bool((w < -1e-12).any())
    if not has_negative:
        w_pos = pd.Series(np.maximum(w.to_numpy(dtype=float), 0.0), index=w.index, dtype=float)
        s = float(w_pos.sum())
        p = w_pos / s if s > 1e-12 else w_pos
        hhi = float(np.sum(p.to_numpy(dtype=float) ** 2))
        top_s = p.sort_values(ascending=False).head(top_k)
        return {
            "hhi": hhi,
            "effective_n_donors": 1.0 / hhi if hhi > 0 else np.nan,
            "top_donors": [(idx, float(val)) for idx, val in top_s.items()],
            "top_donor_share": float(top_s.sum()),
            "n_donors": int(len(w)),
        }

    # Signed/extrapolating weights (e.g. ASCM / unconstrained Robust SCM):
    # concentration is defined on normalized gross leverage shares |w_j| / ||w||_1 in [0, 1],
    # while top_donors preserves the true signed weights and l1_leverage quantifies extrapolation.
    p_gross = w.abs() / l1
    hhi = float(np.sum(p_gross**2))
    top_idx = w.abs().sort_values(ascending=False).head(top_k).index
    return {
        "hhi": hhi,
        "effective_n_donors": 1.0 / hhi if hhi > 0 else np.nan,
        "top_donors": [(idx, float(w[idx])) for idx in top_idx],
        "top_donor_share": float(p_gross.loc[top_idx].sum()),
        "l1_leverage": l1,
        "negative_weight_share": float(-w[w < 0.0].sum() / l1),
        "n_donors": int(len(w)),
    }


def scm_diagnostics(
    scm_result: dict[str, Any] | pd.DataFrame,
    cutoff_date: str,
    top_k: int = 5,
    *,
    panel: pd.DataFrame | None = None,
    donors: list[str] | None = None,
    treated_unit: str | None = None,
    unit_col: str = "unit",
    lat_col: str = "lat",
    lon_col: str = "lon",
    n_sectors: int = 8,
) -> dict[str, Any]:
    """Summarise pre/post fit, donor weight concentration, pre-trend test, and optional spatial layout."""
    cutoff_ts = pd.to_datetime(cutoff_date)
    synthetic_df, weights = _extract_synthetic_df(scm_result, require_cols=("effect",))

    pt = pre_trend_test(scm_result, cutoff_date)
    out: dict[str, Any] = {
        **_pre_period_fit(synthetic_df, cutoff_ts),
        **_post_period_effect(synthetic_df, cutoff_ts),
        **_weight_concentration(weights, top_k=top_k),
        "pre_trend": {
            "slope": pt.slope,
            "p_slope": pt.p_slope,
            "rmpe_drift": pt.rmpe_drift,
            "n_periods": pt.n_periods,
            "verdict": pt.verdict,
        },
    }

    if (
        panel is not None
        and treated_unit is not None
        and lat_col in getattr(panel, "columns", [])
        and lon_col in getattr(panel, "columns", [])
    ):
        from .spatial import donor_spatial_summary, spatial_summary

        donor_names = (
            list(donors)
            if donors is not None
            else (list(weights.index) if weights is not None else None)
        )
        if donor_names:
            table = donor_spatial_summary(
                panel,
                donor_names,
                treated_unit,
                unit_col=unit_col,
                lat_col=lat_col,
                lon_col=lon_col,
                n_sectors=n_sectors,
                weights=weights,
            )
            out["spatial"] = {
                "donors": table,
                **spatial_summary(table, n_donors=len(donor_names), n_sectors=n_sectors),
            }
    return out


def loo_weight_stability(
    df: pd.DataFrame,
    *,
    date_col: str,
    unit_col: str,
    outcome_col: str,
    treated_unit: str,
    cutoff_date: str,
    donors: list[str],
    scm_backend: str = "ascm",
    **scm_kwargs: Any,
) -> pd.DataFrame:
    """Leave-one-donor-out weight drift and ATT shift stability across weight-bearing SCM backends."""
    from ._common import _resolve_std_backend

    fit_fn = _resolve_std_backend((scm_backend or "ascm").lower())
    if fit_fn is None:
        raise ValueError(
            f"loo_weight_stability requires a standard weight-bearing backend, got {scm_backend!r}."
        )

    common: dict[str, Any] = {
        "df": df,
        "date_col": date_col,
        "unit_col": unit_col,
        "outcome_col": outcome_col,
        "treated_unit": treated_unit,
        "cutoff_date": cutoff_date,
    }
    base = fit_fn(**common, donors=donors, **scm_kwargs)
    w_base = pd.Series(base["weights"], dtype=float).reindex(donors).fillna(0.0)
    cutoff_ts = pd.to_datetime(cutoff_date)
    att_base = float(base["synthetic"].loc[base["synthetic"].index >= cutoff_ts, "effect"].mean())

    rows = []
    for d in donors:
        sub_donors = [u for u in donors if u != d]
        if len(sub_donors) < 2:
            continue
        try:
            r = fit_fn(**common, donors=sub_donors, **scm_kwargs)
        except Exception as e:
            log.warning("LOO failed dropping donor %s: %s", d, e)
            continue
        w_loo_full = (
            pd.Series(r["weights"], dtype=float).reindex(donors, fill_value=0.0).fillna(0.0)
        )
        drift_full = (w_loo_full - w_base).abs()
        att = float(r["synthetic"].loc[r["synthetic"].index >= cutoff_ts, "effect"].mean())
        rows.append(
            {
                "dropped_donor": d,
                "mean_abs_drift": float(drift_full.mean()),
                "max_abs_drift": float(drift_full.max()),
                "l2_drift": float(np.linalg.norm(drift_full.to_numpy(dtype=float))),
                "effect_shift": float(att - att_base),
            }
        )
    return pd.DataFrame(rows)
