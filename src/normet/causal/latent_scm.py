"""Latent-dynamics and representation-based donor selection and synthetic control.

Consolidates donor-screening and deweathered latent synthetic-control estimators
under :mod:`normet.causal` so callers have one canonical causal entry point:

* :func:`select_donors` — unified donor ranking & filtering across ``method="jepa"``
  (deweathered spectral/lag latent dynamics), ``method="chronos"`` (zero-shot
  foundation-model embeddings), and ``method="correlation"`` (pre-cutoff Pearson
  correlation + simplex matching weights).
* :func:`jepa_select_donors` / :func:`jepa_scm` / :class:`JEPASCMResult` —
  pre-cutoff deweathered latent donor ranking and demeaned synthetic control.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from ..core.hac import newey_west_se_mean
from ..world_model._common import (
    _align_timestamp,
    _build_calendar_basis,
    _build_met_design,
    _encode_spectral_lag_windows,
    _extract_unit_frame,
    _met_feature_matrix,
    _pool_patch_means,
    _ridge_cv_fit,
    _standardize_apply,
    _standardize_fit,
)
from ._common import solve_simplex_weights_fast

__all__ = [
    "JEPASCMResult",
    "jepa_scm",
    "jepa_select_donors",
    "select_donors",
]


@dataclass
class JEPASCMResult:
    """Causal policy evaluation outputs from JEPA-deweathered synthetic control."""

    synthetic: pd.DataFrame
    weights: pd.Series
    donor_table: pd.DataFrame
    cutoff_date: pd.Timestamp
    att: float
    att_pct: float
    att_hac_se: float
    pre_rmspe: float
    diagnostics: dict[str, Any] = field(default_factory=dict)
    placebo_p_value: float = float("nan")
    att_ci_low: float = float("nan")
    att_ci_high: float = float("nan")
    att_p_value: float = float("nan")


def _flat_centered(mat: np.ndarray) -> np.ndarray:
    return (mat - np.mean(mat, axis=0, keepdims=True)).ravel()


def _prepare_panel(
    df: pd.DataFrame,
    date_col: str,
    unit_col: str,
    outcome_col: str,
    cutoff_date: str | pd.Timestamp,
) -> tuple[pd.DataFrame, pd.Timestamp]:
    for name, col in (("date_col", date_col), ("unit_col", unit_col), ("outcome_col", outcome_col)):
        if col not in df.columns:
            raise KeyError(f"`{name}` {col!r} not found in DataFrame.")
    work = df.copy()
    work[date_col] = pd.to_datetime(work[date_col])
    work = work[work[unit_col].notna()]
    work[unit_col] = work[unit_col].astype(str)  # units are named by string throughout
    return work, _align_timestamp(cutoff_date, work[date_col])


def jepa_select_donors(
    df: pd.DataFrame,
    *,
    date_col: str = "date",
    unit_col: str = "ID",
    outcome_col: str = "value",
    met_cols: Sequence[str],
    treated_unit: str,
    cutoff_date: str | pd.Timestamp,
    donors: Sequence[str] | None = None,
    patch_length: int = 6,
    stride: int | None = None,
    latent_dim: int = 6,
    met_degree: int = 2,
    top_k: int | None = None,
    min_similarity: float | None = None,
    return_weights: bool = True,
    l2_penalty: float = 0.05,
) -> pd.DataFrame:
    """Select synthetic-control donors by pre-cutoff deweathered JEPA latent dynamics."""
    if top_k is not None and int(top_k) < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    work, cutoff_ts = _prepare_panel(df, date_col, unit_col, outcome_col, cutoff_date)
    pre = work.loc[work[date_col] < cutoff_ts].copy()
    if pre.empty:
        raise ValueError("No pre-cutoff observations available before `cutoff_date`.")
    treated_unit = str(treated_unit)
    units_all = [str(u) for u in pre[unit_col].unique()]
    if treated_unit not in units_all:
        raise ValueError(f"Treated unit {treated_unit!r} absent in pre-cutoff period.")
    donor_list = (
        [u for u in units_all if u != treated_unit]
        if donors is None
        else [str(u) for u in donors if str(u) in units_all and str(u) != treated_unit]
    )
    if not donor_list:
        raise ValueError("No valid candidate donors available in pre-cutoff period.")

    st, mcols = (
        patch_length if stride is None else max(1, int(stride)),
        [c for c in met_cols if c in pre.columns],
    )
    raw_map, w_map, c_map, times_map, obs_map = {}, {}, {}, {}, {}
    for u in [treated_unit, *donor_list]:
        sub = _extract_unit_frame(pre, unit_col, u, date_col)
        y_u = pd.to_numeric(sub[outcome_col], errors="coerce").ffill().bfill()
        if len(y_u) < max(patch_length * 4, patch_length + 4):
            continue
        raw_s, bounds = _encode_spectral_lag_windows(
            y_u.to_numpy(dtype=float)[:, None], patch_length, st
        )
        raw_map[u] = raw_s
        w_map[u] = _pool_patch_means(_met_feature_matrix(sub, mcols, degree=met_degree)[0], bounds)
        c_map[u] = _pool_patch_means(
            _build_calendar_basis(pd.DatetimeIndex(sub.index), n_harmonics=2), bounds
        )
        times_map[u], obs_map[u] = pd.DatetimeIndex([sub.index[e - 1] for _, e in bounds]), y_u
    if treated_unit not in raw_map:
        raise ValueError(f"Treated unit {treated_unit!r} has too few pre-cutoff observations.")

    pooled = np.vstack(list(raw_map.values()))
    Z_pool, p_mu, p_sd = _standardize_fit(pooled)
    proj = np.linalg.svd(Z_pool, full_matrices=False)[2][
        : min(int(latent_dim), pooled.shape[1], max(1, pooled.shape[0] - 1))
    ].T
    deweathered: dict[str, np.ndarray] = {}
    for u, raw_s in raw_map.items():
        S_u, W_u, C_u = _standardize_apply(raw_s, p_mu, p_sd) @ proj, w_map[u], c_map[u]
        if W_u.shape[1] > 0 and len(S_u) >= 6:
            X_st = np.hstack([C_u, W_u])
            coef, *_ = _ridge_cv_fit(X_st, S_u, alphas=(0.1, 1.0, 10.0, 50.0))
            met_part = _standardize_fit(X_st)[0][:, C_u.shape[1] :] @ coef[C_u.shape[1] :]
            S_u = S_u - (met_part - np.mean(met_part, axis=0, keepdims=True))
        deweathered[u] = S_u

    valid_donors = [d for d in donor_list if d in deweathered]
    if not valid_donors:
        raise ValueError("No candidate donors have sufficient pre-cutoff patches.")
    min_len = min(len(deweathered[u]) for u in [treated_unit, *valid_donors])
    t_mat, t_times, t_obs = (
        deweathered[treated_unit],
        times_map[treated_unit],
        obs_map[treated_unit],
    )
    t_fb, t_norm_fb = (
        _flat_centered(t_mat[-min_len:]),
        float(np.linalg.norm(_flat_centered(t_mat[-min_len:]))),
    )

    scored: list[tuple[str, float, float]] = []
    for d in valid_donors:
        common_pt = t_times.intersection(times_map[d])
        if len(common_pt) >= 3:
            tv, dv = (
                _flat_centered(t_mat[t_times.get_indexer(common_pt)]),
                _flat_centered(deweathered[d][times_map[d].get_indexer(common_pt)]),
            )
            denom = float(np.linalg.norm(tv)) * float(np.linalg.norm(dv))
            sim = float(np.dot(tv, dv) / denom) if denom > 0.0 else 0.0
        else:
            dv = _flat_centered(deweathered[d][-min_len:])
            denom = t_norm_fb * float(np.linalg.norm(dv))
            sim = float(np.dot(t_fb, dv) / denom) if denom > 0.0 else 0.0
        common_idx = t_obs.index.intersection(obs_map[d].index)
        if len(common_idx) >= 5:
            a_raw, b_raw = (
                t_obs.loc[common_idx].to_numpy(dtype=float),
                obs_map[d].loc[common_idx].to_numpy(dtype=float),
            )
            raw_sim = (
                float(np.corrcoef(a_raw, b_raw)[0, 1])
                if float(np.std(a_raw)) > 1e-12 and float(np.std(b_raw)) > 1e-12
                else 0.0
            )
        else:
            raw_sim = float("nan")
        scored.append((d, sim, raw_sim))

    scored.sort(key=lambda r: (-r[1], r[0]))
    rows, selected_units = [], []
    for rank, (unit, sim, raw_sim) in enumerate(scored, start=1):
        sel = (min_similarity is None or sim >= float(min_similarity)) and (
            top_k is None or rank <= int(top_k)
        )
        if sel:
            selected_units.append(unit)
        rows.append(
            {
                "unit": unit,
                "similarity": sim,
                "raw_similarity": raw_sim,
                "rank": rank,
                "selected": sel,
                "weight": 0.0,
            }
        )

    out_df = pd.DataFrame(rows)
    if return_weights and selected_units:
        common_all = t_times
        for u in selected_units:
            common_all = common_all.intersection(times_map[u])
        if len(common_all) >= 3:
            t_vec = _flat_centered(t_mat[t_times.get_indexer(common_all)])
            X_mat = np.column_stack(
                [
                    _flat_centered(deweathered[u][times_map[u].get_indexer(common_all)])
                    for u in selected_units
                ]
            )
        else:
            sel_min = min(len(deweathered[u]) for u in [treated_unit, *selected_units])
            t_vec, X_mat = (
                _flat_centered(t_mat[-sel_min:]),
                np.column_stack(
                    [_flat_centered(deweathered[u][-sel_min:]) for u in selected_units]
                ),
            )
        w_map_sol = dict(
            zip(
                selected_units,
                solve_simplex_weights_fast(X_mat, t_vec, l2_penalty=float(l2_penalty)),
                strict=True,
            )
        )
        out_df["weight"] = out_df["unit"].map(lambda u: float(w_map_sol.get(u, 0.0)))
    return out_df


def select_donors(
    df: pd.DataFrame,
    *,
    method: str = "jepa",
    date_col: str = "date",
    unit_col: str = "ID",
    outcome_col: str = "value",
    treated_unit: str,
    cutoff_date: str | pd.Timestamp,
    donors: Sequence[str] | None = None,
    met_cols: Sequence[str] | None = None,
    top_k: int | None = None,
    min_similarity: float | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Unified pre-cutoff donor ranking and screening dispatcher.

    Parameters
    ----------
    method
        * ``"jepa"`` (default): pre-cutoff deweathered spectral/lag latent similarity
          via :func:`jepa_select_donors` (requires ``met_cols``, or falls back to
          raw spectral/lag latent dynamics when ``met_cols=()``).
        * ``"chronos"``: zero-shot Chronos foundation-model embedding similarity
          via :func:`normet.foundation.select_donors_by_embedding`.
        * ``"correlation"``: pre-cutoff Pearson outcome correlation + demeaned
          simplex matching weights (no extra dependencies or meteorology needed).
    """
    mode = (method or "jepa").strip().lower()
    if mode == "jepa":
        return jepa_select_donors(
            df,
            date_col=date_col,
            unit_col=unit_col,
            outcome_col=outcome_col,
            met_cols=tuple(met_cols or ()),
            treated_unit=treated_unit,
            cutoff_date=cutoff_date,
            donors=donors,
            top_k=top_k,
            min_similarity=min_similarity,
            **kwargs,
        )
    if mode == "chronos":
        from ..foundation.operators import select_donors_by_embedding

        return select_donors_by_embedding(
            df,
            date_col=date_col,
            unit_col=unit_col,
            outcome_col=outcome_col,
            treated_unit=treated_unit,
            cutoff_date=cutoff_date,
            donors=donors,
            top_k=top_k,
            min_similarity=min_similarity,
            **kwargs,
        )
    if mode == "correlation":
        if top_k is not None and int(top_k) < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")
        l2_pen = float(kwargs.pop("l2_penalty", 0.05))
        if kwargs:
            raise TypeError(
                f"Unexpected keyword arguments for method='correlation': {sorted(kwargs)}"
            )
        work, cutoff_ts = _prepare_panel(df, date_col, unit_col, outcome_col, cutoff_date)
        pre = work.loc[work[date_col] < cutoff_ts]
        if pre.empty:
            raise ValueError("No pre-cutoff observations available before `cutoff_date`.")
        piv = pre.pivot_table(
            index=date_col, columns=unit_col, values=outcome_col, aggfunc="mean"
        ).sort_index()
        piv.columns = [str(c) for c in piv.columns]
        t_key = str(treated_unit)
        if t_key not in piv.columns:
            raise ValueError(f"Treated unit {treated_unit!r} absent in pre-cutoff period.")
        cand = (
            [c for c in piv.columns if c != t_key]
            if donors is None
            else [
                str(d) for d in dict.fromkeys(donors) if str(d) in piv.columns and str(d) != t_key
            ]
        )
        if not cand:
            raise ValueError("No valid candidate donors available in pre-cutoff period.")
        yt = piv[t_key].to_numpy(dtype=float)
        scored: list[tuple[str, float]] = []
        for d in cand:
            yd = piv[d].to_numpy(dtype=float)
            ok = np.isfinite(yt) & np.isfinite(yd)
            if (
                int(ok.sum()) >= 3
                and float(np.std(yt[ok])) > 1e-12
                and float(np.std(yd[ok])) > 1e-12
            ):
                sim = float(np.corrcoef(yt[ok], yd[ok])[0, 1])
            else:
                sim = 0.0
            scored.append((d, sim))
        scored.sort(key=lambda r: (-r[1], r[0]))
        rows, sel_units = [], []
        for rank, (u, sim) in enumerate(scored, start=1):
            sel = (min_similarity is None or sim >= float(min_similarity)) and (
                top_k is None or rank <= int(top_k)
            )
            if sel:
                sel_units.append(u)
            rows.append(
                {
                    "unit": u,
                    "similarity": sim,
                    "raw_similarity": sim,
                    "rank": rank,
                    "selected": sel,
                    "weight": 0.0,
                }
            )
        out_df = pd.DataFrame(rows)
        if sel_units:
            X = piv[sel_units].to_numpy(dtype=float)
            ok = np.isfinite(yt) & np.all(np.isfinite(X), axis=1)
            if int(ok.sum()) >= 3:
                Xc = X[ok] - X[ok].mean(axis=0, keepdims=True)
                yc = yt[ok] - float(yt[ok].mean())
                w_sol = solve_simplex_weights_fast(Xc, yc, l2_penalty=l2_pen)
                w_map = dict(zip(sel_units, (float(v) for v in w_sol), strict=True))
                out_df["weight"] = out_df["unit"].map(lambda u: w_map.get(u, 0.0))
        return out_df
    raise ValueError(f"method must be 'jepa', 'chronos', or 'correlation', got {method!r}.")


def jepa_scm(
    df: pd.DataFrame,
    *,
    date_col: str = "date",
    unit_col: str = "ID",
    outcome_col: str = "value",
    met_cols: Sequence[str],
    treated_unit: str,
    cutoff_date: str | pd.Timestamp,
    donors: Sequence[str] | None = None,
    patch_length: int = 6,
    stride: int | None = None,
    latent_dim: int = 6,
    met_head: str = "gam",
    n_knots: int = 6,
    top_k: int | None = None,
    min_similarity: float | None = None,
    l2_penalty: float = 0.05,
    weights: str = "outcome",
    placebo: bool = True,
    inference: str = "conformal",
    ci_level: float = 0.95,
    conformal_grid_points: int = 31,
) -> JEPASCMResult:
    """Synthetic control on de-weathered outcomes, with donors ranked by latent similarity."""
    if weights not in ("outcome", "latent"):
        raise ValueError(f"weights must be 'outcome' or 'latent', got {weights!r}")
    if inference not in ("conformal", "hac"):
        raise ValueError(f"inference must be 'conformal' or 'hac', got {inference!r}")
    treated_unit = str(treated_unit)
    donor_tbl = jepa_select_donors(
        df,
        date_col=date_col,
        unit_col=unit_col,
        outcome_col=outcome_col,
        met_cols=met_cols,
        treated_unit=treated_unit,
        cutoff_date=cutoff_date,
        donors=donors,
        patch_length=patch_length,
        stride=stride,
        latent_dim=latent_dim,
        top_k=top_k,
        min_similarity=min_similarity,
        return_weights=True,
        l2_penalty=l2_penalty,
    ).copy()
    work, cutoff_ts = _prepare_panel(df, date_col, unit_col, outcome_col, cutoff_date)
    selected_rows = donor_tbl.loc[donor_tbl["selected"].astype(bool)]
    if selected_rows.empty:
        max_sim = float(donor_tbl["similarity"].max()) if not donor_tbl.empty else float("nan")
        raise ValueError(
            f"No candidate donors satisfy min_similarity={min_similarity!r} "
            f"(highest similarity is {max_sim:.3f})."
        )
    if weights == "latent":
        active = selected_rows.loc[selected_rows["weight"] > 1e-8]
        if active.empty:
            active = selected_rows
    else:
        active = selected_rows
    sel_donors = active["unit"].astype(str).tolist()
    latent_w: npt.NDArray[np.float64] = active["weight"].to_numpy(dtype=float)
    latent_w = (
        latent_w / float(np.sum(latent_w))
        if float(np.sum(latent_w)) > 0.0
        else np.full(len(sel_donors), 1.0 / len(sel_donors))
    )
    mcols = [c for c in met_cols if c in work.columns]

    def _deweather_unit(unit_id: str) -> tuple[pd.Series, pd.Series]:
        sub = _extract_unit_frame(work, unit_col, unit_id, date_col)
        idx_u = pd.DatetimeIndex(sub.index)
        y_u = pd.to_numeric(sub[outcome_col], errors="coerce").to_numpy(dtype=float)
        fit_m = np.asarray(idx_u < cutoff_ts, dtype=bool) & np.isfinite(y_u)
        if not mcols or int(fit_m.sum()) < 10:
            ser = pd.Series(y_u, index=idx_u, name=unit_id)
            return ser, ser
        C_full = _build_calendar_basis(idx_u, n_harmonics=2)
        M_pre, met_state = _build_met_design(
            sub.iloc[fit_m], mcols, met_head=met_head, degree=1, n_knots=n_knots
        )
        coef, _, x_mu, x_sd, _ = _ridge_cv_fit(
            np.hstack([C_full[fit_m], M_pre]), y_u[fit_m], alphas=(0.1, 1.0, 10.0, 50.0)
        )
        M_full, _ = _build_met_design(sub, mcols, state=met_state)
        y_dew = (
            y_u
            - _standardize_apply(np.hstack([C_full, M_full]), x_mu, x_sd)[:, C_full.shape[1] :]
            @ coef[C_full.shape[1] :, 0]
        )
        return pd.Series(y_u, index=idx_u, name=unit_id), pd.Series(
            y_dew, index=idx_u, name=unit_id
        )

    obs_tr, dew_tr = _deweather_unit(treated_unit)
    dew_donors = {d: _deweather_unit(d)[1] for d in sel_donors}
    common_idx = dew_tr.index
    for d_ser in dew_donors.values():
        common_idx = common_idx.intersection(d_ser.index)
    common_idx = common_idx.sort_values()
    panel = pd.DataFrame(
        {
            treated_unit: dew_tr.reindex(common_idx).to_numpy(dtype=float),
            **{d: dew_donors[d].reindex(common_idx).to_numpy(dtype=float) for d in sel_donors},
        },
        index=common_idx,
    )
    obs_tr_al = obs_tr.reindex(common_idx).to_numpy(dtype=float)
    pre_mask = np.asarray(pd.DatetimeIndex(common_idx) < cutoff_ts, dtype=bool)
    post_mask = ~pre_mask

    def _fit(target_u: str, pool: list[str], w_fixed: np.ndarray | None = None) -> dict[str, Any]:
        y = panel[target_u].to_numpy(dtype=float)
        X = panel[pool].to_numpy(dtype=float)
        ok_pre = pre_mask & np.isfinite(y) & np.all(np.isfinite(X), axis=1)
        if int(ok_pre.sum()) < 3:
            raise ValueError(
                "No aligned pre-cutoff timestamps with the treated unit and every selected donor observed."
            )
        if w_fixed is not None:
            w = w_fixed
        elif len(pool) == 1:
            w = np.ones(1, dtype=float)
        else:
            Xc = X[ok_pre] - X[ok_pre].mean(axis=0, keepdims=True)
            yc = y[ok_pre] - float(y[ok_pre].mean())
            lam = float(l2_penalty) * float(np.mean(np.sum(Xc**2, axis=0)))
            w = solve_simplex_weights_fast(Xc, yc, l2_penalty=lam)
        synth_raw = X @ w
        shift = float(np.mean(y[ok_pre] - synth_raw[ok_pre]))
        synth = synth_raw + shift
        effect = y - synth
        ok_post = post_mask & np.isfinite(effect)
        pre_rmspe = float(np.sqrt(np.mean(effect[ok_pre] ** 2)))
        post_rmspe = (
            float(np.sqrt(np.mean(effect[ok_post] ** 2))) if ok_post.any() else float("nan")
        )
        return {
            "w": w,
            "y": y,
            "synth": synth,
            "effect": effect,
            "shift": shift,
            "ok_post": ok_post,
            "pre_rmspe": pre_rmspe,
            "post_rmspe": post_rmspe,
            "n_fit": int(ok_pre.sum()),
        }

    fit = _fit(treated_unit, sel_donors, latent_w if weights == "latent" else None)
    w_vec, synth, effect, ok_post = fit["w"], fit["synth"], fit["effect"], fit["ok_post"]
    if np.any(ok_post):
        post_eff = effect[ok_post]
        att = float(np.mean(post_eff))
        att_pct = float(100.0 * att / max(abs(float(np.mean(synth[ok_post]))), 1e-12))
        pre_eff = effect[pre_mask & np.isfinite(effect)]
        hac_se = (
            float(
                np.hypot(
                    newey_west_se_mean(post_eff, bandwidth="andrews")[0],
                    newey_west_se_mean(pre_eff, bandwidth="andrews")[0],
                )
            )
            if int(ok_post.sum()) >= 4 and len(pre_eff) >= 4
            else float("nan")
        )
    else:
        att = att_pct = hac_se = float("nan")

    placebo_p, placebo_tbl = float("nan"), None
    if placebo and weights == "outcome" and len(sel_donors) >= 2 and np.any(ok_post):
        rows = []
        for d in sel_donors:
            try:
                pf = _fit(d, [u for u in sel_donors if u != d])
            except ValueError:
                continue
            rows.append(
                {
                    "unit": d,
                    "pre_rmspe": pf["pre_rmspe"],
                    "post_rmspe": pf["post_rmspe"],
                    "ratio": pf["post_rmspe"] / max(pf["pre_rmspe"], 1e-12),
                    "att": float(np.mean(pf["effect"][pf["ok_post"]]))
                    if pf["ok_post"].any()
                    else float("nan"),
                }
            )
        placebo_tbl = pd.DataFrame(rows)
        ratios = placebo_tbl["ratio"].to_numpy(dtype=float) if rows else np.empty(0)
        ratios = ratios[np.isfinite(ratios)]
        if ratios.size:
            r_tr = fit["post_rmspe"] / max(fit["pre_rmspe"], 1e-12)
            placebo_p = float((1 + np.sum(ratios >= r_tr)) / (1 + ratios.size))

    ci_low = ci_high = ci_p = float("nan")
    if inference == "conformal" and np.any(ok_post):
        from .inference import conformal_inference

        conf = conformal_inference(
            work,
            date_col=date_col,
            unit_col=unit_col,
            outcome_col=outcome_col,
            treated_unit=treated_unit,
            cutoff_date=str(cutoff_ts),
            donors=None if donors is None else [str(d) for d in donors],
            scm_backend="jepa",
            ci_level=float(ci_level),
            grid_points=int(conformal_grid_points),
            met_cols=list(met_cols),
            patch_length=patch_length,
            stride=stride,
            latent_dim=latent_dim,
            met_head=met_head,
            n_knots=n_knots,
            top_k=top_k,
            min_similarity=min_similarity,
            l2_penalty=l2_penalty,
            weights=weights,
            placebo=False,
            inference="hac",
        )
        ci_low, ci_high, ci_p = float(conf["low"]), float(conf["high"]), float(conf["p_value"])

    final_w = dict(zip(sel_donors, (float(v) for v in w_vec), strict=True))
    donor_tbl["latent_weight"] = donor_tbl["weight"].astype(float)
    donor_tbl["weight"] = donor_tbl["unit"].astype(str).map(lambda u: final_w.get(u, 0.0))
    return JEPASCMResult(
        synthetic=pd.DataFrame(
            {
                "observed": obs_tr_al,
                "deweathered": fit["y"],
                "synthetic": synth,
                "effect": effect,
            },
            index=common_idx,
        ),
        weights=pd.Series(w_vec, index=sel_donors, name="weight"),
        donor_table=donor_tbl,
        cutoff_date=cutoff_ts,
        att=att,
        att_pct=att_pct,
        att_hac_se=hac_se if np.isfinite(hac_se) else float("nan"),
        pre_rmspe=fit["pre_rmspe"],
        diagnostics={
            "n_pre": int(pre_mask.sum()),
            "n_post": int(post_mask.sum()),
            "n_pre_fit": fit["n_fit"],
            "n_post_missing": int(post_mask.sum() - ok_post.sum()),
            "n_donors_selected": len(sel_donors),
            "met_head": met_head,
            "weights": weights,
            "pre_level_alignment": fit["shift"],
            "placebo": placebo_tbl,
            "inference": inference,
        },
        placebo_p_value=placebo_p,
        att_ci_low=ci_low,
        att_ci_high=ci_high,
        att_p_value=ci_p,
    )
