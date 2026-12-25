# src/normet/causal/batch.py
"""Parallel batch SCM (:func:`scm_all`) and staggered multi-unit SCM (:func:`run_scm_staggered`)."""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import pandas as pd

from ..utils._config import resolve_workers
from ..utils._time import to_datetime_coerced
from ..utils.logging import get_logger
from ._common import (
    _coerce_post_agg,
    _format_cutoff_timestamp,
    _parallel_map,
    _permutation_pvalue,
)
from .placebo import _resolve_chronos_scm_kwargs
from .run_scm import run_scm

log = get_logger(__name__)
__all__ = ["run_scm_staggered", "scm_all"]
_NS_PER_DAY = 86_400_000_000_000.0


def scm_all(
    df: pd.DataFrame,
    *,
    date_col: str,
    outcome_col: str,
    unit_col: str,
    donors: list[str] | None,
    cutoff_date: str,
    scm_backend: str = "ascm",
    n_cores: int | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Run synthetic control across every unit in ``df`` in parallel."""
    units = sorted(pd.unique(df[unit_col]))
    is_chronos, run_kw = _resolve_chronos_scm_kwargs(scm_backend, kwargs)
    log.info(
        "scm_all: scm_backend=%s | cutoff=%s | units=%d | n_cores=%d",
        scm_backend,
        cutoff_date,
        len(units),
        resolve_workers(n_cores),
    )

    def _one(code: str) -> pd.DataFrame | None:
        try:
            syn = run_scm(
                df=df,
                date_col=date_col,
                outcome_col=outcome_col,
                unit_col=unit_col,
                treated_unit=code,
                donors=donors if donors is not None else [u for u in units if u != code],
                cutoff_date=cutoff_date,
                scm_backend=scm_backend,
                **run_kw,
            )
            out = syn.copy()
            out[unit_col] = code
            return out.reset_index().rename(columns={syn.index.name or "index": date_col})
        except Exception as e:
            log.warning("%s failed for unit %s: %s", scm_backend, code, e)
            return None

    pieces = [p for p in _parallel_map(_one, units, n_cores, serial=is_chronos) if p is not None]
    if not pieces:
        raise RuntimeError("All synthetic-control runs failed.")
    return pd.concat(pieces, ignore_index=True)


def _staggered_cutoffs(
    treated_units: list[str], cutoff_dates: list[str] | dict[str, str]
) -> list[tuple[str, pd.Timestamp]]:
    if isinstance(cutoff_dates, dict):
        if missing := [u for u in treated_units if u not in cutoff_dates]:
            raise ValueError(f"cutoff_dates is missing entries for treated units: {missing}")
        return [(u, pd.to_datetime(cutoff_dates[u])) for u in treated_units]
    if isinstance(cutoff_dates, (list, tuple)):
        if len(cutoff_dates) != len(treated_units):
            raise ValueError(
                f"cutoff_dates as a list must align with treated_units ({len(cutoff_dates)} != {len(treated_units)})."
            )
        return [(u, pd.to_datetime(c)) for u, c in zip(treated_units, cutoff_dates, strict=True)]
    raise ValueError(
        "cutoff_dates must be a list aligned with treated_units, or a dict mapping unit to cutoff date."
    )


def _panel_step_days(dates: pd.Series | pd.Index) -> float:
    """Median positive spacing between distinct panel dates, in days."""
    uniq = np.unique(
        np.sort(
            np.asarray(
                pd.DatetimeIndex(pd.unique(pd.to_datetime(dates))), dtype="datetime64[ns]"
            ).astype(np.int64)
        )
    )
    if uniq.size < 2:
        return 1.0
    pos = (diffs := np.diff(uniq).astype(float) / _NS_PER_DAY)[diffs > 0]
    return float(step) if pos.size and (step := float(np.median(pos))) > 0.0 else 1.0


def _period_positions(index: pd.DatetimeIndex, step_days: float) -> np.ndarray:
    """Accumulated integer panel-period position of each sorted date."""
    ns = np.diff(np.asarray(index, dtype="datetime64[ns]").astype(np.int64)).astype(float)
    return np.concatenate(
        ([0], np.cumsum(np.maximum(np.rint(ns / (_NS_PER_DAY * float(step_days))).astype(int), 0)))
    )


def _rel_event_series(
    syn: pd.DataFrame, cutoff_ts: pd.Timestamp, step_days: float = 1.0
) -> pd.Series:
    """Re-index an effect path onto event time in panel periods (``0 = first post-cutoff date``)."""
    s = syn.sort_index()
    idx = pd.to_datetime(s.index)
    post_pos = np.nonzero(np.asarray(idx >= cutoff_ts, dtype=bool))[0]
    if post_pos.size == 0:
        return pd.Series(dtype=float, name="effect")
    pos = _period_positions(idx, step_days)
    return pd.Series(
        s["effect"].to_numpy(dtype=float),
        index=pd.Index((pos - pos[int(post_pos[0])]).astype(int), name="event_time"),
        name="effect",
    )


def _donor_perm_tuples(
    donor_pool: list[str], n_slots: int, *, max_permutations: int, random_state: int
) -> list[tuple[str, ...]]:
    """Build distinct ``n_slots``-tuples of donors for the cross-unit permutation test."""
    n_donors, cap = len(donor_pool), int(max_permutations)
    if n_slots == 1:
        return [(u,) for u in donor_pool]
    if n_donors >= n_slots:
        if math.perm(n_donors, n_slots) <= cap:
            return list(itertools.permutations(donor_pool, n_slots))
        rng, arr, tries = (
            np.random.default_rng(random_state),
            np.asarray(donor_pool, dtype=object),
            0,
        )
        seen: set[tuple[Any, ...]] = set()
        out: list[tuple[Any, ...]] = []
        while len(out) < cap and tries < cap * 4:
            tries += 1
            if (
                cand := tuple(
                    str(x) for x in arr[rng.choice(n_donors, size=n_slots, replace=False)]
                )
            ) not in seen:
                seen.add(cand)
                out.append(cand)
        return out

    log.warning(
        "run_scm_staggered: fewer donors (%d) than treated units (%d); sampling with replacement.",
        n_donors,
        n_slots,
    )
    if n_donors == 1:
        return [(donor_pool[0],) * n_slots]
    if n_donors**n_slots <= cap:
        return list(itertools.product(donor_pool, repeat=n_slots))
    rng, arr = np.random.default_rng(random_state), np.asarray(donor_pool, dtype=object)
    return [tuple(str(x) for x in arr[rng.integers(0, n_donors, size=n_slots)]) for _ in range(cap)]


def run_scm_staggered(
    df: pd.DataFrame,
    *,
    treated_units: list[str],
    cutoff_dates: list[str] | dict[str, str],
    date_col: str,
    unit_col: str,
    outcome_col: str,
    donors: list[str] | None = None,
    scm_backend: str = "ascm",
    post_agg: str = "mean",
    include_not_yet_treated: bool = False,
    horizon: int | None = None,
    max_permutations: int = 2000,
    random_state: int = 7_654_321,
    n_cores: int | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Fit staggered multi-unit SCM with cross-unit permutation inference and dynamic event-study ATT(e)."""
    if not treated_units:
        raise ValueError("treated_units must not be empty.")
    if len(set(treated_units)) != len(treated_units):
        raise ValueError("treated_units must be unique.")
    if horizon is not None and int(horizon) < 1:
        raise ValueError(f"horizon must be >= 1 or None, got {horizon}")
    if int(max_permutations) < 1:
        raise ValueError(f"max_permutations must be >= 1, got {max_permutations}")

    d = df.copy()
    d[date_col] = to_datetime_coerced(d[date_col])
    all_units = list(sorted(pd.unique(d[unit_col])))
    if missing := [u for u in treated_units if u not in all_units]:
        raise ValueError(f"treated units not in the panel: {missing}")
    pairs, treated_set = _staggered_cutoffs(treated_units, cutoff_dates), set(treated_units)
    if donors is not None:
        if overlap := sorted(set(donors) & treated_set):
            raise ValueError(f"donors must not include treated units: {overlap}")
        donor_pool = [u for u in sorted(set(donors)) if u in all_units]
    else:
        donor_pool = [u for u in all_units if u not in treated_set]
    if not donor_pool:
        raise ValueError("No donor units left after excluding the treated units.")

    post_agg = _coerce_post_agg(post_agg, log)
    unit_dates = {u: pd.to_datetime(sub).sort_values() for u, sub in d.groupby(unit_col)[date_col]}
    panel_step_days = _panel_step_days(d[date_col])
    if no_post := [u for u, c in pairs if not (unit_dates[u] >= c).any()]:
        raise ValueError(
            f"No post-cutoff observations at/after the cutoff for treated units: {[(u, str(pd.to_datetime(c).date())) for u, c in pairs if u in no_post]}"
        )

    is_chronos, run_kw = _resolve_chronos_scm_kwargs(scm_backend, kwargs)
    log.info(
        "run_scm_staggered: scm_backend=%s | treated=%d | donors=%d | post_agg=%s | n_cores=%d",
        scm_backend,
        len(pairs),
        len(donor_pool),
        post_agg,
        resolve_workers(n_cores),
    )

    slot_specs = []
    for unit, c_ts in pairs:
        u_post = unit_dates[unit][unit_dates[unit] >= c_ts]
        u_sliced = False
        if horizon is not None:
            u_end = pd.Timestamp(
                u_post.iloc[
                    max(
                        int(
                            np.searchsorted(
                                _period_positions(pd.DatetimeIndex(u_post), panel_step_days),
                                int(horizon) - 1,
                                side="right",
                            )
                            - 1
                        ),
                        0,
                    )
                ]
            )
            u_sliced = True
        elif include_not_yet_treated:
            later_cutoffs = [c_v for v, c_v in pairs if v != unit and c_v > c_ts]
            if later_cutoffs:
                next_cutoff = min(later_cutoffs)
                u_clean = u_post[u_post < next_cutoff]
                if not u_clean.empty:
                    u_end = pd.Timestamp(u_clean.iloc[-1])
                    u_sliced = True
                else:
                    u_end = pd.Timestamp(unit_dates[unit].iloc[-1])
            else:
                u_end = pd.Timestamp(unit_dates[unit].iloc[-1])
        else:
            u_end = pd.Timestamp(unit_dates[unit].iloc[-1])

        pool_u = list(donor_pool) + (
            [v for v, c_v in pairs if v != unit and c_v > u_end] if include_not_yet_treated else []
        )
        slot_specs.append(
            (unit, c_ts, _format_cutoff_timestamp(c_ts), u_end if u_sliced else None, pool_u)
        )

    plc_run_kw = {k: v for k, v in run_kw.items() if k != "pre_holdout"}

    def _one(
        spec: tuple[Any, ...],
    ) -> tuple[str, Any, float, float, int, int, pd.Series, pd.DataFrame | None] | None:
        unit, cutoff, end_ts, pool, kind, key_tag = spec
        call_kw = run_kw if kind == "real" else plc_run_kw
        try:
            syn = run_scm(
                df=d.loc[d[date_col] <= end_ts] if end_ts is not None else df,
                date_col=date_col,
                unit_col=unit_col,
                outcome_col=outcome_col,
                treated_unit=unit,
                cutoff_date=cutoff,
                donors=pool,
                scm_backend=scm_backend,
                **call_kw,
            )
        except Exception as e:
            log.warning(
                "Staggered %s run failed for unit %s (cutoff %s): %s", kind, unit, cutoff, e
            )
            return None
        c_ts = pd.Timestamp(cutoff)
        syn_sub = syn[syn.index.to_series() <= end_ts] if end_ts is not None else syn
        pre, post = (
            syn_sub[syn_sub.index.to_series() < c_ts],
            syn_sub[syn_sub.index.to_series() >= c_ts],
        )
        stat, rel = (
            float(post["effect"].mean() if post_agg == "mean" else post["effect"].sum()),
            _rel_event_series(syn_sub, c_ts, panel_step_days),
        )
        if kind != "real":
            return (kind, key_tag, stat, float("nan"), len(pre), len(post), rel, None)
        pre_r2 = float("nan")
        if len(pre) >= 2:
            y_raw = pre["observed"].to_numpy(dtype=float)
            y_use: np.ndarray | None = None
            err: np.ndarray | None = None
            if "effect_holdout" in pre.columns:
                held = pre["effect_holdout"].to_numpy(dtype=float)
                h_mask = np.isfinite(y_raw) & np.isfinite(held)
                if int(h_mask.sum()) >= 2:
                    y_use, err = y_raw[h_mask], held[h_mask]
            if y_use is None or err is None:
                x_raw = pre["synthetic"].to_numpy(dtype=float)
                mask = np.isfinite(y_raw) & np.isfinite(x_raw)
                if int(mask.sum()) >= 2:
                    y_use, err = y_raw[mask], y_raw[mask] - x_raw[mask]
            if y_use is not None and err is not None:
                ss_tot = float(np.sum((y_use - y_use.mean()) ** 2))
                pre_r2 = 1.0 - float(np.sum(err**2)) / ss_tot if ss_tot > 0 else float("nan")
        return (kind, key_tag, stat, pre_r2, len(pre), len(post), rel, syn_sub)

    call_specs: list[tuple[Any, ...]] = [
        (u, c_str, end_ts, pool_u, "real", u) for u, _, c_str, end_ts, pool_u in slot_specs
    ]
    unique_plc_keys: dict[tuple[str, str, pd.Timestamp | None, tuple[str, ...]], list[int]] = {}
    for s_idx, (_, _, c_str, end_ts, pool_u) in enumerate(slot_specs):
        for pu in donor_pool:
            unique_plc_keys.setdefault((pu, c_str, end_ts, tuple(pool_u)), []).append(s_idx)
    plc_specs = list(unique_plc_keys.items())
    call_specs.extend(
        (pu, c_str, end_ts, [x for x in pool_key if x != pu], "placebo", idx_k)
        for idx_k, ((pu, c_str, end_ts, pool_key), _) in enumerate(plc_specs)
    )

    real, placebo, plc_rel = {}, {}, {}
    for r in _parallel_map(_one, call_specs, n_cores, serial=is_chronos):
        if r is None:
            continue
        kind, tag, stat, pre_r2, n_pre_r, n_post_r, rel, syn_eval = r
        if kind == "real" and syn_eval is not None:
            real[str(tag)] = (stat, pre_r2, n_pre_r, n_post_r, rel, syn_eval)
        elif kind == "placebo":
            (pu, _, _, _), s_indices = plc_specs[int(tag)]
            for s_idx in s_indices:
                placebo[(pu, s_idx)], plc_rel[(pu, s_idx)] = stat, rel

    if len(real) != len(pairs):
        raise RuntimeError(
            f"Staggered fits failed for treated units: {[u for u, _ in pairs if u not in real]}"
        )

    rows, unit_stats, unit_effect_frames = [], [], {}
    for s_idx, (unit, _, c_str, _, _) in enumerate(slot_specs):
        stat, pre_r2, n_pre_u, n_post_u, _, syn_eval = real[unit]
        unit_effect_frames[unit] = syn_eval
        refs = [placebo[(pu, s_idx)] for pu in donor_pool if (pu, s_idx) in placebo]
        rows.append(
            {
                "unit": unit,
                "cutoff_date": c_str,
                "n_pre": n_pre_u,
                "n_post": n_post_u,
                "pre_r2": pre_r2,
                "effect": stat,
                "p_value": _permutation_pvalue(stat, refs),
            }
        )
        unit_stats.append(stat)

    stat_obs = float(np.mean(unit_stats) if post_agg == "mean" else np.sum(unit_stats))
    perm_tuples = _donor_perm_tuples(
        donor_pool, len(pairs), max_permutations=max_permutations, random_state=random_state
    )
    pooled = [
        float(np.mean(vals_t) if post_agg == "mean" else np.sum(vals_t))
        for tup in perm_tuples
        if len(
            vals_t := [placebo[(tup[k], k)] for k in range(len(pairs)) if (tup[k], k) in placebo]
        )
        == len(pairs)
    ]
    rows.extend(
        [
            {
                "unit": "mean",
                "cutoff_date": None,
                "n_pre": None,
                "n_post": None,
                "pre_r2": None,
                "effect": stat_obs,
                "p_value": _permutation_pvalue(stat_obs, pooled),
            },
            {
                "unit": "median",
                "cutoff_date": None,
                "n_pre": None,
                "n_post": None,
                "pre_r2": None,
                "effect": float(np.median(unit_stats)),
                "p_value": float("nan"),
            },
        ]
    )
    out_df = pd.DataFrame(
        rows, columns=["unit", "cutoff_date", "n_pre", "n_post", "pre_r2", "effect", "p_value"]
    )

    real_rel_list = [real[u][4] for u, _ in pairs]
    if all_e := sorted({int(e) for s in real_rel_list for e in s.index}):
        e_index, u_to_col = (
            pd.Index(all_e, name="event_time"),
            {u: i for i, u in enumerate(donor_pool)},
        )
        real_mat = np.column_stack(
            [s.reindex(e_index).to_numpy(dtype=float) for s in real_rel_list]
        )
        m_plc = np.full((len(pairs), len(all_e), len(donor_pool)), np.nan, dtype=float)
        for (pu, s_idx), rel_s in plc_rel.items():
            if pu in u_to_col and not rel_s.empty:
                m_plc[s_idx, :, u_to_col[pu]] = rel_s.reindex(e_index).to_numpy(dtype=float)
        perm_idx = (
            np.array([[u_to_col[u] for u in tup] for tup in perm_tuples], dtype=int)
            if perm_tuples
            else np.empty((0, len(pairs)), dtype=int)
        )
        es_rows = []
        for ei, e_val in enumerate(all_e):
            if (active := np.flatnonzero(np.isfinite(real_mat[ei]))).size == 0:
                continue
            r_act, n_u = real_mat[ei][active], int(active.size)
            att_e, se_e = (
                float(np.mean(r_act)),
                (float(np.std(r_act, ddof=1) / np.sqrt(n_u)) if n_u >= 2 else float("nan")),
            )
            if perm_idx.shape[0] > 0:
                p_vals = np.column_stack([m_plc[k, ei, perm_idx[:, k]] for k in active])
                perm_e = p_vals[np.all(np.isfinite(p_vals), axis=1)].mean(axis=1)
            else:
                perm_e = np.empty(0, dtype=float)
            if perm_e.size > 0:
                if not np.isfinite(se_e) and perm_e.size >= 2:
                    se_e = float(np.std(perm_e, ddof=1))
                p_e, ci_lo, ci_hi = (
                    _permutation_pvalue(att_e, perm_e),
                    float(att_e - np.quantile(perm_e, 0.975)),
                    float(att_e - np.quantile(perm_e, 0.025)),
                )
            else:
                p_e, ci_lo, ci_hi = (
                    float("nan"),
                    (att_e - 1.96 * se_e if np.isfinite(se_e) else float("nan")),
                    (att_e + 1.96 * se_e if np.isfinite(se_e) else float("nan")),
                )
            es_rows.append(
                {
                    "event_time": int(e_val),
                    "att": att_e,
                    "se": se_e,
                    "ci_low": ci_lo,
                    "ci_high": ci_hi,
                    "p_value": p_e,
                    "n_units": n_u,
                }
            )
        es_df = pd.DataFrame(es_rows).set_index("event_time")
    else:
        es_df = pd.DataFrame(columns=["att", "se", "ci_low", "ci_high", "p_value", "n_units"])
        es_df.index.name = "event_time"

    out_df.attrs["event_study"], out_df.attrs["unit_effects"] = es_df, unit_effect_frames
    return out_df
