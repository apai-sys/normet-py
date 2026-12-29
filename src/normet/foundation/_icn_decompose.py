"""Uncertainty and meteorological attribution from ICN draws."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ._icn_aggregate import _aggregate
from ._icn_anchors import (
    _batch_limit_for,
    _compute_anchor_paired,
    _factual_error_seg,
    _iter_anchor_windows,
    _prepare_gap_covariates,
    _resolve_freeze_idx,
    _resolve_quantile_plan,
    _run_directions,
    _run_univariate_batch,
    _transform_target_values,
)
from ._icn_engine import ChronosICLPipeline
from ._icn_pool import (
    MetPool,
    _draw_pool_futures,
    _resolve_ext_pool,
    _resolve_met_cols,
    _reverse_frame,
)
from ._icn_types import ICLPipeline, ICNDesign, ICNDrawBank


def decompose_icn_uncertainty(bank: ICNDrawBank, *, direction: str | None = None) -> Any:
    """Zero-inference Law-of-Total-Variance decomposition over cached :class:`ICNDrawBank` draws."""
    # A subclass can delegate its override to this function. Use the base
    # implementation directly to avoid calling that override recursively.
    return ICNDrawBank.decompose_uncertainty(bank, direction=direction)


def _eval_icn_coalitions_dir(
    df: pd.DataFrame,
    target: str,
    design: ICNDesign,
    pipeline: ICLPipeline,
    players: list[tuple[str, list[str]]],
    coalitions: Sequence[frozenset[int]],
    met_cols: list[str],
    cols: list[str],
    estimate: str,
    external_pool: MetPool | None = None,
) -> dict[frozenset[int], tuple[dict[int, list[tuple[float, int]]], dict[int, list[float]]]]:
    """Evaluate all requested Shapley/sequential coalitions in one direction sharing CRN weather."""
    all_fixed, rng = frozenset(range(len(players))), np.random.default_rng(design.seed)
    obs_arr = df[target].to_numpy(dtype=float)
    work_target = _transform_target_values(obs_arr, design.log_transform)
    pool = external_pool if external_pool is not None else MetPool(df[met_cols], met_cols)
    draws_by_c: dict[frozenset[int], dict[int, list[tuple[float, int]]]] = {
        c: {} for c in coalitions
    }
    errs_by_c: dict[frozenset[int], dict[int, list[float]]] = {c: {} for c in coalitions}
    coal_res_cols = [
        (c, [f for i, (_, feats) in enumerate(players) if i not in c for f in feats])
        for c in coalitions
        if c != all_fixed
    ]
    has_met = bool(met_cols)
    qplan = _resolve_quantile_plan("chronos", None, pipeline, design)
    can_batch = bool(qplan.ask_qs) or hasattr(pipeline, "forecast_batch")
    batch_limit = _batch_limit_for(
        pipeline, 1 + len(coal_res_cols) * (design.n_resamples if met_cols else 0), can_batch
    )
    pending: list[
        tuple[
            int,
            int,
            int,
            tuple[np.ndarray, pd.DataFrame, pd.DataFrame],
            list[tuple[frozenset[int], list[tuple[np.ndarray, pd.DataFrame, pd.DataFrame]]]],
        ]
    ] = []
    pending_items, pending_horizon = 0, None

    def _flush() -> None:
        nonlocal pending, pending_items, pending_horizon
        if not pending:
            return
        flat_items = [
            item
            for _, _, _, fi, cbs in pending
            for item in (fi, *(ci for _, cis in cbs for ci in cis))
        ]
        preds_med, preds_q = _run_univariate_batch(
            pipeline, flat_items, cols, target, qplan, point_estimate=design.point_estimate
        )
        cursor = 0
        for s, e, gap_eff, _, coal_blocks in pending:
            fact_cursor = cursor
            pred_fact = preds_med[cursor][..., gap_eff:] if gap_eff > 0 else preds_med[cursor]
            fact_dq = (
                (
                    preds_q[cursor, qplan.dist_idx, gap_eff:]
                    if gap_eff > 0
                    else preds_q[cursor, qplan.dist_idx, :]
                )
                if (preds_q is not None and qplan.dist_idx)
                else None
            )
            cursor += 1
            obs_seg, z_obs_seg = obs_arr[s:e], work_target[s:e]
            err_seg = _factual_error_seg(obs_seg, z_obs_seg, pred_fact, design.log_transform)
            fact_level = np.maximum(np.expm1(pred_fact), 0.0) if design.log_transform else pred_fact
            if all_fixed in draws_by_c:
                vals_f = (
                    np.where(np.isfinite(obs_seg), np.maximum(obs_seg, 0.0), np.nan)
                    if (estimate == "paired" and design.log_transform)
                    else (obs_seg.copy() if estimate == "paired" else fact_level)
                )
                for offset, h in enumerate(range(s, e)):
                    draws_by_c[all_fixed].setdefault(h, []).append(
                        (float(vals_f[offset]), gap_eff + offset)
                    )
                    errs_by_c[all_fixed].setdefault(h, []).append(float(err_seg[offset]))
            for c, c_items in coal_blocks:
                n_cf = len(c_items)
                if n_cf > 0:
                    pred_cf = preds_med[cursor : cursor + n_cf]
                    preds_q_cf = preds_q[cursor : cursor + n_cf] if preds_q is not None else None
                    cursor += n_cf
                else:
                    pred_cf = np.repeat(preds_med[fact_cursor][None, :], design.n_resamples, axis=0)
                    preds_q_cf = (
                        np.repeat(preds_q[fact_cursor][None, :, :], design.n_resamples, axis=0)
                        if preds_q is not None
                        else None
                    )
                if gap_eff > 0:
                    pred_cf = pred_cf[..., gap_eff:]
                    preds_q_cf = preds_q_cf[..., gap_eff:] if preds_q_cf is not None else None
                _, _, cf_levels, _, paired = _compute_anchor_paired(
                    obs_seg,
                    z_obs_seg,
                    pred_fact,
                    pred_cf,
                    design,
                    has_met,
                    pred_fact_dist_q=fact_dq,
                    preds_dist_q_cf=preds_q_cf[:, qplan.dist_idx, :]
                    if (preds_q_cf is not None and qplan.dist_idx)
                    else None,
                    dist_q_arr=qplan.dist_q_arr if qplan.dist_idx else None,
                )
                for offset, h in enumerate(range(s, e)):
                    lead = gap_eff + offset
                    if estimate == "paired":
                        draws_by_c[c].setdefault(h, []).append((float(paired[offset]), lead))
                    else:
                        draws_by_c[c].setdefault(h, []).extend(
                            (float(v), lead) for v in cf_levels[:, offset]
                        )
                    errs_by_c[c].setdefault(h, []).append(float(err_seg[offset]))
        pending, pending_items, pending_horizon = [], 0, None

    freeze_idx = _resolve_freeze_idx(df, design)
    for (
        s,
        e,
        horizon,
        gap_eff,
        past,
        hist,
        factual_full,
        factual_target,
    ) in _iter_anchor_windows(df, work_target, design, freeze_idx=freeze_idx):
        factual_full, _ = _prepare_gap_covariates(factual_full, past, cols, gap_eff, design)
        full_horizon = gap_eff + horizon
        if (
            design.support_min_frac > 0
            and met_cols
            and pool.support_check(factual_target[met_cols])[0] < design.support_min_frac
        ):
            continue
        cf_future_mets = (
            _draw_pool_futures(pool, df.index[s - gap_eff : e], full_horizon, design, rng)
            if met_cols
            else []
        )
        if cf_future_mets is None:
            continue
        coal_blocks, entry_items = [], 1
        for c, res_c in coal_res_cols:
            if not met_cols or not res_c:
                c_items = (
                    [(hist, past, factual_full[cols])] * design.n_resamples if met_cols else []
                )
            else:
                c_items = []
                for fm in cf_future_mets:
                    ff = factual_full.copy()
                    ff[res_c] = fm[res_c].to_numpy()
                    c_items.append((hist, past, ff[cols]))
            coal_blocks.append((c, c_items))
            entry_items += len(c_items)
        if pending and (
            pending_horizon != full_horizon or pending_items + entry_items > batch_limit
        ):
            _flush()
        pending.append((s, e, gap_eff, (hist, past, factual_full[cols]), coal_blocks))
        pending_items += entry_items
        pending_horizon = full_horizon
        if not can_batch:
            _flush()
    _flush()
    return {c: (draws_by_c[c], errs_by_c[c]) for c in coalitions}


def _term_summary_row(term: str, kind: str, arr: np.ndarray) -> tuple[float, float, dict[str, Any]]:
    fin = arr[np.isfinite(arr)]
    m_val = float(np.mean(fin)) if fin.size else float("nan")
    s_val = float(np.std(fin)) if fin.size else float("nan")
    return (
        m_val,
        s_val,
        {
            "term": term,
            "kind": kind,
            "mean": m_val,
            "std": s_val,
            "mean_abs": float(np.mean(np.abs(fin))) if fin.size else float("nan"),
            "max_abs": float(np.max(np.abs(fin))) if fin.size else 0.0,
        },
    )


def icn_decompose(
    estimator: Any,
    df: pd.DataFrame,
    target: str = "value",
    *,
    design: ICNDesign | None = None,
    pipeline: ICLPipeline | None = None,
    met_features: list[str] | None = None,
    groups: Mapping[str, Sequence[str]] | None = None,
    attribution: str | None = None,
    n_permutations: int | None = None,
    estimate: str = "level",
    pool: MetPool | pd.DataFrame | None = None,
    include_diagnostics: bool = False,
    return_interactions: bool = False,
    past_only_covariates: Sequence[str] | None = None,
) -> Any:
    """In-context meteorological attribution and Shapley decomposition for Chronos."""
    from math import factorial

    from ..core.attribution import (
        _MET_RESULT_COLUMNS,
        ShapleyInteractionResult,
        _compute_interaction_indices,
        _met_result,
        _players_from_groups,
    )
    from .estimator import to_indexed_frame

    if estimate not in ("level", "paired"):
        raise ValueError(f"estimate must be 'level' or 'paired', got {estimate!r}")
    method = (
        attribution
        if attribution is not None
        else ("shapley" if (groups is not None or return_interactions) else "sequential")
    )
    if method not in ("sequential", "shapley"):
        raise ValueError(f"attribution must be 'sequential' or 'shapley', got {attribution!r}")
    if return_interactions and (method != "shapley" or n_permutations is not None):
        raise ValueError("`return_interactions=True` requires exact Shapley (n_permutations=None).")

    work = df.copy() if isinstance(df.index, pd.DatetimeIndex) else to_indexed_frame(df.copy())
    if target not in work.columns:
        raise KeyError(f"target {target!r} absent from df")
    design = design or ICNDesign.v1()
    if hasattr(estimator, "_check_index"):
        estimator._check_index(work.index)
    cols, met_cols, past_only_cols = _resolve_met_cols(
        estimator, work, target, met_features, past_only_covariates=past_only_covariates
    )
    if not met_cols:
        raise ValueError("icn_decompose requires at least one meteorological feature.")

    if groups is not None:
        players = _players_from_groups(groups, met_cols)
    else:
        reserved = [f for f in met_cols if f in _MET_RESULT_COLUMNS]
        if reserved:
            raise ValueError(
                f"meteorological feature(s) {reserved} clash with result column names; pass `groups` to give them different player names."
            )
        players = [(f, [f]) for f in met_cols]
    k_players = len(players)
    if method == "shapley" and n_permutations is None and k_players > 10:
        raise ValueError(
            f"exact Shapley over {k_players} features needs 2**{k_players} coalitions; pass `groups` or `n_permutations`."
        )

    all_fixed, none_fixed = frozenset(range(k_players)), frozenset[int]()
    orders_sampled: list[list[int]] = []
    if method == "sequential":
        needed = {frozenset(range(i)) for i in range(k_players + 1)}
    elif n_permutations is None:
        needed = {
            frozenset(i for i in range(k_players) if mask >> i & 1)
            for mask in range(1 << k_players)
        }
    else:
        rng_perm = np.random.default_rng(design.seed)
        needed = {none_fixed, all_fixed}
        for _ in range((int(n_permutations) + 1) // 2):
            perm = [int(i) for i in rng_perm.permutation(k_players)]
            for order in (perm, perm[::-1]):
                orders_sampled.append(order)
                cur = none_fixed
                for i in order:
                    cur = cur | {i}
                    needed.add(cur)

    coalitions = sorted(needed, key=lambda s: (len(s), sorted(s)))
    pipe = (
        pipeline
        if pipeline is not None
        else ChronosICLPipeline(estimator, past_only_cols=past_only_cols)
    )
    ext_pool = _resolve_ext_pool(pool, met_cols)
    n = len(work)
    fwd_map, rev_map = _run_directions(
        design.direction,
        work,
        ext_pool,
        _reverse_frame,
        lambda f, p: _eval_icn_coalitions_dir(
            f, target, design, pipe, players, coalitions, met_cols, cols, estimate, p
        ),
    )

    coal_series: dict[frozenset[int], np.ndarray] = {}
    for c in coalitions:
        arr = np.full(n, np.nan, dtype=float)
        for h in range(n):
            draws_h: list[tuple[float, int]] = []
            errs_h: list[float] = []
            if fwd_map is not None:
                draws_h.extend(fwd_map[c][0].get(h, ()))
                errs_h.extend(fwd_map[c][1].get(h, ()))
            if rev_map is not None:
                draws_h.extend(rev_map[c][0].get(n - 1 - h, ()))
                errs_h.extend(rev_map[c][1].get(n - 1 - h, ()))
            if draws_h:
                arr[h] = _aggregate(
                    draws_h,
                    design.aggregate,
                    design.lead_tau,
                    surprise_errors=errs_h,
                    surprise_tau=design.surprise_tau,
                )
        coal_series[c] = arr

    contribs: dict[str, np.ndarray] = {name: np.zeros(n, dtype=float) for name, _ in players}
    if method == "sequential":
        prev = none_fixed
        for idx, (name, _) in enumerate(players):
            cur_s = prev | {idx}
            contribs[name], prev = coal_series[cur_s] - coal_series[prev], cur_s
    elif n_permutations is None:
        wt = [
            factorial(s) * factorial(k_players - s - 1) / factorial(k_players)
            for s in range(k_players)
        ]
        for s_set in coalitions:
            for idx, (name, _) in enumerate(players):
                if idx not in s_set:
                    contribs[name] += wt[len(s_set)] * (
                        coal_series[s_set | {idx}] - coal_series[s_set]
                    )
    else:
        for order in orders_sampled:
            prev = none_fixed
            for idx in order:
                cur_s = prev | {idx}
                contribs[players[idx][0]] += coal_series[cur_s] - coal_series[prev]
                prev = cur_s
        for name, _ in players:
            contribs[name] /= float(len(orders_sampled))

    res_df = pd.DataFrame(
        {"observed": work[target].to_numpy(dtype=float)},
        index=pd.DatetimeIndex(work.index, name="date"),
    )
    frame = _met_result(
        res_df,
        coal_series[none_fixed],
        contribs,
        include_diagnostics=bool(include_diagnostics or return_interactions),
    )
    if not return_interactions:
        return frame

    pnames = [p[0] for p in players]
    main_dict, pair_dict = _compute_interaction_indices(pnames, coal_series, contribs)
    main_df, pair_df = (
        pd.DataFrame(main_dict, index=frame.index),
        pd.DataFrame(pair_dict, index=frame.index),
    )
    mean_mat = pd.DataFrame(np.zeros((k_players, k_players)), index=pnames, columns=pnames)
    std_mat = pd.DataFrame(np.zeros((k_players, k_players)), index=pnames, columns=pnames)
    summary_rows: list[dict[str, Any]] = []
    for i, name in enumerate(pnames):
        mv, sv, row = _term_summary_row(name, "main", main_df[name].to_numpy(dtype=float))
        mean_mat.iloc[i, i], std_mat.iloc[i, i] = mv, sv
        summary_rows.append(row)
        for j in range(i + 1, k_players):
            pn = f"{name}:{pnames[j]}"
            mv, sv, row = _term_summary_row(pn, "interaction", pair_df[pn].to_numpy(dtype=float))
            mean_mat.iloc[i, j] = mean_mat.iloc[j, i] = mv
            std_mat.iloc[i, j] = std_mat.iloc[j, i] = sv
            summary_rows.append(row)
    summary_df = pd.DataFrame(
        summary_rows, columns=["term", "kind", "mean", "std", "mean_abs", "max_abs"]
    )
    if not summary_df.empty:
        summary_df = summary_df.sort_values(
            ["std", "mean_abs"], ascending=[False, False]
        ).reset_index(drop=True)
    return ShapleyInteractionResult(
        decomposition=frame,
        main_effects=main_df,
        pairwise=pair_df,
        mean_matrix=mean_mat,
        std_matrix=std_mat,
        summary=summary_df,
    )
