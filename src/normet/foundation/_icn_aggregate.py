"""Merge directional draws, aggregate their distributions and assemble ICN results."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ._icn_records import _T, ICNDesign, ICNResult, _DirResult
from ._icn_serde import _design_hash
from ._quantile_math import eval_quantile_function, mixture_quantiles, quantile_grid_std
from .estimator import _qname


def _draw_weights(
    leads: Sequence[int],
    lead_tau: float,
    *,
    surprise_errors: Sequence[float] | None = None,
    surprise_tau: float = 0.0,
) -> np.ndarray:
    """Compute normalised non-negative draw weights from lead-time and surprise gating."""
    n = len(leads)
    if n == 0:
        return np.empty(0, dtype=float)
    log_w = np.zeros(n, dtype=float)
    if lead_tau and lead_tau > 0:
        log_w = log_w - np.asarray([float(lead) for lead in leads], dtype=float) / float(lead_tau)
    if surprise_tau and surprise_tau > 0.0 and surprise_errors and n % len(surprise_errors) == 0:
        err_arr = np.repeat(np.asarray(surprise_errors, dtype=float), n // len(surprise_errors))
        log_w = log_w + np.where(np.isfinite(err_arr), -((err_arr / float(surprise_tau)) ** 2), 0.0)
    finite_lw = np.isfinite(log_w)
    w = (
        np.exp(np.where(finite_lw, log_w - float(np.max(log_w[finite_lw])), -np.inf))
        if bool(finite_lw.any())
        else np.ones(n, dtype=float)
    )
    w_sum = float(w.sum())
    return (
        (np.ones(n, dtype=float) / float(n))
        if (not np.isfinite(w_sum) or w_sum <= 0.0)
        else (w / w_sum)
    )


def _aggregate(
    items: list[tuple[float, int]],
    mode: str,
    lead_tau: float,
    *,
    surprise_errors: Sequence[float] | None = None,
    surprise_tau: float = 0.0,
) -> float:
    """Aggregate ``(value, lead)`` draws with lead-time and optional surprise weighting."""
    if not items:
        return float("nan")
    vals = np.asarray([v for v, _ in items], dtype=float)
    if not np.all(np.isfinite(vals)):
        return float("nan")
    w = _draw_weights(
        [lead for _, lead in items],
        lead_tau,
        surprise_errors=surprise_errors,
        surprise_tau=surprise_tau,
    )
    if mode == "mean":
        return float(np.sum(w * vals))
    if mode == "median":
        order = np.argsort(vals, kind="stable")
        return float(vals[order][np.searchsorted(np.cumsum(w[order]), 0.5 - 1e-12, side="left")])
    lo, hi = np.percentile(vals, [10, 90])
    sel = (vals >= lo) & (vals <= hi)
    return (
        float(np.sum((w[sel] / w[sel].sum()) * vals[sel]))
        if (sel.sum() > 0 and float(w[sel].sum()) > 0.0)
        else float(np.sum(w * vals))
    )


def _enforce_monotone_quantiles(q_vals: np.ndarray, q_levels: np.ndarray) -> np.ndarray:
    """Enforce non-decreasing quantiles outward from the median along axis -2."""
    out = np.asarray(q_vals, dtype=float).copy()
    mid = int(np.argmin(np.abs(np.asarray(q_levels, dtype=float) - 0.5)))
    if mid > 0:
        out[..., : mid + 1, :] = np.minimum.accumulate(
            out[..., : mid + 1, :][..., ::-1, :], axis=-2
        )[..., ::-1, :]
    out[..., mid:, :] = np.maximum.accumulate(out[..., mid:, :], axis=-2)
    return out


def _empty_dir_result(fan_levels: tuple[float, ...]) -> _DirResult:
    return _DirResult(
        level_draws={},
        paired_draws={},
        anchor_count={},
        anchor_values={},
        mc_vars={},
        low_support=[],
        quantile_draws={},
        paired_quantile_draws={},
        factual_errors={},
        factual_draws={},
        fan_levels=fan_levels,
    )


def _mirror_map(m: Mapping[int, _T], n: int) -> dict[int, _T]:
    return {n - 1 - h: v for h, v in m.items()}


def _mirror_dir_result(r: _DirResult, n: int) -> _DirResult:
    """Mirror reversed-frame hour indices back onto the original orientation."""
    return _DirResult(
        level_draws=_mirror_map(r.level_draws, n),
        paired_draws=_mirror_map(r.paired_draws, n),
        anchor_count=_mirror_map(r.anchor_count, n),
        anchor_values=_mirror_map(r.anchor_values, n),
        mc_vars=_mirror_map(r.mc_vars, n),
        low_support=[(n - 1 - a, x) for a, x in r.low_support],
        quantile_draws=_mirror_map(r.quantile_draws, n),
        paired_quantile_draws=_mirror_map(r.paired_quantile_draws, n),
        factual_errors=_mirror_map(r.factual_errors, n),
        factual_draws=_mirror_map(r.factual_draws, n),
        n_anchors_candidate=r.n_anchors_candidate,
        n_anchors_used=r.n_anchors_used,
        n_anchors_skipped=r.n_anchors_skipped,
        skip_reasons=dict(r.skip_reasons),
        observed_support_scores=[
            {**entry, "anchor": n - 1 - int(entry["anchor"])} if "anchor" in entry else dict(entry)
            for entry in r.observed_support_scores
        ],
        sampled_draws_meta=list(r.sampled_draws_meta),
        gap_imputations=r.gap_imputations,
        fan_levels=r.fan_levels,
    )


def _merge_list_map(a: dict[int, list[Any]], b: dict[int, list[Any]]) -> dict[int, list[Any]]:
    out = {h: list(v) for h, v in a.items()}
    for h, vals in b.items():
        out.setdefault(h, []).extend(vals)
    return out


def _merge_counts(a: Mapping[str, int], b: Mapping[str, int]) -> dict[str, int]:
    out = dict(a)
    for k, v in b.items():
        out[k] = out.get(k, 0) + int(v)
    return out


def _merge_dir_results(fwd: _DirResult, revr: _DirResult, n: int) -> _DirResult:
    """Combine forward and reversed orientation results onto original hour indices."""
    rev = _mirror_dir_result(revr, n)
    keys = set(fwd.anchor_count) | set(rev.anchor_count)
    return _DirResult(
        level_draws=_merge_list_map(fwd.level_draws, rev.level_draws),
        paired_draws=_merge_list_map(fwd.paired_draws, rev.paired_draws),
        anchor_count={h: fwd.anchor_count.get(h, 0) + rev.anchor_count.get(h, 0) for h in keys},
        anchor_values=_merge_list_map(fwd.anchor_values, rev.anchor_values),
        mc_vars=_merge_list_map(fwd.mc_vars, rev.mc_vars),
        low_support=[*fwd.low_support, *rev.low_support],
        quantile_draws=_merge_list_map(fwd.quantile_draws, rev.quantile_draws),
        paired_quantile_draws=_merge_list_map(fwd.paired_quantile_draws, rev.paired_quantile_draws),
        factual_errors=_merge_list_map(fwd.factual_errors, rev.factual_errors),
        factual_draws=_merge_list_map(fwd.factual_draws, rev.factual_draws),
        n_anchors_candidate=fwd.n_anchors_candidate + rev.n_anchors_candidate,
        n_anchors_used=fwd.n_anchors_used + rev.n_anchors_used,
        n_anchors_skipped=fwd.n_anchors_skipped + rev.n_anchors_skipped,
        skip_reasons=_merge_counts(fwd.skip_reasons, rev.skip_reasons),
        observed_support_scores=[*fwd.observed_support_scores, *rev.observed_support_scores],
        sampled_draws_meta=[*fwd.sampled_draws_meta, *rev.sampled_draws_meta],
        gap_imputations=fwd.gap_imputations + rev.gap_imputations,
        fan_levels=fwd.fan_levels,
    )


def _quantile_frames(
    fans: Mapping[int, list[np.ndarray]],
    merged: _DirResult,
    req_qs: tuple[float, ...],
    index: pd.DatetimeIndex,
    design: ICNDesign,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Mixture quantiles over draws and anchors, their conditional summary, and the model SD.

    Both are read at ``req_qs`` off the fan each draw was stored with, so a quantile does not
    depend on which others were requested with it.
    """
    levels, targets = np.asarray(merged.fan_levels, dtype=float), np.asarray(req_qs, dtype=float)
    mix, cond = (np.full((len(req_qs), len(index)), np.nan) for _ in range(2))
    model_sd = np.full(len(index), np.nan)
    for h, blocks in fans.items():
        fan = np.concatenate(blocks)[:, :, None]  # (draws, levels, 1)
        leads, errors = [lead for _, lead in merged.level_draws[h]], merged.factual_errors.get(h)
        at_targets = eval_quantile_function(fan, levels, targets)[:, :, 0]
        for i in range(len(req_qs)):
            cond[i, h] = _aggregate(
                list(zip(at_targets[:, i], leads, strict=True)),
                design.aggregate,
                design.lead_tau,
                surprise_errors=errors,
                surprise_tau=design.surprise_tau,
            )
        w = _draw_weights(
            leads, design.lead_tau, surprise_errors=errors, surprise_tau=design.surprise_tau
        )
        ok = np.all(np.isfinite(fan[:, :, 0]), axis=1) & np.isfinite(w) & (w > 0.0)
        if not bool(ok.any()):
            continue
        fan, w = fan[ok], w[ok] / float(w[ok].sum())
        if len(levels) >= 2:
            fan = _enforce_monotone_quantiles(fan, levels)
            sd = quantile_grid_std(fan, levels, n_grid=128)[:, 0]
            model_sd[h] = float(np.sqrt(np.sum(w * sd**2)))
        mix[:, h] = mixture_quantiles(fan, levels, targets, weights=w)[:, 0]
    names = [_qname(q) for q in req_qs]
    return (
        pd.DataFrame(dict(zip(names, mix, strict=True)), index=index),
        pd.DataFrame(dict(zip(names, cond, strict=True)), index=index),
        model_sd,
    )


def _summarize_support(merged: _DirResult) -> dict[str, Any]:
    obs_entries = merged.observed_support_scores
    marginals = [
        float(e["marginal"]) for e in obs_entries if np.isfinite(e.get("marginal", np.nan))
    ]
    joints = [float(e["joint"]) for e in obs_entries if np.isfinite(e.get("joint", np.nan))]
    scores = [float(e["score"]) for e in obs_entries if np.isfinite(e.get("score", np.nan))]

    fallback_reasons: dict[str, int] = {}
    discontinuities = 0
    source_dates: list[Any] = []
    for rec in merged.sampled_draws_meta:
        for reason in rec.get("fallback_reasons", ()):
            fallback_reasons[reason] = fallback_reasons.get(reason, 0) + 1
        discontinuities += int(rec.get("n_discontinuous_draws", 0))
        if rec.get("source_dates"):
            source_dates.append({"anchor": rec.get("anchor"), "dates": list(rec["source_dates"])})
    return {
        "observed_in_pool": {
            "n_checked": len(obs_entries),
            "mean_marginal": float(np.mean(marginals)) if marginals else float("nan"),
            "mean_joint": float(np.mean(joints)) if joints else float("nan"),
            "mean_score": float(np.mean(scores)) if scores else float("nan"),
            "n_low_support": len(merged.low_support),
        },
        "sampled_draws": {
            "n_records": len(merged.sampled_draws_meta),
            "climatology_fallbacks": int(sum(fallback_reasons.values())),
            "fallback_reasons": fallback_reasons,
            "context_discontinuities": int(discontinuities),
            "source_dates": source_dates,
        },
    }


def _anchor_spread(anchor_values: dict[int, list[float]], n: int) -> np.ndarray:
    """Per-hour across-anchor standard deviation."""
    out = np.full(n, np.nan)
    for h, vals in anchor_values.items():
        if len(vals) >= 2:
            out[h] = float(np.nanstd(vals))
    return out


def _assemble_icn_result(
    *,
    index: pd.DatetimeIndex,
    observed_arr: np.ndarray,
    merged: _DirResult,
    design: ICNDesign,
    req_qs: tuple[float, ...] | None,
    ext_pool: bool,
    schema: str,
    past_only_cols: Sequence[str] = (),
) -> ICNResult:
    n = len(index)
    level_vals, paired_vals, factual_vals, weather_sd, mc_se = (
        np.full(n, np.nan) for _ in range(5)
    )
    contrib_arr = np.zeros(n, dtype=int)
    k_draws = max(1, int(design.n_resamples))
    for h in range(n):
        errs_h = merged.factual_errors.get(h)
        if merged.level_draws.get(h):
            level_vals[h] = _aggregate(
                merged.level_draws[h],
                design.aggregate,
                design.lead_tau,
                surprise_errors=errs_h,
                surprise_tau=design.surprise_tau,
            )
            if merged.mc_vars.get(h):
                vars_h = np.asarray(merged.mc_vars[h], dtype=float)
                mean_var = float(np.mean(vars_h))
                weather_sd[h] = float(np.sqrt(max(mean_var, 0.0)))
                if k_draws >= 2:
                    n_a = max(1, len(vars_h))
                    # Bessel-corrected sample variance s^2 = var_ddof0 * K / (K - 1),
                    # so Var(mean across A anchors x K draws) = mean(s^2) / (A * K).
                    unbiased_var = max(mean_var, 0.0) * (float(k_draws) / float(k_draws - 1))
                    mc_se[h] = float(np.sqrt(unbiased_var / float(k_draws * n_a)))
        if merged.paired_draws.get(h):
            paired_vals[h] = _aggregate(
                merged.paired_draws[h],
                design.aggregate,
                design.lead_tau,
                surprise_errors=errs_h,
                surprise_tau=design.surprise_tau,
            )
        if merged.factual_draws.get(h):
            factual_vals[h] = _aggregate(
                merged.factual_draws[h],
                design.aggregate,
                design.lead_tau,
                surprise_errors=errs_h,
                surprise_tau=design.surprise_tau,
            )
        if h in merged.anchor_count:
            contrib_arr[h] = merged.anchor_count[h]

    model_sd = np.full(n, np.nan)
    q_frame: pd.DataFrame | None = None
    cond_q_frame: pd.DataFrame | None = None
    pq_frame: pd.DataFrame | None = None
    cond_pq_frame: pd.DataFrame | None = None
    if req_qs is not None:
        q_frame, cond_q_frame, model_sd = _quantile_frames(
            merged.quantile_draws, merged, req_qs, index, design
        )
        pq_frame, cond_pq_frame, _ = _quantile_frames(
            merged.paired_quantile_draws, merged, req_qs, index, design
        )

    covered_mask = contrib_arr > 0
    covered_hours = int(np.count_nonzero(covered_mask))
    valid_mask = np.isfinite(level_vals)
    valid_idx = index[valid_mask]
    valid_ts = {
        "start": valid_idx[0].isoformat() if len(valid_idx) else None,
        "end": valid_idx[-1].isoformat() if len(valid_idx) else None,
        "n_valid": int(len(valid_idx)),
    }
    diagnostics: dict[str, Any] = {
        "design": dict(design.__dict__),
        "design_hash": _design_hash(design),
        "n_anchors": int(merged.n_anchors_used),
        "n_anchors_candidate": int(merged.n_anchors_candidate),
        "n_anchors_used": int(merged.n_anchors_used),
        "n_anchors_skipped": int(merged.n_anchors_skipped),
        "anchor_skip_reasons": dict(merged.skip_reasons),
        "covered_hours": covered_hours,
        "uncovered_hours": int(n - covered_hours),
        "total_hours": int(n),
        "overlap_summary": {
            "mean_contrib_covered": float(contrib_arr[covered_mask].mean())
            if covered_hours
            else 0.0,
            "max_contrib": int(contrib_arr.max()) if n else 0,
            "multi_anchor_hours": int(np.count_nonzero(contrib_arr > 1)),
        },
        "valid_timestamps": valid_ts,
        "schema": schema,
        "min_context": design.min_context,
        "low_support": list(merged.low_support),
        "support": _summarize_support(merged),
        "external_pool": ext_pool,
        "task_mode": design.task_mode,
        "freeze_at": design.freeze_at,
        "gap_imputations": int(merged.gap_imputations),
        "quantile_semantics": {
            "quantiles": "predictive_mixture",
            "conditional_quantiles": "conditional_summary",
            "fan_levels": list(merged.fan_levels),
            "note": (
                "Repeated runs with identical model weights and different weather seeds "
                "reflect finite weather-resampling variability (mc_se), not model uncertainty."
            ),
        },
    }
    if past_only_cols:
        diagnostics["past_only_covariates"] = list(past_only_cols)
    return ICNResult(
        level=pd.Series(
            level_vals, index=index, name="normalised" if schema == "normet" else "level"
        ),
        paired=pd.Series(paired_vals, index=index, name="paired"),
        weather_effect=pd.Series(observed_arr - level_vals, index=index, name="weather_effect"),
        spread_by_source=pd.DataFrame(
            {
                "anchor": _anchor_spread(merged.anchor_values, n),
                "mc": weather_sd,
                "weather": weather_sd,
                "model": model_sd,
                "mc_se": mc_se,
            },
            index=index,
        ),
        hour_contrib=pd.Series(contrib_arr, index=index, name="hour_contrib"),
        diagnostics=diagnostics,
        observed=pd.Series(observed_arr, index=index, name="observed"),
        quantiles=q_frame,
        paired_quantiles=pq_frame,
        factual=pd.Series(factual_vals, index=index, name="factual"),
        conditional_quantiles=cond_q_frame,
        paired_conditional_quantiles=cond_pq_frame,
    )
