# src/normet/causal/bands.py
"""Effect bands, bootstrap/jackknife uncertainty quantification, and event-study plotting."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from ..utils._config import DEFAULT_SEED, resolve_workers
from ..utils._time import to_datetime_coerced
from ..utils.logging import get_logger
from ..viz import style as S
from ..viz.style import styled
from ._common import _att_noise_variance, _holdout_blocks, _parallel_map, _welch_dof
from .run_scm import run_scm

log = get_logger(__name__)
_SMALL_POOL_BLOCK_DAYS = 7

__all__ = [
    "effect_bands_space",
    "effect_bands_time",
    "uncertainty_bands",
    "plot_effect_with_bands",
    "plot_event_study",
    "plot_uncertainty_bands",
]


def _eff_cores(n_cores: int | None) -> int:
    """Resolve worker count: explicit value, else the allocation minus one."""
    return resolve_workers(n_cores)


def _ensure_ax(ax: Any) -> Any:
    if ax is None:
        import matplotlib.pyplot as plt

        _, ax = plt.subplots(figsize=(8, 3), layout="constrained")
    return ax


def _finish_effect_ax(
    ax: Any,
    title: str,
    *,
    time_axis: bool = False,
    xlabel: str | None = None,
    margin_x: float = 0.0,
) -> Any:
    ax.set_title(title)
    if time_axis:
        S.format_time_axis(ax)
    elif xlabel is not None:
        ax.set_xlabel(xlabel)
    ax.set_ylabel("Effect (observed − synthetic)")
    ax.margins(x=margin_x)
    S.legend(ax)
    S.grid(ax)
    return ax


def effect_bands_space(
    placebo_space_out: dict, level: float = 0.95, method: str = "quantile"
) -> pd.DataFrame:
    """Build pivotal-inversion per-time uncertainty bands from :func:`placebo_in_space` output."""
    df_true = placebo_space_out.get("treated")
    if df_true is None or "effect" not in df_true.columns:
        raise ValueError(
            "`placebo_space_out['treated']` must be a DataFrame with an 'effect' column."
        )
    effect = df_true["effect"]
    out = pd.DataFrame({"effect": effect}, index=df_true.index)
    if not (plc_dict := placebo_space_out.get("placebos", {}) or {}):
        out["lower"] = out["upper"] = np.nan
        return out

    plc_mat = pd.concat(
        [
            d[k]
            if k in d.columns
            else (d["effect"].rename(k) if "effect" in d.columns else d.iloc[:, 0].rename(k))
            for k, d in plc_dict.items()
        ],
        axis=1,
    ).reindex(df_true.index)
    if method == "quantile":
        alpha = (1.0 - level) / 2.0
        q_low, q_high = plc_mat.quantile(alpha, axis=1), plc_mat.quantile(1.0 - alpha, axis=1)
        out["lower"], out["upper"], out["plc_q_low"], out["plc_q_high"] = (
            effect - q_high,
            effect - q_low,
            q_low,
            q_high,
        )
        out["plc_p10"], out["plc_p90"] = (
            plc_mat.quantile(0.10, axis=1),
            plc_mat.quantile(0.90, axis=1),
        )
    elif method == "std":
        from scipy.stats import norm

        z, mu, sd = (
            float(norm.ppf(0.5 + level / 2.0)),
            plc_mat.mean(axis=1),
            plc_mat.std(axis=1, ddof=1),
        )
        out["lower"], out["upper"], out["plc_mean"], out["plc_std"], out["z"] = (
            effect - mu - z * sd,
            effect - mu + z * sd,
            mu,
            sd,
            z,
        )
    else:
        raise ValueError("`method` must be 'quantile' or 'std'.")
    return out


def effect_bands_time(
    placebo_time_out: dict,
    *,
    level: float = 0.95,
    method: str = "quantile",
    horizon: int | None = None,
    return_segments: bool = False,
) -> dict:
    """Build event-time uncertainty bands from :func:`placebo_in_time` output."""
    plc_dict = placebo_time_out.get("placebos") or {}
    if not isinstance(plc_dict, dict) or not plc_dict:
        raise ValueError(
            "`placebo_time_out['placebos']` must be a non-empty dict of cutoff -> DataFrame."
        )

    pairs = [
        (str(cutoff), seg)
        for cutoff, df_eff in plc_dict.items()
        if isinstance(df_eff, pd.DataFrame)
        and not df_eff.empty
        and (
            seg := (df_eff["effect"] if "effect" in df_eff.columns else df_eff.iloc[:, 0]).to_numpy(
                dtype=float
            )
        ).size
        >= 2
    ]
    if not pairs:
        raise ValueError(
            "No valid placebo segments could be constructed from `placebo_in_time` output."
        )
    labels, segments = [p[0] for p in pairs], [p[1] for p in pairs]
    K = int(min(s.size for s in segments)) if horizon is None else int(horizon)
    if K <= 0:
        raise ValueError("`horizon` must be a positive integer.")

    M = np.vstack([seg[:K] for seg in segments])
    if M.shape != (len(segments), K):
        raise RuntimeError("Failed to assemble placebo matrix with the requested horizon.")
    idx_k = pd.RangeIndex(start=0, stop=K, step=1, name="event_time")
    out = pd.DataFrame(index=idx_k)

    eff_k: np.ndarray | None = None
    df_true = placebo_time_out.get("treated")
    if isinstance(df_true, pd.DataFrame) and "effect" in df_true.columns and not df_true.empty:
        cut_raw = placebo_time_out.get("cutoff_date") or df_true.attrs.get("cutoff_date")
        if cut_raw is not None:
            post_s = df_true.loc[df_true.index >= pd.to_datetime(cut_raw), "effect"]
        else:
            plc_max_ts = [
                df_eff.index.max()
                for df_eff in plc_dict.values()
                if isinstance(df_eff, pd.DataFrame)
                and isinstance(df_eff.index, pd.DatetimeIndex)
                and not df_eff.empty
            ]
            post_s = (
                df_true.loc[df_true.index > max(plc_max_ts), "effect"]
                if plc_max_ts
                else df_true["effect"].iloc[-K:]
            )
        arr_t = post_s.to_numpy(dtype=float)
        eff_k = np.full(K, np.nan, dtype=float)
        n_copy = min(K, arr_t.size)
        if n_copy > 0:
            eff_k[:n_copy] = arr_t[:n_copy]
        out["effect"] = eff_k

    has_eff = eff_k is not None and bool(np.any(np.isfinite(eff_k)))
    if method == "quantile":
        alpha = (1.0 - float(level)) / 2.0
        q_low = np.nanquantile(M, alpha, axis=0)
        q_high = np.nanquantile(M, 1.0 - alpha, axis=0)
        if has_eff and eff_k is not None:
            out["lower"], out["upper"] = eff_k - q_high, eff_k - q_low
        else:
            out["lower"], out["upper"] = q_low, q_high
        out["plc_q_low"], out["plc_q_high"] = q_low, q_high
        out["p10"], out["p90"] = np.nanpercentile(M, 10, axis=0), np.nanpercentile(M, 90, axis=0)
    elif method == "std":
        from scipy.stats import norm

        z, mu, sd = (
            float(norm.ppf(0.5 + float(level) / 2.0)),
            np.nanmean(M, axis=0),
            np.nanstd(M, axis=0, ddof=1),
        )
        out["mean"], out["std"] = mu, sd
        out["plc_mean"], out["plc_std"] = mu, sd
        if has_eff and eff_k is not None:
            out["lower"], out["upper"] = eff_k - mu - z * sd, eff_k - mu + z * sd
        else:
            out["lower"], out["upper"] = mu - z * sd, mu + z * sd
    else:
        raise ValueError("`method` must be 'quantile' or 'std'.")
    return {
        "bands": out,
        "segments": pd.DataFrame(M.T, index=idx_k, columns=labels) if return_segments else None,
        "cutoffs": labels,
    }


def _out_of_sample_error(
    effect: np.ndarray,
    pre_rows: np.ndarray,
    n_donors: int,
    holdout: np.ndarray | None = None,
    *,
    holdout_point: bool = True,
) -> tuple[float, float, float, int, int] | None:
    """Per-period out-of-sample variance and the ATT's noise parts, from the pre-period fit.

    The per-period variance is the pre-period residual mean square, scaled by
    ``n_pre / (n_pre - k)`` with ``k = min(n_donors + 1, n_pre // 2)`` for the
    degrees of freedom the fit spent, plus the level-calibration variance.
    ``holdout``, where given, holds pre-period effects predicted with their own
    block hidden. They are out of sample already and always set the ATT's level
    term. With ``holdout_point`` they replace the in-sample residuals in the
    per-period variance too, with ``k = 0``.
    Returns ``None`` on a pre period too short to say anything.
    """
    held = holdout[pre_rows] if holdout is not None else np.empty(0)
    held = held[np.isfinite(held)]
    pre_in = effect[pre_rows]
    pre_in = pre_in[np.isfinite(pre_in)]
    from_held = held.size >= 4
    pre = held if from_held and holdout_point else pre_in
    n0 = int(pre.size)
    if n0 < 4:
        return None
    k = 0 if from_held and holdout_point else min(int(n_donors) + 1, n0 // 2)
    post = effect[~pre_rows]
    v1, v0, lrv0, nu1, nu0 = _att_noise_variance(post, pre)
    level = lrv0 / n0 if np.isfinite(lrv0) else 0.0
    point = float(np.mean(pre * pre)) * n0 / max(n0 - k, 1) + level
    if from_held and not holdout_point:
        v1, v0, _, nu1, nu0 = _att_noise_variance(post, held)
    return point, v1, v0, nu1, nu0


# Backends that fit a treated unit with a gap in its record, so a refit without one of
# its pre-period blocks predicts that block. mcnnm and mlscm hold out natively.
_NATIVE_HOLDOUT = frozenset({"mcnnm", "mlscm"})
_REFIT_HOLDOUT = frozenset({"scm", "ascm", "sdid", "abadie", "did", "robust"})


def _refit_held_out_effects(
    df: pd.DataFrame,
    observed: pd.Series,
    pre_rows: np.ndarray,
    *,
    donors: list[str],
    run_kw: dict[str, Any],
) -> np.ndarray:
    """The treated unit's pre-period effects, each block predicted by a refit without it.

    The treated unit's observed pre-period rows are split into contiguous blocks
    about as long as the post period. Each block is dropped from ``df`` in turn,
    the backend is refitted on the rest, and its synthetic predicts the block as
    it predicts the post period. Returns the held-out effects on those rows,
    ``NaN`` elsewhere.
    """
    out = np.full(len(observed), np.nan)
    obs = observed.to_numpy(dtype=float)
    rows = np.flatnonzero(pre_rows & np.isfinite(obs))
    if rows.size < 4:
        return out
    n_post = int((~pre_rows).sum())
    date_col, unit_col = run_kw["date_col"], run_kw["unit_col"]
    is_treated = (df[unit_col] == run_kw["treated_unit"]).to_numpy()
    for blk in _holdout_blocks(rows, n_post if n_post > 0 else rows.size // 4):
        hide = is_treated & df[date_col].isin(observed.index[blk]).to_numpy()
        try:
            syn = run_scm(df=df.loc[~hide], donors=donors, **run_kw)["synthetic"]
        except Exception as e:
            log.debug("held-out refit of %d pre-period rows failed: %s", blk.size, e)
            continue
        out[blk] = obs[blk] - syn.reindex(observed.index).to_numpy(dtype=float)[blk]
    return out


def uncertainty_bands(
    df: pd.DataFrame,
    date_col: str,
    unit_col: str,
    outcome_col: str,
    treated_unit: str,
    cutoff_date: str,
    donors: list[str] | None = None,
    *,
    scm_backend: str = "ascm",
    method: str = "jackknife",
    B: int = 200,
    random_state: int = DEFAULT_SEED,
    donor_frac: float = 0.8,
    bootstrap_mode: str = "subsample",
    time_block_days: int | None = None,
    ci_level: float = 0.95,
    n_cores: int | None = None,
    out_of_sample: bool = True,
    **kwargs: Any,
) -> dict:
    """Pointwise bands and an ATT interval from donor resampling via :func:`run_scm`.

    The effect estimate at a post-period time is off by two errors
    (Cattaneo, Feng & Titiunik 2021):

    * **In-sample:** the error of the donor weights, which the resampled
      paths measure.
    * **Out-of-sample:** the treated unit's own shock at that time, which no
      refit of the donors can see.

    With ``out_of_sample=True`` (the default) the second error enters too. Its
    variance is the pre-period residual mean square, with a degrees-of-freedom
    correction for the fit, plus the level-calibration variance (the
    pre-period long-run variance over its length). The two errors are added in
    quadrature to each pointwise half-width.

    The test panels are null panels with AR(1) noise (phi = 0.7), persistent
    common factors and 20 donors, 100 per backend. On them the 95 %
    pointwise bands covered 0.95-0.97 of the post-cutoff points for
    ``scm``, ``ascm`` and ``sdid``, by jackknife and by bootstrap. Without the
    out-of-sample term they covered 0.42-0.61: a measure of the sensitivity
    to the donor pool, not of the effect's uncertainty. ``out_of_sample=False`` gives that former
    band.

    ``mcnnm`` and ``mlscm`` fit the treated unit's observed pre-period outcomes:
    MC-NNM through its low-rank term, ``mlscm`` through a learner trained on
    what its linear base leaves. Their in-sample residuals had an RMSE of 0.71
    and 0.63 against 1.12 and 1.16 after the cutoff, and no degrees-of-freedom
    count repairs that.
    For these two the out-of-sample term is therefore taken from held-out
    pre-period effects (``pre_holdout=True``). Each block of the pre period,
    as long as the post period, is predicted with that block hidden. Those
    errors are out of sample as the post period's are, so they hold the fit's
    own error at a new time as well as the treated unit's shock. The pointwise
    half-width is then the out-of-sample term alone: adding the refits' spread
    would count the fit's error twice. The pointwise bands covered 0.97 on
    ``mcnnm`` (120 panels) and 0.944 on ``mlscm`` (60 panels), by either
    method. With the refits' spread and the in-sample term they covered 0.82
    and 0.926 by jackknife.

    The ATT (post-period mean effect) is returned with ``att_se``,
    ``att_low``, ``att_high`` and ``att_p_value``. Its variance is the spread
    of the resampled ATTs plus two noise parts, as in
    :func:`conformal_effect_interval`: the post-period noise and the level
    calibration. It is referred to Student t with Welch-Satterthwaite degrees
    of freedom. The level-calibration part comes from held-out pre-period
    effects on every backend that has them. On ``scm``, ``ascm``, ``sdid``,
    ``abadie``, ``did`` and ``robust`` each block is dropped from the treated
    unit's record and the backend is refitted without it: one refit per
    block, about ``n_pre / n_post`` blocks and at least two.
    ``pre_holdout=False`` skips them. An in-sample fit absorbs
    the persistent part of the error, the weights' error times the donors'
    drift, and the jackknife misses it where the weights are sparse: dropping a
    donor whose weight is zero changes nothing. With the held-out level term
    the jackknife ATT interval covered (200 panels per backend, 60 for
    ``abadie``):

    * ``scm`` 0.945 (0.925 with the in-sample term);
    * ``ascm`` 0.965 (0.94);
    * ``sdid`` 0.96 (0.95);
    * ``robust`` 0.94 (0.92);
    * ``abadie`` 0.967 (0.933);
    * ``did`` 0.84 (0.77). ``did`` assumes parallel trends, which do not hold
      on these panels.

    By bootstrap (``B = 60``, 100 panels) it covered 0.94 / 0.93 / 0.97 on
    ``scm`` / ``ascm`` / ``sdid``. On those backends the pointwise bands keep
    the in-sample term: the refits' spread carries the error's profile over
    time, which a flat held-out term would lose. On ``abadie``, held-out
    effects alone covered 0.935 pointwise, against 0.961.

    ``mcnnm``'s ATT error is mostly a persistent prediction error, the
    loadings' error times the factors over the post period. Bootstrap subsets
    of 80 % of the donors move the loadings enough to see it: the ATT interval
    covered 0.97 (60 panels). Leaving out one donor at a time barely moves
    them, so the jackknife ATT interval covered 0.78 (0.68 before the held-out
    term). ``mlscm``'s learner moves a lot when a donor is dropped: its
    jackknife ATT interval covered 0.967, its bootstrap one 0.933 (60 panels,
    ``B = 40``).
    :func:`conformal_inference` stays the reference for the ATT on every
    backend but ``did`` (0.95-0.97).
    ``treated`` carries the held-out effects as ``effect_holdout``; passed to
    :func:`conformal_effect_interval`, they raise its coverage too.
    ``out_of_sample_sd`` is the per-period out-of-sample standard deviation.
    """
    from scipy.stats import norm

    bmode = (bootstrap_mode or "subsample").lower()
    if bmode not in {"subsample", "replace"}:
        raise ValueError(
            f"`bootstrap_mode` must be 'subsample' or 'replace', got {bootstrap_mode!r}"
        )

    rng, df = np.random.default_rng(random_state), df.copy()
    if not pd.api.types.is_datetime64_dtype(df[date_col]):
        df[date_col] = to_datetime_coerced(df[date_col])
    if df[date_col].isna().any():
        raise ValueError("Non-parseable dates found; clean 'date_col' first.")

    cutoff_ts = pd.to_datetime(cutoff_date)
    base_donors = [
        u
        for u in (donors if donors is not None else sorted(df[unit_col].unique()))
        if u != treated_unit
    ]
    if len(base_donors) < 3:
        raise ValueError("Need at least 3 donors in the pool.")

    common = {
        "date_col": date_col,
        "unit_col": unit_col,
        "outcome_col": outcome_col,
        "treated_unit": treated_unit,
        "cutoff_date": cutoff_date,
        "scm_backend": scm_backend,
        **kwargs,
    }
    # Held-out effects serve the base fit's out-of-sample term only; the refits
    # measure the weights' error and would compute them for nothing.
    holdout_req = common.pop("pre_holdout", None)
    want_holdout = bool(out_of_sample) if holdout_req is None else bool(holdout_req)
    backend_l = str(scm_backend).lower()
    base_kw = dict(common)
    if want_holdout and backend_l in _NATIVE_HOLDOUT:
        base_kw["pre_holdout"] = True
    df_true = run_scm(df=df, donors=base_donors, **base_kw)
    effect_index = df_true.index
    eff_true = df_true["effect"].to_numpy(dtype=float)
    pre_rows = np.asarray(pd.DatetimeIndex(effect_index) < cutoff_ts, dtype=bool)
    if want_holdout and backend_l in _REFIT_HOLDOUT and "effect_holdout" not in df_true:
        df_true = df_true.copy()
        df_true["effect_holdout"] = _refit_held_out_effects(
            df, df_true["observed"], pre_rows, donors=base_donors, run_kw=common
        )
    holdout = (
        df_true["effect_holdout"].to_numpy(dtype=float)
        if "effect_holdout" in df_true.columns
        else None
    )
    # mcnnm and mlscm fit the treated unit's pre-period outcomes, so only held-out
    # effects measure their per-period error. The other backends' in-sample residuals
    # do, after the degrees-of-freedom correction, and their refits' spread carries
    # the error's profile over time; there the held-out effects set the ATT's level
    # term only, where they see the persistent error an in-sample fit absorbs.
    holdout_point = backend_l in _NATIVE_HOLDOUT
    oos = (
        _out_of_sample_error(
            eff_true, pre_rows, len(base_donors), holdout, holdout_point=holdout_point
        )
        if out_of_sample
        else None
    )
    oos_sd = float(np.sqrt(oos[0])) if oos is not None else 0.0
    # Where held-out effects set the per-period term (mcnnm, mlscm), they are out of
    # sample as the post period is: their error holds the fit's own error at a new time
    # as well as the treated unit's shock. The refits' pointwise spread is part of the
    # former, so adding it would count it twice. The ATT still takes the refits'
    # spread: the held-out effects enter it only through the level calibration, which
    # does not see an error that persists over the post period.
    held_oos = (
        holdout_point
        and oos is not None
        and holdout is not None
        and int(np.isfinite(holdout[pre_rows]).sum()) >= 4
    )

    def _att_parts(paths_post_means: np.ndarray, in_scale: float, in_dof: int) -> dict:
        att = float(np.nanmean(eff_true[~pre_rows])) if (~pre_rows).any() else float("nan")
        means = paths_post_means[np.isfinite(paths_post_means)]
        v_in = float(np.var(means, ddof=1)) * in_scale * in_scale if means.size > 1 else 0.0
        parts = [(v_in, max(int(in_dof), 1))]
        if oos is not None:
            parts += [(oos[1], oos[3]), (oos[2], oos[4])]
        var = sum(v for v, _ in parts if np.isfinite(v))
        se = float(np.sqrt(var))
        dof = _welch_dof(parts)
        from scipy.stats import t as _t

        if se > 0.0 and np.isfinite(se):
            q = float(_t.ppf(0.5 + float(ci_level) / 2.0, dof)) * se
            p = float(min(max(2.0 * _t.sf(abs(att) / se, dof), 0.0), 1.0))
        else:
            # no spread was estimated: that is an unknown interval, not a zero-width one
            q, p = float("nan"), float("nan")
        return {
            "att": att,
            "att_se": se,
            "att_low": att - q,
            "att_high": att + q,
            "att_p_value": p,
            "out_of_sample_sd": oos_sd,
        }

    if method.lower() == "bootstrap":
        n_base = len(base_donors)
        pre_mask = df[date_col] < cutoff_ts
        df_pre_raw, df_post_raw = df.loc[pre_mask].copy(), df.loc[~pre_mask].copy()
        pre_norm = pd.to_datetime(df_pre_raw[date_col]).dt.normalize()
        pre_days = [pd.Timestamp(d) for d in np.sort(np.asarray(pre_norm.unique()))]

        block_len = (
            min(int(time_block_days), len(pre_days))
            if (
                time_block_days is not None
                and int(time_block_days) > 0
                and len(pre_days) >= int(time_block_days)
            )
            else 0
        )
        if block_len == 0 and n_base <= 3 and len(pre_days) >= 2:
            block_len = min(_SMALL_POOL_BLOCK_DAYS, len(pre_days) - 1)
            log.warning(
                "uncertainty_bands: %d donors cannot vary across donor resamples; using moving-block time resampling (block=%d days).",
                n_base,
                block_len,
            )
        do_time_block = block_len > 0
        day_groups = (
            {pd.Timestamp(day): grp.copy() for day, grp in df_pre_raw.groupby(pre_norm, sort=False)}
            if do_time_block
            else {}
        )

        k_req = max(3, int(round(n_base * float(donor_frac))))
        if do_time_block and float(donor_frac) >= 1.0:
            pure_time_mbb, bmode_eff, k, scale = True, "pure_time", n_base, 1.0
        elif bmode == "subsample":
            pure_time_mbb = False
            if n_base <= 3 and not do_time_block:
                log.warning(
                    "uncertainty_bands: bootstrap_mode='subsample' with %d donors and one-day pre-period; falling back to 'replace'.",
                    n_base,
                )
                bmode_eff, k, scale = "replace", n_base, 1.0
            else:
                bmode_eff, k = "subsample", (min(k_req, n_base - 1) if n_base > 3 else n_base)
                scale = float(np.sqrt(k / (n_base - k))) if n_base > k else 1.0
        else:
            pure_time_mbb, bmode_eff, k = False, "replace", k_req
            scale = float(np.sqrt(k / n_base)) if k != n_base else 1.0

        def _one_bootstrap(seed: int) -> np.ndarray | None:
            r = np.random.default_rng(seed)
            if do_time_block:
                n_days = len(pre_days)
                boot_days = (
                    list(pre_days)
                    if n_days == block_len
                    else [
                        d
                        for s in r.integers(
                            0, n_days - block_len + 1, size=int(np.ceil(n_days / block_len))
                        )
                        for d in pre_days[s : s + block_len]
                    ][:n_days]
                )
                pre_parts = []
                for pos, src_day in enumerate(boot_days):
                    if (blk := day_groups.get(src_day)) is not None and not blk.empty:
                        blk_s = blk.copy()
                        blk_s[date_col] = blk_s[date_col] + (
                            pd.Timestamp(pre_days[pos]) - pd.Timestamp(src_day)
                        )
                        pre_parts.append(blk_s[blk_s[date_col] < cutoff_ts])
                df_b = pd.concat([*pre_parts, df_post_raw], ignore_index=True)
            else:
                df_b = df

            if pure_time_mbb:
                boot_donors = list(base_donors)
            elif bmode_eff == "subsample":
                boot_donors = list(r.choice(base_donors, size=k, replace=False))
            else:
                min_unique, drawn = min(3, n_base), r.choice(base_donors, size=k, replace=True)
                for _ in range(10):
                    if len(set(drawn)) >= min_unique:
                        break
                    drawn = r.choice(base_donors, size=k, replace=True)
                if len(set(drawn)) < min_unique:
                    return None
                parts_rep, unit_groups, boot_donors = (
                    [df_b.loc[df_b[unit_col] == treated_unit]],
                    {u: g for u, g in df_b.groupby(unit_col, sort=False) if u != treated_unit},
                    [],
                )
                for idx_c, orig_u in enumerate(drawn):
                    if (g_u := unit_groups.get(orig_u)) is not None:
                        cloned_id = f"{orig_u}__b{idx_c}"
                        g_copy = g_u.copy()
                        g_copy[unit_col] = cloned_id
                        parts_rep.append(g_copy)
                        boot_donors.append(cloned_id)
                if len(boot_donors) < 3:
                    return None
                df_b = pd.concat(parts_rep, ignore_index=True)

            try:
                return (
                    run_scm(df=df_b, donors=boot_donors, **common)["effect"]
                    .reindex(effect_index)
                    .to_numpy()
                )
            except Exception as e:
                log.debug("bootstrap replicate failed: %s", e)
                return None

        eff_paths = [
            r
            for r in _parallel_map(
                _one_bootstrap, [int(s) for s in rng.integers(0, 2**32 - 1, size=int(B))], n_cores
            )
            if r is not None
        ]
        if n_fail := int(B) - len(eff_paths):
            (log.warning if n_fail > int(B) // 2 else log.debug)(
                "%d/%d bootstrap replicates failed and were skipped.", n_fail, int(B)
            )
        if not eff_paths:
            return {"treated": df_true, "low": None, "high": None}

        M, alpha = np.vstack(eff_paths), (1.0 - float(ci_level)) / 2.0
        q_low, q_high = np.nanquantile(M, alpha, axis=0), np.nanquantile(M, 1.0 - alpha, axis=0)
        center = eff_true
        if scale != 1.0:
            q_low, q_high = center + scale * (q_low - center), center + scale * (q_high - center)
        if oos is not None:
            h = float(norm.ppf(0.5 + ci_level / 2.0)) * oos_sd
            if held_oos:
                q_low, q_high = center - h, center + h
            else:
                q_low = center - np.hypot(np.maximum(center - q_low, 0.0), h)
                q_high = center + np.hypot(np.maximum(q_high - center, 0.0), h)
        return {
            "treated": df_true,
            "low": pd.Series(q_low, index=effect_index, name="low"),
            "high": pd.Series(q_high, index=effect_index, name="high"),
            **_att_parts(np.nanmean(M[:, ~pre_rows], axis=1), scale, M.shape[0] - 1),
        }

    if method.lower() == "jackknife":

        def _one_jackknife(d: str) -> pd.Series | None:
            try:
                return run_scm(df=df, donors=[u for u in base_donors if u != d], **common)[
                    "effect"
                ].reindex(effect_index)
            except Exception as e:
                log.debug("jackknife fit (dropping donor %s) failed: %s", d, e)
                return None

        jackknife_paths = [
            r for r in _parallel_map(_one_jackknife, base_donors, n_cores) if r is not None
        ]
        if n_fail := len(base_donors) - len(jackknife_paths):
            (log.warning if n_fail > len(base_donors) // 2 else log.debug)(
                "%d/%d jackknife fits failed and were skipped.", n_fail, len(base_donors)
            )
        if not jackknife_paths:
            return {"treated": df_true, "low": None, "high": None}

        jack_df, m = pd.concat(jackknife_paths, axis=1), len(jackknife_paths)
        se = np.sqrt(((m - 1) / m) * ((jack_df.sub(jack_df.mean(axis=1), axis=0) ** 2).sum(axis=1)))
        se = pd.Series(oos_sd, index=se.index) if held_oos else np.sqrt(se * se + oos_sd * oos_sd)
        z = norm.ppf(0.5 + ci_level / 2.0)
        # the jackknife variance of a mean is (m - 1)^2 / m times the sample variance
        jack_post = jack_df.loc[~pre_rows].mean(axis=0, skipna=True).to_numpy(dtype=float)
        return {
            "treated": df_true,
            "low": pd.Series(df_true["effect"] - z * se, index=effect_index, name="low"),
            "high": pd.Series(df_true["effect"] + z * se, index=effect_index, name="high"),
            "jackknife_effects": jack_df,
            **_att_parts(jack_post, float(m - 1) / np.sqrt(m) if m > 1 else 0.0, m - 1),
        }

    raise ValueError("`method` must be either 'bootstrap' or 'jackknife'.")


@styled
def plot_effect_with_bands(
    bands_df: pd.DataFrame | Mapping[str, Any],
    cutoff_date: object | None = None,
    title: str = "Effect with Placebo Bands",
    ax: Any = None,
) -> Any:
    """Plot treated effect with placebo-based uncertainty bands (date or event-time index)."""
    if isinstance(bands_df, Mapping):
        if "bands" not in bands_df or not isinstance(bands_df["bands"], pd.DataFrame):
            raise ValueError(
                "Mapping passed to plot_effect_with_bands must contain a 'bands' DataFrame."
            )
        bands_df = bands_df["bands"]
    ax = _ensure_ax(ax)
    if "effect" not in bands_df.columns:
        raise ValueError("bands_df must have an 'effect' column.")
    lower_col = (
        "lower" if "lower" in bands_df.columns else ("low" if "low" in bands_df.columns else None)
    )
    upper_col = (
        "upper" if "upper" in bands_df.columns else ("high" if "high" in bands_df.columns else None)
    )
    idx, is_dt = bands_df.index, pd.api.types.is_datetime64_any_dtype(bands_df.index)
    if lower_col and upper_col:
        ax.fill_between(
            idx,
            bands_df[lower_col],
            bands_df[upper_col],
            color=S.NEUTRAL,
            alpha=0.3,
            lw=0,
            label="placebo band",
        )
    ax.plot(idx, bands_df["effect"], lw=1.2, color=S.MODELLED, label="treated effect")
    S.zero_line(ax)
    if cutoff_date is not None:
        try:
            S.cutoff_line(ax, pd.to_datetime(cutoff_date) if is_dt else int(cutoff_date))  # type: ignore[call-overload]
        except Exception:
            pass
    return _finish_effect_ax(ax, title, time_axis=is_dt, xlabel=None if is_dt else "Event time")


@styled
def plot_uncertainty_bands(
    out: dict,
    cutoff_date: object | None = None,
    title: str = "SCM Effect with Uncertainty Bands",
    ax: Any = None,
) -> Any:
    """Plot synthetic-control treatment effects with bootstrap or jackknife uncertainty bands."""
    if out is None or "treated" not in out:
        raise ValueError("`out` must include key 'treated'.")
    df_true = out["treated"]
    if not isinstance(df_true, pd.DataFrame) or "effect" not in df_true.columns:
        raise ValueError("`out['treated']` must be a DataFrame with an 'effect' column.")
    ax, low, high = _ensure_ax(ax), out.get("low"), out.get("high")
    if low is not None and high is not None:
        lbl = (
            "jackknife band"
            if "jackknife_effects" in out
            else ("bootstrap band" if "bootstrap" in title.lower() else "uncertainty band")
        )
        ax.fill_between(
            df_true.index,
            low.reindex(df_true.index),
            high.reindex(df_true.index),
            color=S.MODELLED,
            alpha=0.18,
            lw=0,
            label=lbl,
        )
    ax.plot(df_true.index, df_true["effect"], lw=1.2, color=S.MODELLED, label="treated effect")
    S.zero_line(ax)
    if cutoff_date is not None:
        S.cutoff_line(ax, pd.to_datetime(cutoff_date))  # type: ignore[call-overload]
    return _finish_effect_ax(ax, title, time_axis=isinstance(df_true.index, pd.DatetimeIndex))


@styled
def plot_event_study(
    eff_by_period: pd.DataFrame | dict,
    cutoff_date: object,
    *,
    band: pd.DataFrame | None = None,
    title: str = "Event study",
    ax: Any = None,
) -> Any:
    """Plot treated effect against period-indexed event time with pre/post colouring and optional post band."""
    df = eff_by_period.get("treated") if isinstance(eff_by_period, dict) else eff_by_period
    if not isinstance(df, pd.DataFrame) or "effect" not in df.columns:
        raise ValueError("`eff_by_period` must be a DataFrame with an 'effect' column.")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("`eff_by_period` must be indexed by dates.")

    df = df.sort_index()
    cut: Any = cutoff_date
    post: np.ndarray = np.asarray(df.index >= pd.Timestamp(cut), dtype=np.bool_)
    n_pre, n_post = int((~post).sum()), int(post.sum())
    event_time, effect, ax = (
        np.arange(-n_pre, n_post),
        df["effect"].to_numpy(dtype=float),
        _ensure_ax(ax),
    )

    if band is not None and n_post:
        cols = next(
            (
                (lo, hi)
                for lo, hi in (
                    ("ci_lo", "ci_hi"),
                    ("lower", "upper"),
                    ("low", "high"),
                    ("p10", "p90"),
                )
                if lo in band.columns and hi in band.columns
            ),
            None,
        )
        if cols is None:
            raise ValueError(
                "`band` must have ci_lo/ci_hi, lower/upper, low/high or p10/p90 columns."
            )
        lo_col, hi_col = cols
        band = (
            band.reindex(df.index[post]) if isinstance(band.index, pd.DatetimeIndex) else band
        ).reset_index(drop=True)
        if len(band) == 0 or band[lo_col].isna().all():
            raise ValueError("`band` does not cover the post-period.")
        n_draw = min(n_post, len(band))
        ax.fill_between(
            event_time[post][:n_draw],
            band[lo_col].to_numpy(dtype=float)[:n_draw],
            band[hi_col].to_numpy(dtype=float)[:n_draw],
            color=S.MODELLED,
            alpha=0.18,
            lw=0,
            label="placebo band",
        )

    if n_pre:
        ax.plot(
            event_time[:n_pre],
            effect[:n_pre],
            lw=1.0,
            color=S.NEUTRAL,
            marker="o",
            ms=3,
            label="pre-period",
        )
    if n_post:
        ax.plot(
            event_time[post],
            effect[post],
            lw=1.0,
            color=S.MODELLED,
            marker="o",
            ms=3,
            label="post-period",
        )
    S.zero_line(ax)
    S.cutoff_line(ax, 0)
    return _finish_effect_ax(ax, title, xlabel="Periods since cutoff", margin_x=0.02)
