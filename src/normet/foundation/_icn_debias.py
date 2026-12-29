"""Cross-validated residual weather correction for ICN results."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd

from ._icn_pool import MetPool
from ._icn_records import ICNResult

# Ridge penalties per training row, on standardised weather; the folds choose among them.
_DEBIAS_PENALTIES = (1e-4, 0.3, 1.0, 3.0)


def _weather_score(r: np.ndarray, pred: np.ndarray, ref: np.ndarray) -> float:
    """Share of the held-out squared residual that weather explains beyond the folds' means."""
    fin = np.isfinite(pred) & np.isfinite(ref)
    if not np.any(fin) or (e0 := float(np.mean((r[fin] - ref[fin]) ** 2))) <= 1e-12:
        return 0.0
    return float(max(0.0, 1.0 - float(np.mean((r[fin] - pred[fin]) ** 2)) / e0))


def _named_series(series: pd.Series, name: Any) -> pd.Series:
    series.name = name
    return series


def debias_icn_residuals(
    result: ICNResult,
    df_met: pd.DataFrame,
    *,
    met_cols: Sequence[str] | None = None,
    pool: MetPool | pd.DataFrame | None = None,
    pool_weights: Sequence[float] | np.ndarray | None = None,
    method: str = "ridge",
    n_splits: int = 3,
    min_rc_score: float = 0.02,
    min_days: float = 45.0,
    seed: int = 0,
) -> ICNResult:
    """Out-of-fold semiparametric residual debiasing for zero-shot ICN outputs.

    The correction is applied only if weather explains more than *min_rc_score* of the
    held-out squared residual beyond the residual's mean, and the record spans at least
    *min_days*. Otherwise the result is returned unchanged and
    ``diagnostics["residual_debias"]["reason"]`` says why.

    Hourly residuals are autocorrelated, so a short record holds few independent hours. On a
    year of Chronos residuals at three UK stations, corrections fitted on less than about 45
    days predicted the residuals of nearby days worse than no correction. ``method="ridge"``
    chooses its penalty on the same folds; ``"extratrees"`` gained little under 60 days.
    """
    from ..core.met_coords import _is_time_feature
    from ..core.time_align import _align_by_date
    from ..utils.cv import blocked_time_cv

    if method not in ("ridge", "extratrees"):
        raise ValueError(f"method must be 'ridge' or 'extratrees', got {method!r}")
    if result.observed is None or result.factual is None:
        raise ValueError("debias_icn_residuals requires result.observed and result.factual")

    met_idx = _align_by_date(df_met)
    if not met_idx.index.is_unique:
        met_idx = (
            met_idx[met_idx.select_dtypes(include=[np.number]).columns].groupby(level=0).mean()
        )
    obs_idx = pd.DatetimeIndex(result.observed.index)
    met_al = met_idx.reindex(obs_idx)
    if met_cols is None:
        use_cols = [
            c
            for c in met_al.columns
            if not _is_time_feature(c)
            and c not in ("observed", "normalised", "level", "paired", "factual", "value")
            and pd.api.types.is_numeric_dtype(met_al[c])
        ]
    else:
        use_cols = [str(c) for c in met_cols]
        missing = [c for c in use_cols if c not in met_al.columns]
        if missing:
            raise KeyError(f"met_cols absent from df_met: {missing}")
    if not use_cols:
        raise ValueError("No numeric meteorological columns available for debiasing")

    obs_arr, fact_arr = (
        result.observed.to_numpy(dtype=float),
        result.factual.reindex(obs_idx).to_numpy(dtype=float),
    )
    X_arr = met_al[use_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    ok = np.isfinite(obs_arr) & np.isfinite(fact_arr) & np.all(np.isfinite(X_arr), axis=1)
    n_ok = int(ok.sum())
    ok_times = obs_idx[ok]
    span_days = (ok_times.max() - ok_times.min()) / pd.Timedelta(days=1) if n_ok else 0.0

    def _unchanged(reason: str, score: float = float("nan")) -> ICNResult:
        info = {
            "applied": False,
            "reason": reason,
            "rc_score_before": score,
            "rc_score_after": score,
            "method": method,
            "record_days": float(span_days),
        }
        return replace(result, diagnostics={**result.diagnostics, "residual_debias": info})

    if n_ok < 15:
        return _unchanged(f"{n_ok} complete rows; 15 are needed")
    if span_days < float(min_days):
        reason = f"the record spans {span_days:.1f} days; min_days is {min_days:g}"
        warnings.warn(f"The residual correction was not applied: {reason}.", stacklevel=2)
        return _unchanged(reason)

    if pool is None:
        pool_df = met_al.loc[met_al.index[ok], use_cols]
    elif isinstance(pool, MetPool):
        pool_df = pool.df[use_cols]
    elif isinstance(pool, pd.DataFrame):
        pool_df = pool[use_cols]
    else:
        raise TypeError(f"pool must be a MetPool or DataFrame, got {type(pool).__name__}")
    X_pool_raw = pool_df.apply(pd.to_numeric, errors="coerce")
    pool_valid = X_pool_raw.notna().all(axis=1).to_numpy(dtype=bool)
    if bool(pool_valid.any()):
        X_pool = X_pool_raw.loc[pool_valid].to_numpy(dtype=float)
        if pool_weights is not None:
            pw_arr = np.asarray(pool_weights, dtype=float).ravel()
            if pw_arr.size != len(pool_df):
                raise ValueError(
                    f"pool_weights length ({pw_arr.size}) does not match pool length ({len(pool_df)})"
                )
            pw_sub = pw_arr[pool_valid]
            if not bool(np.all(np.isfinite(pw_sub))) or bool(np.any(pw_sub < 0.0)):
                raise ValueError("pool_weights must be finite and non-negative")
            pw_sum = float(pw_sub.sum())
            if pw_sum <= 0.0:
                raise ValueError("pool_weights must have strictly positive sum on finite pool rows")
            w_pool = pw_sub / pw_sum
        else:
            w_pool = np.full(len(X_pool), 1.0 / float(len(X_pool)), dtype=float)
    else:
        X_pool = X_arr[ok]
        w_pool = np.full(len(X_pool), 1.0 / float(len(X_pool)), dtype=float)

    X_ok, r_ok = X_arr[ok], obs_arr[ok] - fact_arr[ok]
    eff_splits = min(max(2, int(n_splits)), max(2, n_ok // 5))
    folds = list(
        blocked_time_cv(pd.DataFrame({"date": obs_idx[ok]}), n_splits=eff_splits, embargo=0)
    )

    def _fit_predict_folds(
        target_r: np.ndarray, penalty: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Held-out predictions, the same fold's pool mean, and its mean training residual."""
        c_oof_a, c_pl_a, ref_a = (np.full(len(target_r), np.nan) for _ in range(3))
        for f_i, (tr_idx, te_idx) in enumerate(folds):
            x_tr, r_tr = X_ok[tr_idx], target_r[tr_idx]
            if method == "ridge":
                mu, sd = x_tr.mean(axis=0), x_tr.std(axis=0)
                sd = np.where(sd > 1e-12, sd, 1.0)
                z = (x_tr - mu) / sd
                r_mean = float(r_tr.mean())
                gram = z.T @ z + penalty * len(tr_idx) * np.eye(z.shape[1])
                coef = np.linalg.solve(gram, z.T @ (r_tr - r_mean))
                c_te = r_mean + (X_ok[te_idx] - mu) / sd @ coef
                c_pool = r_mean + (X_pool - mu) / sd @ coef
            else:
                from sklearn.ensemble import ExtraTreesRegressor

                reg_et = ExtraTreesRegressor(
                    n_estimators=40,
                    max_depth=8,
                    min_samples_leaf=3,
                    random_state=int(seed) + f_i,
                    n_jobs=1,
                )
                reg_et.fit(x_tr, r_tr)
                c_te, c_pool = reg_et.predict(X_ok[te_idx]), reg_et.predict(X_pool)
            c_oof_a[te_idx], c_pl_a[te_idx] = c_te, float(np.sum(w_pool * c_pool))
            ref_a[te_idx] = r_tr.mean()
        return c_oof_a, c_pl_a, ref_a

    penalties = _DEBIAS_PENALTIES if method == "ridge" else (0.0,)
    fits = [(pen, *_fit_predict_folds(r_ok, pen)) for pen in penalties]
    scores = [_weather_score(r_ok, c, ref) for _, c, _, ref in fits]
    best = int(np.argmax(scores))
    rc_before, (penalty, c_oof, c_pl_ok, _) = scores[best], fits[best]
    delta_ok = c_pl_ok - c_oof
    fin = np.isfinite(delta_ok)
    if rc_before <= max(0.0, float(min_rc_score)) or not np.any(fin):
        return _unchanged("weather does not predict the held-out residuals", rc_before)

    r_after = r_ok - np.where(np.isfinite(c_oof), c_oof, 0.0)
    c_after, _, ref_after = _fit_predict_folds(r_after, penalty)
    rc_after = _weather_score(r_after, c_after, ref_after)

    c_full = np.zeros(len(obs_idx))
    c_pl_full = np.zeros(len(obs_idx))
    delta_full = np.zeros(len(obs_idx))
    c_full[ok] = np.where(np.isfinite(c_oof), c_oof, 0.0)
    c_pl_full[ok] = np.where(np.isfinite(c_pl_ok), c_pl_ok, 0.0)
    delta_full[ok] = np.where(np.isfinite(delta_ok), delta_ok, 0.0)
    # `level` already averages over the resampled weather pool (no current-hour W_t term),
    # so it receives only the pool-mean shift E_{W'}[c(W')]. Additive `paired` retains
    # `Y_t - f(C_t, W_t)` and therefore receives `E_{W'}[c(W')] - c(W_t)`.
    new_level = _named_series(
        result.level + pd.Series(c_pl_full, index=result.level.index), result.level.name
    )
    new_factual = _named_series(
        result.factual + pd.Series(c_full, index=result.factual.index), result.factual.name
    )
    pmode = str(result.diagnostics.get("paired_mode", "additive")).lower()
    lvl_arr = new_level.reindex(obs_idx).to_numpy(dtype=float)
    nf_arr = new_factual.reindex(obs_idx).to_numpy(dtype=float)
    base_paired_arr = result.paired.reindex(obs_idx).to_numpy(dtype=float)
    add_paired = base_paired_arr + delta_full
    if pmode == "log_ratio":
        pos_m = ok & np.isfinite(lvl_arr) & (obs_arr >= 0.0) & (lvl_arr >= 0.0) & (nf_arr > 0.0)
        paired_vals = np.where(
            pos_m,
            np.expm1(
                np.log1p(np.maximum(obs_arr, -1.0 + 1e-12))
                + np.log1p(np.maximum(lvl_arr, -1.0 + 1e-12))
                - np.log1p(np.maximum(nf_arr, -1.0 + 1e-12))
            ),
            add_paired,
        )
        new_paired = _named_series(
            pd.Series(paired_vals, index=obs_idx).reindex(result.paired.index), result.paired.name
        )
    elif pmode == "ratio":
        pos_m = ok & np.isfinite(lvl_arr) & (nf_arr > 1e-6) & (lvl_arr >= 0.0)
        safe_nf = np.where(pos_m, nf_arr, 1.0)
        paired_vals = np.where(pos_m, obs_arr * (lvl_arr / safe_nf), add_paired)
        new_paired = _named_series(
            pd.Series(paired_vals, index=obs_idx).reindex(result.paired.index), result.paired.name
        )
    else:
        new_paired = _named_series(
            result.paired + pd.Series(delta_full, index=result.paired.index), result.paired.name
        )
    new_we = _named_series(result.observed - new_level, result.weather_effect.name)
    return replace(
        result,
        level=new_level,
        paired=new_paired,
        factual=new_factual,
        weather_effect=new_we,
        diagnostics={
            **result.diagnostics,
            "residual_debias": {
                "applied": True,
                "reason": "",
                "rc_score_before": rc_before,
                "rc_score_after": rc_after,
                "mean_abs_adjustment": float(np.mean(np.abs(delta_ok[fin]))),
                "mean_pool_shift": float(np.mean(c_pl_ok[fin])),
                "method": method,
                "penalty": float(penalty),
                "record_days": float(span_days),
            },
        },
    )
