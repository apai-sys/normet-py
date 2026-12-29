"""Time-feature names and circular meteorological support coordinates."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from .exceptions import ConfigError

_TIME_VARS_EXACT: frozenset[str] = frozenset(
    {
        "date_unix",
        "day_julian",
        "weekday",
        "hour",
        "month",
        "year",
        "dayofyear",
        "dayofweek",
        "day_of_year",
        "day_of_week",
        "doy",
        "dow",
        "week",
        "quarter",
        "season",
        "trend",
        "time_trend",
    }
)


_TIME_VARS_CYCLICAL: frozenset[str] = frozenset(
    {
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "doy_sin",
        "doy_cos",
        "weekday_sin",
        "weekday_cos",
        "day_julian_sin",
        "day_julian_cos",
        "month_sin",
        "month_cos",
        "week_sin",
        "week_cos",
    }
)


def _is_time_feature(col: str) -> bool:
    low = str(col).strip().lower()
    return low in _TIME_VARS_EXACT or low in _TIME_VARS_CYCLICAL


_DIRECTIONS = {
    "wd",
    "wd10",
    "wind_dir",
    "wind_deg",
    "wdir",
    "winddir",
    "wind_direction",
    "wind_direction_10m",
}


def _support_coordinates(
    pool: np.ndarray, target: np.ndarray, columns: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Give each feature one variance unit, keeping wind distances rotation invariant."""
    ref, obs = [], []
    for j, col in enumerate(columns):
        p, t = pool[:, j : j + 1], target[:, j : j + 1]
        if col.lower().removesuffix("_era5") in _DIRECTIONS:
            p, t = np.deg2rad(p % 360), np.deg2rad(t % 360)
            p = np.hstack((np.cos(p), np.sin(p)))
            t = np.hstack((np.cos(t), np.sin(t)))
        centre = p.mean(axis=0)
        scale = float(np.sqrt(p.var(axis=0).sum()))
        if scale < 1e-12:
            scale = 1.0
        ref.append((p - centre) / scale)
        obs.append((t - centre) / scale)
    return np.hstack(ref), np.hstack(obs)


def support_audit(
    df: pd.DataFrame,
    pool: pd.DataFrame,
    met_cols: Sequence[str],
    *,
    k: int = 10,
    quantile: float = 0.99,
) -> dict[str, Any]:
    """Audit directional A2 range support and multivariate kNN extrapolation of *df* against *pool*."""
    if not isinstance(k, (int, np.integer)) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer.")
    if not 0 <= quantile <= 1:
        raise ValueError("quantile must be between zero and one.")
    requested = list(dict.fromkeys(met_cols))
    use_cols = [
        c
        for c in requested
        if c in df
        and c in pool
        and pd.api.types.is_numeric_dtype(df[c])
        and pd.api.types.is_numeric_dtype(pool[c])
        and np.isfinite(pool[c].to_numpy(dtype=float, na_value=np.nan)).any()
    ]
    missing = [c for c in requested if c not in use_cols]
    n_target, n_pool = len(df), len(pool)
    # Never promote a lower-dimensional projection to a full support claim.
    # The marginal checks remain useful when the joint check is unavailable.
    audit: dict[str, Any] = {
        "status": "unavailable",
        "requested_cols": requested,
        "used_cols": use_cols,
        "missing_cols": missing,
        "n_pool_complete": 0,
        "n_target_complete": 0,
        "support_fraction": float("nan"),
        "per_col": {},
        "extrapolation_rate": float("nan"),
        "knn_threshold": float("nan"),
        "n_target": n_target,
        "n_pool": n_pool,
    }
    if not use_cols or n_target == 0 or n_pool == 0:
        return audit

    per_col: dict[str, float] = {}
    inside_total = cell_total = 0
    for c in use_cols:
        p_vals = pd.to_numeric(pool[c], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        t_vals = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        p_fin = p_vals[np.isfinite(p_vals)]
        ok = np.isfinite(t_vals)
        if c.lower().removesuffix("_era5") in _DIRECTIONS:
            # The shortest enclosing arc is the complement of the largest gap.
            angles = np.sort(p_fin % 360)
            gaps = np.diff(angles, append=angles[0] + 360)
            cut = int(gaps.argmax())
            start = angles[(cut + 1) % len(angles)]
            ok[ok] = (t_vals[ok] - start) % 360 <= 360 - gaps[cut] + 1e-10
        else:
            ok &= (t_vals >= np.min(p_fin)) & (t_vals <= np.max(p_fin))
        per_col[c] = float(ok.mean()) if len(ok) else 0.0
        inside_total += int(ok.sum())
        cell_total += len(ok)

    audit.update(status="partial", per_col=per_col)
    if missing:
        return audit
    audit["support_fraction"] = float(inside_total / cell_total)
    x_pool = pool[use_cols].to_numpy(dtype=float, na_value=np.nan)
    x_tgt = df[use_cols].to_numpy(dtype=float, na_value=np.nan)
    x_pool = x_pool[np.all(np.isfinite(x_pool), axis=1)]
    tgt_fin_rows = np.all(np.isfinite(x_tgt), axis=1)
    audit.update(n_pool_complete=len(x_pool), n_target_complete=int(tgt_fin_rows.sum()))
    if len(x_pool) >= 2:
        from scipy.spatial import cKDTree

        z_pool, z_tgt_fin = _support_coordinates(x_pool, x_tgt[tgt_fin_rows], use_cols)
        k_eff = min(max(1, int(k)), len(z_pool) - 1)
        tree = cKDTree(z_pool)
        pool_k = np.asarray(tree.query(z_pool, k=k_eff + 1)[0], dtype=float).reshape(
            len(z_pool), k_eff + 1
        )[:, -1]
        knn_thresh = float(np.quantile(pool_k, float(quantile)))

        tgt_extrap = np.ones(n_target, dtype=bool)
        if np.any(tgt_fin_rows):
            k_q = min(len(z_pool), k_eff + 1)
            dists = np.asarray(tree.query(z_tgt_fin, k=k_q)[0], dtype=float).reshape(
                len(z_tgt_fin), k_q
            )
            if k_q == k_eff + 1:
                tgt_k_fin = np.where(dists[:, 0] <= 1e-12, dists[:, k_eff], dists[:, k_eff - 1])
            else:
                tgt_k_fin = dists[:, -1]
            tgt_extrap[tgt_fin_rows] = tgt_k_fin > knn_thresh + 1e-12
        audit.update(
            status="completed" if tgt_fin_rows.any() else "partial",
            extrapolation_rate=float(np.mean(tgt_extrap)),
            knn_threshold=knn_thresh,
        )
    return audit


def _world_model_met_cols(
    df: pd.DataFrame, covariates: Sequence[str] | None, variables_resample: Sequence[str] | None
) -> list[str]:
    weather = [str(c) for c in (covariates or []) if not _is_time_feature(str(c))]
    if missing := [c for c in weather if c not in df]:
        raise ConfigError(f"Missing world-model meteorological predictors: {missing}.")
    if variables_resample is None:
        return weather
    chosen = [str(c) for c in variables_resample]
    if absent := [c for c in chosen if c not in df.columns]:
        raise ConfigError(
            f"`variables_resample` names {absent}, which `df` does not hold. The world model "
            "builds its calendar terms from the timestamps and does not resample them."
        )
    if held := [c for c in weather if c not in chosen]:
        raise ConfigError(
            f"backend='world_model' resamples all of its meteorological predictors together, so {held} "
            "cannot be held at their observed values. Leave `variables_resample` unset, or take them out of `covariates`."
        )
    return chosen


def _check_world_model_selection(
    variables_resample: Sequence[str] | None, met_cols: Sequence[str]
) -> None:
    if variables_resample is None:
        return
    chosen = {str(c) for c in variables_resample}
    held, unknown = [c for c in met_cols if c not in chosen], sorted(chosen - set(met_cols))
    if held or unknown:
        raise ConfigError(
            f"A SeparableWorldModel resamples all of its meteorological predictors together: `variables_resample` "
            f"must be None or exactly {list(met_cols)}. Left out: {held}; not a predictor of the model: {unknown}."
        )
