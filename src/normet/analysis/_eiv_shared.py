"""Shared EIV day/night, stability-proxy, and blocked tabular-regression primitives."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from ..utils.featureeng import add_met_physics_features


def _day_night_masks(
    hours: np.ndarray, day_hours: Sequence[int], night_hours: Sequence[int]
) -> tuple[np.ndarray, np.ndarray, tuple[int, ...], tuple[int, ...]]:
    day_tup = tuple(sorted({int(h) % 24 for h in day_hours}))
    night_tup = tuple(sorted({int(h) % 24 for h in night_hours}))
    return np.isin(hours, list(day_tup)), np.isin(hours, list(night_tup)), day_tup, night_tup


_TEMP_FALLBACK_NAMES: tuple[str, ...] = ("t2m", "temp", "temperature", "air_temp", "tas", "t_2m")
_WS_FALLBACK_NAMES: tuple[str, ...] = ("ws", "wind_speed")


def _resolve_col_case_insensitive(
    columns: Sequence[str], requested: str | None, fallbacks: Sequence[str]
) -> str | None:
    col_set = set(columns)
    if requested and requested in col_set:
        return requested
    lower_map = {str(c).lower(): str(c) for c in columns}
    if requested and requested.lower() in lower_map:
        return lower_map[requested.lower()]
    for fb in fallbacks:
        if fb in col_set:
            return fb
        if fb.lower() in lower_map:
            return lower_map[fb.lower()]
    return requested


def _enrich_stability_proxies(
    df: pd.DataFrame,
    *,
    ws_col: str | None,
    blh_col: str | None,
    temp_col: str,
    reset_date: bool = False,
    group_col: str | None = None,
) -> pd.DataFrame:
    res_temp = _resolve_col_case_insensitive(list(df.columns), temp_col, _TEMP_FALLBACK_NAMES)
    res_ws = _resolve_col_case_insensitive(list(df.columns), ws_col, _WS_FALLBACK_NAMES)
    if (
        res_temp is None
        or res_temp not in df.columns
        or ("nocturnal_cooling_rate" in df.columns and "diurnal_temp_range" in df.columns)
    ):
        return df
    inp = df.reset_index() if reset_date else df
    enriched = add_met_physics_features(
        inp,
        ws_col=res_ws if (res_ws and res_ws in df.columns) else None,
        wd_col=None,
        blh_col=blh_col if (blh_col and blh_col in df.columns) else None,
        temp_col=res_temp,
        rh_col=None,
        dewpoint_col=None,
        ssrd_col=None,
        precip_col=None,
        include_stability=True,
        group_col=group_col if (group_col and group_col in inp.columns) else None,
    )
    if reset_date:
        enriched = enriched.set_index("date")
    out = df.copy()
    for c_new in ("nocturnal_cooling_rate", "diurnal_temp_range", "shear_stability_proxy"):
        if c_new in enriched.columns and c_new not in out.columns:
            out[c_new] = enriched[c_new]
    return out


def _write_calibrated_col(
    work: pd.DataFrame,
    src_col: str,
    values: np.ndarray,
    *,
    replace: bool,
    output_col: str | None,
    suffix: str,
) -> tuple[pd.DataFrame, str]:
    out_df = work.copy()
    if replace:
        raw_backup = f"{src_col}_raw"
        if raw_backup not in out_df.columns:
            out_df[raw_backup] = out_df[src_col]
        out_col = src_col
    else:
        out_col = output_col or f"{src_col}_{suffix}"
    out_df[out_col] = values
    return out_df, out_col


def _blocked_folds(n: int, n_splits: int, min_block: int) -> list[tuple[np.ndarray, np.ndarray]]:
    edges = np.linspace(0, n, min(max(2, int(n_splits)), max(2, n // min_block)) + 1, dtype=int)
    all_idx = np.arange(n)
    return [
        (np.concatenate([all_idx[:s], all_idx[e:]]), np.arange(s, e))
        for s, e in zip(edges[:-1], edges[1:], strict=True)
        if e > s
    ]


def _fit_predict_ridge_cv(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    alphas: Sequence[float] = (0.01, 0.1, 1.0, 10.0, 100.0),
) -> tuple[np.ndarray, np.ndarray]:
    n, p = len(y_tr), X_tr.shape[1]
    mu = np.where(np.isfinite(m := np.nanmean(X_tr, axis=0)), m, 0.0)
    X_tr_imp, X_te_imp = (
        np.where(np.isfinite(X_tr), X_tr, mu[None, :]),
        np.where(np.isfinite(X_te), X_te, mu[None, :]),
    )
    sd = np.where((s := np.std(X_tr_imp, axis=0)) > 1e-12, s, 1.0)
    Z_tr, Z_te = (X_tr_imp - mu[None, :]) / sd[None, :], (X_te_imp - mu[None, :]) / sd[None, :]

    def _solve(Z: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
        Xd = np.column_stack([np.ones(len(y), dtype=np.float64), Z])
        xtx = Xd.T @ Xd
        xtx[1:, 1:] += float(alpha) * np.eye(p)
        return np.linalg.pinv(xtx) @ (Xd.T @ y)

    best_alpha = float(alphas[0])
    if n >= 15:
        folds, best_mse = _blocked_folds(n, 3, 5), float("inf")
        for a in alphas:
            preds = np.full(n, np.nan, dtype=np.float64)
            for tr_i, te_i in folds:
                if tr_i.size >= 3:
                    preds[te_i] = np.column_stack([np.ones(te_i.size), Z_tr[te_i]]) @ _solve(
                        Z_tr[tr_i], y_tr[tr_i], float(a)
                    )
            if (
                np.any(ok_p := np.isfinite(preds))
                and (mse := float(np.mean((y_tr[ok_p] - preds[ok_p]) ** 2))) < best_mse
            ):
                best_mse, best_alpha = mse, float(a)
    coef = _solve(Z_tr, y_tr, best_alpha)
    return np.column_stack([np.ones(n, dtype=np.float64), Z_tr]) @ coef, np.column_stack(
        [np.ones(len(Z_te), dtype=np.float64), Z_te]
    ) @ coef


def _fit_pred_tabular(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xte: np.ndarray,
    *,
    model_type: str,
    seed: int,
    leaf_floor: int,
    leaf_div: int,
) -> tuple[np.ndarray, np.ndarray]:
    if model_type == "ridge":
        return _fit_predict_ridge_cv(Xtr, ytr, Xte)
    from ..utils._lazy import require

    lgb = require("lightgbm", hint="pip install lightgbm")
    est = lgb.LGBMRegressor(
        n_estimators=120,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=max(leaf_floor, len(ytr) // leaf_div),
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=int(seed),
        n_jobs=1,
        verbose=-1,
    )
    est.fit(Xtr, ytr)
    return np.asarray(est.predict(Xtr), dtype=np.float64), np.asarray(
        est.predict(Xte), dtype=np.float64
    )
