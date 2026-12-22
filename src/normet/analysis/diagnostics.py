# src/normet/analysis/diagnostics.py
"""Quality diagnostics for meteorological normalisation: MRF, support, separability, mediation, and EIV."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..utils._config import DEFAULT_SEED
from .normalise import _is_time_feature

__all__ = [
    "NormalisationDiagnostics",
    "counterfactual_separability_audit",
    "support_audit",
    "diagnose_normalisation",
]


def _align_by_date(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy indexed by sorted ``pd.DatetimeIndex`` named ``date``."""
    work = frame.copy()
    if "date" in work.columns:
        work["date"] = pd.to_datetime(work["date"], errors="coerce")
        work = work.loc[work["date"].notna()].set_index("date")
    elif isinstance(work.index, pd.DatetimeIndex):
        work.index.name = "date"
    else:
        raise ValueError("Input frame must contain a 'date' column or DatetimeIndex.")
    return work.sort_index()


def _prepare_support_frame(
    frame: pd.DataFrame, *, name: str, met_cols: Sequence[str], require_all: bool = False
) -> pd.DataFrame:
    """Validate and optionally date-align an external support reference frame."""
    work = (
        _align_by_date(frame)
        if ("date" in frame.columns or isinstance(frame.index, pd.DatetimeIndex))
        else frame.copy()
    )
    if len(work) == 0:
        raise ValueError(f"`{name}` must contain at least one valid row.")
    if require_all:
        missing = [
            c
            for c in met_cols
            if c not in work.columns or not pd.api.types.is_numeric_dtype(work[c])
        ]
        if missing:
            raise ValueError(f"`{name}` is missing numeric meteorological column(s): {missing}.")
    avail = [c for c in met_cols if c in work.columns and pd.api.types.is_numeric_dtype(work[c])]
    if not avail:
        raise ValueError(
            f"`{name}` contains none of the numeric meteorological columns {list(met_cols)!r}."
        )
    return work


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


def _oof_ridge_predict(
    X: np.ndarray, y: np.ndarray, folds: Sequence[tuple[np.ndarray, np.ndarray]]
) -> np.ndarray:
    n = len(y)
    oof_pred = np.full(n, np.nan, dtype=float)
    if n < 3 or X.shape[1] == 0:
        return oof_pred
    for tr_idx, te_idx in list(folds) if folds else [(np.arange(n), np.arange(n))]:
        x_tr, x_te = X[tr_idx], X[te_idx]
        mu = x_tr.mean(axis=0)
        sd = np.where((s := x_tr.std(axis=0)) > 1e-12, s, 1.0)
        d_tr = np.column_stack([np.ones(len(tr_idx)), (x_tr - mu) / sd])
        d_te = np.column_stack([np.ones(len(te_idx)), (x_te - mu) / sd])
        gram = d_tr.T @ d_tr
        reg = np.eye(gram.shape[0]) * 1e-6
        reg[0, 0] = 0.0
        oof_pred[te_idx] = d_te @ np.linalg.solve(gram + reg, d_tr.T @ y[tr_idx])
    return oof_pred


def _oof_r2_raw(y: np.ndarray, oof_pred: np.ndarray) -> float | None:
    mask = np.isfinite(oof_pred) & np.isfinite(y)
    if not np.any(mask):
        return None
    ym, pm = y[mask], oof_pred[mask]
    sst = float(np.sum((ym - np.mean(ym)) ** 2))
    return 0.0 if sst <= 1e-12 else float(1.0 - float(np.sum((ym - pm) ** 2)) / sst)


def _oof_r2_linear(
    X: np.ndarray, y: np.ndarray, folds: Sequence[tuple[np.ndarray, np.ndarray]]
) -> float:
    r2 = _oof_r2_raw(y, _oof_ridge_predict(X, y, folds))
    return float(max(0.0, r2)) if r2 is not None else 0.0


def _oof_extratrees_predict(
    X: np.ndarray, y: np.ndarray, folds: Sequence[tuple[np.ndarray, np.ndarray]], *, seed: int
) -> np.ndarray | None:
    if len(y) < 15 or X.shape[1] == 0 or not folds:
        return None
    try:
        from sklearn.ensemble import ExtraTreesRegressor
    except ImportError:
        return None
    oof_pred = np.full(len(y), np.nan, dtype=float)
    for idx, (tr_idx, te_idx) in enumerate(folds):
        if len(tr_idx) < 5 or len(te_idx) == 0:
            continue
        reg = ExtraTreesRegressor(
            n_estimators=40, max_depth=8, min_samples_leaf=3, random_state=int(seed) + idx, n_jobs=1
        )
        reg.fit(X[tr_idx], y[tr_idx])
        oof_pred[te_idx] = reg.predict(X[te_idx])
    return oof_pred


def _oof_r2_nonlinear(
    X: np.ndarray, y: np.ndarray, folds: Sequence[tuple[np.ndarray, np.ndarray]], *, seed: int
) -> float | None:
    oof_pred = _oof_extratrees_predict(X, y, folds, seed=seed)
    if oof_pred is None:
        return None
    r2 = _oof_r2_raw(y, oof_pred)
    return float(max(0.0, r2)) if r2 is not None else None


def _power_transform(y: np.ndarray, gamma: float) -> np.ndarray:
    x = np.maximum(np.asarray(y, dtype=float), 0.0) + 1.0
    return np.log(x) if abs(gamma) <= 1e-6 else (np.power(x, gamma) - 1.0) / float(gamma)


def _rc_from_arrays(r: np.ndarray, c: np.ndarray) -> float:
    m = np.isfinite(r) & np.isfinite(c)
    if not np.any(m) or (e0 := float(np.mean(r[m] ** 2))) <= 1e-12:
        return 0.0
    return float(max(0.0, (e0 - float(np.mean((r[m] - c[m]) ** 2))) / max(e0, 1e-12)))


def _oof_residual_correction_details(
    X: np.ndarray,
    r: np.ndarray,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    nonlinear: bool,
    seed: int,
) -> tuple[float, float | None, np.ndarray]:
    if float(np.mean(r**2)) <= 1e-12:
        return 0.0, (0.0 if nonlinear else None), np.zeros(len(r), dtype=float)
    c_lin = _oof_ridge_predict(X, r, folds)
    rc_lin = _rc_from_arrays(r, c_lin)
    rc_nl = None
    if nonlinear and len(r) >= 30 and folds and X.shape[1] > 0:
        c_nl = _oof_extratrees_predict(X, r, folds, seed=seed)
        if c_nl is not None:
            rc_nl = _rc_from_arrays(r, c_nl)
    return rc_lin, rc_nl, c_lin


def _oof_residual_correction_score(
    X: np.ndarray,
    r: np.ndarray,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    nonlinear: bool,
    seed: int,
) -> tuple[float, float | None]:
    rc_lin, rc_nl, _ = _oof_residual_correction_details(X, r, folds, nonlinear=nonlinear, seed=seed)
    return rc_lin, rc_nl


def _best_spread_pred(
    X: np.ndarray,
    r2_target: np.ndarray,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    nonlinear: bool,
    seed: int,
) -> tuple[np.ndarray, float]:
    best_v = _oof_ridge_predict(X, r2_target, folds)
    r2_lin = _oof_r2_raw(r2_target, best_v)
    best_r2 = float(r2_lin) if r2_lin is not None else float("-inf")
    if nonlinear and len(r2_target) >= 30 and folds:
        v_nl = _oof_extratrees_predict(X, r2_target, folds, seed=seed)
        if (
            v_nl is not None
            and (r2_nl := _oof_r2_raw(r2_target, v_nl)) is not None
            and float(r2_nl) > best_r2
        ):
            best_r2, best_v = float(r2_nl), v_nl
    return best_v, best_r2


def _interaction_rho_lower_bound(
    X: np.ndarray,
    r: np.ndarray,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    nonlinear: bool,
    seed: int,
) -> tuple[float, float]:
    if len(r) < 3 or X.shape[1] == 0:
        return 0.0, 0.0
    best_v, best_r2 = _best_spread_pred(X, r**2, folds, nonlinear=nonlinear, seed=seed)
    if not np.isfinite(best_r2) or best_r2 <= 0.0:
        return 0.0, 0.0
    mask = np.isfinite(best_v) & np.isfinite(r)
    if not np.any(mask):
        return 0.0, 0.0
    sigma_hat = np.sqrt(np.maximum(best_v[mask], 0.0))
    return float(
        np.clip(2.0 * np.var(sigma_hat) / max(float(np.mean(r[mask] ** 2)), 1e-12), 0.0, 1.0)
    ), float(best_r2)


def _interaction_w2_lower_bound(
    X: np.ndarray,
    r: np.ndarray,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    nonlinear: bool,
    seed: int,
) -> float:
    n = len(r)
    if n < 20 or X.shape[1] == 0:
        return 0.0
    score, best_r2 = _best_spread_pred(X, r**2, folds, nonlinear=nonlinear, seed=seed)
    if not np.isfinite(best_r2) or best_r2 <= 0.0 or not np.any(np.isfinite(score)):
        score = np.full(n, np.nan, dtype=float)
        for tr, te in folds:
            if len(tr) == 0 or len(te) == 0:
                continue
            mu = np.mean(X[tr], axis=0)
            sd = np.where((s := np.std(X[tr], axis=0)) > 1e-9, s, 1.0)
            Z_tr, Z_te = (X[tr] - mu) / sd, (X[te] - mu) / sd
            try:
                score[te] = Z_te @ np.linalg.svd(Z_tr, full_matrices=False)[2][0]
            except np.linalg.LinAlgError:
                score[te] = Z_te[:, 0]

    ok = np.isfinite(score) & np.isfinite(r)
    if int(ok.sum()) < 20:
        return 0.0
    sc, rv = score[ok], r[ok]
    rv_c = rv - float(np.mean(rv))
    denom = max(float(np.mean(rv_c**2)), 1e-12)
    bins = [
        b
        for b in np.array_split(np.argsort(sc, kind="mergesort"), min(6, max(2, len(rv_c) // 25)))
        if len(b) >= 5
    ]
    if len(bins) < 2:
        return 0.0
    q_grid = np.linspace(0.05, 0.95, 19)

    def _grouped_w2(vals: np.ndarray) -> float:
        q_bar = np.quantile(vals, q_grid)
        w_sum = sum(float(len(b)) for b in bins)
        return sum(
            float(len(b)) * float(np.mean((np.quantile(vals[b], q_grid) - q_bar) ** 2))
            for b in bins
        ) / max(w_sum, 1.0)

    rng = np.random.default_rng(seed)
    w2_null = sum(_grouped_w2(rng.permutation(rv_c)) for _ in range(8)) / 8.0
    return float(np.clip(2.0 * max(0.0, _grouped_w2(rv_c) - w2_null) / denom, 0.0, 1.0))


def _block_bootstrap_rc_upper(
    r: np.ndarray, c_lin: np.ndarray, *, block_length: int, n_boot: int, seed: int
) -> float:
    m = np.isfinite(r) & np.isfinite(c_lin)
    r_m, c_m = r[m], c_lin[m]
    n_m = len(r_m)
    if n_m < 10 or n_boot < 1:
        return float("nan")
    b = max(1, min(int(block_length), n_m // 2))
    n_starts, k = n_m - b + 1, int(np.ceil(n_m / b))
    rng, offsets = np.random.default_rng(seed), np.arange(b)[None, :]
    boots = [
        _rc_from_arrays(r_m[idx], c_m[idx])
        for _ in range(n_boot)
        if (idx := (rng.integers(0, n_starts, size=k)[:, None] + offsets).ravel()[:n_m]).size
    ]
    return float(np.nanpercentile(boots, 95.0))


def _lag_autocorr(arr: np.ndarray, lag: int) -> float:
    if len(arr) <= lag + 2:
        return float("nan")
    a, b = arr[:-lag], arr[lag:]
    return (
        float("nan")
        if (float(np.std(a)) <= 1e-12 or float(np.std(b)) <= 1e-12)
        else float(np.corrcoef(a, b)[0, 1])
    )


def counterfactual_separability_audit(
    y_obs: np.ndarray,
    y_fact: np.ndarray,
    X_met: np.ndarray,
    *,
    folds: Sequence[tuple[np.ndarray, np.ndarray]] | None = None,
    nonlinear: bool = True,
    met_names: Sequence[str] | None = None,
    n_boot: int = 200,
    block_length: int = 24,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Audit residual-reuse validity (RC score, interaction rho/W2 bounds, saturation, per-feature drivers)."""
    y_o, y_f, X_arr = (
        np.asarray(y_obs, dtype=float),
        np.asarray(y_fact, dtype=float),
        np.asarray(X_met, dtype=float),
    )
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    if X_arr.shape[0] != len(y_o):
        raise ValueError(
            f"Length mismatch between y_obs ({len(y_o)}) and X_met ({X_arr.shape[0]})."
        )
    n_features = X_arr.shape[1] if X_arr.ndim == 2 else 0
    feat_names = (
        [str(nm) for nm in met_names]
        if (met_names is not None and len(met_names) == n_features)
        else [f"x{j}" for j in range(n_features)]
    )

    ok = np.isfinite(y_o) & np.isfinite(y_f)
    if X_arr.shape[1] > 0:
        ok &= np.all(np.isfinite(X_arr), axis=1)
    n_ok = int(ok.sum())
    if n_ok < 10:
        nan = float("nan")
        return {
            "n_obs": n_ok,
            "rc_score_linear": nan,
            "rc_score_nonlinear": nan if nonlinear else None,
            "rc_score_linear_upper95": nan,
            "rc_score_last_block": nan,
            "interaction_rho_lb_raw": nan,
            "interaction_rho_lb_log": nan,
            "interaction_w2_lb_raw": nan,
            "interaction_w2_lb_log": nan,
            "optimal_power_gamma": nan,
            "interaction_rho_lb_optimal_power": nan,
            "spread_r2_raw": nan,
            "spread_r2_log": nan,
            "floor_saturation_rate": nan,
            "ceiling_saturation_rate": nan,
            "residual_fresh_share": nan,
            "rc_by_feature": {},
            "rho_lb_by_feature": {},
            "top_rc_feature": None,
            "top_interaction_feature": None,
            "recommended_coordinate": "insufficient_data",
        }

    yo, yf, Xm = y_o[ok], y_f[ok], X_arr[ok]
    use_folds: list[tuple[np.ndarray, np.ndarray]]
    if folds is not None:
        if bool(np.all(ok)):
            use_folds = list(folds)
        else:
            remap = np.full(len(ok), -1, dtype=np.int64)
            remap[np.flatnonzero(ok)] = np.arange(n_ok, dtype=np.int64)
            remapped: list[tuple[np.ndarray, np.ndarray]] = []
            for tr_i, te_i in folds:
                tr_arr = np.asarray(tr_i, dtype=np.int64)
                te_arr = np.asarray(te_i, dtype=np.int64)
                tr_arr = tr_arr[(tr_arr >= 0) & (tr_arr < len(ok))]
                te_arr = te_arr[(te_arr >= 0) & (te_arr < len(ok))]
                tr_m, te_m = remap[tr_arr], remap[te_arr]
                tr_m, te_m = tr_m[tr_m >= 0], te_m[te_m >= 0]
                if tr_m.size >= 3 and te_m.size >= 1:
                    remapped.append((tr_m, te_m))
            use_folds = remapped or [(np.arange(n_ok), np.arange(n_ok))]
    elif n_ok >= 15:
        edges = np.linspace(0, n_ok, min(3, n_ok // 5) + 1, dtype=int)
        all_idx = np.arange(n_ok)
        use_folds = [
            (np.concatenate([all_idx[:s], all_idx[e:]]), np.arange(s, e))
            for s, e in zip(edges[:-1], edges[1:], strict=True)
            if e > s and (s > 0 or e < n_ok)
        ] or [(all_idx, all_idx)]
    else:
        all_idx = np.arange(n_ok)
        use_folds = [(all_idx, all_idx)]

    r_raw = yo - yf
    rc_lin, rc_nl, c_lin = _oof_residual_correction_details(
        Xm, r_raw, use_folds, nonlinear=nonlinear, seed=seed
    )
    rc_upper95 = _block_bootstrap_rc_upper(
        r_raw, c_lin, block_length=block_length, n_boot=n_boot, seed=seed
    )
    rc_last = (
        _rc_from_arrays(r_raw[use_folds[-1][1]], c_lin[use_folds[-1][1]])
        if (len(use_folds) >= 2 and len(use_folds[-1][1]) > 0)
        else rc_lin
    )

    rho_raw, spread_r2_raw = _interaction_rho_lower_bound(
        Xm, r_raw, use_folds, nonlinear=nonlinear, seed=seed
    )
    w2_raw = _interaction_w2_lower_bound(Xm, r_raw, use_folds, nonlinear=nonlinear, seed=seed)

    if bool(np.all(yo >= -1e-9)) and bool(np.all(yf >= -1e-9)):
        r_log = np.log1p(np.maximum(yo, 0.0)) - np.log1p(np.maximum(yf, 0.0))
        rho_log, spread_r2_log = _interaction_rho_lower_bound(
            Xm, r_log, use_folds, nonlinear=nonlinear, seed=seed
        )
        w2_log = _interaction_w2_lower_bound(Xm, r_log, use_folds, nonlinear=nonlinear, seed=seed)
        opt_gamma, rho_opt = 0.0, float("inf")
        for g in (0.0, 0.25, 0.5, 0.75, 1.0):
            rho_g, _ = _interaction_rho_lower_bound(
                Xm,
                _power_transform(yo, g) - _power_transform(yf, g),
                use_folds,
                nonlinear=nonlinear,
                seed=seed,
            )
            if rho_g < rho_opt - 1e-12:
                opt_gamma, rho_opt = float(g), float(rho_g)
    else:
        rho_log = spread_r2_log = w2_log = float("nan")
        opt_gamma, rho_opt = 1.0, float(rho_raw)

    hi, lo = float(np.nanmax(yo)), float(np.nanmin(yo))
    rng_y = hi - lo
    if lo >= -1e-9:
        med_abs = float(np.median(np.abs(yo)))
        floor_rate = float(np.mean(yo <= (max(1e-6, 0.01 * med_abs) if med_abs > 1e-6 else 1e-6)))
        if floor_rate == 0.0 and rng_y > 1e-12:
            n_lo = int(np.sum(yo <= lo + max(1e-7, 1e-5 * rng_y)))
            if n_lo >= max(3, int(0.02 * n_ok)):
                floor_rate = float(n_lo / n_ok)
    else:
        floor_rate = 0.0
    ceiling_rate = (
        1.0
        if rng_y <= 1e-12
        else (
            0.0
            if (n_hi := int(np.sum(yo >= hi - max(1e-7, 1e-5 * rng_y)))) <= 1
            else float(n_hi / n_ok)
        )
    )

    ac1 = _lag_autocorr(r_raw, 1)
    fresh_share = (
        float(np.clip(1.0 - max(0.0, ac1), 0.0, 1.0)) if np.isfinite(ac1) else float("nan")
    )

    rc_by_feature = {
        fname: float(
            _oof_residual_correction_score(
                Xm[:, [j]], r_raw, use_folds, nonlinear=False, seed=seed
            )[0]
        )
        for j, fname in enumerate(feat_names)
    }
    rho_lb_by_feature = {
        fname: float(
            _interaction_rho_lower_bound(Xm[:, [j]], r_raw, use_folds, nonlinear=False, seed=seed)[
                0
            ]
        )
        for j, fname in enumerate(feat_names)
    }
    top_rc = max(rc_by_feature, key=rc_by_feature.__getitem__) if rc_by_feature else None
    top_inter = (
        max(rho_lb_by_feature, key=rho_lb_by_feature.__getitem__) if rho_lb_by_feature else None
    )

    if np.isfinite(rho_log):
        if rho_raw >= 0.15 and rho_log >= 0.15:
            rec_coord = "conserved_or_rank"
        elif rho_raw >= 0.05 and rho_log < 0.6 * rho_raw:
            rec_coord = "log1p"
        elif rho_raw < 0.05 and rho_log < 0.05:
            rec_coord = "raw_or_log"
        else:
            rec_coord = "log1p" if rho_log < rho_raw else "raw"
    else:
        rec_coord = "conserved_or_rank" if rho_raw >= 0.15 else "raw"

    return {
        "n_obs": n_ok,
        "rc_score_linear": float(rc_lin),
        "rc_score_nonlinear": float(rc_nl) if rc_nl is not None else None,
        "rc_score_linear_upper95": float(rc_upper95),
        "rc_score_last_block": float(rc_last),
        "interaction_rho_lb_raw": float(rho_raw),
        "interaction_rho_lb_log": float(rho_log),
        "interaction_w2_lb_raw": float(w2_raw),
        "interaction_w2_lb_log": float(w2_log),
        "optimal_power_gamma": float(opt_gamma),
        "interaction_rho_lb_optimal_power": float(rho_opt),
        "spread_r2_raw": float(spread_r2_raw),
        "spread_r2_log": float(spread_r2_log),
        "floor_saturation_rate": float(floor_rate),
        "ceiling_saturation_rate": float(ceiling_rate),
        "residual_fresh_share": float(fresh_share),
        "rc_by_feature": rc_by_feature,
        "rho_lb_by_feature": rho_lb_by_feature,
        "top_rc_feature": top_rc,
        "top_interaction_feature": top_inter,
        "recommended_coordinate": rec_coord,
    }


@dataclass
class NormalisationDiagnostics:
    """Comprehensive diagnostic report for a de-weathered time series."""

    mrf_linear: float
    mrf_nonlinear: float | None
    r2_met_observed_linear: float
    r2_met_normalised_linear: float
    r2_met_observed_nonlinear: float | None
    r2_met_normalised_nonlinear: float | None
    variable_correlations: pd.DataFrame
    overcorrection_flags: list[str]
    support_fraction: float | None
    support_per_col: dict[str, float]
    extrapolation_rate: float | None
    mc_se_summary: dict[str, float] | None = None
    residual_diagnostics: dict[str, float] | None = None
    counterfactual_diagnostics: dict[str, Any] | None = None
    thermal_mediation: dict[str, Any] | None = None
    diurnal_eiv: dict[str, Any] | None = None
    warnings: list[str] = field(default_factory=list)

    audit_status: dict[str, str] = field(default_factory=dict)
    pool_support_fraction: float | None = None
    pool_support_per_col: dict[str, float] | None = None
    pool_extrapolation_rate: float | None = None
    train_support: dict[str, Any] | None = None

    def summary(self) -> pd.DataFrame:
        """Return a tidy two-column (``metric``, ``value``) summary table."""
        rows: list[tuple[str, Any]] = [
            ("mrf_linear", self.mrf_linear),
            ("mrf_nonlinear", self.mrf_nonlinear),
            ("r2_met_observed_linear", self.r2_met_observed_linear),
            ("r2_met_normalised_linear", self.r2_met_normalised_linear),
            ("r2_met_observed_nonlinear", self.r2_met_observed_nonlinear),
            ("r2_met_normalised_nonlinear", self.r2_met_normalised_nonlinear),
            ("support_fraction", self.support_fraction),
            ("extrapolation_rate", self.extrapolation_rate),
            ("n_overcorrection_flags", len(self.overcorrection_flags)),
        ]
        if self.pool_support_fraction is not None:
            rows.append(("pool_support_fraction", self.pool_support_fraction))
        if self.pool_extrapolation_rate is not None:
            rows.append(("pool_extrapolation_rate", self.pool_extrapolation_rate))
        rows.extend((f"{name}_status", status) for name, status in self.audit_status.items())
        blocks: list[tuple[dict[str, Any] | None, str, tuple[str, ...] | None]] = [
            (self.train_support, "train_", None),
            (self.mc_se_summary, "mc_", None),
            (self.residual_diagnostics, "residual_", None),
            (self.counterfactual_diagnostics, "cf_", None),
            (
                self.thermal_mediation,
                "mediation_",
                (
                    "over_adjustment_risk",
                    "heating_base_c",
                    "heating_kink_slope",
                    "heating_kink_p_value",
                    "hdd_variance_share",
                ),
            ),
            (
                self.diurnal_eiv,
                "eiv_",
                (
                    "severity",
                    "trend_night_minus_day_per_year",
                    "trend_diff_p_value",
                    "day_proxy_leakage_r2",
                    "night_proxy_leakage_r2",
                    "stagnation_divergence_spearman",
                ),
            ),
        ]
        for mapping, prefix, allow in blocks:
            if not mapping:
                continue
            keys = [k for k in allow if k in mapping] if allow is not None else list(mapping)
            for k in keys:
                if not isinstance(mapping[k], dict):
                    rows.append((f"{prefix}{k}", mapping[k]))
        return pd.DataFrame(rows, columns=["metric", "value"])

    def __str__(self) -> str:
        def _pct(v: float | None) -> str:
            return f"{100 * v:.1f}%" if v is not None and np.isfinite(v) else "n/a"

        lines = [
            f"NormalisationDiagnostics: MRF(lin)={_pct(self.mrf_linear)}, MRF(nl)={_pct(self.mrf_nonlinear)}",
            f"  support={_pct(self.support_fraction)}, extrapolation_rate={_pct(self.extrapolation_rate)}"
            + (
                f", pool_support={_pct(self.pool_support_fraction)}, pool_extrapolation_rate={_pct(self.pool_extrapolation_rate)}"
                if self.pool_support_fraction is not None
                else ""
            )
            + f", overcorrection_flags={self.overcorrection_flags or 'none'}",
        ]
        parts = []
        if self.thermal_mediation:
            parts.append(
                f"Trap1_mediation={self.thermal_mediation.get('over_adjustment_risk', 'n/a')}"
            )
        if self.diurnal_eiv:
            parts.append(f"Trap3_eiv={self.diurnal_eiv.get('severity', 'n/a')}")
        if parts:
            lines.append("  causal_physics: " + ", ".join(parts))
        if self.warnings:
            lines.append("  warnings: " + "; ".join(self.warnings))
        return "\n".join(lines)


def diagnose_normalisation(
    df_norm: pd.DataFrame,
    df_met: pd.DataFrame,
    *,
    met_cols: Sequence[str] | None = None,
    normalised_col: str = "normalised",
    observed_col: str = "observed",
    resample_df: pd.DataFrame | None = None,
    train_df: pd.DataFrame | None = None,
    model: object | None = None,
    log_transform: bool | str = "auto",
    back_transform: str = "arithmetic",
    smearing_factor: float | None = None,
    nonlinear_mrf: bool = True,
    audit_mediation: bool = True,
    audit_eiv: bool = True,
    temp_col: str | None = None,
    seed: int = DEFAULT_SEED,
) -> NormalisationDiagnostics:
    """Run meteorological-removal, over-correction, directional support, separability, mediation, and EIV audits."""
    from scipy.stats import spearmanr

    from ..utils.cv import blocked_time_cv

    if not isinstance(log_transform, bool) and log_transform != "auto":
        raise ValueError(f"`log_transform` must be bool or 'auto', got {log_transform!r}.")
    if back_transform not in ("arithmetic", "smearing", "geometric"):
        raise ValueError(
            f"`back_transform` must be 'arithmetic', 'smearing', or 'geometric', got {back_transform!r}."
        )
    df_met_logged_cols = set(df_met.attrs.get("_normet_log1p_cols", ()))
    norm_idx, met_idx = _align_by_date(df_norm), _align_by_date(df_met)
    for req_col in (normalised_col, observed_col):
        if req_col not in norm_idx.columns:
            raise ValueError(f"Column {req_col!r} not found in `df_norm`.")

    if met_cols is None:
        excluded = {
            "date",
            "value",
            "set",
            observed_col,
            normalised_col,
            "normalised",
            "observed",
            "paired",
            "factual",
            "weather_effect",
            "mc_se",
            "fold",
        }
        inferred = [
            c
            for c in met_idx.columns
            if c not in excluded
            and not _is_time_feature(c)
            and pd.api.types.is_numeric_dtype(met_idx[c])
        ]
    else:
        inferred = [
            c
            for c in met_cols
            if c in met_idx.columns and pd.api.types.is_numeric_dtype(met_idx[c])
        ]
    if not inferred:
        raise ValueError("No numeric meteorological columns found for diagnostics.")

    if not norm_idx.index.is_unique:
        norm_idx = norm_idx.groupby(level=0).mean(numeric_only=True)
    if not met_idx.index.is_unique:
        agg_met = (
            met_idx[met_idx.select_dtypes(include=[np.number]).columns].groupby(level=0).mean()
        )
        if "set" in met_idx.columns:
            agg_met["set"] = met_idx["set"].groupby(level=0).first()
        met_idx = agg_met

    common = norm_idx.index.intersection(met_idx.index)
    if common.empty:
        raise ValueError("`df_norm` and `df_met` share no common timestamps.")

    norm_al, met_al = norm_idx.loc[common], met_idx.loc[common]
    y_obs = pd.to_numeric(norm_al[observed_col], errors="coerce").to_numpy(dtype=float)
    y_norm = pd.to_numeric(norm_al[normalised_col], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(y_obs) & np.isfinite(y_norm)
    if int(valid.sum()) < 5:
        raise ValueError("Need at least 5 finite paired observations for diagnostics.")

    norm_al, met_al, y_obs, y_norm = (
        norm_al.iloc[valid],
        met_al.iloc[valid],
        y_obs[valid],
        y_norm[valid],
    )
    X_df = met_al[inferred].apply(pd.to_numeric, errors="coerce")
    X_mat = X_df.fillna(X_df.mean(axis=0).fillna(0.0)).to_numpy(dtype=np.float64)

    n = len(y_obs)
    folds = (
        list(
            blocked_time_cv(
                pd.DataFrame({"date": norm_al.index}), n_splits=min(3, n // 5), embargo=0
            )
        )
        if (n >= 15 and min(3, n // 5) >= 2)
        else []
    )
    r2_obs_lin, r2_norm_lin = (
        _oof_r2_linear(X_mat, y_obs, folds),
        _oof_r2_linear(X_mat, y_norm, folds),
    )
    mrf_lin = float(1.0 - r2_norm_lin / r2_obs_lin) if r2_obs_lin > 1e-6 else float("nan")

    r2_obs_nl = r2_norm_nl = mrf_nl = None
    if nonlinear_mrf and n >= 30 and folds:
        r2_obs_nl = _oof_r2_nonlinear(X_mat, y_obs, folds, seed=seed)
        r2_norm_nl = _oof_r2_nonlinear(X_mat, y_norm, folds, seed=seed)
        if r2_obs_nl is not None and r2_norm_nl is not None:
            mrf_nl = float(1.0 - r2_norm_nl / r2_obs_nl) if r2_obs_nl > 1e-6 else float("nan")

    corr_rows: list[dict[str, Any]] = []
    over_flags: list[str] = []
    for c in inferred:
        xc = X_df[c].to_numpy(dtype=float)
        ok = np.isfinite(xc)
        if int(ok.sum()) < 5 or float(np.std(xc[ok])) <= 1e-12:
            r_o = p_o = r_n = p_n = float("nan")
        else:
            res_o, res_n = spearmanr(xc[ok], y_obs[ok]), spearmanr(xc[ok], y_norm[ok])
            r_o, p_o, r_n, p_n = (
                float(res_o.statistic),
                float(res_o.pvalue),
                float(res_n.statistic),
                float(res_n.pvalue),
            )
        sign_flip = bool(
            np.isfinite(r_o)
            and np.isfinite(r_n)
            and abs(r_o) >= 0.1
            and abs(r_n) >= 0.05
            and np.sign(r_o) != np.sign(r_n)
        )
        if sign_flip:
            over_flags.append(c)
        corr_rows.append(
            {
                "variable": c,
                "spearman_observed": r_o,
                "p_observed": p_o,
                "spearman_normalised": r_n,
                "p_normalised": p_n,
                "abs_reduction": abs(r_o) - abs(r_n)
                if (np.isfinite(r_o) and np.isfinite(r_n))
                else float("nan"),
                "sign_flip": sign_flip,
            }
        )
    corr_df = pd.DataFrame(corr_rows)
    pool_al = (
        _prepare_support_frame(resample_df, name="resample_df", met_cols=inferred)
        if resample_df is not None
        else met_al
    )
    requested_met = list(met_cols) if met_cols is not None else inferred
    sup = support_audit(met_al, pool_al, requested_met)
    sup_pool: dict[str, Any] | None = (
        support_audit(pool_al, met_al, requested_met) if resample_df is not None else None
    )

    train_ref: pd.DataFrame | None = None
    train_source: str | None = None
    if train_df is not None:
        train_ref = _prepare_support_frame(
            train_df, name="train_df", met_cols=inferred, require_all=True
        )
        train_source = "train_df"
    elif "set" in met_idx.columns:
        tr_mask_full = (met_idx["set"].astype(str).str.strip().str.lower() == "training").to_numpy()
        if int(tr_mask_full.sum()) >= 10 and (
            not bool(np.all(tr_mask_full)) or resample_df is not None
        ):
            train_ref = met_idx.iloc[tr_mask_full]
            train_source = "set_column"

    train_sup_diag: dict[str, Any] | None = None
    if train_ref is not None and train_source is not None:
        t_vs_tr = support_audit(met_al, train_ref, requested_met)
        p_vs_tr = (
            support_audit(pool_al, train_ref, requested_met) if resample_df is not None else t_vs_tr
        )
        train_sup_diag = {
            "source": train_source,
            "n_train": int(t_vs_tr["n_pool"]),
            "target_support_fraction": float(t_vs_tr["support_fraction"]),
            "target_per_col": dict(t_vs_tr["per_col"]),
            "target_extrapolation_rate": float(t_vs_tr["extrapolation_rate"]),
            "pool_support_fraction": float(p_vs_tr["support_fraction"]),
            "pool_per_col": dict(p_vs_tr["per_col"]),
            "pool_extrapolation_rate": float(p_vs_tr["extrapolation_rate"]),
        }

    mc_se_summary: dict[str, float] | None = None
    if "mc_se" in norm_al.columns:
        se = pd.to_numeric(norm_al["mc_se"], errors="coerce").to_numpy(dtype=float)
        if np.any(ok_se := np.isfinite(se)):
            rse = se[ok_se] / np.maximum(np.abs(y_norm[ok_se]), 1e-12)
            mc_se_summary = {
                "median_se": float(np.median(se[ok_se])),
                "p95_se": float(np.percentile(se[ok_se], 95.0)),
                "median_rse": float(np.median(rse)),
                "p95_rse": float(np.percentile(rse, 95.0)),
            }

    y_fact: np.ndarray | None = None
    if "factual" in norm_al.columns:
        cand_f = pd.to_numeric(norm_al["factual"], errors="coerce").to_numpy(dtype=float)
        if np.isfinite(cand_f).sum() >= 5:
            y_fact = cand_f
    elif model is not None:
        try:
            from ..model.predict import ml_predict
            from ..utils.prepare import compute_duan_smearing

            cand_f = np.asarray(ml_predict(model, met_al, num_threads=1), dtype=float)
            if len(cand_f) == len(y_obs):
                fin_cf = np.isfinite(cand_f) & np.isfinite(y_obs)
                need_expm1 = False
                if isinstance(log_transform, bool):
                    need_expm1 = log_transform
                elif int(fin_cf.sum()) >= 5 and bool(np.all(y_obs[fin_cf] >= -1e-9)):
                    yo_f, cf_f = np.maximum(y_obs[fin_cf], 0.0), cand_f[fin_cf]
                    if bool(np.all(cf_f < 25.0)):
                        mse_phys = float(np.mean((cf_f - yo_f) ** 2))
                        mse_log = float(np.mean((cf_f - np.log1p(yo_f)) ** 2))
                        if (
                            df_met_logged_cols
                            and float(np.median(yo_f)) > float(np.median(cf_f)) + 1.0
                        ):
                            need_expm1 = mse_log * 10.0 < mse_phys
                        elif float(np.median(yo_f)) > 10.0:
                            need_expm1 = mse_log * 25.0 < mse_phys
                if need_expm1:
                    if back_transform == "smearing":
                        if smearing_factor is not None:
                            phi = float(smearing_factor)
                        else:
                            ref_m = np.ones(len(y_obs), dtype=bool)
                            if "set" in met_al.columns:
                                tr_cand = (met_al["set"].to_numpy() == "training") & fin_cf
                                if np.any(tr_cand):
                                    ref_m = tr_cand
                            phi = compute_duan_smearing(
                                np.log1p(np.maximum(y_obs[ref_m], 0.0)), cand_f[ref_m]
                            )
                        cand_f = np.clip(phi * np.exp(cand_f) - 1.0, 0.0, None)
                    else:
                        cand_f = np.clip(np.expm1(cand_f), 0.0, None)
                y_fact = cand_f
        except Exception:
            y_fact = None

    residual_diag: dict[str, float] | None = None
    cf_diag: dict[str, Any] | None = None
    if y_fact is not None:
        ok_f = np.isfinite(y_fact)
        n_cf = int(ok_f.sum())
        if n_cf >= 5:
            resid = y_obs[ok_f] - y_fact[ok_f]
            residual_diag = {
                "rmse": float(np.sqrt(np.mean(resid**2))),
                "mae": float(np.mean(np.abs(resid))),
                "lag1_acf": _lag_autocorr(resid, 1),
                "lag24_acf": _lag_autocorr(resid, 24),
            }
            if "set" in met_al.columns:
                set_arr = met_al.loc[met_al.index[ok_f], "set"].to_numpy()
                tr_m, te_m = set_arr == "training", set_arr == "testing"
                if np.any(tr_m) and np.any(te_m):
                    tr_r, te_r = (
                        float(np.sqrt(np.mean(resid[tr_m] ** 2))),
                        float(np.sqrt(np.mean(resid[te_m] ** 2))),
                    )
                    residual_diag.update(
                        {
                            "train_rmse": tr_r,
                            "test_rmse": te_r,
                            "overfit_ratio": te_r / max(tr_r, 1e-12),
                        }
                    )
        if n_cf >= 10:
            sub_folds = (
                folds
                if (bool(np.all(ok_f)) and folds)
                else list(
                    blocked_time_cv(
                        pd.DataFrame({"date": norm_al.index[ok_f]}),
                        n_splits=min(3, n_cf // 5),
                        embargo=0,
                    )
                )
                if (n_cf >= 15 and min(3, n_cf // 5) >= 2)
                else None
            )
            cf_diag = counterfactual_separability_audit(
                y_obs[ok_f],
                y_fact[ok_f],
                X_mat[ok_f],
                folds=sub_folds,
                nonlinear=nonlinear_mrf,
                met_names=inferred,
                seed=seed,
            )

    # Trap 1: zero-external-data RKD/HDD thermal mediation audit
    audit_status = {
        "mediation": "insufficient data" if audit_mediation else "disabled",
        "separability": "completed" if cf_diag is not None else "insufficient data",
        "eiv": "insufficient data" if audit_eiv else "disabled",
    }
    med_diag: dict[str, Any] | None = None
    resolved_temp = (
        temp_col
        if (temp_col is not None and temp_col in met_al.columns)
        else next(
            (
                c
                for c in inferred
                if c.lower() in {"t2m", "temp", "temperature", "air_temp", "tas", "t_2m"}
            ),
            None,
        )
    )
    if audit_mediation and resolved_temp is not None and n >= 40:
        try:
            from .mediation import audit_thermal_mediation

            thermal_derived_lower = {
                "ssrd",
                "rh",
                "rh_derived",
                "d2m",
                "dewpoint",
                "dewpoint_depression",
                "vpd",
                "hdd",
                "cdd",
                "nocturnal_cooling_rate",
                "diurnal_temp_range",
                "shear_stability_proxy",
                "photochemical_dose",
                "radiative_cooling_flux",
                "dtheta_dz",
                "bulk_richardson",
            }
            disp_for_med = [
                c for c in inferred if c != resolved_temp and c.lower() not in thermal_derived_lower
            ]
            med_df = met_al[[resolved_temp, *disp_for_med]].reset_index(drop=True)
            med_df["__obs__"], med_df["date"] = y_obs, norm_al.index.to_numpy()
            # Non-negative concentrations are audited on the unit-free log scale with a
            # quadratic smooth term (log_transform="auto"): the raw scale mislocates the
            # kink under multiplicative dilution, so it is not consulted first.
            med_res = audit_thermal_mediation(
                med_df,
                target="__obs__",
                temp_col=resolved_temp,
                dispersion_vars=disp_for_med or None,
            )
            med_diag = med_res.to_dict()
        except Exception as exc:
            audit_status["mediation"] = f"failed: {exc}"
        else:
            audit_status["mediation"] = "completed"

    # Trap 3: zero-external-data diurnal CBL vs SBL EIV leakage audit
    eiv_diag: dict[str, Any] | None = None
    if audit_eiv and n >= 48:
        hrs = pd.DatetimeIndex(norm_al.index).hour.to_numpy()
        if (
            int(np.isin(hrs, [13, 14, 15, 16]).sum()) >= 15
            and int(np.isin(hrs, [22, 23, 0, 1, 2, 3, 4, 5]).sum()) >= 15
        ):
            try:
                from .eiv import audit_diurnal_eiv

                blh_c = next((c for c in inferred if c.lower() in {"blh", "pblh"}), "blh")
                ws_c = next((c for c in inferred if c.lower() in {"ws", "wind_speed"}), "ws")
                eiv_diag = audit_diurnal_eiv(
                    norm_al,
                    met_al,
                    normalised_col=normalised_col,
                    observed_col=observed_col,
                    blh_col=blh_c,
                    ws_col=ws_c,
                    temp_col=resolved_temp or "t2m",
                ).to_dict()
            except Exception as exc:
                audit_status["eiv"] = f"failed: {exc}"
            else:
                audit_status["eiv"] = "completed"

    support_warns: list[str] = []
    support_checks = {"support": sup}
    if sup_pool is not None:
        support_checks["pool_support"] = sup_pool
    if train_sup_diag is not None:
        support_checks.update(target_vs_train=t_vs_tr, pool_vs_train=p_vs_tr)
    for name, check in support_checks.items():
        if check["status"] != "completed":
            audit_status[name] = check["status"]
            support_warns.append(
                f"{name} audit {check['status']}: unavailable columns {check['missing_cols']}, "
                f"complete reference rows {check['n_pool_complete']}. "
                "Full joint support cannot be assessed."
            )
    if train_source == "train_df" and train_sup_diag is not None:
        if train_sup_diag["target_support_fraction"] < 0.9:
            support_warns.append(
                f"Low target marginal support fraction ({train_sup_diag['target_support_fraction']:.2f} < 0.90) vs training data."
            )
        if train_sup_diag["target_extrapolation_rate"] > 0.1:
            support_warns.append(
                f"High target multivariate kNN extrapolation rate ({train_sup_diag['target_extrapolation_rate']:.2f} > 0.10) vs training data."
            )
        if resample_df is not None:
            if train_sup_diag["pool_support_fraction"] < 0.9:
                support_warns.append(
                    f"Low resampling-pool marginal support fraction ({train_sup_diag['pool_support_fraction']:.2f} < 0.90) vs training data."
                )
            if train_sup_diag["pool_extrapolation_rate"] > 0.1:
                support_warns.append(
                    f"High resampling-pool multivariate kNN extrapolation rate ({train_sup_diag['pool_extrapolation_rate']:.2f} > 0.10) vs training data."
                )
    else:
        if sup["support_fraction"] < 0.9:
            support_warns.append(
                f"Low marginal support fraction ({sup['support_fraction']:.2f} < 0.90) vs pool."
            )
        if sup["extrapolation_rate"] > 0.1:
            support_warns.append(
                f"High multivariate kNN extrapolation rate ({sup['extrapolation_rate']:.2f} > 0.10) vs pool."
            )
        if train_source == "set_column" and train_sup_diag is not None:
            if train_sup_diag["target_support_fraction"] < 0.9:
                support_warns.append(
                    f"Low target marginal support fraction ({train_sup_diag['target_support_fraction']:.2f} < 0.90) vs training split."
                )
            if train_sup_diag["target_extrapolation_rate"] > 0.1:
                support_warns.append(
                    f"High target multivariate kNN extrapolation rate ({train_sup_diag['target_extrapolation_rate']:.2f} > 0.10) vs training split."
                )
            if resample_df is not None:
                if train_sup_diag["pool_support_fraction"] < 0.9:
                    support_warns.append(
                        f"Low resampling-pool marginal support fraction ({train_sup_diag['pool_support_fraction']:.2f} < 0.90) vs training split (pass train_df=... if the model was trained on a broader dataset)."
                    )
                if train_sup_diag["pool_extrapolation_rate"] > 0.1:
                    support_warns.append(
                        f"High resampling-pool multivariate kNN extrapolation rate ({train_sup_diag['pool_extrapolation_rate']:.2f} > 0.10) vs training split (pass train_df=... if the model was trained on a broader dataset)."
                    )
        elif sup_pool is not None and (
            sup_pool["support_fraction"] < 0.9 or sup_pool["extrapolation_rate"] > 0.1
        ):
            support_warns.append(
                f"Resampling pool extends outside target meteorology (pool support={sup_pool['support_fraction']:.2f}, pool kNN extrapolation={sup_pool['extrapolation_rate']:.2f}); counterfactual draws extrapolate unless the model was trained on the broader pool (pass train_df=... to verify)."
            )

    warn_list = [
        msg
        for cond, msg in (
            (
                np.isfinite(mrf_lin) and mrf_lin < 0.5,
                f"Low linear MRF ({mrf_lin:.2f} < 0.50): substantial meteorological signal remains.",
            ),
            (
                mrf_nl is not None and np.isfinite(mrf_nl) and mrf_nl < 0.5,
                f"Low nonlinear MRF ({mrf_nl:.2f} < 0.50): nonlinear meteorological signal remains."
                if mrf_nl is not None
                else "",
            ),
            (
                bool(over_flags),
                f"Potential meteorological over-correction (sign flip) on: {', '.join(over_flags)}.",
            ),
            *((True, w) for w in support_warns),
            (
                mc_se_summary is not None and mc_se_summary["p95_rse"] > 0.05,
                f"Monte Carlo P95 RSE is {mc_se_summary['p95_rse']:.3f} (> 0.05); increase n_samples or use sampling='balanced'."
                if mc_se_summary
                else "",
            ),
            (
                residual_diag is not None and residual_diag.get("overfit_ratio", 0.0) > 1.5,
                f"Train/test residual ratio {residual_diag.get('overfit_ratio', 0.0):.2f} > 1.50 suggests in-sample overfitting."
                if residual_diag
                else "",
            ),
        )
        if cond
    ]
    if cf_diag is not None:
        rc_lin_v, rc_nl_v = (
            float(cf_diag.get("rc_score_linear", float("nan"))),
            cf_diag.get("rc_score_nonlinear"),
        )
        if (np.isfinite(rc_lin_v) and rc_lin_v > 0.10) or (
            rc_nl_v is not None and np.isfinite(float(rc_nl_v)) and float(rc_nl_v) > 0.15
        ):
            warn_list.append(
                f"Factual residual retains meteorological predictability (RC-score={rc_lin_v:.2f}); action-contrast bias may affect counterfactuals (consider debias_icn_residuals or refit)."
            )
        rho_r, rho_l = (
            float(cf_diag.get("interaction_rho_lb_raw", float("nan"))),
            float(cf_diag.get("interaction_rho_lb_log", float("nan"))),
        )
        if np.isfinite(rho_r) and rho_r > 0.15:
            warn_list.append(
                f"Raw-coordinate residual spread varies strongly with meteorology (rho_lb_raw={rho_r:.2f} vs rho_lb_log={rho_l:.2f}); recommend log_transform=True / paired='log_ratio'."
                if (np.isfinite(rho_l) and rho_l < 0.6 * rho_r)
                else f"Non-separable meteorology-emission interaction detected in both raw and log coordinates (rho_lb_raw={rho_r:.2f}); recommend normalise_ox_invariant or paired_mode='rank'."
            )
        if (
            np.isfinite(fr := float(cf_diag.get("floor_saturation_rate", float("nan"))))
            and fr > 0.10
        ):
            warn_list.append(
                f"Lower-boundary saturation rate is {100 * fr:.1f}% (> 10%); disturbance separability weakens near the floor."
            )
        if (
            np.isfinite(cr := float(cf_diag.get("ceiling_saturation_rate", float("nan"))))
            and cr > 0.10
        ):
            warn_list.append(
                f"Upper-boundary saturation rate is {100 * cr:.1f}% (> 10%); ceiling clipping weakens disturbance separability."
            )
    if med_diag is not None and med_diag.get("over_adjustment_risk") in ("high", "moderate"):
        warn_list.append(
            f"Trap 1 thermal-mediation risk is {med_diag['over_adjustment_risk']} (heating kink p={float(med_diag['heating_kink_p_value']):.3g}, base={float(med_diag['heating_base_c']):.1f} C): full temperature resampling may over-adjust T -> E -> Y emissions; consider normalise_path_conditional()."
        )
    if eiv_diag is not None and eiv_diag.get("severity") in ("high", "moderate"):
        warn_list.append(
            f"Trap 3 night/day discrepancy severity is {eiv_diag['severity']} (night R²={100 * float(eiv_diag['night_proxy_leakage_r2']):.1f}% vs day R²={100 * float(eiv_diag['day_proxy_leakage_r2']):.1f}%): consider add_met_physics_features(include_stability=True), fuse_latent_blh(), calibrate_met_errors(), or simex_deweather()."
        )

    return NormalisationDiagnostics(
        mrf_linear=float(mrf_lin),
        mrf_nonlinear=mrf_nl,
        r2_met_observed_linear=float(r2_obs_lin),
        r2_met_normalised_linear=float(r2_norm_lin),
        r2_met_observed_nonlinear=r2_obs_nl,
        r2_met_normalised_nonlinear=r2_norm_nl,
        variable_correlations=corr_df,
        overcorrection_flags=over_flags,
        support_fraction=float(sup["support_fraction"]),
        support_per_col=dict(sup["per_col"]),
        extrapolation_rate=float(sup["extrapolation_rate"]),
        pool_support_fraction=float(sup_pool["support_fraction"]) if sup_pool is not None else None,
        pool_support_per_col=dict(sup_pool["per_col"]) if sup_pool is not None else None,
        pool_extrapolation_rate=float(sup_pool["extrapolation_rate"])
        if sup_pool is not None
        else None,
        train_support=train_sup_diag,
        mc_se_summary=mc_se_summary,
        residual_diagnostics=residual_diag,
        counterfactual_diagnostics=cf_diag,
        thermal_mediation=med_diag,
        diurnal_eiv=eiv_diag,
        audit_status=audit_status,
        warnings=warn_list,
    )
