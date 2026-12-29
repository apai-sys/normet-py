"""Array-based residual correction and counterfactual separability diagnostics."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from .constants import DEFAULT_SEED
from .exceptions import ConfigError


def _fold_features(
    X: np.ndarray, train: np.ndarray, test: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Impute within each fold. A column unseen in training contributes no signal."""
    x_tr, x_te = X[train], X[test]
    finite = np.isfinite(x_tr)
    if finite.all() and np.isfinite(x_te).all():
        return x_tr, x_te
    counts = finite.sum(axis=0)
    means = np.where(finite, x_tr, 0.0).sum(axis=0) / np.maximum(counts, 1)
    return np.where(finite, x_tr, means), np.where(np.isfinite(x_te) & (counts > 0), x_te, means)


def _audit_folds(
    valid: np.ndarray, folds: Sequence[tuple[np.ndarray, np.ndarray]] | None
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Keep the original holdout boundaries when incomplete rows are removed."""
    n = int(valid.sum())
    if folds is None:
        edges = np.linspace(0, n, min(3, n // 5) + 1, dtype=int)
        idx = np.arange(n)
        return [
            (np.concatenate([idx[:start], idx[end:]]), idx[start:end])
            for start, end in zip(edges[:-1], edges[1:], strict=True)
        ]

    positions = np.full(len(valid), -1, dtype=np.intp)
    positions[valid] = np.arange(n)

    def remap(indices: np.ndarray) -> np.ndarray:
        arr = np.asarray(indices)
        if (
            arr.ndim != 1
            or not np.issubdtype(arr.dtype, np.integer)
            or (arr < 0).any()
            or (arr >= len(valid)).any()
        ):
            raise ConfigError("Each fold requires one-dimensional, in-range integer indices.")
        mapped = positions[arr]
        return mapped[mapped >= 0]

    out = []
    for train, test in folds:
        tr, te = remap(train), remap(test)
        if np.intersect1d(tr, te).size:
            raise ConfigError("Training and test rows must be disjoint in each fold.")
        if not len(tr) or not len(te):
            raise ConfigError("A fold has no finite training or test rows.")
        out.append((tr, te))
    if not out:
        raise ConfigError("At least one non-empty holdout fold is required.")
    return out


def _oof_ridge_predict(
    X: np.ndarray, y: np.ndarray, folds: Sequence[tuple[np.ndarray, np.ndarray]]
) -> np.ndarray:
    n = len(y)
    oof_pred = np.full(n, np.nan, dtype=float)
    if n < 3 or X.shape[1] == 0:
        return oof_pred
    for tr_idx, te_idx in folds:
        x_tr, x_te = _fold_features(X, tr_idx, te_idx)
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
        x_tr, x_te = _fold_features(X, tr_idx, te_idx)
        reg.fit(x_tr, y[tr_idx])
        oof_pred[te_idx] = reg.predict(x_te)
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
    if y_o.ndim != 1 or y_f.shape != y_o.shape:
        raise ConfigError("y_obs and y_fact must be equal-length one-dimensional arrays.")
    if X_arr.ndim not in (1, 2):
        raise ConfigError("X_met must be a vector or a two-dimensional feature matrix.")
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    if X_arr.shape[0] != len(y_o):
        raise ValueError(
            f"Length mismatch between y_obs ({len(y_o)}) and X_met ({X_arr.shape[0]})."
        )
    n_features = X_arr.shape[1]
    feat_names = (
        [str(name) for name in met_names]
        if met_names is not None
        else [f"x{j}" for j in range(n_features)]
    )
    if len(feat_names) != n_features or len(set(feat_names)) != n_features:
        raise ConfigError("met_names must supply one distinct name per meteorological feature.")
    if n_boot < 0 or block_length < 1:
        raise ConfigError("n_boot must be non-negative and block_length must be positive.")

    ok = np.isfinite(y_o) & np.isfinite(y_f)
    if X_arr.shape[1] > 0:
        ok &= np.all(np.isfinite(X_arr), axis=1)
    n_ok = int(ok.sum())
    if n_ok < 10 or not n_features:
        nan = float("nan")
        return {
            "status": "unavailable",
            "reason": "No meteorological features"
            if not n_features
            else "Fewer than 10 finite paired observations",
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
    use_folds = _audit_folds(ok, folds)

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
