"""Shared numerical, calendar, ridge, and coordinate utilities for ``normet.world_model``."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


def _ensure_datetime_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return a time-sorted copy with a valid :class:`pandas.DatetimeIndex`."""
    out = df.copy()
    if not isinstance(out.index, pd.DatetimeIndex):
        if "date" not in out.columns:
            raise ValueError("Input DataFrame must have a DatetimeIndex or a 'date' column.")
        out = out.set_index(pd.to_datetime(out["date"]))
    if out.index.hasnans:
        raise ValueError("Input DataFrame index contains NaT timestamps.")
    return out.sort_index() if not out.index.is_monotonic_increasing else out


def _extract_unit_frame(
    work: pd.DataFrame, unit_col: str, unit_id: str, date_col: str
) -> pd.DataFrame:
    """Slice one station's de-duplicated time-indexed frame from a long panel."""
    return (
        work.loc[work[unit_col] == unit_id]
        .sort_values(date_col)
        .drop_duplicates(subset=[date_col])
        .set_index(date_col)
    )


def _calendar_basis_width(span_days: float, n_harmonics: int) -> int:
    k, d = max(1, int(n_harmonics)), float(span_days)
    return 3 + 2 * k + (1 if d >= 90.0 else 0) + (2 * k if d >= 180.0 else 0)


def _align_timestamp(ts: str | pd.Timestamp, index: pd.DatetimeIndex | pd.Series) -> pd.Timestamp:
    """Align ``ts`` to ``index``'s timezone (or strip tz if naive)."""
    t = pd.Timestamp(ts)
    tz = index.tz if isinstance(index, pd.DatetimeIndex) else index.dt.tz
    if tz is None:
        return t.tz_localize(None) if t.tzinfo is not None else t
    return t.tz_localize(tz) if t.tzinfo is None else t.tz_convert(tz)


def _calendar_basis_state(index: pd.DatetimeIndex, *, n_harmonics: int = 2) -> dict[str, Any]:
    """Pin calendar basis epoch, span, and column count for reuse across evaluation windows."""
    h, n = max(1, int(n_harmonics)), len(index)
    if n == 0:
        return {
            "t0": None,
            "span_sec": 3600.0,
            "span_days": 3600.0 / 86400.0,
            "n_harmonics": h,
            "n_cols": 0,
        }
    span_sec = max(
        float((index - index[0]).total_seconds().to_numpy(dtype=np.float64)[-1]) if n > 1 else 1.0,
        3600.0,
    )
    span_days = span_sec / 86400.0
    return {
        "t0": pd.Timestamp(index[0]),
        "span_sec": span_sec,
        "span_days": span_days,
        "n_harmonics": h,
        "n_cols": _calendar_basis_width(span_days, h),
    }


def _build_calendar_basis(
    index: pd.DatetimeIndex, *, n_harmonics: int = 2, state: dict[str, Any] | None = None
) -> np.ndarray:
    """Smooth trend + diurnal/weekly (and annual when span >= 180d) harmonic basis."""
    if len(index) == 0:
        return np.empty((0, 0), dtype=float)
    st = _calendar_basis_state(index, n_harmonics=n_harmonics) if state is None else state
    k_max, span_sec, span_days = (
        max(1, int(st["n_harmonics"])),
        float(st["span_sec"]),
        float(st["span_days"]),
    )
    ref_raw = st.get("t0")
    ref = index[0] if ref_raw is None else _align_timestamp(pd.Timestamp(ref_raw), index)
    t_norm = (index - ref).total_seconds().to_numpy(dtype=np.float64) / span_sec - 0.5
    hr = index.hour.to_numpy(dtype=np.float64) + index.minute.to_numpy(dtype=np.float64) / 60.0
    doy, dw = index.dayofyear.to_numpy(dtype=np.float64), index.dayofweek.to_numpy(dtype=np.float64)
    cols: list[np.ndarray] = [t_norm] + ([t_norm**2] if span_days >= 90.0 else [])
    for k in range(1, k_max + 1):
        ang_d = 2.0 * np.pi * k * hr / 24.0
        cols.extend([np.sin(ang_d), np.cos(ang_d)])
        if span_days >= 180.0:
            ang_a = 2.0 * np.pi * k * doy / 365.25
            cols.extend([np.sin(ang_a), np.cos(ang_a)])
    ang_w = 2.0 * np.pi * dw / 7.0
    cols.extend([np.sin(ang_w), np.cos(ang_w)])
    return np.column_stack(cols).astype(float)


def _calendar_basis_groups(state: dict[str, Any]) -> dict[str, list[int]]:
    """Map calendar component names (``date_unix``, ``day_julian``, ``weekday``, ``hour``) to column indices."""
    k_max, span_days = max(1, int(state["n_harmonics"])), float(state["span_days"])
    trend, annual, daily, j = [0], [], [], 1
    if span_days >= 90.0:
        trend.append(j)
        j += 1
    for _ in range(k_max):
        daily += [j, j + 1]
        j += 2
        if span_days >= 180.0:
            annual += [j, j + 1]
            j += 2
    return {
        k: v
        for k, v in {
            "date_unix": trend,
            "day_julian": annual,
            "weekday": [j, j + 1],
            "hour": daily,
        }.items()
        if v
    }


def _standardize_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr = np.asarray(X, dtype=float)
    if arr.shape[1] == 0:
        return arr, np.empty(0, dtype=float), np.empty(0, dtype=float)
    mu = np.nanmean(arr, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    filled = np.where(np.isfinite(arr), arr, mu[None, :])
    sd = np.std(filled, axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return (filled - mu[None, :]) / sd[None, :], mu, sd


def _standardize_apply(X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=float)
    return (
        arr
        if arr.shape[1] == 0
        else (np.where(np.isfinite(arr), arr, mu[None, :]) - mu[None, :]) / sd[None, :]
    )


def _ridge_fit(
    X: np.ndarray, Y: np.ndarray, *, alpha: float = 1.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Multi-output ridge regression with feature standardization and unpenalized intercept."""
    Y_arr = np.asarray(Y, dtype=float)
    squeeze = Y_arr.ndim == 1
    if squeeze:
        Y_arr = Y_arr[:, None]
    Z, mu, sd = _standardize_fit(X)
    y_mu = np.mean(Y_arr, axis=0)
    Yc, p = Y_arr - y_mu[None, :], Z.shape[1]
    if p == 0:
        coef = np.zeros((0, Y_arr.shape[1]), dtype=float)
        return (coef[:, 0] if squeeze else coef), y_mu, mu, sd
    gram, rhs = Z.T @ Z + max(float(alpha), 1e-8) * np.eye(p, dtype=float), Z.T @ Yc
    try:
        coef = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        coef, *_ = np.linalg.lstsq(gram, rhs, rcond=None)
    return (coef[:, 0] if squeeze else coef), y_mu, mu, sd


def _ridge_predict(
    X: np.ndarray, coef: np.ndarray, intercept: np.ndarray, mu: np.ndarray, sd: np.ndarray
) -> np.ndarray:
    if X.shape[1] == 0:
        if intercept.ndim == 0 or len(intercept) == 1:
            return np.full(len(X), float(np.ravel(intercept)[0]), dtype=float)
        return np.repeat(intercept[None, :], len(X), axis=0)
    return _standardize_apply(X, mu, sd) @ coef + intercept


def _ridge_cv_fit(
    X: np.ndarray, Y: np.ndarray, *, alphas: Sequence[float] = (1e-2, 1e-1, 1.0, 10.0, 100.0)
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Select multi-output ridge penalty via exact SVD leave-one-out CV."""
    Y_arr = np.asarray(Y, dtype=float)
    if Y_arr.ndim == 1:
        Y_arr = Y_arr[:, None]
    n, p = X.shape
    if p == 0 or n < 5:
        a0 = float(alphas[0]) if alphas else 1.0
        return (*_ridge_fit(X, Y_arr, alpha=a0), a0)
    Z, mu, sd = _standardize_fit(X)
    y_mu = np.mean(Y_arr, axis=0)
    Yc = Y_arr - y_mu[None, :]
    U, s, Vt = np.linalg.svd(Z, full_matrices=False)
    s2, UtY, U2, eps = s**2, U.T @ Yc, U**2, np.finfo(float).eps
    best_alpha, best_mse = float(alphas[0]), float("inf")
    for a in alphas:
        alpha = max(float(a), 1e-8)
        d = s2 / (s2 + alpha)
        mse = float(
            np.mean(
                ((Yc - U @ (d[:, None] * UtY)) / np.maximum(1.0 - 1.0 / n - (U2 @ d), eps)[:, None])
                ** 2
            )
        )
        if np.isfinite(mse) and mse < best_mse:
            best_mse, best_alpha = mse, alpha
    scale = np.where(s2 + best_alpha > 1e-12, s / (s2 + best_alpha), 0.0)
    return (Vt.T * scale[None, :]) @ UtY, y_mu, mu, sd, best_alpha


def _blocked_folds(
    n: int, n_splits: int = 3, *, embargo: int = 0
) -> list[tuple[np.ndarray, np.ndarray]]:
    all_idx = np.arange(n)
    if n < 9:
        return [(all_idx, all_idx)]
    k = max(2, min(int(n_splits), n // 5))
    edges, emb = (
        np.linspace(0, n, k + 1, dtype=int),
        min(max(0, int(embargo)), max(0, n // (2 * k) - 1)),
    )
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for s_i, e_i in zip(edges[:-1], edges[1:], strict=True):
        te = np.arange(s_i, e_i)
        tr = np.concatenate([all_idx[: max(0, s_i - emb)], all_idx[min(n, e_i + emb) :]])
        if len(tr) == 0:
            tr = np.concatenate([all_idx[:s_i], all_idx[e_i:]])
        if len(tr) > 0 and len(te) > 0:
            folds.append((tr, te))
    return folds or [(all_idx, all_idx)]


def _day_interleaved_folds(
    n: int, *, block_len: int = 24, n_splits: int = 3, embargo: int = 0
) -> list[tuple[np.ndarray, np.ndarray]]:
    """24h-block interleaved folds with optional boundary embargo against AR leakage."""
    b, k = max(1, int(block_len)), max(2, int(n_splits))
    if n < b * k * 2:
        return _blocked_folds(n, n_splits=k, embargo=embargo)
    idx, emb = np.arange(n), min(max(0, int(embargo)), max(0, (k - 1) * b // 2 - 2))
    block_ids = (idx // b) % k
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for f in range(k):
        te_mask = block_ids == f
        te = idx[te_mask]
        if emb > 0:
            emb_mask = te_mask.copy()
            for off in range(1, emb + 1):
                emb_mask[:-off] |= te_mask[off:]
                emb_mask[off:] |= te_mask[:-off]
            tr = idx[~emb_mask]
            if len(tr) == 0:
                tr = idx[~te_mask]
        else:
            tr = idx[~te_mask]
        if len(tr) > 0 and len(te) > 0:
            folds.append((tr, te))
    return folds or _blocked_folds(n, n_splits=k, embargo=embargo)


def _met_feature_matrix(
    df: pd.DataFrame,
    met_cols: Sequence[str],
    *,
    degree: int = 1,
    fit_stats: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """Build linear or degree-2 standardized meteorological design matrix."""
    cols = list(met_cols)
    if not cols:
        return np.empty((len(df), 0), dtype=float), (
            np.empty(0, dtype=float),
            np.empty(0, dtype=float),
        )
    X_raw = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    Z, mu, sd = (
        _standardize_fit(X_raw)
        if fit_stats is None
        else (_standardize_apply(X_raw, *fit_stats), *fit_stats)
    )
    if int(degree) <= 1 or Z.shape[1] == 0:
        return Z, (mu, sd)
    k_inter = min(Z.shape[1], 8)
    Z_sub = Z[:, :k_inter]
    Z_tan = np.tanh(0.5 * Z_sub)
    inter = [Z_tan[:, i] * Z_tan[:, j] for i in range(k_inter) for j in range(i + 1, k_inter)]
    return np.hstack(
        [
            Z,
            np.log1p(np.exp(-np.clip(Z_sub, -6.0, 6.0))),
            *([np.column_stack(inter)] if inter else []),
        ]
    ), (mu, sd)


def _dedup_knots(q: np.ndarray, *, min_gap: float = 1e-5) -> np.ndarray:
    kept: list[float] = []
    for val in np.sort(q):
        v = float(val)
        if np.isfinite(v) and (not kept or v - kept[-1] >= min_gap):
            kept.append(v)
    return np.asarray(kept, dtype=float)


def _gam_basis_fit(X: np.ndarray, *, n_knots: int = 6) -> tuple[np.ndarray, dict[str, Any]]:
    """Build truncated-power linear spline basis ``[z, max(z - q_k, 0)]`` with interior quantile knots."""
    Z, mu, sd = _standardize_fit(X)
    if Z.shape[1] == 0:
        return np.empty((Z.shape[0], 0), dtype=float), {"mu": mu, "sd": sd, "knots": []}
    q_probs = np.linspace(0.10, 0.90, max(2, int(n_knots)))
    state: dict[str, Any] = {
        "mu": mu,
        "sd": sd,
        "knots": [_dedup_knots(np.quantile(Z[:, j], q_probs)) for j in range(Z.shape[1])],
    }
    return _gam_basis_apply(X, state), state


def _gam_basis_apply(X: np.ndarray, state: dict[str, Any]) -> np.ndarray:
    Z = _standardize_apply(X, state["mu"], state["sd"])
    if Z.shape[1] == 0:
        return np.empty((Z.shape[0], 0), dtype=float)
    return np.column_stack(
        [
            term
            for j, ks in enumerate(state["knots"])
            for term in (Z[:, j], *(np.maximum(Z[:, j] - float(qk), 0.0) for qk in ks))
        ]
    )


def _build_met_design(
    df: pd.DataFrame,
    met_cols: Sequence[str],
    *,
    met_head: str = "gam",
    degree: int = 1,
    n_knots: int = 6,
    state: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build meteorological action design matrix for ``gam``, ``linear``, ``poly``, or ``tree`` heads."""
    cols = list(met_cols)
    head_eff = str(state["met_head"] if state is not None else met_head).lower().strip()
    if head_eff not in ("gam", "linear", "poly", "tree"):
        raise ValueError(
            f"`met_head` must be 'gam', 'linear', 'poly', or 'tree', got {head_eff!r}."
        )
    if not cols:
        e0 = np.empty(0, dtype=float)
        return np.empty((len(df), 0), dtype=float), {
            "met_head": head_eff,
            "stats": (e0, e0),
            "gam_state": {"mu": e0, "sd": e0, "knots": []},
        }
    if head_eff in ("linear", "tree", "poly"):
        deg_eff = (
            (int(state["degree"]) if state is not None else max(2, int(degree)))
            if head_eff == "poly"
            else 1
        )
        X_mat, stats = _met_feature_matrix(
            df, cols, degree=deg_eff, fit_stats=state["stats"] if state is not None else None
        )
        out_state: dict[str, Any] = {"met_head": head_eff, "stats": stats}
        if head_eff == "poly":
            out_state["degree"] = deg_eff
        return X_mat, out_state
    X_raw = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if state is None:
        X_gam, gam_state = _gam_basis_fit(X_raw, n_knots=n_knots)
        return X_gam, {"met_head": "gam", "gam_state": gam_state}
    return _gam_basis_apply(X_raw, state["gam_state"]), state


def _shifted_power(y: np.ndarray, gamma: float) -> np.ndarray:
    """Bijective shifted Box-Cox transform (gamma=0 -> log1p, gamma=1 -> identity)."""
    arr, g = np.asarray(y, dtype=float), float(gamma)
    if abs(g - 1.0) <= 1e-6:
        return arr.copy()
    pos = np.maximum(arr, 0.0)
    return np.log1p(pos) if abs(g) <= 1e-6 else (np.power(pos + 1.0, g) - 1.0) / g


def _inv_shifted_power_checked(s: np.ndarray, gamma: float) -> tuple[np.ndarray, int]:
    """Inverse of :func:`_shifted_power`, returning ``(decoded, n_clamped)``."""
    arr, g = np.asarray(s, dtype=float), float(gamma)
    if abs(g - 1.0) <= 1e-6:
        return arr.copy(), 0
    if abs(g) <= 1e-6:
        ex = np.expm1(np.clip(arr, -30.0, 30.0))
        return np.maximum(ex, 0.0), int(
            np.sum(np.isfinite(arr) & ((arr < -30.0) | (arr > 30.0) | (ex < 0.0)))
        )
    raw_inner = 1.0 + g * arr
    raw_y = np.power(np.maximum(raw_inner, 1e-12), 1.0 / g) - 1.0
    return np.maximum(raw_y, 0.0), int(
        np.sum(np.isfinite(arr) & ((raw_inner <= 1e-12) | (raw_y < 0.0)))
    )


def _inv_shifted_power(s: np.ndarray, gamma: float) -> np.ndarray:
    return _inv_shifted_power_checked(s, gamma)[0]


def _fast_oof_separability(
    S: np.ndarray,
    X_met: np.ndarray,
    X_cal: np.ndarray,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    alpha: float = 2.0,
) -> tuple[float, float, np.ndarray, float]:
    """Fast OOF multi-output RC-score, heteroscedastic rho_lb, residuals, and FVU."""
    n, m_dim = S.shape
    if n < 12 or m_dim == 0 or X_met.shape[1] == 0:
        return 0.0, 0.0, np.zeros_like(S), 0.0
    X_full = np.hstack([X_cal, X_met]) if X_cal.shape[1] > 0 else X_met
    S_hat = np.empty_like(S)
    for tr, te in folds:
        S_hat[te] = _ridge_predict(X_full[te], *_ridge_fit(X_full[tr], S[tr], alpha=alpha))
    R = S - S_hat
    R2 = R**2
    fvu = float(np.mean(np.mean(R2, axis=0) / np.maximum(np.var(S, axis=0), 1e-12)))
    C_pred, V_pred = np.empty_like(R), np.empty_like(R2)
    for tr, te in folds:
        c_coef, c_mu, xm_mu, xm_sd = _ridge_fit(X_met[tr], R[tr], alpha=alpha)
        C_pred[te] = _ridge_predict(X_met[te], c_coef, c_mu, xm_mu, xm_sd)
        v_coef, v_mu, _, _ = _ridge_fit(X_met[tr], R2[tr], alpha=alpha)
        V_pred[te] = _ridge_predict(X_met[te], v_coef, v_mu, xm_mu, xm_sd)
    rc_vals, rho_vals = [], []
    for j in range(m_dim):
        rj, r2j, vj = R[:, j], R2[:, j], V_pred[:, j]
        e0 = float(np.mean(r2j))
        if e0 <= 1e-12:
            rc_vals.append(0.0)
            rho_vals.append(0.0)
            continue
        rc_vals.append(float(max(0.0, (e0 - float(np.mean((rj - C_pred[:, j]) ** 2))) / e0)))
        sst = float(np.var(r2j))
        r2_var = (1.0 - float(np.mean((r2j - vj) ** 2)) / sst) if sst > 1e-12 else 0.0
        rho_vals.append(
            float(np.clip(2.0 * np.var(np.sqrt(np.maximum(vj, 0.0))) / e0, 0.0, 2.0))
            if r2_var > 0.0
            else 0.0
        )
    return float(np.mean(rc_vals)), float(np.mean(rho_vals)), R, fvu


@dataclass
class _FoldProjector:
    """Precomputed fold ridge projection matrices for sub-millisecond coordinate scoring."""

    folds: list[tuple[np.ndarray, np.ndarray]]
    full_tr: list[np.ndarray]
    full_te: list[np.ndarray]
    met_tr: list[np.ndarray]
    met_te: list[np.ndarray]
    met_action_te: list[np.ndarray]
    n_cal: int


def _fold_ridge_op(
    X_tr: np.ndarray, X_te: np.ndarray, alpha: float
) -> tuple[np.ndarray, np.ndarray]:
    if X_tr.shape[1] == 0:
        return np.empty((0, len(X_tr)), dtype=float), np.empty((len(X_te), 0), dtype=float)
    Z_tr, mu, sd = _standardize_fit(X_tr)
    Z_te = _standardize_apply(X_te, mu, sd)
    gram = Z_tr.T @ Z_tr + max(float(alpha), 1e-8) * np.eye(Z_tr.shape[1], dtype=float)
    try:
        A = np.linalg.solve(gram, Z_tr.T)
    except np.linalg.LinAlgError:
        A = np.linalg.pinv(gram) @ Z_tr.T
    return A, Z_te


def _build_fold_projector(
    X_cal: np.ndarray,
    X_met_design: np.ndarray,
    X_met_audit: np.ndarray,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    alpha_mean: float = 1.0,
    alpha_audit: float = 2.0,
) -> _FoldProjector:
    """Precompute standardization and linear ridge operators across CV folds."""
    X_full = np.hstack([X_cal, X_met_design]) if X_met_design.shape[1] > 0 else X_cal
    n_c = int(X_cal.shape[1])
    full_tr, full_te, met_tr, met_te, met_act_te = [], [], [], [], []
    for tr, te in folds:
        A_f, Z_te = _fold_ridge_op(X_full[tr], X_full[te], alpha_mean)
        A_m, Zm_te = _fold_ridge_op(X_met_audit[tr], X_met_audit[te], alpha_audit)
        full_tr.append(A_f)
        full_te.append(Z_te)
        met_act_te.append(Z_te[:, n_c:])
        met_tr.append(A_m)
        met_te.append(Zm_te)
    return _FoldProjector(list(folds), full_tr, full_te, met_tr, met_te, met_act_te, n_c)


def _fast_oof_separability_proj(S: np.ndarray, proj: _FoldProjector) -> tuple[float, float, float]:
    """Return ``(rc_mean, het_excess_mean, fvu_mean)`` using precomputed fold operators."""
    n, m_dim = S.shape
    if n < 12 or m_dim == 0 or (proj.met_te and proj.met_te[0].shape[1] == 0):
        return 0.0, 0.0, 0.0
    S_hat, m_hat = np.empty_like(S), np.empty_like(S)
    for k, (tr, te) in enumerate(proj.folds):
        y_tr, mu_y = S[tr], np.mean(S[tr], axis=0)
        if proj.full_tr[k].shape[0] > 0:
            coef = proj.full_tr[k] @ (y_tr - mu_y[None, :])
            S_hat[te], m_hat[te] = (
                mu_y[None, :] + proj.full_te[k] @ coef,
                proj.met_action_te[k] @ coef[proj.n_cal :],
            )
        else:
            S_hat[te], m_hat[te] = mu_y[None, :], 0.0
    R = S - S_hat
    R2, C_pred = R * R, np.empty_like(R)
    for k, (tr, te) in enumerate(proj.folds):
        r_tr, mu_r = R[tr], np.mean(R[tr], axis=0)
        C_pred[te] = (
            mu_r[None, :] + proj.met_te[k] @ (proj.met_tr[k] @ (r_tr - mu_r[None, :]))
            if proj.met_tr[k].shape[0] > 0
            else mu_r[None, :]
        )
    R_orth = R - C_pred
    fvu = float(np.mean(np.mean(R2, axis=0) / np.maximum(np.var(S, axis=0), 1e-12)))
    rc_vals, het_vals = [], []
    for j in range(m_dim):
        e0 = float(np.mean(R2[:, j]))
        if e0 <= 1e-12:
            rc_vals.append(0.0)
            het_vals.append(0.0)
            continue
        rc_vals.append(float(max(0.0, (e0 - float(np.mean(R_orth[:, j] ** 2))) / e0)))
        ra, mh = np.abs(R_orth[:, j]), m_hat[:, j]
        c = (
            float(np.corrcoef(ra, mh)[0, 1])
            if (float(np.std(ra)) > 1e-12 and float(np.std(mh)) > 1e-12)
            else 0.0
        )
        het_vals.append(max(0.0, c * c - 0.015))
    return float(np.mean(rc_vals)), float(np.mean(het_vals)), fvu


def _encode_spectral_lag_windows(
    Y: np.ndarray, patch_length: int, stride: int
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Encode windows of shape ``(L, M)`` into multi-scale spectral/lag features."""
    n, m_dim = Y.shape
    L, st = max(2, int(patch_length)), max(1, int(stride))
    if n < L:
        raise ValueError(f"Need at least patch_length={L} timestamps, got {n}.")
    t_grid = np.linspace(-1.0, 1.0, L)
    t_denom = float(np.sum(t_grid**2)) or 1.0
    ang = 2.0 * np.pi * np.arange(L, dtype=float) / max(L, 4)
    sin_b, cos_b = np.sin(ang), np.cos(ang)
    starts = list(range(0, n - L + 1, st))
    if starts[-1] != n - L:
        starts.append(n - L)

    feats, bounds = [], []
    for s in starts:
        e = s + L
        seg = Y[s:e]
        col_vec: list[float] = []
        for j in range(m_dim):
            v = seg[:, j]
            fin = np.isfinite(v)
            if not np.any(fin):
                col_vec.extend([0.0] * 9)
                continue
            vf = np.where(fin, v, float(np.nanmean(v)))
            mu = float(np.mean(vf))
            q25, q75 = np.quantile(vf, [0.25, 0.75])
            diffs = np.diff(vf)
            col_vec.extend(
                [
                    mu,
                    float(np.std(vf)),
                    float(q25),
                    float(q75),
                    float(np.dot(t_grid, vf - mu) / t_denom),
                    float(np.sqrt(np.mean(diffs**2))) if diffs.size else 0.0,
                    float(vf[-1] - vf[0]),
                    float(np.mean((vf - mu) * sin_b)),
                    float(np.mean((vf - mu) * cos_b)),
                ]
            )
        if m_dim >= 2:
            m0 = max(float(np.nanmean(seg[:, 0])), 0.0)
            col_vec.extend(
                float(np.log1p(m0) - np.log1p(max(float(np.nanmean(seg[:, j])), 0.0)))
                for j in range(1, m_dim)
            )
        feats.append(np.asarray(col_vec, dtype=float))
        bounds.append((s, e))
    return np.vstack(feats), bounds


def _pool_patch_means(X: np.ndarray, bounds: Sequence[tuple[int, int]]) -> np.ndarray:
    return (
        np.empty((len(bounds), 0), dtype=float)
        if X.shape[1] == 0
        else np.vstack([np.mean(X[s:e], axis=0) for s, e in bounds])
    )
