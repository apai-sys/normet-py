"""Model performance metrics, time-stratified :func:`modStats`, exceedance & DM tests."""

from __future__ import annotations

import numbers
from collections.abc import Callable
from typing import Any, cast

import numpy as np
import pandas as pd

from ..core import _hooks
from ..core.exceptions import ConfigError
from ._config import DEFAULT_SEED
from .logging import get_logger

log = get_logger(__name__)
__all__ = ["Stats", "modStats", "exceedance_stats", "compare_models"]

_DEFAULT_STATS: list[str] = [
    "n",
    "FAC2",
    "MB",
    "MGE",
    "NMB",
    "NMGE",
    "RMSE",
    "r",
    "COE",
    "IOA",
    "R2",
]
_TIME_GROUP_TOKENS = {"season", "month", "hour", "weekday", "year", "day_of_year"}
_SEASON_BY_MONTH = {
    12: "DJF",
    1: "DJF",
    2: "DJF",
    3: "MAM",
    4: "MAM",
    5: "MAM",
    6: "JJA",
    7: "JJA",
    8: "JJA",
    9: "SON",
    10: "SON",
    11: "SON",
}


def _numeric_column(values: Any) -> np.ndarray:
    s = values if isinstance(values, pd.Series) else pd.Series(np.asarray(values).reshape(-1))
    return np.asarray(pd.to_numeric(s, errors="coerce"), dtype=float)


def _fac2(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """Fraction of predictions within a factor of 2 of observations."""
    valid = np.isfinite(y_pred) & np.isfinite(y_true) & (y_true != 0.0)
    if not np.any(valid):
        return np.nan
    r = y_pred[valid] / y_true[valid]
    return float(np.mean((r >= 0.5) & (r <= 2.0)))


def _lag1_autocorr(arr: np.ndarray) -> float:
    if len(arr) < 3 or float(np.std(arr[:-1])) <= 1e-12 or float(np.std(arr[1:])) <= 1e-12:
        return 0.0
    val = float(np.corrcoef(arr[:-1], arr[1:])[0, 1])
    return val if np.isfinite(val) else 0.0


def _stats_from_arrays(
    y_pred: np.ndarray, y_true: np.ndarray, statistic: list[str], *, effective_n: bool = False
) -> pd.DataFrame:
    """Compute requested scalar evaluation statistics from two aligned 1D arrays."""
    yhat, yobs = _numeric_column(y_pred), _numeric_column(y_true)
    mask = np.isfinite(yhat) & np.isfinite(yobs)
    yhat, yobs = yhat[mask], yobs[mask]
    n = yhat.size
    wanted = set(statistic)
    if n == 0:
        out: dict[str, Any] = dict.fromkeys(
            wanted | ({"p_level"} if "r" in wanted else set()), np.nan
        )
        if "n" in wanted:
            out["n"] = 0
        return pd.DataFrame([out])

    diff = yhat - yobs
    adiff = np.abs(diff)
    mu_pred, mu_obs = float(np.mean(yhat)), float(np.mean(yobs))
    res: dict[str, float | int | str] = {}

    if "n" in wanted:
        res["n"] = int(n)
    if "FAC2" in wanted:
        res["FAC2"] = _fac2(yhat, yobs)
    if "MB" in wanted:
        res["MB"] = float(np.mean(diff))
    if "MGE" in wanted:
        res["MGE"] = float(np.mean(adiff))
    if "RMSE" in wanted or "NRMSE" in wanted:
        rmse = float(np.sqrt(np.mean(diff * diff)))
        if "RMSE" in wanted:
            res["RMSE"] = rmse
        if "NRMSE" in wanted:
            res["NRMSE"] = float(rmse / mu_obs) if abs(mu_obs) > 1e-12 else np.nan
    if "NSE" in wanted or "R2_oos" in wanted:
        sst = float(np.sum((yobs - mu_obs) ** 2))
        nse = float(1.0 - float(np.sum(diff * diff)) / sst) if sst > 1e-12 else np.nan
        for k in ("NSE", "R2_oos"):
            if k in wanted:
                res[k] = nse
    if "FB" in wanted or "FE" in wanted:
        mean_sum = mu_pred + mu_obs
        if "FB" in wanted:
            res["FB"] = float(2.0 * np.mean(diff) / mean_sum) if abs(mean_sum) > 1e-12 else np.nan
        if "FE" in wanted:
            res["FE"] = float(2.0 * np.mean(adiff) / mean_sum) if abs(mean_sum) > 1e-12 else np.nan
    if "MG" in wanted or "VG" in wanted:
        pos = (yhat > 0.0) & (yobs > 0.0)
        if np.any(pos):
            lr = np.log(yobs[pos]) - np.log(yhat[pos])
            if "MG" in wanted:
                res["MG"] = float(np.exp(np.clip(np.mean(lr), -50.0, 50.0)))
            if "VG" in wanted:
                res["VG"] = float(np.exp(np.clip(np.mean(lr * lr), -50.0, 50.0)))
        else:
            for k in ("MG", "VG"):
                if k in wanted:
                    res[k] = np.nan
    if "logMAE" in wanted or "logRMSE" in wanted:
        lmask = (yhat > -1.0) & (yobs > -1.0)
        if bool(lmask.any()):
            ldiff = np.log1p(yhat[lmask]) - np.log1p(yobs[lmask])
            if "logMAE" in wanted:
                res["logMAE"] = float(np.mean(np.abs(ldiff)))
            if "logRMSE" in wanted:
                res["logRMSE"] = float(np.sqrt(np.mean(ldiff * ldiff)))

    sum_obs = float(np.sum(yobs))
    if "NMB" in wanted:
        res["NMB"] = float(np.sum(diff) / sum_obs) if sum_obs != 0.0 else np.nan
    if "NMGE" in wanted:
        res["NMGE"] = float(np.sum(adiff) / sum_obs) if sum_obs != 0.0 else np.nan

    denom_abs_obs = float(np.sum(np.abs(yobs - mu_obs)))
    if "COE" in wanted:
        res["COE"] = (
            float(1.0 - (np.sum(adiff) / denom_abs_obs)) if denom_abs_obs != 0.0 else np.nan
        )
    if "IOA" in wanted:
        lhs, rhs = float(np.sum(adiff)), float(2.0 * denom_abs_obs)
        res["IOA"] = (
            1.0
            if (rhs == 0.0 and lhs == 0.0)
            else (
                np.nan
                if rhs == 0.0
                else (float(1.0 - lhs / rhs) if lhs <= rhs else float(rhs / lhs - 1.0))
            )
        )

    r_val = p_val = np.nan
    if wanted & {"r", "R2", "KGE"}:
        try:
            from scipy import stats as _stats

            r_val, p_val = _stats.pearsonr(yhat, yobs)
            if effective_n and n >= 4 and np.isfinite(r_val):
                rho = _lag1_autocorr(yhat) * _lag1_autocorr(yobs)
                n_eff = max(
                    3.0, min(float(n), float(n) * max(1e-6, 1.0 - rho) / max(1e-6, 1.0 + rho))
                )
                t_stat = abs(float(r_val)) * float(
                    np.sqrt(
                        (n_eff - 2.0) / max(1e-15, 1.0 - min(float(r_val * r_val), 1.0 - 1e-15))
                    )
                )
                p_val = float(2.0 * _stats.t.sf(t_stat, df=n_eff - 2.0))
        except Exception:
            r_val = p_val = np.nan

    if "KGE" in wanted:
        sd_pred, sd_obs = float(np.std(yhat)), float(np.std(yobs))
        res["KGE"] = (
            float(
                1.0
                - np.sqrt(
                    (float(r_val) - 1.0) ** 2
                    + (sd_pred / sd_obs - 1.0) ** 2
                    + (mu_pred / mu_obs - 1.0) ** 2
                )
            )
            if (np.isfinite(r_val) and sd_obs > 1e-12 and abs(mu_obs) > 1e-12)
            else np.nan
        )
    if "Spearman" in wanted:
        if n >= 2 and float(np.std(yhat)) > 1e-12 and float(np.std(yobs)) > 1e-12:
            from scipy import stats as _stats

            res["Spearman"] = float(_stats.spearmanr(yhat, yobs).statistic)
        else:
            res["Spearman"] = np.nan
    if "slope" in wanted or "intercept" in wanted:
        yc_o = yobs - mu_obs
        denom_s = float(np.sum(yc_o * yc_o))
        sl_val = float(np.sum(yc_o * (yhat - mu_pred)) / denom_s) if denom_s > 1e-12 else np.nan
        ic_val = float(mu_pred - sl_val * mu_obs) if np.isfinite(sl_val) else np.nan
        if "slope" in wanted:
            res["slope"] = sl_val
        if "intercept" in wanted:
            res["intercept"] = ic_val
    if "r" in wanted:
        res["r"] = float(r_val)
        res["p_level"] = (
            ""
            if (not np.isfinite(p_val) or p_val >= 0.1)
            else (
                "+"
                if p_val >= 0.05
                else ("*" if p_val >= 0.01 else ("**" if p_val >= 0.001 else "***"))
            )
        )
    if "R2" in wanted:
        res["R2"] = float(r_val * r_val) if np.isfinite(r_val) else np.nan

    for k in wanted | ({"p_level"} if "r" in wanted else set()):
        res.setdefault(k, np.nan)
    return pd.DataFrame([res])


def Stats(
    df: pd.DataFrame,
    mod: str = "value_predict",
    obs: str = "value",
    statistic: list[str] | None = None,
    *,
    effective_n: bool = False,
) -> pd.DataFrame:
    """Compute requested evaluation statistics from two DataFrame columns."""
    missing = [c for c in (mod, obs) if c not in df.columns]
    if missing:
        raise ValueError(f"Stats: columns not found in DataFrame: {missing}")
    return _stats_from_arrays(
        _numeric_column(df[mod]),
        _numeric_column(df[obs]),
        statistic or _DEFAULT_STATS,
        effective_n=effective_n,
    )


def _expand_time_token(df: pd.DataFrame, token: str, *, weekday_start: int = 0) -> pd.Series:
    if "date" not in df.columns:
        raise ValueError(f"`by='{token}'` requires a 'date' column.")
    dt = pd.to_datetime(df["date"])
    if token == "season":
        return dt.dt.month.map(_SEASON_BY_MONTH).rename("season")
    if token == "weekday":
        return (dt.dt.weekday + int(weekday_start)).rename("weekday")
    if token == "day_of_year":
        return dt.dt.dayofyear.rename("day_of_year")
    if token in ("month", "hour", "year"):
        return getattr(dt.dt, token).rename(token)
    raise ValueError(f"Unknown time token '{token}'.")


def _invert_log_vals(z: np.ndarray, back_transform: str, phi: float) -> np.ndarray:
    return (
        np.clip(phi * np.exp(z) - 1.0, 0.0, None)
        if back_transform == "smearing"
        else np.clip(np.expm1(z), 0.0, None)
    )


def _wrap_log_predictor(
    df: pd.DataFrame,
    model: object,
    raw_predictor: Callable[[object, pd.DataFrame], np.ndarray],
    *,
    back_transform: str,
    smearing_factor: float | None,
    y_scale: str = "auto",
) -> tuple[pd.DataFrame, Callable[[object, pd.DataFrame], np.ndarray]]:
    from .prepare import compute_duan_smearing

    if back_transform not in ("arithmetic", "smearing", "geometric"):
        raise ValueError(
            f"`back_transform` must be 'arithmetic', 'smearing', or 'geometric', got {back_transform!r}."
        )
    if y_scale not in ("auto", "log1p", "original"):
        raise ValueError(f"`y_scale` must be 'auto', 'log1p', or 'original', got {y_scale!r}.")

    val_arr = pd.to_numeric(df["value"], errors="coerce").to_numpy(dtype=float)
    fin_vals = val_arr[np.isfinite(val_arr)]
    logged_cols = set(df.attrs.get("_normet_log1p_cols", ()))
    if y_scale == "log1p":
        value_is_logged = True
    elif y_scale == "original":
        value_is_logged = False
    elif "value" in logged_cols:
        value_is_logged = True
    elif fin_vals.size > 0 and float(np.max(fin_vals)) > 25.0:
        # exp(25) - 1 > 7.2e10 ug/m3 exceeds solid-matter density in air; input is physical scale
        value_is_logged = False
    else:
        value_is_logged = True

    phi = 1.0
    if back_transform == "smearing":
        if smearing_factor is not None:
            phi = float(smearing_factor)
            if not np.isfinite(phi) or phi <= 0.0:
                raise ValueError(
                    f"`smearing_factor` must be positive finite, got {smearing_factor!r}."
                )
        else:
            ref = (
                df[df["set"] == "training"]
                if ("set" in df.columns and bool((df["set"] == "training").any()))
                else df
            )
            ref_vals = pd.to_numeric(ref["value"], errors="coerce").to_numpy(dtype=float)
            ref_y_log = ref_vals if value_is_logged else np.log1p(np.clip(ref_vals, 0.0, None))
            phi = compute_duan_smearing(
                ref_y_log, np.asarray(raw_predictor(model, ref), dtype=float)
            )
    df_orig = df.copy()
    if value_is_logged:
        df_orig["value"] = np.expm1(val_arr)
    else:
        df_orig["value"] = val_arr
    return df_orig, lambda m, x: _invert_log_vals(
        np.asarray(raw_predictor(m, x), dtype=float), back_transform, phi
    )


def modStats(
    df: pd.DataFrame,
    model: object,
    subset: str | None = None,
    statistic: list[str] | None = None,
    predictor: Callable[[object, pd.DataFrame], np.ndarray] | None = None,
    *,
    by: str | list[str] | None = None,
    include_all: bool = True,
    log_transform: bool = False,
    back_transform: str = "arithmetic",
    smearing_factor: float | None = None,
    y_scale: str = "auto",
    effective_n: bool = False,
    weekday_start: int = 0,
) -> pd.DataFrame:
    """Predict with a model on ``df`` and compute evaluation metrics by split or ``by`` groups.

    When ``log_transform=True``, ``back_transform="geometric"`` coincides with ``"arithmetic"`` for per-row predictions.
    """
    if weekday_start not in (0, 1):
        raise ValueError(f"`weekday_start` must be 0 or 1, got {weekday_start!r}.")
    stat_list = statistic or _DEFAULT_STATS
    base_pred = _hooks.predict_fn if predictor is None else predictor

    df_eval, predict_fn = (
        _wrap_log_predictor(
            df,
            model,
            base_pred,
            back_transform=back_transform,
            smearing_factor=smearing_factor,
            y_scale=y_scale,
        )
        if log_transform
        else (df, base_pred)
    )
    if subset is not None and subset != "all":
        if "set" not in df_eval.columns:
            raise ValueError("DataFrame has no 'set' column but a `subset` was requested.")
        df_eval = df_eval[df_eval["set"] == subset]

    def _one(df_in: pd.DataFrame, tag: str) -> pd.DataFrame:
        st = _stats_from_arrays(
            predict_fn(model, df_in), df_in["value"].to_numpy(), stat_list, effective_n=effective_n
        )
        st["set"] = tag
        return st

    if by is not None:
        work, group_cols = df_eval.copy(), []
        for k in [by] if isinstance(by, str) else list(by):
            if k in _TIME_GROUP_TOKENS:
                work[k] = _expand_time_token(work, k, weekday_start=weekday_start).to_numpy()
            elif k not in work.columns:
                raise ValueError(f"`by` key '{k}' is neither a column nor a known time token.")
            group_cols.append(k)
        pieces: list[pd.DataFrame] = []
        for keys_val, sub in work.groupby(group_cols, dropna=False, sort=True):
            row = _stats_from_arrays(
                predict_fn(model, sub), sub["value"].to_numpy(), stat_list, effective_n=effective_n
            )
            for col_name, val in zip(
                group_cols, keys_val if isinstance(keys_val, tuple) else (keys_val,), strict=False
            ):
                row[col_name] = cast(Any, val)
            pieces.append(row)
        if include_all:
            row = _stats_from_arrays(
                predict_fn(model, work),
                work["value"].to_numpy(),
                stat_list,
                effective_n=effective_n,
            )
            for col_name in group_cols:
                row[col_name] = "all"
            pieces.append(row)
        if not pieces:
            return pd.DataFrame()
        out = pd.concat(pieces, ignore_index=True)
        return out[group_cols + [c for c in out.columns if c not in group_cols]]

    if subset is not None:
        return _one(df_eval, subset)
    if "set" not in df_eval.columns:
        return _one(df_eval, "all")
    return pd.concat(
        [
            *(_one(df_eval[df_eval["set"] == s], s) for s in pd.unique(df_eval["set"])),
            _one(df_eval, "all"),
        ],
        ignore_index=True,
    )


def exceedance_stats(y_pred: Any, y_true: Any, threshold: float) -> pd.DataFrame:
    """Compute contingency and upper-tail skill metrics above ``threshold``."""
    thresh = float(threshold)
    if not np.isfinite(thresh):
        raise ValueError(f"`threshold` must be finite, got {threshold!r}.")
    yp, yt = _numeric_column(y_pred), _numeric_column(y_true)
    mask = np.isfinite(yp) & np.isfinite(yt)
    yp, yt = yp[mask], yt[mask]
    n = int(yp.size)
    if n == 0:
        return pd.DataFrame(
            [
                {
                    "threshold": thresh,
                    "n": 0,
                    "n_obs_exc": 0,
                    "n_pred_exc": 0,
                    "hits": 0,
                    "misses": 0,
                    "false_alarms": 0,
                    "correct_negatives": 0,
                    "POD": np.nan,
                    "FAR": np.nan,
                    "CSI": np.nan,
                    "FBI": np.nan,
                    "HSS": np.nan,
                    "tail_RMSE": np.nan,
                }
            ]
        )
    obs_exc, pred_exc = yt >= thresh, yp >= thresh
    a, b = int(np.sum(pred_exc & obs_exc)), int(np.sum(pred_exc & ~obs_exc))
    c, d = int(np.sum(~pred_exc & obs_exc)), int(np.sum(~pred_exc & ~obs_exc))
    hss_denom = float((a + c) * (c + d) + (a + b) * (b + d))
    return pd.DataFrame(
        [
            {
                "threshold": thresh,
                "n": n,
                "n_obs_exc": int(obs_exc.sum()),
                "n_pred_exc": int(pred_exc.sum()),
                "hits": a,
                "misses": c,
                "false_alarms": b,
                "correct_negatives": d,
                "POD": float(a / (a + c)) if (a + c) > 0 else np.nan,
                "FAR": float(b / (a + b)) if (a + b) > 0 else np.nan,
                "CSI": float(a / (a + b + c)) if (a + b + c) > 0 else np.nan,
                "FBI": float((a + b) / (a + c)) if (a + c) > 0 else np.nan,
                "HSS": float(2.0 * (a * d - b * c) / hss_denom) if hss_denom > 0.0 else np.nan,
                "tail_RMSE": float(np.sqrt(np.mean((yp[obs_exc] - yt[obs_exc]) ** 2)))
                if np.any(obs_exc)
                else np.nan,
            }
        ]
    )


def _r2_value_and_eif(p: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """Return sample Pearson ``R^2`` and its zero-mean empirical influence function."""
    pc = p - float(np.mean(p))
    yc = y - float(np.mean(y))
    vp = float(np.mean(pc * pc))
    vy = float(np.mean(yc * yc))
    if vp <= 1e-15 or vy <= 1e-15:
        return 0.0, np.zeros_like(y, dtype=float)
    denom = float(np.sqrt(vp * vy))
    r = float(np.clip(float(np.mean(pc * yc)) / denom, -1.0, 1.0))
    psi_r = (pc * yc) / denom - 0.5 * r * ((pc * pc) / vp + (yc * yc) / vy)
    return float(r * r), 2.0 * r * psi_r


def _kge_value_and_eif(p: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """Return sample Kling-Gupta Efficiency and its first-order empirical influence function."""
    mu_p, mu_y = float(np.mean(p)), float(np.mean(y))
    pc, yc = p - mu_p, y - mu_y
    vp, vy = float(np.mean(pc * pc)), float(np.mean(yc * yc))
    if vy <= 1e-15 or abs(mu_y) <= 1e-12:
        return np.nan, np.zeros_like(y, dtype=float)
    sd_p, sd_y = float(np.sqrt(vp)), float(np.sqrt(vy))
    alpha = sd_p / sd_y
    beta = mu_p / mu_y
    psi_beta = (p - beta * y) / mu_y
    if vp <= 1e-15:
        r = 0.0
        psi_r = np.zeros_like(y, dtype=float)
        psi_alpha = np.zeros_like(y, dtype=float)
    else:
        denom = sd_p * sd_y
        r = float(np.clip(float(np.mean(pc * yc)) / denom, -1.0, 1.0))
        psi_r = (pc * yc) / denom - 0.5 * r * ((pc * pc) / vp + (yc * yc) / vy)
        psi_alpha = 0.5 * alpha * ((pc * pc) / vp - (yc * yc) / vy)
    dist = float(np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))
    kge = 1.0 - dist
    if dist <= 1e-15:
        return float(kge), np.zeros_like(y, dtype=float)
    psi_kge = -((r - 1.0) * psi_r + (alpha - 1.0) * psi_alpha + (beta - 1.0) * psi_beta) / dist
    return float(kge), psi_kge


def _dm_loss_differential(
    pa: np.ndarray, pb: np.ndarray, yt: np.ndarray, metric_norm: str
) -> np.ndarray:
    """Generalized per-timestamp loss differential ``L_A - L_B`` (negative => Model A better)."""
    if metric_norm == "MGE":
        return np.abs(pa - yt) - np.abs(pb - yt)
    if metric_norm == "RMSE":
        return (pa - yt) ** 2 - (pb - yt) ** 2
    if metric_norm == "NSE":
        yc = yt - float(np.mean(yt))
        vy = float(np.mean(yc * yc))
        sq_diff = (pa - yt) ** 2 - (pb - yt) ** 2
        return sq_diff / vy if vy > 1e-15 else sq_diff
    if metric_norm == "R2":
        r2_a, psi_a = _r2_value_and_eif(pa, yt)
        r2_b, psi_b = _r2_value_and_eif(pb, yt)
        return (r2_b - r2_a) + (psi_b - psi_a)
    if metric_norm == "KGE":
        kge_a, psi_a = _kge_value_and_eif(pa, yt)
        kge_b, psi_b = _kge_value_and_eif(pb, yt)
        if not (np.isfinite(kge_a) and np.isfinite(kge_b)):
            return np.zeros_like(yt, dtype=float)
        return (kge_b - kge_a) + (psi_b - psi_a)
    return (pa - yt) ** 2 - (pb - yt) ** 2


def compare_models(
    df: pd.DataFrame,
    model_a: object,
    model_b: object,
    *,
    target: str = "value",
    subset: str | None = "testing",
    metric: str = "RMSE",
    block_size: int = 24,
    n_bootstrap: int = 500,
    confidence_level: float = 0.95,
    log_transform_a: bool = False,
    log_transform_b: bool = False,
    back_transform: str = "arithmetic",
    smearing_a: float = 1.0,
    smearing_b: float = 1.0,
    y_scale: str = "original",
    predictor_a: Callable[[object, pd.DataFrame], np.ndarray] | None = None,
    predictor_b: Callable[[object, pd.DataFrame], np.ndarray] | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compare two models on aligned observations via block bootstrap and Diebold-Mariano test."""
    from scipy import stats as _stats

    ml_predict = _hooks.predict_fn

    valid_metrics = {"RMSE", "MGE", "MAE", "NSE", "R2", "KGE"}
    metric_norm = (
        "MGE"
        if metric.upper() == "MAE"
        else (metric if metric in valid_metrics else metric.upper())
    )
    if metric_norm not in valid_metrics:
        raise ValueError(f"Unsupported `metric` {metric!r}; choose from {sorted(valid_metrics)}.")
    checks: tuple[tuple[str, object], ...] = (
        ("block_size", block_size),
        ("n_bootstrap", n_bootstrap),
    )
    for name, val in checks:
        if isinstance(val, bool) or not isinstance(val, numbers.Integral) or int(val) < 1:
            raise ValueError(f"`{name}` must be >= 1, got {val!r}.")
    if not (0.0 < float(confidence_level) < 1.0):
        raise ValueError("`confidence_level` must be strictly between 0 and 1.")
    if back_transform not in ("arithmetic", "smearing", "geometric"):
        raise ValueError(
            f"`back_transform` must be 'arithmetic', 'smearing', or 'geometric', got {back_transform!r}."
        )
    if y_scale not in ("original", "log1p"):
        raise ValueError(f"`y_scale` must be 'original' or 'log1p', got {y_scale!r}.")
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in DataFrame.")

    work = df
    if "set" in work.columns and subset not in (None, "all"):
        work = work.loc[work["set"] == subset]
        if work.empty:
            raise ConfigError(f"No rows in the requested subset {subset!r}.")
    work = work.copy()
    if "date" in work.columns and pd.api.types.is_datetime64_any_dtype(work["date"]):
        work = work.sort_values("date", kind="stable")

    y_raw = _numeric_column(work[target])
    pa = np.asarray(
        (ml_predict if predictor_a is None else predictor_a)(model_a, work), dtype=float
    ).reshape(-1)
    pb = np.asarray(
        (ml_predict if predictor_b is None else predictor_b)(model_b, work), dtype=float
    ).reshape(-1)
    if log_transform_a:
        pa = _invert_log_vals(pa, back_transform, float(smearing_a))
    if log_transform_b:
        pb = _invert_log_vals(pb, back_transform, float(smearing_b))
    y_eval = np.expm1(y_raw) if y_scale == "log1p" else y_raw

    mask = np.isfinite(y_eval) & np.isfinite(pa) & np.isfinite(pb)
    yt, pa_m, pb_m = y_eval[mask], pa[mask], pb[mask]
    n = int(yt.size)
    if n < 3:
        raise ValueError(f"Need at least 3 aligned finite observations to compare models; got {n}.")

    score_a = float(cast(Any, _stats_from_arrays(pa_m, yt, [metric_norm])[metric_norm].iloc[0]))
    score_b = float(cast(Any, _stats_from_arrays(pb_m, yt, [metric_norm])[metric_norm].iloc[0]))
    diff_val = float(score_b - score_a)

    rng = np.random.default_rng(seed)
    b_len = max(1, min(int(block_size), n))
    n_blocks, offsets = int(np.ceil(n / b_len)), np.arange(b_len, dtype=np.int64)
    max_start = max(1, n - b_len + 1)
    boot_diffs = np.empty(int(n_bootstrap), dtype=float)
    for b_idx in range(int(n_bootstrap)):
        starts = rng.integers(0, max_start, size=n_blocks)
        idx = (starts[:, None] + offsets[None, :]).ravel()[:n]
        sa_b = float(
            cast(Any, _stats_from_arrays(pa_m[idx], yt[idx], [metric_norm])[metric_norm].iloc[0])
        )
        sb_b = float(
            cast(Any, _stats_from_arrays(pb_m[idx], yt[idx], [metric_norm])[metric_norm].iloc[0])
        )
        boot_diffs[b_idx] = sb_b - sa_b

    alpha = (1.0 - float(confidence_level)) / 2.0
    fin_bd = boot_diffs[np.isfinite(boot_diffs)]
    ci_low, ci_high = (
        (float(np.quantile(fin_bd, alpha)), float(np.quantile(fin_bd, 1.0 - alpha)))
        if fin_bd.size > 0
        else (np.nan, np.nan)
    )

    d = _dm_loss_differential(pa_m, pb_m, yt, metric_norm)
    d_mean = float(np.mean(d))
    dc = d - d_mean
    max_lag = min(max(0, b_len - 1), n - 1)
    lrv_raw = float(np.dot(dc, dc) / n) + sum(
        2.0 * (1.0 - lag / (max_lag + 1.0)) * float(np.dot(dc[lag:], dc[:-lag]) / n)
        for lag in range(1, max_lag + 1)
    )
    # Exact white-noise finite-sample bias factor for Bartlett HAC variance
    bartlett_df_factor = max(
        1e-6,
        1.0 - (max_lag + 1.0) / n + (max_lag * (max_lag + 2.0)) / (3.0 * n * n),
    )
    lrv = lrv_raw / bartlett_df_factor
    if not np.isfinite(lrv) or lrv <= 1e-18:
        dm_stat, dm_pval = 0.0, 1.0
    else:
        dm_stat = float(d_mean / np.sqrt(lrv / n))
        dm_pval = float(2.0 * _stats.t.sf(abs(dm_stat), df=n - 1))

    summary_df = pd.DataFrame(
        [
            {
                "metric": metric,
                "n": n,
                "score_a": score_a,
                "score_b": score_b,
                "diff_b_minus_a": diff_val,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "dm_stat": dm_stat,
                "dm_pvalue": dm_pval,
            }
        ]
    )
    return {
        "metric": metric,
        "n": n,
        "score_a": score_a,
        "score_b": score_b,
        "diff": diff_val,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "dm_stat": dm_stat,
        "dm_pvalue": dm_pval,
        "summary": summary_df,
    }
