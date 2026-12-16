"""Feature-engineering, QA/QC screening, met-physics, and lag-diagnostics helpers."""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, overload

import numpy as np
import pandas as pd

from ._lazy import require
from .logging import get_logger

log = get_logger(__name__)
__all__ = [
    "DEFAULT_MET_BOUNDS",
    "add_lag_features",
    "add_rolling_features",
    "add_met_physics_features",
    "analyze_lag",
    "cyclical_encode",
    "screen_aq_data",
    "wind_to_uv",
    "LagDiagnostics",
]

DEFAULT_MET_BOUNDS: dict[str, tuple[float | None, float | None]] = {
    "wd": (0.0, 360.0),
    "ws": (0.0, 100.0),
    "rh": (0.0, 100.0),
    "blh": (0.0, 10_000.0),
}


def _ensure_sorted_by_date(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    if date_col not in df.columns:
        if isinstance(df.index, pd.DatetimeIndex):
            df = df.reset_index().rename(columns={df.index.name or "index": date_col})
        else:
            raise ValueError(f"`{date_col}` column not found and index is not DatetimeIndex.")
    if not pd.api.types.is_datetime64_any_dtype(df[date_col]):
        raise ValueError(f"`{date_col}` must be datetime-like.")
    return df.sort_values(date_col).reset_index(drop=True)


def _iter_freq_grids(
    out: pd.DataFrame, col_list: list[str], group_col: str | None, date_col: str, freq: str
) -> Iterator[tuple[pd.DataFrame, pd.Index, np.ndarray]]:
    for sub in [s for _, s in out.groupby(group_col, sort=False)] if group_col else [out]:
        if sub.empty:
            continue
        if sub[date_col].duplicated().any():
            raise ValueError(
                f"Duplicate timestamps in `{date_col}` cannot be uniquely aligned to `freq={freq!r}`."
            )
        orig_dates = pd.Index(sub[date_col])
        yield (
            sub.set_index(date_col)[col_list].reindex(
                pd.date_range(orig_dates.min(), orig_dates.max(), freq=freq)
            ),
            orig_dates,
            sub.index.to_numpy(dtype=np.intp),
        )


def add_lag_features(
    df: pd.DataFrame,
    cols: Sequence[str],
    lags: Sequence[int],
    *,
    group_col: str | None = None,
    date_col: str = "date",
    suffix: str = "_lag",
    freq: str | None = None,
) -> pd.DataFrame:
    """Add lagged copies of ``cols`` shifted by positive integer steps in ``lags``."""
    if not cols or not lags:
        return df.copy()
    if bad := [c for c in cols if c not in df.columns]:
        raise ValueError(f"Columns not in df: {bad}")
    if any(int(k) <= 0 for k in lags):
        raise ValueError("`lags` must contain positive integers.")
    if fractional := [k for k in lags if float(k) != int(k)]:
        raise ValueError(f"`lags` must be whole numbers of rows; got {fractional}.")

    out = _ensure_sorted_by_date(df, date_col=date_col)
    if freq is None:
        grouped = out.groupby(group_col, sort=False) if group_col else None
        new_cols = {
            f"{c}{suffix}{int(k)}": (grouped[c] if grouped is not None else out[c]).shift(int(k))
            for c in cols
            for k in lags
        }
        return (
            pd.concat([out, pd.DataFrame(new_cols, index=out.index)], axis=1) if new_cols else out
        )

    col_list = list(dict.fromkeys(cols))
    lag_arrays = {
        f"{c}{suffix}{int(k)}": np.full(len(out), np.nan, dtype=float)
        for k in lags
        for c in col_list
    }
    for grid, orig_dates, pos in _iter_freq_grids(out, col_list, group_col, date_col, freq):
        for c in col_list:
            for k in lags:
                lag_arrays[f"{c}{suffix}{int(k)}"][pos] = (
                    grid[c].shift(int(k)).reindex(orig_dates).to_numpy(dtype=float)
                )
    return (
        pd.concat([out, pd.DataFrame(lag_arrays, index=out.index)], axis=1) if lag_arrays else out
    )


def add_rolling_features(
    df: pd.DataFrame,
    cols: Sequence[str],
    windows: Sequence[int],
    *,
    aggs: Sequence[str] = ("mean",),
    min_periods: int | None = None,
    group_col: str | None = None,
    date_col: str = "date",
    suffix: str = "_roll",
    causal: bool = True,
    freq: str | None = None,
) -> pd.DataFrame:
    """Add trailing (or centered) rolling-window statistics for ``cols``."""
    if not cols or not windows:
        return df.copy()
    allowed = {"mean", "std", "min", "max", "median", "sum"}
    if bad_aggs := [a for a in aggs if a not in allowed]:
        raise ValueError(f"Unsupported aggs: {bad_aggs}. Choose from {sorted(allowed)}.")
    if bad_cols := [c for c in cols if c not in df.columns]:
        raise ValueError(f"Columns not in df: {bad_cols}")
    if any(int(w) <= 0 for w in windows):
        raise ValueError("`windows` must contain positive integers.")

    out = _ensure_sorted_by_date(df, date_col=date_col)
    if freq is None:
        grouped = out.groupby(group_col, sort=False) if group_col else None
        new_roll: dict[str, Any] = {}
        for c in cols:
            for w in windows:
                w_int = int(w)
                r: Any = (grouped[c] if grouped is not None else out[c]).rolling(
                    window=w_int,
                    min_periods=w_int if min_periods is None else int(min_periods),
                    center=not causal,
                )
                for agg in aggs:
                    vals = getattr(r, agg)()
                    if grouped is not None:
                        vals = vals.reset_index(level=0, drop=True).sort_index()
                    new_roll[f"{c}{suffix}{w_int}_{agg}"] = (
                        vals.to_numpy() if hasattr(vals, "to_numpy") else np.asarray(vals)
                    )
        return (
            pd.concat([out, pd.DataFrame(new_roll, index=out.index)], axis=1) if new_roll else out
        )

    col_list = list(dict.fromkeys(cols))
    roll_arrays = {
        f"{c}{suffix}{int(w)}_{agg}": np.full(len(out), np.nan, dtype=float)
        for c in col_list
        for w in windows
        for agg in aggs
    }
    for grid, orig_dates, pos in _iter_freq_grids(out, col_list, group_col, date_col, freq):
        for c in col_list:
            for w in windows:
                w_int = int(w)
                roll = grid[c].rolling(
                    window=w_int,
                    min_periods=w_int if min_periods is None else int(min_periods),
                    center=not causal,
                )
                for agg in aggs:
                    roll_arrays[f"{c}{suffix}{w_int}_{agg}"][pos] = (
                        getattr(roll, agg)().reindex(orig_dates).to_numpy(dtype=float)
                    )
    return (
        pd.concat([out, pd.DataFrame(roll_arrays, index=out.index)], axis=1) if roll_arrays else out
    )


def cyclical_encode(
    df: pd.DataFrame, col: str, period: float, *, drop: bool = False, prefix: str | None = None
) -> pd.DataFrame:
    """Encode a periodic numeric column into sine and cosine components."""
    if col not in df.columns:
        raise ValueError(f"Column '{col}' not in df.")
    if period <= 0:
        raise ValueError("`period` must be positive.")
    out, base = df.copy(), prefix or col
    theta = 2.0 * np.pi * pd.to_numeric(out[col], errors="coerce") / float(period)
    out[f"{base}_sin"], out[f"{base}_cos"] = np.sin(theta), np.cos(theta)
    return out.drop(columns=[col]) if drop else out


def _magnus_es(temp_c: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):
        return 0.6108 * np.exp(
            (17.27 * temp_c) / np.where(temp_c + 237.3 > 1.0, temp_c + 237.3, np.nan)
        )


def _to_celsius(series: pd.Series, temp_unit: str) -> np.ndarray:
    raw = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    fin = raw[np.isfinite(raw)]
    return (
        raw - 273.15
        if (
            temp_unit == "K"
            or (temp_unit == "auto" and fin.size > 0 and float(np.median(fin)) > 150.0)
        )
        else raw
    )


def _causal_ema(
    values: np.ndarray,
    decay: np.ndarray | float,
    *,
    reset: np.ndarray | None = None,
    exact_order: bool = False,
) -> np.ndarray:
    """First-order causal exponential accumulation ``s[t] = d[t]*s[t-1] + (1-d[t])*x[t]``."""
    n = len(values)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    x_arr, scalar_decay = np.asarray(values, dtype=np.float64), np.ndim(decay) == 0
    d_arr = np.broadcast_to(np.asarray(decay, dtype=np.float64), (n,))
    if reset is None:
        starts = [0]
    else:
        r_arr = np.asarray(reset, dtype=bool)
        if r_arr.size != n:
            raise ValueError(f"`reset` length ({r_arr.size}) must match `values` length ({n}).")
        cut_pts = np.flatnonzero(r_arr)
        starts = [
            int(s)
            for s in (
                cut_pts
                if (cut_pts.size and int(cut_pts[0]) == 0)
                else np.concatenate(([0], cut_pts))
            )
        ]

    lfilter_fn: Any = None
    for s0, s1 in zip(starts, [*starts[1:], n], strict=True):
        seg_len = s1 - s0
        if seg_len <= 0:
            continue
        x_seg = x_arr[s0:s1]
        if seg_len == 1:
            out[s0] = x_seg[0]
            continue
        d_seg = d_arr[s0:s1]
        d_const = float(d_seg[1])
        const_ok = (
            bool(np.isfinite(d_const))
            if scalar_decay
            else bool(np.isfinite(d_const) and np.all(d_seg[1:] == d_const))
        )
        if not exact_order and const_ok and bool(np.isfinite(x_seg).all()):
            if lfilter_fn is None:
                import scipy.signal

                lfilter_fn = scipy.signal.lfilter
            out[s0] = x_seg[0]
            out[s0 + 1 : s1] = lfilter_fn(
                [1.0 - d_const], [1.0, -d_const], x_seg[1:], zi=[d_const * float(x_seg[0])]
            )[0]
            continue
        x_list, d_list, seg_out = x_seg.tolist(), d_seg.tolist(), [0.0] * seg_len
        acc = seg_out[0] = x_list[0]
        for i in range(1, seg_len):
            acc = d_list[i] * acc + (1.0 - d_list[i]) * x_list[i]
            seg_out[i] = acc
        out[s0:s1] = seg_out
    return out


def _group_time_order(
    out: pd.DataFrame, group_col: str | None
) -> tuple[pd.DatetimeIndex | None, np.ndarray, np.ndarray, np.ndarray | None]:
    n = len(out)
    date_idx = (
        pd.DatetimeIndex(out["date"])
        if ("date" in out.columns and pd.api.types.is_datetime64_any_dtype(out["date"]))
        else (out.index if isinstance(out.index, pd.DatetimeIndex) else None)
    )
    date_codes = (
        date_idx.to_numpy(dtype="datetime64[ns]").astype("int64") if date_idx is not None else None
    )
    reset_mask: np.ndarray | None = None
    if group_col is not None:
        if group_col not in out.columns:
            raise ValueError(f"`group_col` {group_col!r} is not a column of `df`.")
        g_arr = out[group_col].to_numpy(dtype=object)
        g_codes = pd.factorize(g_arr)[0]
        ord_idx = (
            np.lexsort((date_codes, g_codes))
            if date_codes is not None
            else np.argsort(g_codes, kind="stable")
        )
        g_sorted = g_arr[ord_idx]
        reset_mask = np.empty(n, dtype=bool)
        reset_mask[0], reset_mask[1:] = True, g_sorted[1:] != g_sorted[:-1]
    else:
        ord_idx = (
            np.argsort(date_codes, kind="stable")
            if date_codes is not None
            else np.arange(n, dtype=np.int64)
        )
    inv_idx = np.empty(n, dtype=np.int64)
    inv_idx[ord_idx] = np.arange(n, dtype=np.int64)
    return date_idx, ord_idx, inv_idx, reset_mask


def _step_hours(
    date_idx: pd.DatetimeIndex | None,
    ord_idx: np.ndarray,
    reset_mask: np.ndarray | None,
    n: int,
    boundary: float,
) -> np.ndarray:
    if date_idx is None:
        return np.ones(n, dtype=np.float64)
    step = pd.Series(date_idx[ord_idx]).diff().dt.total_seconds().to_numpy(dtype=float) / 3600.0
    step[0] = boundary
    if reset_mask is not None:
        step[reset_mask] = boundary
    return step


def add_met_physics_features(
    df: pd.DataFrame,
    *,
    ws_col: str | None = "ws",
    wd_col: str | None = "wd",
    blh_col: str | None = "blh",
    temp_col: str | None = "t2m",
    rh_col: str | None = "rh",
    dewpoint_col: str | None = "d2m",
    ssrd_col: str | None = "ssrd",
    precip_col: str | None = "tp",
    upper_temp_col: str | None = None,
    upper_height_m: float = 100.0,
    upper_pressure_hpa: float | None = None,
    surface_pressure_hpa: float | str = 1013.25,
    net_lw_col: str | None = None,
    friction_velocity_col: str | None = None,
    temp_unit: str = "auto",
    include_memory: bool = False,
    include_stability: bool = False,
    heating_base_c: float = 18.0,
    cooling_base_c: float = 24.0,
    residence_tau_hours: float = 12.0,
    group_col: str | None = None,
) -> pd.DataFrame:
    """Derive boundary-layer, thermodynamic, residence-memory, and stability meteorological features."""
    if temp_unit not in ("auto", "C", "K"):
        raise ValueError(f"`temp_unit` must be 'auto', 'C', or 'K', got {temp_unit!r}.")
    if float(residence_tau_hours) <= 0.0:
        raise ValueError(f"`residence_tau_hours` must be positive, got {residence_tau_hours!r}.")
    if float(upper_height_m) <= 0.0:
        raise ValueError(f"`upper_height_m` must be positive, got {upper_height_m!r}.")
    if upper_pressure_hpa is not None:
        if isinstance(surface_pressure_hpa, str):
            if surface_pressure_hpa not in df.columns:
                raise ValueError(
                    f"`surface_pressure_hpa` column {surface_pressure_hpa!r} not found in DataFrame."
                )
            p_sfc_chk = pd.to_numeric(df[surface_pressure_hpa], errors="coerce").to_numpy(
                dtype=float
            )
            fin_p = p_sfc_chk[np.isfinite(p_sfc_chk)]
            if fin_p.size == 0 or not (0.0 < float(upper_pressure_hpa) < float(np.min(fin_p))):
                raise ValueError(
                    "`upper_pressure_hpa` must lie strictly between 0 and `surface_pressure_hpa`."
                )
        elif not (0.0 < float(upper_pressure_hpa) < float(surface_pressure_hpa)):
            raise ValueError(
                "`upper_pressure_hpa` must lie strictly between 0 and `surface_pressure_hpa`."
            )

    out = df.copy()

    def num(c: str) -> np.ndarray:
        return pd.to_numeric(out[c], errors="coerce").to_numpy(dtype=float)

    if ws_col and wd_col and ws_col in out.columns and wd_col in out.columns:
        out["u_wind"], out["v_wind"] = wind_to_uv(
            num(ws_col), num(wd_col), convention="meteorological"
        )
    if ws_col and blh_col and ws_col in out.columns and blh_col in out.columns:
        out["ventilation_coef"] = pd.to_numeric(out[ws_col], errors="coerce") * pd.to_numeric(
            out[blh_col], errors="coerce"
        )

    t_c: np.ndarray | None = None
    if temp_col and temp_col in out.columns:
        t_c = _to_celsius(out[temp_col], temp_unit)
        es_t = _magnus_es(t_c)
        has_rh, has_td = (
            bool(rh_col and rh_col in out.columns),
            bool(dewpoint_col and dewpoint_col in out.columns),
        )
        if has_rh:
            assert rh_col is not None
            rh_vals = np.clip(num(rh_col), 0.0, 100.0)
            out["vpd"] = np.maximum(0.0, es_t * (1.0 - rh_vals / 100.0))
            if not has_td:
                with np.errstate(divide="ignore", invalid="ignore"):
                    gamma = np.log(np.clip(rh_vals, 1e-3, 100.0) / 100.0) + (
                        17.27 * t_c
                    ) / np.where(t_c + 237.3 > 1.0, t_c + 237.3, np.nan)
                    out["dewpoint_depression"] = np.maximum(
                        0.0,
                        t_c
                        - (237.3 * gamma)
                        / np.where(np.abs(17.27 - gamma) > 1e-6, 17.27 - gamma, np.nan),
                    )
        if has_td:
            assert dewpoint_col is not None
            td_c = _to_celsius(out[dewpoint_col], temp_unit)
            out["dewpoint_depression"] = t_c - td_c
            es_td = _magnus_es(td_c)
            if not has_rh:
                out["vpd"] = np.maximum(0.0, es_t - es_td)
                with np.errstate(divide="ignore", invalid="ignore"):
                    out["rh_derived"] = 100.0 * np.clip(es_td / np.maximum(es_t, 1e-12), 0.0, 1.0)

    order_info = (
        _group_time_order(out, group_col)
        if (len(out) > 0 and (include_memory or (include_stability and t_c is not None)))
        else None
    )
    if include_memory and order_info is not None:
        n, (date_idx, ord_idx, inv_idx, reset_mask) = len(out), order_info
        step = _step_hours(date_idx, ord_idx, reset_mask, n, 1.0)
        dt_hours, tau_base = (
            np.where(np.isfinite(step) & (step >= 0.0), step, 1.0),
            float(residence_tau_hours),
        )
        if blh_col and blh_col in out.columns:
            blh_a = num(blh_col)[ord_idx]
            inv_blh = 1000.0 / np.maximum(np.where(np.isfinite(blh_a), blh_a, 500.0), 50.0)
            tau_eff = (
                tau_base
                / (
                    1.0
                    + np.maximum(np.where(np.isfinite(w := num(ws_col)[ord_idx]), w, 2.0), 0.0)
                    / 3.0
                )
                if (ws_col and ws_col in out.columns)
                else np.full(n, tau_base)
            )
            out["stagnation_memory"] = _causal_ema(
                inv_blh, np.exp(-dt_hours / np.maximum(tau_eff, 0.25)), reset=reset_mask
            )[inv_idx]
        if ssrd_col and ssrd_col in out.columns:
            rad_a = num(ssrd_col)[ord_idx]
            out["photochemical_dose"] = _causal_ema(
                np.maximum(np.where(np.isfinite(rad_a), rad_a, 0.0), 0.0),
                np.exp(-dt_hours / 6.0),
                reset=reset_mask,
            )[inv_idx]
        if precip_col and precip_col in out.columns:
            tp_a = num(precip_col)[ord_idx]
            out["wet_scavenging_memory"] = _causal_ema(
                np.maximum(np.where(np.isfinite(tp_a), tp_a, 0.0), 0.0),
                np.exp(-dt_hours / max(tau_base, 0.5)),
                reset=reset_mask,
            )[inv_idx]

    if net_lw_col and net_lw_col in out.columns:
        out["radiative_cooling_flux"] = -num(net_lw_col)
    if (
        friction_velocity_col
        and friction_velocity_col in out.columns
        and blh_col
        and blh_col in out.columns
    ):
        out["mechanical_mixing_scale"] = np.maximum(num(friction_velocity_col), 0.0) * np.maximum(
            num(blh_col), 0.0
        )
    if upper_temp_col and upper_temp_col in out.columns and t_c is not None:
        tu_c = _to_celsius(out[upper_temp_col], temp_unit)
        t_sfc_k, t_up_k = t_c + 273.15, tu_c + 273.15
        dz_m: np.ndarray | float
        if upper_pressure_hpa is not None:
            p_up = float(upper_pressure_hpa)
            p_sfc: np.ndarray | float = (
                num(surface_pressure_hpa)
                if isinstance(surface_pressure_hpa, str)
                else float(surface_pressure_hpa)
            )
            theta_sfc, theta_up = (
                t_sfc_k * ((1000.0 / p_sfc) ** 0.2854),
                t_up_k * ((1000.0 / p_up) ** 0.2854),
            )
            d_theta, theta_bar, dz_m = (
                theta_up - theta_sfc,
                0.5 * (theta_sfc + theta_up),
                (287.05 / 9.80665) * (0.5 * (t_sfc_k + t_up_k)) * np.log(p_sfc / p_up),
            )
        else:
            dz_m = float(upper_height_m)
            d_theta, theta_bar = (tu_c - t_c) + 0.0098 * dz_m, 0.5 * (t_sfc_k + t_up_k)
        with np.errstate(divide="ignore", invalid="ignore"):
            out["dtheta_dz"] = (d_theta / dz_m) * 100.0
            if ws_col and ws_col in out.columns:
                ws_v = np.maximum(num(ws_col), 0.0)
                out["bulk_richardson"] = (
                    (9.80665 / np.maximum(theta_bar, 150.0))
                    * (d_theta * dz_m)
                    / (ws_v * ws_v + 0.25)
                )

    if include_stability and order_info is not None and t_c is not None:
        n_s, (date_idx_s, ord_s, inv_s, reset_s) = len(out), order_info
        dt_s = _step_hours(date_idx_s, ord_s, reset_s, n_s, np.nan)
        t_ord, cooling_ord = t_c[ord_s], np.full(n_s, np.nan, dtype=np.float64)
        if n_s > 1:
            dt_valid = np.isfinite(dt_s[1:]) & (dt_s[1:] > 0.0) & (dt_s[1:] <= 6.0)
            with np.errstate(divide="ignore", invalid="ignore"):
                cooling_ord[1:] = np.where(dt_valid, -(t_ord[1:] - t_ord[:-1]) / dt_s[1:], np.nan)
            if reset_s is not None:
                cooling_ord[reset_s] = np.nan
        cooling_rate = cooling_ord[inv_s]
        out["nocturnal_cooling_rate"] = cooling_rate
        dtr_ord = np.full(n_s, np.nan, dtype=np.float64)
        seg_starts = np.flatnonzero(reset_s) if reset_s is not None else np.array([0], dtype=int)
        if seg_starts.size == 0 or int(seg_starts[0]) != 0:
            seg_starts = np.concatenate(([0], seg_starts))
        for s0, s1 in zip(seg_starts, np.append(seg_starts[1:], n_s), strict=True):
            seg = (
                pd.Series(t_ord[s0:s1], index=date_idx_s[ord_s[s0:s1]])
                if date_idx_s is not None
                else pd.Series(t_ord[s0:s1])
            )
            roll_s = seg.rolling("24h" if date_idx_s is not None else 24, min_periods=2)
            dtr_ord[s0:s1] = roll_s.max().to_numpy(dtype=float) - roll_s.min().to_numpy(dtype=float)
        out["diurnal_temp_range"] = dtr_ord[inv_s]
        out["hdd"] = np.where(
            np.isfinite(t_c), np.maximum(0.0, float(heating_base_c) - t_c), np.nan
        )
        out["cdd"] = np.where(
            np.isfinite(t_c), np.maximum(0.0, t_c - float(cooling_base_c)), np.nan
        )
        if ws_col and ws_col in out.columns:
            ws_v2 = np.maximum(num(ws_col), 0.0)
            out["shear_stability_proxy"] = np.where(
                np.isfinite(cooling_rate) & np.isfinite(ws_v2),
                np.maximum(0.0, cooling_rate) / (ws_v2 * ws_v2 + 0.5),
                np.nan,
            )
    return out


@overload
def screen_aq_data(
    df: pd.DataFrame, target: str, *, return_flags: Literal[False] = False, **kwargs: Any
) -> pd.DataFrame: ...


@overload
def screen_aq_data(
    df: pd.DataFrame, target: str, *, return_flags: Literal[True], **kwargs: Any
) -> tuple[pd.DataFrame, pd.DataFrame]: ...


def screen_aq_data(
    df: pd.DataFrame,
    target: str,
    *,
    date_col: str = "date",
    min_value: float | None = 0.0,
    max_value: float | None = None,
    negative_action: str = "nan",
    flatline_window: int | None = 6,
    bounds: Mapping[str, tuple[float | None, float | None]] | None = None,
    iqr_multiplier: float | None = None,
    group_col: str | None = None,
    return_flags: bool = False,
    **kwargs: Any,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Screen air-quality observations and meteorology for QA/QC anomalies."""
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in DataFrame.")
    if group_col is not None and group_col not in df.columns:
        raise ValueError(f"Group column '{group_col}' not found in DataFrame.")
    if negative_action not in ("nan", "clip", "drop", "keep"):
        raise ValueError(
            f"`negative_action` must be 'nan', 'clip', 'drop', or 'keep', got {negative_action!r}."
        )
    if flatline_window is not None and (
        isinstance(flatline_window, bool) or int(flatline_window) < 2
    ):
        raise ValueError(
            f"`flatline_window` must be an integer >= 2 or None, got {flatline_window!r}."
        )
    if iqr_multiplier is not None and float(iqr_multiplier) <= 0.0:
        raise ValueError(f"`iqr_multiplier` must be positive or None, got {iqr_multiplier!r}.")

    out, n, orig_index = df.copy(), len(df), df.index
    flag_cols = [
        "flag_negative",
        "flag_above_max",
        "flag_flatline",
        "flag_iqr_outlier",
        "flag_met_bounds",
        "flag_any",
    ]
    if n == 0:
        return (out, pd.DataFrame(columns=flag_cols, index=orig_index)) if return_flags else out

    date_values = (
        out[date_col].to_numpy()
        if (date_col in out.columns and pd.api.types.is_datetime64_any_dtype(out[date_col]))
        else (out.index.to_numpy() if isinstance(out.index, pd.DatetimeIndex) else None)
    )
    if group_col is None:
        group_positions: list[np.ndarray] = [np.arange(n, dtype=np.int64)]
    else:
        groups = out[group_col].astype(object)
        if (missing_g := groups.isna().to_numpy()).any():
            groups = groups.copy()
            groups.loc[missing_g] = "__normet_missing_group__"
        codes = pd.factorize(groups, sort=False)[0]
        group_positions = [np.flatnonzero(codes == code) for code in range(int(codes.max()) + 1)]

    vals = pd.to_numeric(out[target], errors="coerce").to_numpy(dtype=float)
    fin = np.isfinite(vals)
    flag_neg = (vals < float(min_value)) & fin if min_value is not None else np.zeros(n, dtype=bool)
    flag_max = (vals > float(max_value)) & fin if max_value is not None else np.zeros(n, dtype=bool)
    flag_flat, flag_iqr, flag_bounds = (
        np.zeros(n, dtype=bool),
        np.zeros(n, dtype=bool),
        np.zeros(n, dtype=bool),
    )

    if flatline_window is not None:
        w_min = int(flatline_window)
        for pos in group_positions:
            if pos.size < w_min:
                continue
            pos_ord = (
                pos if date_values is None else pos[np.argsort(date_values[pos], kind="stable")]
            )
            v_ord = vals[pos_ord]
            f_ord = np.isfinite(v_ord)
            same_adj = f_ord[:-1] & f_ord[1:] & (np.abs(v_ord[1:] - v_ord[:-1]) <= 1e-12)
            if not bool(same_adj.any()):
                continue
            edges = np.diff(np.concatenate(([0], same_adj.view(np.int8), [0])))
            c_starts, c_stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
            long_mask = (c_stops - c_starts) >= (w_min - 1)
            if not bool(long_mask.any()):
                continue
            flat_ord = np.zeros(pos_ord.size, dtype=bool)
            for cs, ce in zip(c_starts[long_mask], c_stops[long_mask], strict=True):
                i, end_span = int(cs), int(ce) + 1
                while i < end_span:
                    j = i + 1
                    while j < end_span and abs(v_ord[j] - v_ord[i]) <= 1e-12:
                        j += 1
                    if j - i >= w_min:
                        flat_ord[i:j] = True
                    i = j
            flag_flat[pos_ord] = flat_ord

    if iqr_multiplier is not None:
        m = float(iqr_multiplier)
        for pos in group_positions:
            v_base = vals[pos[fin[pos] & ~flag_neg[pos] & ~flag_max[pos]]]
            if v_base.size >= 4:
                q1, q3 = np.nanpercentile(v_base, [25.0, 75.0])
                if (iqr := float(q3 - q1)) > 0.0:
                    flag_iqr[pos] = fin[pos] & (
                        (vals[pos] < float(q1) - m * iqr) | (vals[pos] > float(q3) + m * iqr)
                    )

    for col, (lo_b, hi_b) in (bounds or {}).items():
        if col not in out.columns:
            continue
        c_vals = pd.to_numeric(out[col], errors="coerce").to_numpy(dtype=float)
        c_fin = np.isfinite(c_vals)
        bad = (c_fin & (c_vals < float(lo_b)) if lo_b is not None else np.zeros(n, dtype=bool)) | (
            c_fin & (c_vals > float(hi_b)) if hi_b is not None else np.zeros(n, dtype=bool)
        )
        if np.any(bad):
            c_clean = c_vals.copy()
            c_clean[bad] = np.nan
            out[col] = c_clean
            flag_bounds |= bad

    t_clean = vals.copy()
    t_clean[flag_max | flag_flat | flag_iqr] = np.nan
    if negative_action == "nan":
        t_clean[flag_neg] = np.nan
    elif negative_action == "clip" and min_value is not None:
        t_clean[flag_neg] = float(min_value)
    out[target] = t_clean
    if negative_action == "drop" and np.any(flag_neg):
        out = out.loc[~flag_neg].copy()

    flags_df = pd.DataFrame(
        {
            "flag_negative": flag_neg,
            "flag_above_max": flag_max,
            "flag_flatline": flag_flat,
            "flag_iqr_outlier": flag_iqr,
            "flag_met_bounds": flag_bounds,
            "flag_any": flag_neg | flag_max | flag_flat | flag_iqr | flag_bounds,
        },
        index=orig_index,
    )
    return (out, flags_df) if return_flags else out


def wind_to_uv(
    speed: pd.Series | np.ndarray | Iterable[float],
    direction_deg: pd.Series | np.ndarray | Iterable[float],
    *,
    convention: str = "meteorological",
) -> tuple[np.ndarray, np.ndarray]:
    """Decompose wind speed and direction (degrees) into orthogonal ``(u, v)`` components."""
    s, d = np.asarray(speed, dtype=float), np.asarray(direction_deg, dtype=float)
    if s.shape != d.shape:
        raise ValueError(f"`speed` and `direction_deg` shape mismatch: {s.shape} vs {d.shape}")
    if convention not in ("meteorological", "oceanographic"):
        raise ValueError("`convention` must be 'meteorological' or 'oceanographic'.")
    sign, rad = (-1.0 if convention == "meteorological" else 1.0), np.deg2rad(d)
    return sign * s * np.sin(rad), sign * s * np.cos(rad)


@dataclass
class LagDiagnostics:
    """Result of :func:`analyze_lag` (ACF, PACF, optional CCF, and recommended lags)."""

    target: str
    driver: str | None
    n: int
    alpha: float
    band: float
    acf: pd.DataFrame
    pacf: pd.DataFrame
    ccf: pd.DataFrame | None = None
    target_ar_lags: list[int] = field(default_factory=list)
    driver_lags: list[int] = field(default_factory=list)
    peak_lag: int | None = None
    prewhitened: bool = False

    def summary(self) -> str:
        """Return a short human-readable summary of recommended lags."""
        lines = [
            f"Lag diagnostics for target='{self.target}'"
            + (f", driver='{self.driver}'" if self.driver else ""),
            f"  n={self.n}, significance band=±{self.band:.3f} (alpha={self.alpha})",
            f"  suggested target AR lags (PACF): {self.target_ar_lags or '—'}",
        ]
        if self.driver is not None:
            lines.extend(
                [
                    f"  suggested driver lags (CCF, {'pre-whitened' if self.prewhitened else 'raw'}): {self.driver_lags or '—'}",
                    f"  peak driver-leading lag: {self.peak_lag}",
                ]
            )
        return "\n".join(lines)

    def plot(self, ax: Any = None) -> Any:  # pragma: no cover
        """Stem-plot ACF, PACF, and (if present) CCF with significance bands."""
        plt = require("matplotlib.pyplot", hint="pip install matplotlib")
        npanels = 3 if self.ccf is not None else 2
        axes = np.atleast_1d(
            plt.subplots(npanels, 1, figsize=(8, 2.4 * npanels), sharex=False)[1]
            if ax is None
            else ax
        )

        def _stem(a: Any, frame: pd.DataFrame, title: str) -> None:
            a.stem(frame["lag"].to_numpy(), frame["value"].to_numpy(), basefmt=" ")
            a.axhline(0.0, color="0.5", lw=0.8)
            for sign in (1.0, -1.0):
                a.axhline(sign * self.band, color="crimson", ls="--", lw=0.8)
            a.set(title=title, ylabel="corr")

        _stem(axes[0], self.acf, f"ACF — {self.target}")
        _stem(axes[1], self.pacf, f"PACF — {self.target}")
        if self.ccf is not None:
            _stem(
                axes[2],
                self.ccf,
                f"CCF ({'pre-whitened' if self.prewhitened else 'raw'}) — {self.driver} → {self.target}",
            )
            axes[2].set_xlabel("lag (driver leads target →)")
        axes[-1].set_xlabel(axes[-1].get_xlabel() or "lag")
        return axes


def _z_value(alpha: float) -> float:
    try:
        return float(require("scipy.stats").norm.ppf(1.0 - alpha / 2.0))
    except ImportError:
        return 1.959963984540054


def _clean_target(df: pd.DataFrame, col: str, date_col: str) -> pd.Series:
    out = _ensure_sorted_by_date(df, date_col=date_col)
    if col not in out.columns:
        raise ValueError(f"Column '{col}' not in df.")
    return (
        pd.to_numeric(out[col], errors="coerce")
        .reset_index(drop=True)
        .replace([np.inf, -np.inf], np.nan)
        .astype(float)
    )


def _ccf_at_lags(driver: pd.Series, target: pd.Series, lags: Sequence[int]) -> np.ndarray:
    return np.asarray(
        [
            p.iloc[:, 0].corr(p.iloc[:, 1])
            if len(p := pd.concat([driver.shift(k), target], axis=1).dropna()) >= 3
            else np.nan
            for k in lags
        ],
        dtype=float,
    )


def _pairwise_acf_pacf(y: pd.Series, nlags: int) -> tuple[np.ndarray, np.ndarray]:
    arr = y.to_numpy(dtype=float)
    acf = np.full(nlags + 1, np.nan, dtype=float)
    acf[0] = 1.0
    for k in range(1, nlags + 1):
        a, b = arr[:-k], arr[k:]
        m = np.isfinite(a) & np.isfinite(b)
        if int(m.sum()) >= 3 and float(np.std(a[m])) > 1e-12 and float(np.std(b[m])) > 1e-12:
            acf[k] = float(np.corrcoef(a[m], b[m])[0, 1])
    pacf_lags = min(nlags, max(1, int(np.isfinite(arr).sum()) // 2 - 1))
    pacf = np.full(pacf_lags + 1, np.nan, dtype=float)
    pacf[0] = 1.0
    for k in range(1, pacf_lags + 1):
        sub_r = acf[: k + 1]
        if not np.all(np.isfinite(sub_r)):
            break
        idx = np.arange(k)
        try:
            pacf[k] = float(
                np.clip(
                    np.linalg.solve(
                        sub_r[np.abs(idx[:, None] - idx[None, :])] + 1e-12 * np.eye(k), sub_r[1:]
                    )[-1],
                    -1.0,
                    1.0,
                )
            )
        except np.linalg.LinAlgError:
            break
    return acf, pacf


def _apply_ar_filter(series: pd.Series, phi: np.ndarray) -> pd.Series:
    c = series - series.mean()
    out = c.copy()
    for i, coef in enumerate(phi, 1):
        out = out - coef * c.shift(i)
    return out.iloc[len(phi) :]


def _prewhiten(
    driver: pd.Series, target: pd.Series, max_ar: int
) -> tuple[pd.Series, pd.Series, int]:
    ar_model = require("statsmodels.tsa.ar_model", hint="pip install statsmodels")
    complete = bool(driver.notna().all())
    d_fit = (
        driver
        if complete
        else driver.interpolate(method="linear", limit_area="inside")
        .dropna()
        .reset_index(drop=True)
    )
    eff_max = max(1, int(max_ar)) if complete else min(max(1, int(max_ar)), max(1, len(d_fit) // 3))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sel = ar_model.ar_select_order(d_fit, maxlag=eff_max, ic="aic")
        p = max(sel.ar_lags) if sel.ar_lags else 1
        res = ar_model.AutoReg(d_fit, lags=p).fit()
    phi = np.asarray(res.params[1 : p + 1], dtype=float)
    driver_white, y_f = (
        res.resid if complete else _apply_ar_filter(driver, phi),
        _apply_ar_filter(target, phi),
    )
    common = driver_white.index.intersection(y_f.index)
    return driver_white.loc[common], y_f.loc[common], p


def analyze_lag(
    df: pd.DataFrame,
    target: str,
    driver: str | None = None,
    *,
    max_lag: int = 48,
    date_col: str = "date",
    prewhiten: bool = True,
    max_ar: int = 24,
    alpha: float = 0.05,
    freq: str | None = None,
) -> LagDiagnostics:
    """Diagnose target ACF/PACF and optional pre-whitened driver-target CCF lag structure."""
    if max_lag < 1:
        raise ValueError("`max_lag` must be >= 1.")
    stattools = require("statsmodels.tsa.stattools", hint="pip install statsmodels")

    work = df
    if freq is not None:
        sorted_df = _ensure_sorted_by_date(df, date_col=date_col)
        if sorted_df[date_col].duplicated().any():
            raise ValueError(
                f"Duplicate timestamps in `{date_col}` cannot be uniquely aligned to `freq={freq!r}`."
            )
        work = (
            sorted_df.set_index(date_col)
            .reindex(pd.date_range(sorted_df[date_col].min(), sorted_df[date_col].max(), freq=freq))
            .reset_index()
            .rename(columns={"index": date_col})
        )

    y = _clean_target(work, target, date_col=date_col)
    n_target = int(y.notna().sum())
    if n_target < 3:
        raise ValueError(f"`{target}` has {n_target} finite observation(s); at least 3 are needed.")
    z = _z_value(alpha)

    if freq is not None and y.isna().any():
        acf_vals, pacf_vals = _pairwise_acf_pacf(y, min(int(max_lag), max(1, len(y) - 2)))
    else:
        y_drop = y.dropna()
        nlags = min(int(max_lag), max(1, len(y_drop) - 2))
        acf_vals, pacf_vals = (
            stattools.acf(y, nlags=nlags, missing="drop", fft=True),
            stattools.pacf(y_drop, nlags=min(nlags, len(y_drop) // 2 - 1)),
        )

    acf_df, pacf_df = (
        pd.DataFrame({"lag": np.arange(len(acf_vals)), "value": acf_vals}),
        pd.DataFrame({"lag": np.arange(len(pacf_vals)), "value": pacf_vals}),
    )
    band = z / np.sqrt(n_target)
    target_ar_lags = [
        int(k)
        for k, v in zip(pacf_df["lag"], pacf_df["value"], strict=False)
        if k >= 1 and np.isfinite(v) and abs(v) > band
    ]
    if driver is None:
        return LagDiagnostics(
            target=target,
            driver=None,
            n=n_target,
            alpha=alpha,
            band=float(band),
            acf=acf_df,
            pacf=pacf_df,
            target_ar_lags=target_ar_lags,
        )

    x = _clean_target(work, driver, date_col=date_col)
    prewhitened, x_use, y_use = bool(prewhiten), x, y
    if prewhitened:
        try:
            x_use, y_use, _ = _prewhiten(x, y, max_ar=max_ar)
        except Exception as exc:  # noqa: BLE001
            log.warning("Pre-whitening failed (%s); falling back to raw CCF.", exc)
            prewhitened = False

    lags = list(range(-int(max_lag), int(max_lag) + 1))
    ccf_df = pd.DataFrame({"lag": lags, "value": _ccf_at_lags(x_use, y_use, lags)})
    n_ccf = int(pd.concat([x_use, y_use], axis=1).dropna().shape[0])
    band_ccf = z / np.sqrt(max(n_ccf, 1))
    lead = ccf_df[(ccf_df["lag"] >= 0) & np.isfinite(ccf_df["value"])]
    driver_lags = [
        int(k) for k, v in zip(lead["lag"], lead["value"], strict=False) if abs(v) > band_ccf
    ]
    peak_lag = int(lead.loc[lead["value"].abs().idxmax(), "lag"]) if not lead.empty else None
    return LagDiagnostics(
        target=target,
        driver=driver,
        n=n_ccf,
        alpha=alpha,
        band=float(band_ccf),
        acf=acf_df,
        pacf=pacf_df,
        ccf=ccf_df,
        target_ar_lags=target_ar_lags,
        driver_lags=driver_lags,
        peak_lag=peak_lag,
        prewhitened=prewhitened,
    )
