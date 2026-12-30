"""Data preparation: date parsing, validation, imputation, splitting, and log transforms."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from pandas.api import types as pdt

from ..core.exceptions import ConfigError
from .logging import get_logger

log = get_logger(__name__)
__all__ = [
    "prepare_data",
    "process_date",
    "check_data",
    "impute_values",
    "add_date_variables",
    "split_into_sets",
    "log1p_target",
    "expm1_columns",
    "compute_duan_smearing",
    "add_calendar_covariates",
]

_SET_LABELS = np.array(["training", "testing", "embargo"], dtype=object)
_SEASON_RANK = np.array([0, 0, 0, 2, 2, 2, 1, 1, 1, 3, 3, 3, 0], dtype=np.intp)


def prepare_data(
    df: pd.DataFrame,
    target: str,
    covariates: list[str],
    dropna: bool = True,
    split_method: str = "random",
    train_fraction: float = 0.75,
    seed: int = 7_654_321,
    *,
    impute: str = "median",
    max_gap: int | None = 6,
    embargo: int = 0,
    circular_cols: Sequence[str] | None = None,
    deduplicate: str | None = None,
    strict_covariates: bool = False,
    local_time: bool = False,
) -> pd.DataFrame:
    """Clean, validate, add date features, split, and impute an air-quality DataFrame."""
    if deduplicate not in {None, "mean", "first", "last", "raise"}:
        raise ValueError(
            f"Unknown `deduplicate` mode {deduplicate!r}; expected None or 'mean'/'first'/'last'/'raise'."
        )
    log.debug(
        "Preparing data with split_method=%s, train_fraction=%.3f", split_method, train_fraction
    )
    df_out = df.pipe(process_date).pipe(
        check_data, covariates=covariates, target=target, strict_covariates=strict_covariates
    )
    if dropna and "value" in df_out.columns and bool(df_out["value"].isna().any()):
        before = len(df_out)
        df_out = df_out.dropna(subset=["value"]).reset_index(drop=True)
        if dropped := before - len(df_out):
            log.info("Dropped %d rows with NA in target.", dropped)
    if not df_out.empty and df_out["date"].duplicated().any():
        n_dup = int(df_out["date"].duplicated().sum())
        if deduplicate == "raise":
            raise ValueError(f"Found {n_dup} duplicate timestamp(s) in `date`.")
        if deduplicate in ("first", "last"):
            df_out = df_out.drop_duplicates(
                subset=["date"], keep="first" if deduplicate == "first" else "last"
            ).reset_index(drop=True)
        elif deduplicate == "mean":
            orig_cols = list(df_out.columns)
            num_cols = set(df_out.select_dtypes(include=[np.number]).columns) - {"date"}
            agg_spec = {c: ("mean" if c in num_cols else "first") for c in orig_cols if c != "date"}
            df_out = df_out.groupby("date", as_index=False, sort=True).agg(agg_spec)[orig_cols]
        else:
            log.warning(
                "Detected %d duplicate timestamp(s) in `date`; consider passing `deduplicate='mean'`.",
                n_dup,
            )
    df_out = (
        add_date_variables(df_out, local_time=local_time, _copy=False)
        .pipe(
            split_into_sets,
            split_method=split_method,
            train_fraction=train_fraction,
            seed=seed,
            embargo=embargo,
            _copy=False,
        )
        .pipe(
            impute_values,
            dropna=False,
            strategy=impute,
            max_gap=max_gap,
            circular_cols=circular_cols,
            within_split=split_method != "random",
            _copy=False,
        )
    )
    if not _has_clean_range_index(df_out):
        df_out = df_out.reset_index(drop=True)
    log.info("Prepared data: %d rows, %d columns", len(df_out), df_out.shape[1])
    return df_out


def _coerce_datetime(values: pd.Series) -> pd.Series | None:
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", ".*parsing datetimes with mixed time zones", FutureWarning
            )
            out = pd.to_datetime(values, errors="raise", utc=False)
    except (ValueError, TypeError, OverflowError):
        out = None
    if out is not None and pdt.is_datetime64_any_dtype(out):
        return out
    try:
        return pd.to_datetime(values, errors="raise", utc=True)
    except (ValueError, TypeError, OverflowError):
        return None


def process_date(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure ``df`` carries a single datetime column named ``date``."""
    if isinstance(df.index, pd.DatetimeIndex):
        df = df.reset_index().rename(columns={df.index.name or "index": "date"})
    time_cols = list(df.select_dtypes(include=["datetime64[ns]", "datetimetz"]).columns)
    if not time_cols:
        priority = {"date": 0, "datetime": 1, "timestamp": 2, "time": 3}
        for c in sorted(
            (c for c in df.columns if str(c).lower() in priority),
            key=lambda c: priority[str(c).lower()],
        ):
            if (coerced := _coerce_datetime(df[c])) is not None:
                df = df.copy()
                df[c] = coerced
                time_cols = [c]
                log.debug("Coerced column '%s' to datetime64[ns].", c)
                break
    if not time_cols:
        raise ValueError("No datetime information found in index or columns.")
    if len(time_cols) > 1:
        preferred = [c for c in time_cols if str(c).lower() in {"date", "timestamp"}]
        if len(preferred) != 1:
            raise ValueError(f"More than one datetime column found: {time_cols}")
        date_col = preferred[0]
    else:
        date_col = time_cols[0]
    return df.rename(columns={date_col: "date"}) if date_col != "date" else df


def check_data(
    df: pd.DataFrame, covariates: list[str], target: str, *, strict_covariates: bool = False
) -> pd.DataFrame:
    """Validate ``target`` and ``date`` and return a copy restricted to covariates + date + ``value``."""
    if target not in df.columns:
        raise ValueError(f"The target variable `{target}` is not in the DataFrame columns.")
    if strict_covariates:
        builtin = {"date_unix", "day_julian", "weekday", "hour"}
        if missing := [c for c in covariates if c not in builtin and c not in df.columns]:
            raise ValueError(f"Requested covariate(s) not found in DataFrame: {missing}")
    selected = [c for c in covariates if c in df.columns and c not in ("date", target)]
    if not selected:
        log.warning("No requested covariates found; proceeding with 'date' + target only.")
    df_sel = df[[*selected, "date", target]].copy()
    if not pdt.is_datetime64_any_dtype(df_sel["date"]):
        raise ValueError("`date` must be datetime64[ns] or datetimetz.")
    if target != "value":
        df_sel = df_sel.rename(columns={target: "value"})
    if df_sel["date"].isna().any():
        raise ValueError("`date` must not contain missing (NA) values.")
    return df_sel


def _eligible_interior_gap_mask(is_na: np.ndarray, max_gap: int | None) -> np.ndarray:
    n = len(is_na)
    elig = np.zeros(n, dtype=bool)
    if n == 0 or not bool(is_na.any()):
        return elig
    edges = np.diff(np.concatenate(([0], is_na.astype(np.int8), [0])))
    starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    interior = (starts > 0) & (stops < n)
    if max_gap is not None:
        interior &= (stops - starts) <= int(max_gap)
    for start, stop in zip(starts[interior], stops[interior], strict=True):
        elig[start:stop] = True
    return elig


def _interp_segment_1d(vals: np.ndarray, *, max_gap: int | None, is_circular: bool) -> np.ndarray:
    out_vals = vals.astype(float, copy=True)
    elig = _eligible_interior_gap_mask(~np.isfinite(out_vals), max_gap)
    if not np.any(elig):
        return out_vals
    idx = np.arange(out_vals.size)
    if is_circular:
        rad = np.deg2rad(out_vals)
        sin_v, cos_v = np.sin(rad), np.cos(rad)
        sin_ok, cos_ok = ~np.isnan(sin_v), ~np.isnan(cos_v)
        if not (sin_ok.any() and cos_ok.any()):
            return out_vals
        sin_r, cos_r = (
            np.interp(idx, idx[sin_ok], sin_v[sin_ok]),
            np.interp(idx, idx[cos_ok], cos_v[cos_ok]),
        )
        ok = elig & np.isfinite(sin_r) & np.isfinite(cos_r) & (np.hypot(sin_r, cos_r) > 1e-12)
        out_vals[ok] = np.rad2deg(np.arctan2(sin_r[ok], cos_r[ok])) % 360.0
    else:
        valid = ~np.isnan(out_vals)
        if valid.any():
            out_vals[elig] = np.interp(idx, idx[valid], out_vals[valid])[elig]
    return out_vals


def _has_clean_range_index(df: pd.DataFrame) -> bool:
    return (
        isinstance(df.index, pd.RangeIndex)
        and df.index.start == 0
        and df.index.step == 1
        and df.index.stop == len(df)
    )


def _contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    m = np.asarray(mask, dtype=bool)
    if m.size == 0 or not bool(m.any()):
        return []
    edges = np.diff(np.concatenate(([0], m.view(np.int8), [0])))
    return [
        (int(s), int(e))
        for s, e in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True)
    ]


def _sorted_group_positions(keys: np.ndarray) -> list[np.ndarray]:
    key_arr = np.asarray(keys)
    n = key_arr.size
    if n == 0:
        return []
    change = np.flatnonzero(key_arr[1:] != key_arr[:-1]) + 1
    starts, stops = np.r_[0, change], np.r_[change, n]
    if np.unique(key_arr[starts]).size == starts.size:
        return [
            np.arange(int(starts[i]), int(stops[i]), dtype=np.intp)
            for i in np.argsort(key_arr[starts], kind="stable")
        ]
    return [
        grp.to_numpy()
        for _, grp in pd.Series(np.arange(n, dtype=np.intp)).groupby(key_arr, sort=True)
    ]


def _fill_numeric_median(out: pd.DataFrame, col: str, ref_mask: np.ndarray) -> None:
    ref_vals = pd.to_numeric(out.loc[ref_mask, col], errors="coerce").to_numpy(dtype=float)
    finite = ref_vals[np.isfinite(ref_vals)]
    if finite.size == 0:
        log.warning("Column '%s' has no finite reference values for imputation.", col)
        return
    median = float(np.median(finite))
    try:
        out[col] = out[col].fillna(median)
    except (TypeError, ValueError):
        out[col] = out[col].astype(float).fillna(median)


def impute_values(
    df: pd.DataFrame,
    dropna: bool = True,
    *,
    strategy: str = "median",
    max_gap: int | None = 6,
    circular_cols: Sequence[str] | None = None,
    within_split: bool = True,
    _copy: bool = True,
) -> pd.DataFrame:
    """Impute or drop missing values using ``median``, ``train_median``, ``time_interp``, or ``none``."""
    valid = {"median", "train_median", "time_interp", "none"}
    if strategy not in valid:
        raise ValueError(
            f"Unknown `impute` strategy {strategy!r}; expected one of {sorted(valid)}."
        )
    if max_gap is not None and int(max_gap) < 0:
        raise ValueError(f"`max_gap` must be non-negative or None, got {max_gap!r}.")

    out = df.copy() if _copy else df
    if dropna and "value" in out.columns:
        before = len(out)
        out = out.dropna(subset=["value"]).reset_index(drop=True)
        if dropped := before - len(out):
            log.info("Dropped %d rows with NA in target.", dropped)
    if strategy == "none" or out.empty:
        return out

    ref_mask = np.ones(len(out), dtype=bool)
    if "set" in out.columns and strategy in ("train_median", "time_interp"):
        ref_mask = out["set"].eq("training").fillna(False).to_numpy(dtype=bool)
        if not ref_mask.any() and out.isna().any().any():
            raise ConfigError(f"{strategy} needs training rows in the labelled input.")
    exclude_interp, circular_set = (
        {"value", "date_unix", "day_julian", "hour"},
        set(circular_cols or ()),
    )

    if strategy == "time_interp" and (max_gap is None or int(max_gap) > 0):
        already_sorted = "date" not in out.columns or bool(out["date"].is_monotonic_increasing)
        order_idx = out.index if already_sorted else out["date"].sort_values(kind="stable").index
        limit_val = int(max_gap) if max_gap is not None else None
        if "set" in out.columns and within_split:
            codes = pd.factorize(
                out["set"].to_numpy() if already_sorted else out.loc[order_idx, "set"].to_numpy(),
                sort=False,
            )[0]
            change = np.flatnonzero(codes[1:] != codes[:-1]) + 1 if codes.size else np.empty(0, int)
            segments = list(
                zip(np.r_[0, change].tolist(), np.r_[change, codes.size].tolist(), strict=True)
            )
        else:
            segments = [(0, len(order_idx))]
        for col in out.select_dtypes(include=[np.number]).columns:
            if not out[col].isna().any() or col in exclude_interp:
                continue
            vals = (
                out[col].to_numpy(dtype=float, copy=True)
                if already_sorted
                else out.loc[order_idx, col].astype(float).to_numpy(copy=True)
            )
            is_circ = col in circular_set
            for start, stop in segments:
                if stop - start >= 3:
                    vals[start:stop] = _interp_segment_1d(
                        vals[start:stop], max_gap=limit_val, is_circular=is_circ
                    )
            if already_sorted:
                out[col] = vals
            else:
                try:
                    out.loc[order_idx, col] = vals
                except (TypeError, ValueError):
                    out[col] = out[col].astype(float)
                    out.loc[order_idx, col] = vals

    for col in out.select_dtypes(include=[np.number]).columns:
        if out[col].isna().any():
            _fill_numeric_median(out, col, ref_mask)
    for col in out.select_dtypes(include=["object", "category"]).columns:
        if col in {"date", "set"} or not out[col].isna().any():
            continue
        mode_s = out.loc[ref_mask, col].mode(dropna=True)
        if not mode_s.empty:
            out[col] = out[col].fillna(mode_s.iloc[0])
        else:
            log.warning("Column '%s' has no observed reference values for imputation.", col)
    return out


def add_date_variables(
    df: pd.DataFrame, *, local_time: bool = False, _copy: bool = True
) -> pd.DataFrame:
    """Add ``date_unix``, ``day_julian``, ``weekday`` (1=Mon..7=Sun), and ``hour`` columns."""
    out = df.copy() if _copy else df
    dt_in = pd.DatetimeIndex(out["date"])
    if dt_in.tz is not None:
        dt_utc = dt_in.tz_convert("UTC").tz_localize(None)
        dt_cal = dt_in.tz_localize(None) if local_time else dt_utc
    else:
        dt_utc = dt_cal = dt_in
    out["date_unix"] = dt_utc.as_unit("ns").astype("int64").to_numpy() // 10**9
    out["day_julian"] = dt_cal.dayofyear.to_numpy()
    out["weekday"] = pd.Categorical(dt_cal.weekday + 1)
    out["hour"] = dt_cal.hour.to_numpy()
    return out


def _mark_random_window_training(
    is_train: np.ndarray, group_pos: np.ndarray, train_fraction: float, rng: np.random.Generator
) -> None:
    n = len(group_pos)
    test_len = n - int(train_fraction * n)
    max_start = max(n - test_len, 0)
    start = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
    if start > 0:
        is_train[group_pos[:start]] = 0
    if start + test_len < n:
        is_train[group_pos[start + test_len :]] = 0


def split_into_sets(
    df: pd.DataFrame,
    split_method: str,
    train_fraction: float,
    seed: int,
    *,
    embargo: int = 0,
    _copy: bool = True,
) -> pd.DataFrame:
    """Assign each row to ``training``, ``testing``, or ``embargo`` using ``split_method``."""
    emb = int(embargo)
    if emb < 0:
        raise ValueError(f"`embargo` must be >= 0, got {embargo!r}.")
    if bool(df["date"].is_monotonic_increasing) and _has_clean_range_index(df):
        out = df.copy() if _copy else df
    else:
        out = df.sort_values("date").reset_index(drop=True)

    n = len(out)
    code = np.ones(n, dtype=np.uint8)
    if split_method == "random":
        code[out.sample(frac=train_fraction, random_state=seed).index.to_numpy()] = 0
    elif split_method == "ts":
        code[: int(train_fraction * n)] = 0
    elif split_method in ("month_ts", "season_ts"):
        dt_idx = pd.DatetimeIndex(out["date"])
        if split_method == "month_ts":
            keys = dt_idx.year.to_numpy(dtype=np.int64) * 12 + dt_idx.month.to_numpy(dtype=np.int64)
        else:
            months = dt_idx.month.to_numpy()
            yr = dt_idx.year.to_numpy(dtype=np.int64)
            yr[months == 12] += 1
            keys = yr * 4 + _SEASON_RANK[months]
        rng = np.random.default_rng(seed)
        for grp_pos in _sorted_group_positions(keys):
            _mark_random_window_training(code, grp_pos, train_fraction, rng)
    elif split_method == "blocked":
        if n <= 1 or train_fraction >= 1.0:
            code[:] = 0
        elif train_fraction > 0.0:
            code[:] = 0
            blocks = np.array_split(np.arange(n, dtype=np.int64), min(n, max(4, min(10, n // 24))))
            n_test = max(
                1, min(len(blocks) - 1, int(round((1.0 - float(train_fraction)) * len(blocks))))
            )
            for bid in (
                np.random.default_rng(seed).choice(len(blocks), size=n_test, replace=False).tolist()
            ):
                code[blocks[bid]] = 1
    else:
        raise ValueError(f"Unknown split_method '{split_method}'.")

    if emb > 0 and n > 0:
        embargo_mask = np.zeros(n, dtype=bool)
        for start, stop in _contiguous_runs(code == 1):
            embargo_mask[max(0, start - emb) : start] = True
            embargo_mask[stop : min(n, stop + emb)] = True
        code[embargo_mask & (code == 0)] = 2
        n_train = int(np.sum(code == 0))
        if n_train == 0:
            raise ValueError(f"`embargo={emb}` excludes all training rows across {n} samples.")
        if split_method == "random":
            n_test = int(np.sum(code == 1))
            if n_train < max(20, n // 20):
                raise ValueError(
                    f"`embargo={emb}` leaves only {n_train} of {n} rows for training: with "
                    "split_method='random' each test row purges its neighbours too, so the "
                    "embargoes overlap. Use a contiguous split ('ts', 'blocked', 'month_ts') "
                    "for purging, or a smaller embargo."
                )
            if n_train < n // 2:
                warnings.warn(
                    f"`embargo={emb}` with split_method='random' purges {n - n_train - n_test} of {n} "
                    f"rows and leaves {n_train} for training; a contiguous split ('ts', 'blocked', 'month_ts') "
                    "purges only the block boundaries.",
                    UserWarning,
                    stacklevel=2,
                )
    out["set"] = _SET_LABELS[code]
    return out


def log1p_target(df: pd.DataFrame, target: str = "value") -> pd.DataFrame:
    """Return a copy of ``df`` with non-negative ``target`` replaced by ``log1p(target)``."""
    if target not in df.columns:
        raise ValueError(f"`log1p_target`: column {target!r} not found.")
    values = pd.to_numeric(df[target], errors="coerce")
    negative = values < 0
    if bool(negative.any()):
        raise ValueError(
            f"`log_transform` needs non-negative {target!r}, but {int(negative.sum())} rows are "
            f"negative (min {float(values[negative].min()):g}). Log-scale normalisation cannot represent them; "
            "drop or floor those rows first, or leave `log_transform=False`."
        )
    out = df.copy()
    out[target] = np.log1p(values.to_numpy(dtype=float))
    prev_logged = set(df.attrs.get("_normet_log1p_cols", ()))
    out.attrs["_normet_log1p_cols"] = tuple(sorted(prev_logged | {str(target)}))
    return out


def expm1_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Invert :func:`log1p_target` on all numeric columns of a copy of ``df``."""
    out = df.copy()
    numeric = out.select_dtypes(include=[np.number]).columns
    if len(numeric):
        out[numeric] = np.expm1(out[numeric].to_numpy(dtype=float))
    return out


def compute_duan_smearing(
    y_true_log: np.ndarray | pd.Series, y_pred_log: np.ndarray | pd.Series
) -> float:
    """Compute Duan's (1983) nonparametric log-scale smearing factor ``mean(exp(r))``."""
    y_t, y_p = (
        np.asarray(y_true_log, dtype=float).reshape(-1),
        np.asarray(y_pred_log, dtype=float).reshape(-1),
    )
    if y_t.shape != y_p.shape:
        raise ValueError(
            f"`y_true_log` and `y_pred_log` must have matching length ({y_t.size} vs {y_p.size})."
        )
    mask = np.isfinite(y_t) & np.isfinite(y_p)
    return (
        float(np.mean(np.exp(np.clip(y_t[mask] - y_p[mask], -50.0, 50.0)))) if np.any(mask) else 1.0
    )


_CALENDAR_ENCODERS: dict[str, Callable[[pd.DatetimeIndex], np.ndarray]] = {
    "hour_sin": lambda i: np.sin(2 * np.pi * i.hour / 24.0),
    "hour_cos": lambda i: np.cos(2 * np.pi * i.hour / 24.0),
    "dow_sin": lambda i: np.sin(2 * np.pi * i.dayofweek / 7.0),
    "dow_cos": lambda i: np.cos(2 * np.pi * i.dayofweek / 7.0),
    "doy_sin": lambda i: np.sin(2 * np.pi * i.dayofyear / 365.25),
    "doy_cos": lambda i: np.cos(2 * np.pi * i.dayofyear / 365.25),
}


def add_calendar_covariates(df: pd.DataFrame) -> pd.DataFrame:
    """Return ``df`` with the six cyclical calendar covariates appended."""
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("add_calendar_covariates requires a DatetimeIndex")
    out = df.copy()
    idx = df.index
    for name, fn in _CALENDAR_ENCODERS.items():
        out[name] = fn(idx).astype(np.float32)
    return out
