# src/normet/utils/prepare.py
"""Data preparation: imputation, date features, train/test/season splits, and validation."""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd
from pandas.api import types as pdt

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
]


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
    """
    Clean, validate, and split the input DataFrame in a single pipeline.

    Steps:
      1) Ensure a datetime column named ``date`` is present.
      2) Validate target and covariates (and drop NA targets before splitting when ``dropna=True``).
      3) Optionally deduplicate repeated timestamps before date feature generation.
      4) Add date variables (unix, julian day, weekday, hour).
      5) Split into training/testing sets (with optional ``embargo`` around test blocks).
      6) Impute missing predictor values (see ``impute``; ``"train_median"``
         restricts the statistics to the training rows).

    Parameters
    ----------
    df : pandas.DataFrame
        Raw input dataset containing at least the target column and date/time info.
    target : str
        Target column name in ``df``.
    covariates : list of str
        External predictor variable names to keep (must exist in ``df``).
        Time variables (``date_unix``/``day_julian``/``weekday``/``hour``)
        are added automatically by this pipeline -- don't list them here;
        see :func:`add_date_variables`.
    dropna : bool, default True
        If True, drop rows where the target is NA before splitting.
    split_method : {"random","ts","month_ts","season_ts","blocked"}, default "random"
        Train/test split method. See :func:`split_into_sets`.
    train_fraction : float, default 0.75
        Training fraction for data splitting.
    seed : int, default 7654321
        Random seed for reproducibility.
    impute : {"median","train_median","time_interp","none"}, default "median"
        Missing-value handling applied *after* splitting.
        ``"median"`` (the default, and the behaviour before the strategy was
        configurable) fills numeric NAs from the full-frame median and
        categorical NAs from the full-frame mode; ``"train_median"`` opts into
        training-set-only statistics, so test rows never leak into the fill
        values.
    max_gap : int or None, default 6
        Maximum consecutive missing steps filled by linear temporal interpolation
        when ``impute="time_interp"``. Larger gaps fall back to training medians.
    embargo : int, default 0
        Number of adjacent training rows marked ``"embargo"`` around each contiguous
        testing block (useful for autocorrelated hourly series).
    circular_cols : sequence of str, optional
        Angular degree columns (e.g. ``("wd",)``) interpolated via ``sin``/``cos``
        when ``impute="time_interp"``.
    deduplicate : {"mean", "first", "last", "raise"} or None, default None
        How to handle duplicate timestamps in ``date`` after dropping NA targets.
        ``None`` preserves duplicate rows and emits a warning; ``"raise"``
        raises ``ValueError``; ``"first"``/``"last"`` keeps one row; ``"mean"``
        averages numeric columns and keeps first non-numeric values per timestamp.
    strict_covariates : bool, default False
        If True, raise ``ValueError`` when any non-builtin covariate in
        ``covariates`` is missing from ``df``.
    local_time : bool, default False
        Forwarded to :func:`add_date_variables`. By default the calendar
        features (``day_julian``/``weekday``/``hour``) are derived from UTC
        for tz-aware input, matching the historical encoding; pass True to
        derive them from the frame's local civil time instead.

    Returns
    -------
    pandas.DataFrame
        Processed dataset with:
          - ``date`` column
          - ``value`` column (target, renamed internally)
          - covariates
          - derived date features
          - ``set`` column indicating "training"/"testing" (and "embargo" if ``embargo > 0``).
    """
    valid_dedup = {None, "mean", "first", "last", "raise"}
    if deduplicate not in valid_dedup:
        raise ValueError(
            f"Unknown `deduplicate` mode {deduplicate!r}; expected None or 'mean'/'first'/'last'/'raise'."
        )
    log.debug(
        "Preparing data with split_method=%s, train_fraction=%.3f", split_method, train_fraction
    )
    df_out = df.pipe(process_date).pipe(
        check_data, covariates=covariates, target=target, strict_covariates=strict_covariates
    )
    # `check_data` already handed back a private frame, so the target drop and
    # its index reset only happen when there is something to drop: on a clean
    # panel the old unconditional `dropna(...).reset_index()` copied the whole
    # table for no change.
    if dropna and "value" in df_out.columns and bool(df_out["value"].isna().any()):
        before = len(df_out)
        df_out = df_out.dropna(subset=["value"]).reset_index(drop=True)
        dropped = before - len(df_out)
        if dropped:
            log.info("Dropped %d rows with NA in target.", dropped)
    if not df_out.empty and df_out["date"].duplicated().any():
        n_dup = int(df_out["date"].duplicated().sum())
        if deduplicate == "raise":
            raise ValueError(f"Found {n_dup} duplicate timestamp(s) in `date`.")
        if deduplicate == "first":
            df_out = df_out.drop_duplicates(subset=["date"], keep="first").reset_index(drop=True)
        elif deduplicate == "last":
            df_out = df_out.drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
        elif deduplicate == "mean":
            orig_cols = list(df_out.columns)
            num_cols = [c for c in df_out.select_dtypes(include=[np.number]).columns if c != "date"]
            other_cols = [c for c in orig_cols if c not in num_cols and c != "date"]
            agg_spec: dict[str, str] = {c: "mean" for c in num_cols}
            agg_spec.update({c: "first" for c in other_cols})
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
    """One column read as datetimes, or None when it does not parse.

    ``pd.to_datetime(..., utc=False)`` keeps a single UTC offset, but a
    column spanning a daylight-saving change has two: pandas 2.x returns an
    object column of timestamps (with a FutureWarning) and pandas 3 raises
    "Mixed timezones detected". Both used to make the column unusable here.
    The offsets have no one zone to keep, so a mixed column is read on UTC
    instead -- the same convention as :func:`normet.utils._time.to_datetime_coerced`
    and ``normet.io.tables``.
    """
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
    """
    Ensure the DataFrame has a datetime column named ``date``.

    - If index is DatetimeIndex, reset and rename to ``date``.
    - If no datetime column found, attempts to coerce common names.
    - If multiple datetime columns, raises error unless unambiguous.

    Parameters
    ----------
    df : pandas.DataFrame
        Input DataFrame with a datetime index or column.

    Returns
    -------
    pandas.DataFrame
        Copy of input with a single datetime column ``date``.

    Raises
    ------
    ValueError
        If no datetime information found or multiple ambiguous columns.
    """
    if isinstance(df.index, pd.DatetimeIndex):
        idx_name = df.index.name or "index"
        df = df.reset_index().rename(columns={idx_name: "date"})

    time_cols = list(df.select_dtypes(include=["datetime64[ns]", "datetimetz"]).columns)

    if len(time_cols) == 0:
        # A column named "date" outranks one named "time": a table with both
        # (time,date,NO2) is a clock beside a full date, the reverse of the
        # order the header happens to use.
        priority = {"date": 0, "datetime": 1, "timestamp": 2, "time": 3}
        candidates = sorted(
            (c for c in df.columns if str(c).lower() in priority),
            key=lambda c: priority[str(c).lower()],
        )
        for c in candidates:
            coerced = _coerce_datetime(df[c])
            if coerced is not None:
                df = df.copy()
                df[c] = coerced
                time_cols = [c]
                log.debug("Coerced column '%s' to datetime64[ns].", c)
                break

    if len(time_cols) == 0:
        raise ValueError("No datetime information found in index or columns.")
    if len(time_cols) > 1:
        preferred = [c for c in time_cols if str(c).lower() in {"date", "timestamp"}]
        if len(preferred) == 1:
            date_col = preferred[0]
        else:
            raise ValueError(f"More than one datetime column found: {time_cols}")
    else:
        date_col = time_cols[0]

    if date_col != "date":
        df = df.rename(columns={date_col: "date"})
    return df


def check_data(
    df: pd.DataFrame,
    covariates: list[str],
    target: str,
    *,
    strict_covariates: bool = False,
) -> pd.DataFrame:
    """
    Validate target column and restrict DataFrame to relevant variables.

    Parameters
    ----------
    df : pandas.DataFrame
        Input dataset (must contain ``target`` and ``date``).
    covariates : list of str
        Requested predictor columns.
    target : str
        Target variable name.
    strict_covariates : bool, default False
        If True, raise ``ValueError`` if any non-builtin covariate in
        ``covariates`` is absent from ``df.columns``.

    Returns
    -------
    pandas.DataFrame
        Subset with covariates, ``date``, and target renamed to ``value``.

    Raises
    ------
    ValueError
        If target missing, or ``date`` not datetime, or has NA, or (when
        ``strict_covariates=True``) requested external covariates are missing.
    """
    if target not in df.columns:
        raise ValueError(f"The target variable `{target}` is not in the DataFrame columns.")

    if strict_covariates:
        builtin_time = {"date_unix", "day_julian", "weekday", "hour"}
        missing_cov = [c for c in covariates if c not in builtin_time and c not in df.columns]
        if missing_cov:
            raise ValueError(f"Requested covariate(s) not found in DataFrame: {missing_cov}")

    # Excludes "date"/target here (added back once below) so a caller who
    # accidentally includes either in `covariates` doesn't end up with
    # duplicate-named columns in `df_sel` -- `df[selected]` on a list with
    # a repeated name silently returns a 2-column-wide slice under that
    # name, which corrupts everything downstream with a confusing failure
    # far from the actual mistake.
    selected = [c for c in covariates if c in df.columns and c not in ("date", target)]
    if not selected:
        log.warning("No requested covariates found; proceeding with 'date' + target only.")
    selected.extend(["date", target])
    df_sel = df[selected].copy()

    if not pdt.is_datetime64_any_dtype(df_sel["date"]):
        raise ValueError("`date` must be datetime64[ns] or datetimetz.")

    if target != "value":
        df_sel = df_sel.rename(columns={target: "value"})

    if df_sel["date"].isna().any():
        raise ValueError("`date` must not contain missing (NA) values.")

    return df_sel


def _eligible_interior_gap_mask(is_na: np.ndarray, max_gap: int | None) -> np.ndarray:
    """Mark interior NA runs flanked by valid values with length <= ``max_gap``.

    Run boundaries come from one ``diff`` of the mask rather than a Python
    scan: this runs once per column per contiguous split slice, so a frame cut
    into many runs paid the loop thousands of times.
    """
    n = len(is_na)
    elig = np.zeros(n, dtype=bool)
    if n == 0 or not bool(is_na.any()):
        return elig
    edges = np.diff(np.concatenate(([0], is_na.astype(np.int8), [0])))
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)
    lengths = stops - starts
    interior = (starts > 0) & (stops < n)
    if max_gap is not None:
        interior &= lengths <= int(max_gap)
    for start, stop in zip(starts[interior], stops[interior], strict=True):
        elig[start:stop] = True
    return elig


def _interp_segment_1d(vals: np.ndarray, *, max_gap: int | None, is_circular: bool) -> np.ndarray:
    """Interpolate strictly interior short gaps inside one contiguous split slice.

    ``Series.interpolate(method="linear", limit_area="inside")`` is exactly
    ``np.interp`` over the positions that are not NaN (``inf`` counts as
    present, as pandas counts it), and the loop asked for one or two of those
    per column per split slice. Reading the interpolation off one ``np.interp``
    is the same number and several times cheaper; the eligible positions are
    the only ones written back, so the leading/trailing gaps pandas would have
    left alone are still left alone.
    """
    out_vals = vals.astype(float, copy=True)
    is_na = ~np.isfinite(out_vals)
    elig = _eligible_interior_gap_mask(is_na, max_gap)
    if not np.any(elig):
        return out_vals
    idx = np.arange(out_vals.size)
    if is_circular:
        rad = np.deg2rad(out_vals)
        sin_vals = np.sin(rad)
        cos_vals = np.cos(rad)
        sin_ok = ~np.isnan(sin_vals)
        cos_ok = ~np.isnan(cos_vals)
        if not (sin_ok.any() and cos_ok.any()):
            return out_vals
        sin_raw = np.interp(idx, idx[sin_ok], sin_vals[sin_ok])
        cos_raw = np.interp(idx, idx[cos_ok], cos_vals[cos_ok])
        ok = (
            elig
            & np.isfinite(sin_raw)
            & np.isfinite(cos_raw)
            & (np.hypot(sin_raw, cos_raw) > 1e-12)
        )
        out_vals[ok] = np.rad2deg(np.arctan2(sin_raw[ok], cos_raw[ok])) % 360.0
    else:
        valid = ~np.isnan(out_vals)
        if not valid.any():
            return out_vals
        lin_raw = np.interp(idx, idx[valid], out_vals[valid])
        out_vals[elig] = lin_raw[elig]
    return out_vals


def _has_clean_range_index(df: pd.DataFrame) -> bool:
    """True when ``df`` already carries the canonical ``RangeIndex(0, n, 1)``.

    The pipeline only needs ``reset_index(drop=True)`` for a frame that does
    not already look like a freshly read table; each unnecessary call copies
    every column of a multi-year panel.
    """
    return (
        isinstance(df.index, pd.RangeIndex)
        and df.index.start == 0
        and df.index.step == 1
        and df.index.stop == len(df)
    )


def _contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return maximal contiguous ``[start, stop)`` intervals where *mask* is True."""
    m = np.asarray(mask, dtype=bool)
    if m.size == 0 or not bool(m.any()):
        return []
    edges = np.diff(np.concatenate(([0], m.view(np.int8), [0])))
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)
    return [(int(s), int(e)) for s, e in zip(starts, stops, strict=True)]


#: ``split_into_sets`` writes integer codes and maps them once at the exit;
#: this is the only place the labels themselves are materialised.
_SET_LABELS = np.array(["training", "testing", "embargo"], dtype=object)

#: Alphabetical rank of each season label, indexed by month: ``groupby`` with
#: ``sort=True`` orders "DJF" < "JJA" < "MAM" < "SON", not calendar order.
_SEASON_RANK = np.array([0, 0, 0, 2, 2, 2, 1, 1, 1, 3, 3, 3, 0], dtype=np.intp)


def _sorted_group_positions(keys: np.ndarray) -> list[np.ndarray]:
    """Row positions per group of *keys*, in the order ``groupby(sort=True)`` yields.

    ``split_into_sets`` always holds a date-sorted frame, so a month or
    season group is one contiguous run and its positions are that slice;
    ordering the run-start keys reproduces pandas' sorted group order, so the
    RNG is consumed in exactly the same sequence. A non-contiguous group (an
    unsorted frame) falls back to ``groupby`` so the split stays identical.
    """
    key_arr = np.asarray(keys)
    n = key_arr.size
    if n == 0:
        return []
    change = np.flatnonzero(key_arr[1:] != key_arr[:-1]) + 1
    starts = np.r_[0, change]
    stops = np.r_[change, n]
    if np.unique(key_arr[starts]).size == starts.size:
        order = np.argsort(key_arr[starts], kind="stable")
        return [np.arange(int(starts[i]), int(stops[i]), dtype=np.intp) for i in order]
    return [
        grp.to_numpy()
        for _, grp in pd.Series(np.arange(n, dtype=np.intp)).groupby(key_arr, sort=True)
    ]


def _fill_numeric_median(out: pd.DataFrame, col: str, ref_mask: np.ndarray) -> None:
    """Fill remaining NA in numeric *col* using median fit on *ref_mask* rows."""
    ref_vals = pd.to_numeric(out.loc[ref_mask, col], errors="coerce").to_numpy(dtype=float)
    finite_ref = ref_vals[np.isfinite(ref_vals)]
    if finite_ref.size > 0:
        median = float(np.median(finite_ref))
    else:
        all_vals = pd.to_numeric(out[col], errors="coerce").to_numpy(dtype=float)
        finite_all = all_vals[np.isfinite(all_vals)]
        if finite_all.size == 0:
            return
        median = float(np.median(finite_all))
    try:
        out[col] = out[col].fillna(median)
    except (TypeError, ValueError):
        # A nullable Int64 column accepts only a whole-number fill;
        # a 1.5 median raises "Invalid value '1.5' for dtype
        # 'Int64'" (whether it did depended on the data). The column
        # has to become float to carry the median.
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
    """
    Impute or drop missing values in predictors and target.

    ``"train_median"`` (and the fallback used by ``"time_interp"``) estimates
    summary statistics strictly from the ``"training"`` rows of a frame
    carrying a ``"set"`` column, so held-out test distributions never leak into
    the fill values. ``"median"`` is the legacy full-frame fill.

    Parameters
    ----------
    df : pandas.DataFrame
        Input dataset with target and features.
    dropna : bool, default True
        If True, drop rows with NA in target ``value``.
    strategy : {"median", "train_median", "time_interp", "none"}, default "median"
        - ``"median"``: fill numeric NAs with the full-frame median and
          categorical NAs with the full-frame mode (legacy behaviour).
        - ``"train_median"``: the same fill, but the median/mode is fit on the
          ``"training"`` rows only (opt-in leak-free behaviour).
        - ``"time_interp"``: temporally interpolate numeric predictors over short
          gaps up to ``max_gap`` rows (using ``sin``/``cos`` interpolation for
          ``circular_cols``), then fill any remaining gaps with training medians.
        - ``"none"``: only drop NA targets (if ``dropna=True``); leave predictor
          NAs intact for tree backends with native missing-value routing.
    max_gap : int or None, default 6
        Maximum consecutive missing steps filled by linear interpolation when
        ``strategy="time_interp"``. ``None`` places no gap limit.
    circular_cols : sequence of str, optional
        Degree columns (e.g. wind direction ``"wd"``) to interpolate on the circle
        via ``sin``/``cos`` when ``strategy="time_interp"``.
    within_split : bool, default True
        When a ``"set"`` column is present and ``strategy="time_interp"``,
        interpolate only inside contiguous runs of one split label, so a
        testing value can never fill a training gap (and vice versa). Pass
        False for a random split, where the labels alternate and fragment
        nearly every run: the whole date-ordered series is then one segment,
        which reproduces the historical behaviour. Time-based splits keep
        the leak-free default.

    Returns
    -------
    pandas.DataFrame
        Cleaned DataFrame with missing values handled.
    """
    valid_strategies = {"median", "train_median", "time_interp", "none"}
    if strategy not in valid_strategies:
        raise ValueError(
            f"Unknown `impute` strategy {strategy!r}; expected one of {sorted(valid_strategies)}."
        )
    if max_gap is not None and int(max_gap) < 0:
        raise ValueError(f"`max_gap` must be non-negative or None, got {max_gap!r}.")

    out = df.copy() if _copy else df

    if dropna and "value" in out.columns:
        before = len(out)
        out = out.dropna(subset=["value"]).reset_index(drop=True)
        dropped = before - len(out)
        if dropped:
            log.info("Dropped %d rows with NA in target.", dropped)

    if strategy == "none" or out.empty:
        return out

    has_train = "set" in out.columns and bool((out["set"] == "training").any())
    # Only the opt-in strategies restrict their statistics to the training
    # rows; plain "median" must keep the legacy full-frame fill, otherwise
    # existing prepare_data()/do_all() results change without an opt-in.
    use_train = has_train and strategy in ("train_median", "time_interp")
    ref_mask = (out["set"] == "training").to_numpy() if use_train else np.ones(len(out), dtype=bool)
    exclude_interp = {"value", "date_unix", "day_julian", "hour"}
    circular_set = set(circular_cols or ())

    if strategy == "time_interp":
        already_sorted = "date" not in out.columns or bool(out["date"].is_monotonic_increasing)
        order_idx = out.index if already_sorted else out["date"].sort_values(kind="stable").index
        limit_val = int(max_gap) if max_gap is not None else None
        if limit_val is None or limit_val > 0:
            # A random split alternates the labels, so contiguous same-label
            # runs are mostly one or two rows long and interpolation would
            # fall back to the median at nearly every gap. In that case
            # (within_split=False) the whole sorted series is one segment,
            # as it was before split-aware interpolation was introduced.
            if "set" in out.columns and within_split:
                split_arr = (
                    out["set"].to_numpy()
                    if already_sorted
                    else out.loc[order_idx, "set"].to_numpy()
                )
                # One pass over the label sequence gives every maximal run of
                # one label. It used to be a masked scan per distinct label,
                # which re-walked the whole column once per split.
                codes = pd.factorize(split_arr, sort=False)[0]
                change = (
                    np.flatnonzero(codes[1:] != codes[:-1]) + 1 if codes.size else np.empty(0, int)
                )
                starts = np.r_[0, change]
                stops = np.r_[change, codes.size]
                segments = list(zip(starts.tolist(), stops.tolist(), strict=True))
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
        if col in {"date", "set"}:
            continue
        if out[col].isna().any():
            mode_series = out.loc[ref_mask, col].mode(dropna=True)
            if mode_series.empty:
                mode_series = out[col].mode(dropna=True)
            if not mode_series.empty:
                out[col] = out[col].fillna(mode_series.iloc[0])
            else:
                log.warning("Column '%s' has only NA values; left unchanged.", col)

    return out


def add_date_variables(
    df: pd.DataFrame, *, local_time: bool = False, _copy: bool = True
) -> pd.DataFrame:
    """
    Add basic date/time-derived features from ``date``.

    Adds:
      - ``date_unix`` : seconds since epoch
      - ``day_julian``: day of year
      - ``weekday``   : day of week (1=Mon..7=Sun, categorical)
      - ``hour``      : hour of day

    .. note::
        This always computes and adds all four columns, regardless of
        whether any of them will actually be used to train a model --
        they're opt-in, not mandatory. :func:`normet.build_model` /
        :func:`normet.train_model` only use whichever of these four end up
        in the caller's ``predictors``; a subset (e.g. only ``weekday``
        and ``hour``, omitting ``date_unix``/``day_julian``) or none at all
        (training purely on meteorology, traffic counts, or other
        non-temporal predictors) both work -- just don't list the ones you
        don't want. :func:`normet.decompose`/:func:`normet.decom_emi`
        adapt automatically, producing a component only for whichever time
        variables actually ended up in the model.

    Parameters
    ----------
    df : pandas.DataFrame
        Input dataset with column ``date``.
    local_time : bool, default False
        For tz-aware input, derive ``day_julian``/``weekday``/``hour`` from
        the frame's local civil time. Default False derives them from UTC,
        which is how the function has always behaved: a model whose
        hour-of-day effect was fitted on that encoding keeps seeing the same
        clock, and the calendar features agree with ``date_unix``. Pass True
        when the analysis is deliberately about local wall-clock behaviour
        (e.g. rush hour); the three features then shift by the UTC offset
        and no longer line up with ``date_unix``.

    Returns
    -------
    pandas.DataFrame
        Copy of dataset with added time-derived variables.
    """
    out = df.copy() if _copy else df
    dt_in = pd.DatetimeIndex(out["date"])
    if dt_in.tz is not None:
        dt_utc = dt_in.tz_convert("UTC").tz_localize(None)
        dt_cal = dt_in.tz_localize(None) if local_time else dt_utc
    else:
        dt_utc = dt_in
        dt_cal = dt_in

    # astype("int64") counts in the index's own resolution, not nanoseconds:
    # pandas >= 2.0 keeps a series' unit (datetime64[s]/[ms]/[us], e.g. from
    # Parquet) through ``DatetimeIndex``, so without the explicit ns conversion
    # ``date_unix`` came out in seconds/ms/us -- 1.7e9 -> 1.7 for a s-resolution
    # column -- and the trend feature silently lost its scale.
    # ``date_unix`` always records absolute UTC epoch seconds.
    out["date_unix"] = dt_utc.as_unit("ns").astype("int64").to_numpy() // 10**9
    out["day_julian"] = dt_cal.dayofyear.to_numpy()
    out["weekday"] = pd.Categorical(dt_cal.weekday + 1)
    out["hour"] = dt_cal.hour.to_numpy()
    return out


def _mark_random_window_training(
    is_train: np.ndarray, group_pos: np.ndarray, train_fraction: float, rng: np.random.Generator
) -> None:
    """Mark one group's rows as training outside a random contiguous test window.

    ``group_pos`` holds the group's row positions (contiguous for a
    date-sorted frame), so the training rows are written by slicing this
    integer array; the caller's ``uint8`` code array is left at
    ``0``/``1`` and gets its final labels once, at the exit of
    :func:`split_into_sets`.
    """
    n = len(group_pos)
    cut = int(train_fraction * n)
    test_len = n - cut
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
    """
    Split dataset into training/testing subsets.

    Parameters
    ----------
    df : pandas.DataFrame
        Input dataset with ``date`` column.
    split_method : {"random","ts","month_ts","season_ts","blocked"}
        Splitting strategy:
          - "random": random sample by fraction.
          - "ts": sequential split by time order (single global cutoff).
          - "month_ts": chronological split within each individual
            (year, month); a contiguous (1 - train_fraction) block is held
            out as testing, at a random position within the month (seeded
            by ``seed``, reproducible).
          - "season_ts": chronological split within each individual
            (meteorological year, season) --- DJF/MAM/JJA/SON per year,
            with December assigned to the following year's DJF block; a
            contiguous (1 - train_fraction) block is held out as testing,
            at a random position within the season (seeded by ``seed``,
            reproducible).
          - "blocked": partitions the sorted record into contiguous temporal
            blocks and holds out a seeded subset of blocks as ``"testing"``
            while assigning the rest to ``"training"``.

        .. note::
            Before this random-position placement, "month_ts"/"season_ts"
            held out a block at a **fixed relative position** within every
            period -- always the trailing ``1 - train_fraction`` -- which
            meant any calendar window consistently falling in that
            trailing slice (e.g. late December, with
            ``train_fraction=0.75``'s trailing ~8 days of a 31-day month)
            was excluded from training in *every* year of the record, not
            just some of them. That created a permanent blind spot: a
            decomposition/feature-importance step built on such a model
            could systematically fail to represent whatever real signal
            lived in that window (observed directly in practice: a genuine
            network-corroborated holiday-period activity drop was absent
            from the recovered components under the old fixed-trailing
            "month_ts" but present under "random"). Randomising the
            window's start position per period (via ``seed``) removes that
            permanent alignment -- a given calendar window is no longer
            excluded in every year. Note this doesn't make a *single* run
            immune to coincidentally missing a specific window in some
            subset of years (the window position is still fixed once
            ``seed`` is fixed, just no longer calendar-anchored); "random"
            remains the safest default for data with a recurring feature
            you must not systematically lose from training.
    train_fraction : float
        Proportion of rows per group to assign to training.
    seed : int
        Random seed for reproducibility.
    embargo : int, default 0
        When ``> 0``, marks up to ``embargo`` training rows immediately before and
        after every contiguous ``"testing"`` block as ``"embargo"`` so adjacent
        autocorrelated timestamps never straddle the train/test boundary.

    Returns
    -------
    pandas.DataFrame
        Dataset with added column ``set`` ("training", "testing", or "embargo").

    Raises
    ------
    ValueError
        If ``split_method`` is invalid or ``embargo < 0``.
    """
    emb = int(embargo)
    if emb < 0:
        raise ValueError(f"`embargo` must be >= 0, got {embargo!r}.")

    already_ordered = bool(df["date"].is_monotonic_increasing) and _has_clean_range_index(df)
    if already_ordered:
        out = df.copy() if _copy else df
    else:
        out = df.sort_values("date").reset_index(drop=True)

    n = len(out)
    # ``0`` training, ``1`` testing, ``2`` embargo. Every branch below marks
    # positions on this small integer array; the string column is written once
    # at the exit instead of being re-assigned per group (an ``object`` column
    # write per (year, month) was the dominant cost of a multi-year split).
    code = np.ones(n, dtype=np.uint8)

    if split_method == "random":
        train_pos = out.sample(frac=train_fraction, random_state=seed).index.to_numpy()
        code[train_pos] = 0

    elif split_method == "ts":
        code[: int(train_fraction * n)] = 0

    elif split_method == "month_ts":
        # Chronological split within each individual (year, month) instance:
        # a contiguous (1 - train_fraction) block, at a random position
        # (seeded), is held out as testing; the rest of the month is
        # training. Combines the "ts" split's within-month temporal
        # ordering (a contiguous block is held out, not randomly
        # interleaved with training hours from the same days) with
        # full-record coverage (every calendar month, across every year,
        # contributes training rows) -- avoiding the trend-feature
        # extrapolation failure a single global "ts" cutoff causes for
        # monotonic features like a Unix-time trend.
        code[:] = 1
        dt_idx = pd.DatetimeIndex(out["date"])
        ym_key = dt_idx.year.to_numpy(dtype=np.int64) * 12 + dt_idx.month.to_numpy(dtype=np.int64)
        rng = np.random.default_rng(seed)
        for grp_pos in _sorted_group_positions(ym_key):
            _mark_random_window_training(code, grp_pos, train_fraction, rng)

    elif split_method == "season_ts":
        # Chronological split within each individual (climatological year,
        # season) instance: a contiguous (1 - train_fraction) block, at a
        # random position (seeded), is held out as testing. Same
        # construction as "month_ts" but grouped by season instead of
        # calendar month. December is assigned to the following year's DJF
        # block (standard meteorological-year convention), so each DJF
        # group is a single contiguous Dec-Jan-Feb span rather than being
        # split across two groups.
        code[:] = 1
        dt_idx = pd.DatetimeIndex(out["date"])
        months = dt_idx.month.to_numpy()
        season_year = dt_idx.year.to_numpy(dtype=np.int64)
        season_year[months == 12] += 1
        season_key = season_year * 4 + _SEASON_RANK[months]
        rng = np.random.default_rng(seed)
        for grp_pos in _sorted_group_positions(season_key):
            _mark_random_window_training(code, grp_pos, train_fraction, rng)

    elif split_method == "blocked":
        if n <= 1 or train_fraction >= 1.0:
            code[:] = 0
        elif train_fraction <= 0.0:
            code[:] = 1
        else:
            # Start from "training"; only the drawn blocks become testing.
            code[:] = 0
            n_blocks = min(n, max(4, min(10, n // 24)))
            blocks = np.array_split(np.arange(n, dtype=np.int64), n_blocks)
            n_test = max(
                1, min(len(blocks) - 1, int(round((1.0 - float(train_fraction)) * len(blocks))))
            )
            rng = np.random.default_rng(seed)
            for bid in rng.choice(len(blocks), size=n_test, replace=False).tolist():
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
        # A scattered ("random") test set purges ``emb`` rows on *both* sides of
        # every single test row, and the purges overlap: at emb=6 on 300 rows
        # only 11 training rows survive (at emb=12, none). Left to fail later,
        # the symptom is LightGBM's "range() arg 3 must not be zero" from the
        # CV fold builder, which names neither embargo nor the split. Refuse
        # here, where the cause is still visible, and warn when the run is
        # legal but the purge has eaten half the record.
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
                    f"`embargo={emb}` with split_method='random' purges "
                    f"{n - n_train - n_test} of {n} rows and leaves {n_train} for training; "
                    "a contiguous split ('ts', 'blocked', 'month_ts') purges only the block "
                    "boundaries.",
                    UserWarning,
                    stacklevel=2,
                )
    out["set"] = _SET_LABELS[code]
    return out


def log1p_target(df: pd.DataFrame, target: str = "value") -> pd.DataFrame:
    """Replace ``target`` with ``log1p(target)``, for a log-scale fit.

    A pollutant that ranges from sub-unit to hundreds of µg/m³ spends most of
    its variance in its high hours, so a model fitted on the raw scale buys
    accuracy there at the expense of the low values -- and those are the ones a
    policy or a health assessment reads. Fitting on ``log1p`` makes errors count
    in relative rather than absolute terms: a fixed relative miss maps to a
    bounded error at every level (its weight grows from half a relative unit at
    level 1 toward the full unit), while its absolute error grows without bound.
    The transform also keeps the target non-negative by construction when the
    result is back-transformed.

    Parameters
    ----------
    df : pandas.DataFrame
        Frame carrying ``target``; already prepared (dates parsed, target
        named ``value``) -- this is the step between :func:`prepare_data` and
        the split-aware fit.
    target : str, default "value"
        Column to transform, in place on a copy.

    Returns
    -------
    pandas.DataFrame
        A copy with ``target`` replaced by its ``log1p``.

    Raises
    ------
    ValueError
        If ``target`` is missing, or carries negative values: ``log1p`` is
        undefined below -1, and a concentration that is negative in the
        original units (a de-weathered residual, a difference) is not a
        quantity a log-scale fit can represent.
    """
    if target not in df.columns:
        raise ValueError(f"`log1p_target`: column {target!r} not found.")
    values = pd.to_numeric(df[target], errors="coerce")
    negative = values < 0
    if bool(negative.any()):
        n_bad = int(negative.sum())
        worst = float(values[negative].min())
        raise ValueError(
            f"`log_transform` needs non-negative {target!r}, but {n_bad} rows are "
            f"negative (min {worst:g}). Log-scale normalisation cannot represent them; "
            "drop or floor those rows first, or leave `log_transform=False`."
        )
    out = df.copy()
    out[target] = np.log1p(values.to_numpy(dtype=float))
    return out


def expm1_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Invert :func:`log1p_target`: every numeric column back through ``expm1``.

    Applied to the whole result, not just the point estimate, because every
    column is a value of the same target -- the observations, the normalised
    series and each quantile. ``expm1`` is monotone, so a quantile of the log
    space is the quantile of the original space, and the back-transform cannot
    produce a negative concentration.
    """
    out = df.copy()
    numeric = out.select_dtypes(include=[np.number]).columns
    if len(numeric):
        out[numeric] = np.expm1(out[numeric].to_numpy(dtype=float))
    return out


def compute_duan_smearing(
    y_true_log: np.ndarray | pd.Series,
    y_pred_log: np.ndarray | pd.Series,
) -> float:
    """Compute Duan's (1983) nonparametric smearing factor on the log scale.

    For a model fitted on ``z = log1p(y)`` returning ``z_hat = E[z | X]`` with
    log-scale residual ``r = z - z_hat``, back-transforming by ``expm1(z_hat)``
    alone estimates the conditional geometric mean shifted by ``-1`` rather
    than ``E[y | X]``. Multiplying ``exp(z_hat)`` by the empirical smearing
    factor ``phi = mean(exp(r))`` corrects the log-normal/skewed retransformation
    bias without assuming Gaussian residuals: ``E[y | X] ≈ phi * exp(z_hat) - 1``.

    Parameters
    ----------
    y_true_log : array-like or Series
        Observed target values on the ``log1p`` scale.
    y_pred_log : array-like or Series
        Model predictions on the ``log1p`` scale (same length as ``y_true_log``).

    Returns
    -------
    float
        Duan smearing multiplier ``>= 0`` (defaults to ``1.0`` when no finite pairs exist).
    """
    y_t = np.asarray(y_true_log, dtype=float).reshape(-1)
    y_p = np.asarray(y_pred_log, dtype=float).reshape(-1)
    if y_t.shape != y_p.shape:
        raise ValueError(
            f"`y_true_log` and `y_pred_log` must have matching length ({y_t.size} vs {y_p.size})."
        )
    mask = np.isfinite(y_t) & np.isfinite(y_p)
    if not np.any(mask):
        return 1.0
    resid = np.clip(y_t[mask] - y_p[mask], -50.0, 50.0)
    return float(np.mean(np.exp(resid)))
