"""Station alignment for measured mixing heights and fixed-level temperature profiles."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..core.dataset import _utc
from ..core.exceptions import ConfigError, DataError
from ..utils._lazy import require

__all__ = ["read_blh_profiler", "align_profiler_to_station"]


def _read(source: str | Path | pd.DataFrame, site: str) -> pd.DataFrame:
    if isinstance(source, pd.DataFrame):
        return source.copy()
    path = Path(source)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, dtype={site: "string"})
    if path.suffix.lower() in {".parquet", ".pq"}:
        require("pyarrow", hint="pip install pyarrow")
        return pd.read_parquet(path, engine="pyarrow")
    raise ConfigError("Expected a DataFrame, CSV or Parquet profiler export.")


def _check_keys(frame: pd.DataFrame) -> None:
    if not frame.columns.is_unique or "date" not in frame:
        raise DataError("Expected unique columns including date.")
    if pd.api.types.is_numeric_dtype(frame["date"]):
        raise DataError("Use decoded datetimes or ISO timestamps.")
    frame["date"] = _utc(frame["date"])
    if "site" in frame:
        labels = frame["site"].astype("string")
        if labels.isna().any() or labels.str.strip().eq("").any():
            raise DataError("Missing profiler or station site labels.")
        frame["site"] = labels


def read_blh_profiler(
    source: str | Path | pd.DataFrame,
    *,
    time_col: str = "date",
    site_col: str | None = None,
    blh_col: str | None = "blh",
    height_unit: str = "m",
    qa_col: str | None = None,
    height_col: str | None = None,
    temperature_col: str | None = None,
    temperature_unit: str = "K",
    missing_values: tuple[float, ...] = (-9999.0, 9999.0),
) -> pd.DataFrame:
    """Read measured BLH and optional long-format temperatures on fixed AGL levels.

    Use a date column or DatetimeIndex. Times without offsets denote UTC.
    Canonical site and qa columns are recognised automatically.
    Only true/1 QA flags pass. BLH and profile
    heights share the input height unit (m, km or ft). Missing codes are
    interpreted in source units before conversion. The screening ranges
    are (0, 10000] m for BLH, [0, 50000] m AGL and [150, 350] K for profiles.

    Return one row per valid UTC event, with blh_ref in metres and a
    temperature_K_<height>m column per sampled level. Set blh_col=None
    for temperature-only input. No BLH is inferred from temperature.
    """
    if (height_col is None) != (temperature_col is None) or (
        blh_col is None and height_col is None
    ):
        raise ConfigError("Supply blh_col or both height_col and temperature_col.")
    scale = {"m": 1.0, "km": 1000.0, "ft": 0.3048}.get(height_unit)
    if scale is None or temperature_unit not in {"K", "C"}:
        raise ConfigError("Use height_unit m, km or ft and temperature_unit K or C.")
    if temperature_col is None and temperature_unit != "K":
        raise ConfigError("temperature_unit requires temperature_col.")
    frame = _read(source, site_col or "site")
    if time_col == "date" and "date" not in frame and isinstance(frame.index, pd.DatetimeIndex):
        frame["date"] = frame.index
    # Ignore incidental row labels, including a duplicate index named date.
    frame.reset_index(drop=True, inplace=True)
    if site_col is None and "site" in frame:
        site_col = "site"
    if qa_col is None and "qa" in frame:
        qa_col = "qa"
    fields = (time_col, site_col, blh_col, qa_col, height_col, temperature_col)
    cols = [c for c in fields if c is not None]
    if len(cols) != len(set(cols)) or not frame.columns.is_unique:
        raise ConfigError("Profiler column roles must be distinct and unambiguous.")
    if missing := set(cols) - set(frame):
        raise DataError(f"Missing profiler columns {sorted(missing)}.")
    if qa_col is not None:
        flags = frame[qa_col]
        valid = flags.eq(1) | flags.astype("string").str.strip().str.lower().isin(["true", "1"])
        frame = frame.loc[valid.fillna(False)]
    events = pd.DataFrame({"date": frame[time_col]})
    if site_col is not None:
        events["site"] = frame[site_col]
    _check_keys(events)
    keys = list(events.columns)

    def numbers(col: str) -> pd.Series:
        if frame[col].dtype.kind in "bcMm":
            raise DataError(f"Expected real numeric measurements in {col!r}.")
        values = pd.to_numeric(frame[col], errors="coerce").astype(float)
        return values.mask(values.isin(missing_values) | ~np.isfinite(values))

    if blh_col is not None:
        blh = numbers(blh_col) * scale
        events["blh_ref"] = blh.where((blh > 0) & (blh <= 10000))
        # A long profile can repeat a single event-level BLH across levels.
        if events.dropna(subset=["blh_ref"]).drop_duplicates().duplicated(keys).any():
            raise DataError("Conflicting BLH values for the same site and UTC time.")
    result = events.groupby(keys, sort=True).first()
    if height_col is not None and temperature_col is not None:
        height = numbers(height_col) * scale
        temp = numbers(temperature_col) + (273.15 if temperature_unit == "C" else 0.0)
        profile = events[keys].assign(height=height, temp=temp)
        profile = profile.loc[height.between(0, 50000) & temp.between(150, 350)]
        if profile.duplicated([*keys, "height"]).any():
            raise DataError("Duplicate profile height for the same site and UTC time.")
        wide = profile.pivot(index=keys, columns="height", values="temp")
        wide.columns = [
            f"temperature_K_{np.format_float_positional(float(h), trim='-')}m" for h in wide.columns
        ]
        result = result.join(wide)
    return result.dropna(how="all").reset_index()


def align_profiler_to_station(
    profiler: pd.DataFrame,
    station: pd.DataFrame,
    *,
    tolerance: str | pd.Timedelta = "0s",
) -> pd.DataFrame:
    """Attach observations from read_blh_profiler to a dated station frame.

    Exact UTC matches by default. With a positive tolerance each event can
    label only the first station row at or after the observation. If several
    events compete for that row, the latest wins. No carry-forward or
    interpolation is applied. Unmatched station rows have missing references.
    """
    try:
        window = pd.Timedelta(tolerance)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ConfigError("Invalid profiler alignment tolerance.") from exc
    if pd.isna(window) or window < pd.Timedelta(0):
        raise ConfigError("tolerance must be a non-negative duration.")
    ref, obs = profiler.copy(), station.copy()
    for frame in (ref, obs):
        if "date" not in frame and isinstance(frame.index, pd.DatetimeIndex):
            frame["date"] = frame.index
        frame.reset_index(drop=True, inplace=True)
        _check_keys(frame)
        frame.sort_values("date", inplace=True, kind="stable")
    by = "site" if "site" in ref and "site" in obs else None
    if by is None and any("site" in f and f.site.nunique() > 1 for f in (ref, obs)):
        raise DataError("Multi-site alignment requires site on both inputs.")
    keys = ["date", "site"] if by else ["date"]
    if ref.duplicated(keys).any() or obs.duplicated(keys).any():
        raise DataError("Duplicate site and UTC time in profiler or station.")
    values = [c for c in ref if c not in ("date", "site")]
    if not values or set(values).intersection(obs):
        raise ConfigError("Profiler fields must be present and distinct from station columns.")
    # Map events to rows, not rows to events. This prevents one sounding
    # from being counted repeatedly in regression calibration.
    targets = obs[keys].assign(_row=obs.index)
    matched = pd.merge_asof(
        ref[keys], targets, on="date", by=by, direction="forward", tolerance=window
    )
    rows = matched["_row"].dropna().drop_duplicates(keep="last")
    labels = ref[values].iloc[rows.index].set_axis(rows.astype(int))
    return obs.join(labels).reset_index(drop=True)
