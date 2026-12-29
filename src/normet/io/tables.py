"""Table file reader, automatic date/time discovery, and local/UTC clock conversions."""

from __future__ import annotations

import csv
import gzip
import io
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..utils._time import to_datetime_coerced

EXCEL_SUFFIXES = (".xlsx", ".xlsm", ".xls")
TEXT_SUFFIXES = (".csv", ".txt", ".tsv", ".dat")
BINARY_SUFFIXES = (".parquet", ".feather", ".json")
TABLE_SUFFIXES = (
    TEXT_SUFFIXES + tuple(s + ".gz" for s in TEXT_SUFFIXES) + EXCEL_SUFFIXES + BINARY_SUFFIXES
)

DATE_NAMES = (
    "date",
    "datetime",
    "datetimeutc",
    "dateutc",
    "timestamp",
    "time",
    "times",
    "dt",
    "dateandtime",
    "datetimelocal",
    "starttime",
    "start",
    "readingdatetime",
    "日期",
    "时间",
    "日期时间",
)
TIME_NAMES = ("time", "hour", "hourofday", "timeofday", "时间", "小时")
PART_NAMES = {
    "year": ("year", "yr", "年"),
    "month": ("month", "mon", "月"),
    "day": ("day", "dayofmonth", "date", "日"),
    "hour": ("hour", "hr", "时", "小时"),
}
_NUMERIC_DMY = re.compile(r"^\s*(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{2,4})")
_CLOCK_ONLY = re.compile(r"^\s*\d{1,2}:\d{2}(?::\d{2})?\s*$")
_CJK_DATE = re.compile(r"(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日?")
_CJK_TIME = re.compile(r"(\d{1,2})\s*[时點点]\s*(?:(\d{1,2})\s*分)?\s*(?:(\d{1,2})\s*秒)?")


def _load_table(path: Path) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    s = p.suffix.lower()
    if s in {".csv", ".txt"}:
        return pd.read_csv(p, parse_dates=True)
    if s in {".parquet", ".pq"}:
        return pd.read_parquet(p)
    if s in {".feather", ".ft"}:
        return pd.read_feather(p)
    raise ValueError(f"Unsupported input format: {s}")


def _key(name: Any) -> str:
    return re.sub(r"[\s_\-/().:]+", "", str(name)).lower()


def path_suffix(path: Any) -> str:
    """Return the recognized suffix of ``path`` (handling ``.csv.gz`` etc.)."""
    name = str(path).lower()
    return next((s for s in TABLE_SUFFIXES if name.endswith(s)), os.path.splitext(name)[1])


def _without_blank_rows(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    blank = df.isna()
    for col in df.columns:
        s = df[col]
        if not (pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s)):
            blank[col] = blank[col] | s.astype("string").str.strip().eq("")
    mask = blank.all(axis=1).to_numpy()
    return df.loc[~mask].reset_index(drop=True) if mask.any() else df


def read_table(path: Any, **kwargs: Any) -> pd.DataFrame:
    """Read CSV/TSV/txt/gz, Excel, Parquet, Feather, or JSON tables with encoding/delimiter sniffing."""
    suffix = path_suffix(path)
    if suffix in EXCEL_SUFFIXES:
        keep = {k: v for k, v in kwargs.items() if k in ("header", "usecols", "nrows", "skiprows")}
        try:
            df = pd.read_excel(path, sheet_name=0, **keep)
        except ImportError as exc:
            need = "xlrd" if suffix == ".xls" else "openpyxl"
            raise ImportError(
                f"Reading {os.path.basename(str(path))} needs the {need} package "
                f"(pip install {need}), or save the sheet as .xlsx or .csv."
            ) from exc
        df.columns = [str(c) for c in df.columns]
        return _without_blank_rows(df)
    if suffix == ".parquet":
        return pd.read_parquet(path, **kwargs)
    if suffix == ".feather":
        return pd.read_feather(path, **kwargs)
    if suffix == ".json":
        return _without_blank_rows(pd.read_json(path, **kwargs))

    with open(path, "rb") as fh:
        head = fh.read(1 << 16)
    compressed = suffix.endswith(".gz") or head[:2] == b"\x1f\x8b"
    if compressed:
        with open(path, "rb") as fh:
            head = gzip.decompress(fh.read())
    elif len(head) == 1 << 16:
        head = head[:-4]
    text, encoding = head.decode("latin-1"), "latin-1"
    for cand in ("utf-8-sig", "gb18030", "cp1252"):
        try:
            text, encoding = head.decode(cand), cand
            break
        except UnicodeDecodeError:
            continue
    sample = "\n".join(text.splitlines()[:50])
    if "sep" not in kwargs and "delimiter" not in kwargs:
        try:
            kwargs["sep"] = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
        except csv.Error:
            kwargs["sep"] = r"\s+" if suffix.startswith((".dat", ".txt")) else ","
    if "decimal" not in kwargs and kwargs.get("sep") != ",":
        body = sample.splitlines()[1:]
        if sum(bool(re.search(r"\d,\d", ln)) for ln in body) > sum(
            bool(re.search(r"\d\.\d", ln)) for ln in body
        ):
            kwargs["decimal"] = ","
    if compressed:
        return _without_blank_rows(pd.read_csv(io.StringIO(text), **kwargs))
    kwargs.setdefault("encoding", encoding)
    return _without_blank_rows(pd.read_csv(path, **kwargs))


def _day_first(text: pd.Series) -> bool | None:
    found = text.str.extract(_NUMERIC_DMY).dropna()
    if found.empty:
        return None
    if (found[0].astype(int) > 12).any():
        return True
    if (found[1].astype(int) > 12).any():
        return False
    return None


def _from_cjk(text: pd.Series) -> pd.Series:
    def one(s: str) -> str:
        s = _CJK_DATE.sub(lambda m: f"{m[1]}-{int(m[2]):02d}-{int(m[3]):02d} ", s)
        return _CJK_TIME.sub(
            lambda m: f"{int(m[1]):02d}:{int(m[2] or 0):02d}:{int(m[3] or 0):02d}", s
        ).strip()

    return text.map(one)


def parse_dates(values: Any, *, dayfirst: bool | None = None) -> tuple[pd.Series, str]:
    """Parse a column of numeric or text timestamps and describe how they were read."""
    s = pd.Series(values)
    if pd.api.types.is_datetime64_any_dtype(s):
        return s, "as stored"
    if pd.api.types.is_numeric_dtype(s):
        v = pd.to_numeric(s, errors="coerce")
        if not bool(v.notna().any()):
            raise ValueError("the column has no numbers")
        lo, hi = float(np.nanmin(v)), float(np.nanmax(v))
        if lo >= 19000101 and hi <= 21001231:
            return pd.to_datetime(
                v.astype("Int64").astype(str), format="%Y%m%d", errors="coerce"
            ), "as YYYYMMDD"
        if lo >= 1900010100 and hi <= 2100123123:
            return pd.to_datetime(
                v.astype("Int64").astype(str), format="%Y%m%d%H", errors="coerce"
            ), "as YYYYMMDDHH"
        if lo >= 1e12 and hi < 1e13:
            return pd.to_datetime(v, unit="ms", errors="coerce"), "as Unix milliseconds"
        if lo >= 1e6 and hi < 1e10:
            return pd.to_datetime(v, unit="s", errors="coerce"), "as Unix seconds"
        if lo >= 2e4 and hi <= 8e4:
            return pd.to_datetime(
                v, unit="D", origin="1899-12-30", errors="coerce"
            ), "as Excel serial days"
        raise ValueError(
            f"the numbers {lo:g} to {hi:g} are not times normet can read "
            "(Unix seconds, Excel serial days, or 20200131-style dates)"
        )
    text, how = s.astype("string").str.strip(), "as written"
    if text.str.match(r"^\s*\d{4}[-/.]\d{1,2}[-/.]\d{1,2}", na=False).all():
        first: bool | None = False
    else:
        if text.str.contains("年", na=False).any():
            text, how = _from_cjk(text), "as written (年月日)"
        first = _day_first(text)
        if first is None:
            first = (
                bool(text.str.match(r"^\s*\d{1,2}\.\d{1,2}\.\d{2,4}").any())
                if dayfirst is None
                else dayfirst
            )
            if text.str.match(_NUMERIC_DMY).any():
                how = (
                    "day first (31/01)" if first else "month first (01/31)"
                ) + " · the column does not tell the order"
        else:
            how = "day first (31/01)" if first else "month first (01/31)"
    return to_datetime_coerced(text, dayfirst=first), how


def _match(columns: list[Any], names: tuple[str, ...]) -> Any:
    by_key = {_key(c): c for c in columns}
    return next((by_key[_key(n)] for n in names if _key(n) in by_key), None)


def _clock_only(values: Any) -> bool:
    s = pd.Series(values)
    if pd.api.types.is_datetime64_any_dtype(s):
        return False
    text = s.astype("string").str.strip()
    return bool(text.notna().all() and text.str.match(_CLOCK_ONLY).all())


def find_dates(df: pd.DataFrame, *, dayfirst: bool | None = None) -> tuple[pd.DataFrame, str]:
    """Locate and parse timestamp column(s) into a leading ``date`` column."""
    cols, out = list(df.columns), df.copy()
    parts = {k: _match(cols, v) for k, v in PART_NAMES.items()}
    day_part = parts["day"]
    day_is_part = day_part is None or bool(
        pd.to_numeric(df[day_part], errors="coerce").notna().mean() >= 0.9
    )
    if parts["year"] is not None and parts["month"] is not None and day_is_part:
        part_dates = pd.to_datetime(
            pd.DataFrame(
                {
                    "year": pd.to_numeric(df[parts["year"]], errors="coerce"),
                    "month": pd.to_numeric(df[parts["month"]], errors="coerce"),
                    "day": pd.to_numeric(df[parts["day"]], errors="coerce") if parts["day"] else 1,
                    "hour": pd.to_numeric(df[parts["hour"]], errors="coerce")
                    if parts["hour"]
                    else 0,
                }
            ),
            errors="coerce",
        )
        used = [c for c in parts.values() if c is not None]
        out = out.drop(
            columns=used + (["date"] if "date" in out.columns and "date" not in used else [])
        )
        out.insert(0, "date", part_dates)
        return out, "joined from " + ", ".join(map(str, used))

    by_name = {_key(c): c for c in cols}
    named = list(dict.fromkeys(by_name[_key(n)] for n in DATE_NAMES if _key(n) in by_name))
    datetimes = [c for c in cols if pd.api.types.is_datetime64_any_dtype(df[c])]
    candidates = datetimes + [c for c in named if c not in datetimes]

    found: Any = None
    dates: pd.Series | None = None
    how = ""
    for c in candidates:
        try:
            trial, trial_how = parse_dates(df[c], dayfirst=dayfirst)
        except (ValueError, TypeError):
            continue
        if trial.notna().mean() >= 0.5:
            found, dates, how = c, trial, trial_how
            break
    if found is None:
        for c in cols:
            if c not in candidates and (
                df[c].dtype == object or pd.api.types.is_string_dtype(df[c])
            ):
                try:
                    trial, trial_how = parse_dates(df[c].head(200), dayfirst=dayfirst)
                except (ValueError, TypeError):
                    continue
                if trial.notna().mean() >= 0.9:
                    found, dates, how = c, trial, trial_how
                    break
    if found is None:
        raise ValueError(
            "No column of times was found: name it 'date' (or datetime, timestamp, time), "
            "or give year, month, day and hour columns."
        )
    assert dates is not None
    if _clock_only(df[found]):
        raise ValueError(
            f"'{found}' holds only a time of day, with no date: add a date column "
            "(or year, month and day columns) beside it."
        )
    said = f"from '{found}' · {how}" if str(found) != "date" else how
    clock = _match([c for c in cols if c != found], TIME_NAMES)
    if clock is not None and dates.notna().any():
        times = dates.dropna()
        if bool((times == times.dt.normalize()).all()):
            if pd.api.types.is_numeric_dtype(df[clock]):
                offset = pd.to_timedelta(pd.to_numeric(df[clock], errors="coerce"), unit="h")
            else:
                clock_text = (
                    df[clock]
                    .astype("string")
                    .str.strip()
                    .str.replace(r"^(\d{1,2}:\d{2})$", r"\1:00", regex=True)
                )
                offset = pd.to_timedelta(clock_text, errors="coerce")
            dates = dates + offset
            out = out.drop(columns=[clock])
            said += f" · hours from '{clock}'"
    out = out.drop(
        columns=[found] + (["date"] if "date" in out.columns and found != "date" else [])
    )
    out.insert(0, "date", dates)
    return out, said


def _utc_zone(zone: str | None) -> bool:
    return not zone or zone.upper() == "UTC"


def _as_dt(dates: Any) -> pd.Series:
    s = pd.Series(dates)
    return s if pd.api.types.is_datetime64_any_dtype(s) else to_datetime_coerced(s)


def on_clock(dates: Any, zone: str | None) -> pd.Series:
    """Express timestamps as naive wall-clock times in ``zone`` (or UTC)."""
    s = _as_dt(dates)
    if getattr(s.dt, "tz", None) is None:
        return s
    return s.dt.tz_convert("UTC" if _utc_zone(zone) else zone).dt.tz_localize(None)


def _localized(s: pd.Series, zone: str) -> pd.Series:
    try:
        return s.dt.tz_localize(zone, ambiguous="infer", nonexistent="shift_forward")
    except Exception:  # noqa: BLE001
        return s.dt.tz_localize(zone, ambiguous="NaT", nonexistent="shift_forward")


def clock_to_utc(dates: Any, zone: str | None) -> pd.Series:
    """Convert wall-clock times in ``zone`` to naive UTC."""
    s = on_clock(dates, zone)
    return (
        s if _utc_zone(zone) else _localized(s, str(zone)).dt.tz_convert("UTC").dt.tz_localize(None)
    )


def utc_to_clock(dates: Any, zone: str | None) -> pd.Series:
    """Convert UTC timestamps to naive wall-clock times in ``zone``."""
    s = _as_dt(dates)
    if getattr(s.dt, "tz", None) is None:
        s = s.dt.tz_localize("UTC")
    return s.dt.tz_convert("UTC" if _utc_zone(zone) else zone).dt.tz_localize(None)


def read_time_series(
    path: Any, zone: str | None = None, *, dayfirst: bool | None = None
) -> pd.DataFrame:
    """Read a table file, parse its dates into ``date`` on ``zone``'s clock, and record provenance attrs."""
    df, how = find_dates(read_table(path), dayfirst=dayfirst)
    if getattr(df["date"].dt, "tz", None) is not None:
        how += " · UTC offsets put on " + ("UTC" if _utc_zone(zone) else str(zone))
    df["date"] = on_clock(df["date"], zone)
    df.attrs["normet_dates"] = how
    df.attrs["normet_zone"] = "UTC" if _utc_zone(zone) else zone
    return df
