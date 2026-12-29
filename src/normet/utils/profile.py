"""Column roles and panel structure for table diagnostics."""

from __future__ import annotations

import pandas as pd

from .columns import is_met, is_pollutant


def role(column: str) -> str:
    return "pollutant" if is_pollutant(column) else ("met" if is_met(column) else "other")


def _dates(df: pd.DataFrame) -> pd.Series | None:
    if "date" in df.columns:
        return pd.to_datetime(df["date"], errors="coerce")
    return pd.Series(df.index, index=df.index) if isinstance(df.index, pd.DatetimeIndex) else None


def panel_units(df: pd.DataFrame) -> tuple[str, int] | None:
    dates = _dates(df)
    if dates is None or not dates.duplicated().any():
        return None
    for col in df.columns:
        if col == "date" or pd.api.types.is_numeric_dtype(df[col]):
            continue
        n = int(df[col].nunique())
        if 1 < n < len(df) and not df.assign(_d=dates.values).duplicated(["_d", col]).any():
            return str(col), n
    return None
