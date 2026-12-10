"""Bundled example datasets from the normet case studies (London MY1 & UK AURN)."""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path
from typing import Any

import pandas as pd

__all__ = ["load_my1", "load_scm", "load_my1_pm25", "load_traj_my1", "example_traj_dir"]


def _read(name: str, **kwargs: Any) -> pd.DataFrame:
    with files("normet.data").joinpath(f"{name}.csv.gz").open("rb") as fh:
        return pd.read_csv(fh, compression="gzip", parse_dates=["date"], **kwargs)


def load_my1() -> pd.DataFrame:
    """Hourly NO2 and ERA5 meteorology at London Marylebone Road, Jan-Aug 2020."""
    return _read("my1")


def load_scm() -> pd.DataFrame:
    """Monthly observed and deweathered NO2 panel for 104 UK sites, 2016-2021."""
    return _read("scm")


def load_my1_pm25() -> pd.DataFrame:
    """Hourly PM2.5 and meteorology at London MY1, Jan-Aug 2020."""
    return _read("my1_pm25")


def load_traj_my1() -> pd.DataFrame:
    """6-hourly HYSPLIT 72-hour back-trajectory features arriving at MY1, Jan-Aug 2020."""
    return _read("traj_my1")


def example_traj_dir() -> Path:
    """Directory containing a two-day sample of raw HYSPLIT ``tdump`` files."""
    return Path(str(files("normet.data").joinpath("traj")))
