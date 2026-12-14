"""Open-Meteo keyless ERA5-derived hourly meteorology adapter."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from ..utils.logging import get_logger
from ._http import request_with_retry

log = get_logger(__name__)
__all__ = ["OPENMETEO_HOURLY_DEFAULT", "fetch_openmeteo_timeseries"]

_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPENMETEO_HOURLY_DEFAULT: dict[str, str] = {
    "temperature_2m": "t2m",
    "dew_point_2m": "d2m",
    "relative_humidity_2m": "rh2m",
    "surface_pressure": "sp",
    "cloud_cover": "tcc",
    "precipitation": "tp",
    "shortwave_radiation": "ssrd",
    "wind_speed_10m": "ws",
    "wind_direction_10m": "wd",
    "boundary_layer_height": "blh",
}


def _to_era5_units(df: pd.DataFrame) -> pd.DataFrame:
    for col, scale, offset in (
        ("t2m", 1.0, 273.15),
        ("d2m", 1.0, 273.15),
        ("sp", 100.0, 0.0),
        ("tcc", 0.01, 0.0),
        ("tp", 0.001, 0.0),
        ("ssrd", 3600.0, 0.0),
    ):
        if col in df:
            df[col] = df[col] * scale + offset
    if "ws" in df and "wd" in df:
        from ..utils.featureeng import wind_to_uv

        df["u10"], df["v10"] = wind_to_uv(df["ws"], df["wd"])
    return df


def _coerce_sites(
    sites: pd.DataFrame | Mapping[str, tuple[float, float]],
    site_col: str,
    lat_col: str,
    lon_col: str,
) -> list[tuple[str, float, float]]:
    if isinstance(sites, Mapping):
        return [(str(name), float(lat), float(lon)) for name, (lat, lon) in sites.items()]
    if missing := [c for c in (site_col, lat_col, lon_col) if c not in sites.columns]:
        raise ValueError(f"`sites` DataFrame is missing columns: {missing}")
    return [
        (str(r[site_col]), float(r[lat_col]), float(r[lon_col]))
        for _, r in sites.drop_duplicates(subset=[site_col]).iterrows()
    ]


def fetch_openmeteo_timeseries(
    *,
    sites: pd.DataFrame | Mapping[str, tuple[float, float]],
    date_from: str | pd.Timestamp,
    date_to: str | pd.Timestamp,
    variables: Sequence[str] | None = None,
    site_col: str = "site",
    lat_col: str = "lat",
    lon_col: str = "lon",
    timeout: float = 60.0,
) -> pd.DataFrame:
    """Fetch hourly ERA5-derived meteorology from Open-Meteo in ERA5 units."""
    fields = list(variables) if variables is not None else list(OPENMETEO_HOURLY_DEFAULT)
    start, end = (
        pd.to_datetime(date_from).strftime("%Y-%m-%d"),
        pd.to_datetime(date_to).strftime("%Y-%m-%d"),
    )
    frames: list[pd.DataFrame] = []
    for name, lat, lon in _coerce_sites(sites, site_col, lat_col, lon_col):
        log.info("Open-Meteo: fetching %s (%.4f, %.4f) %s → %s", name, lat, lon, start, end)
        payload = request_with_retry(
            _ARCHIVE_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "start_date": start,
                "end_date": end,
                "hourly": ",".join(fields),
                "wind_speed_unit": "ms",
                "timezone": "UTC",
            },
            timeout=timeout,
        ).json()
        hourly = payload.get("hourly") or {}
        if not hourly.get("time"):
            log.warning("Open-Meteo returned no data for site %s", name)
            continue
        n_t = len(hourly["time"])
        df = _to_era5_units(
            pd.DataFrame(
                {
                    "date": pd.to_datetime(hourly["time"]),
                    **{
                        OPENMETEO_HOURLY_DEFAULT.get(f, f): np.asarray(
                            hourly.get(f, [np.nan] * n_t), dtype=float
                        )
                        for f in fields
                    },
                }
            )
        )
        df.insert(0, "site", name)
        df["lat"], df["lon"] = lat, lon
        frames.append(df)
    if not frames:
        raise RuntimeError("Open-Meteo returned no data for any site.")
    return pd.concat(frames, ignore_index=True).sort_values(["site", "date"]).reset_index(drop=True)
