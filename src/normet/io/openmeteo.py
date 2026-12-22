"""Open-Meteo keyless ERA5-derived archive & operational Previous-Runs vintage meteorology adapters."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from ..utils.logging import get_logger
from ._http import request_with_retry

log = get_logger(__name__)
__all__ = [
    "OPENMETEO_HOURLY_DEFAULT",
    "OPENMETEO_VINTAGE_DEFAULT",
    "fetch_openmeteo_timeseries",
    "fetch_openmeteo_vintage_forecasts",
]

_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
_PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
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
# Verified operational forecast variables populated in Open-Meteo Previous-Runs
# (boundary_layer_height is excluded by default because Previous-Runs returns nulls for it).
OPENMETEO_VINTAGE_DEFAULT: dict[str, str] = {
    k: v for k, v in OPENMETEO_HOURLY_DEFAULT.items() if k != "boundary_layer_height"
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


def fetch_openmeteo_vintage_forecasts(
    *,
    sites: pd.DataFrame | Mapping[str, tuple[float, float]],
    date_from: str | pd.Timestamp,
    date_to: str | pd.Timestamp,
    lead_days: Sequence[int] = (1, 2),
    model: str | None = None,
    variables: Sequence[str] | None = None,
    availability_lag_hours: float = 6.0,
    era5_units: bool = True,
    drop_missing_vars: bool = True,
    site_col: str = "site",
    lat_col: str = "lat",
    lon_col: str = "lon",
    timeout: float = 60.0,
) -> pd.DataFrame:
    """Fetch archived operational NWP forecasts from Open-Meteo Previous-Runs as a vintage table.

    Returns a DataFrame directly accepted by :class:`normet.foundation.VintageForecastTable`
    with columns ``site``, ``lat``, ``lon``, ``issue_time``, ``available_time``,
    ``valid_time``, ``lead_hours``, ``member``, ``weather_source='operational_forecast'``,
    and meteorological covariates.

    Notes
    -----
    Open-Meteo's Previous-Runs archive covers operational forecast runs starting
    in early 2024 (it cannot be paired with earlier years such as 2020 ``my1.csv.gz``).
    Because Previous-Runs indexes daily run offsets (``*_previous_day{d}``) rather
    than exact bulletin dissemination seconds, ``issue_time`` is reconstructed as
    ``valid_time - 24 h * d``, the offset at which Open-Meteo defines
    ``*_previous_day{d}``, and ``available_time`` adds a conservative
    ``availability_lag_hours`` delay (default ``6.0`` h).

    With the default delay, ``lead_days=1`` is known at an origin only for the first
    18 h after it. A complete 24 h window therefore also needs ``lead_days=2``: keep
    both (the default) and :class:`~normet.foundation.VintageForecastTable` takes the
    freshest forecast that had arrived for each hour.
    """
    leads = sorted({int(d) for d in lead_days})
    if not leads or any(d < 1 or d > 5 for d in leads):
        raise ValueError(f"`lead_days` must contain integers in [1, 5], got {list(lead_days)!r}")
    lag_h = float(availability_lag_hours)
    if not np.isfinite(lag_h) or lag_h < 0.0:
        raise ValueError(
            f"`availability_lag_hours` must be finite and >= 0, got {availability_lag_hours!r}"
        )

    fields = (
        list(dict.fromkeys(str(v) for v in variables))
        if variables is not None
        else list(OPENMETEO_VINTAGE_DEFAULT)
    )
    if not fields:
        raise ValueError("`variables` must be non-empty")

    start, end = (
        pd.to_datetime(date_from).strftime("%Y-%m-%d"),
        pd.to_datetime(date_to).strftime("%Y-%m-%d"),
    )
    hourly_keys = [f"{f}_previous_day{d}" for d in leads for f in fields]
    member_label = str(model).strip() if (model is not None and str(model).strip()) else "det"

    frames: list[pd.DataFrame] = []
    for name, lat, lon in _coerce_sites(sites, site_col, lat_col, lon_col):
        log.info(
            "Open-Meteo Previous-Runs: fetching %s (%.4f, %.4f) %s → %s leads=%s model=%s",
            name,
            lat,
            lon,
            start,
            end,
            leads,
            member_label,
        )
        params: dict[str, str | float] = {
            "latitude": lat,
            "longitude": lon,
            "start_date": start,
            "end_date": end,
            "hourly": ",".join(hourly_keys),
            "wind_speed_unit": "ms",
            "timezone": "UTC",
        }
        if model is not None and str(model).strip():
            params["models"] = str(model).strip()
        payload = request_with_retry(_PREVIOUS_RUNS_URL, params=params, timeout=timeout).json()
        hourly = payload.get("hourly") or {}
        raw_times = hourly.get("time")
        if not raw_times:
            log.warning("Open-Meteo Previous-Runs returned no data for site %s", name)
            continue

        valid_times = pd.to_datetime(raw_times)
        n_t = len(valid_times)
        for d in leads:
            issue_times = valid_times - pd.Timedelta(hours=24 * int(d))
            avail_times = issue_times + pd.Timedelta(hours=lag_h)
            lead_hrs = (valid_times - issue_times).total_seconds().to_numpy(dtype=float) / 3600.0
            met_data: dict[str, np.ndarray] = {}
            for f in fields:
                key = f"{f}_previous_day{d}"
                out_col = OPENMETEO_HOURLY_DEFAULT.get(f, f)
                raw_vals = hourly.get(key)
                if raw_vals is None:
                    met_data[out_col] = np.full(n_t, np.nan, dtype=float)
                else:
                    met_data[out_col] = np.asarray(
                        [np.nan if v is None else float(v) for v in raw_vals], dtype=float
                    )
            block = pd.DataFrame(met_data)
            if era5_units:
                block = _to_era5_units(block)
            block.insert(0, "weather_source", "operational_forecast")
            block.insert(0, "member", member_label)
            block.insert(0, "lead_hours", lead_hrs)
            block.insert(0, "valid_time", valid_times)
            block.insert(0, "available_time", avail_times)
            block.insert(0, "issue_time", issue_times)
            block.insert(0, "lon", float(lon))
            block.insert(0, "lat", float(lat))
            block.insert(0, "site", str(name))
            frames.append(block)

    if not frames:
        raise RuntimeError("Open-Meteo Previous-Runs returned no data for any site.")

    out = (
        pd.concat(frames, ignore_index=True)
        .sort_values(["site", "available_time", "issue_time", "valid_time"], kind="mergesort")
        .reset_index(drop=True)
    )

    reserved = {
        "site",
        "lat",
        "lon",
        "issue_time",
        "available_time",
        "valid_time",
        "lead_hours",
        "member",
        "weather_source",
    }
    cov_cols = [c for c in out.columns if c not in reserved]
    dropped: list[str] = [c for c in cov_cols if bool(out[c].isna().all())]
    if dropped:
        if drop_missing_vars:
            warnings.warn(
                f"Open-Meteo Previous-Runs returned all-NaN values for {dropped}; "
                "dropping them from the vintage table (pass drop_missing_vars=False to retain).",
                UserWarning,
                stacklevel=2,
            )
            out = out.drop(columns=dropped)
        else:
            log.warning("Open-Meteo Previous-Runs returned all-NaN values for %s", dropped)

    remaining_covs = [c for c in out.columns if c not in reserved]
    if not remaining_covs:
        raise RuntimeError(
            f"All requested Open-Meteo Previous-Runs variables were all-NaN ({dropped}); "
            "check date range (>= 2024) and model variable availability."
        )

    out.attrs["vintage_reconstruction"] = "openmeteo_previous_runs"
    out.attrs["availability_lag_hours"] = lag_h
    out.attrs["lead_days"] = tuple(leads)
    out.attrs["model"] = member_label
    out.attrs["era5_units"] = bool(era5_units)
    out.attrs["dropped_missing_vars"] = tuple(dropped)
    return out
