"""Hourly ERA5 pressure-level weather and clear-sky radiation at station locations."""

from __future__ import annotations

import tempfile
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..core.dataset import _utc
from ..core.exceptions import ConfigError, DataError
from ..core.specs import CausalMetSchema
from ..utils._lazy import require
from .era5 import _coerce_sites

__all__ = [
    "ERA5_SYNOPTIC_LEVELS_DEFAULT",
    "fetch_era5_synoptic",
    "parse_era5_synoptic_dataset",
    "build_exogenous_synoptic_schema",
]

ERA5_SYNOPTIC_LEVELS_DEFAULT = (500, 850)
_PRESSURE = {
    "z": "geopotential",
    "u": "u_component_of_wind",
    "v": "v_component_of_wind",
    "w": "vertical_velocity",
}
_CLEAR_SKY = "surface_solar_radiation_downward_clear_sky"
_G0 = 9.80665  # standard gravity, m s-2
_OUTPUT_UNITS = {
    "z": {"m", "gpm"},
    "u": {"ms-1", "m/s"},
    "v": {"ms-1", "m/s"},
    "w": {"pas-1", "pa/s"},
    "ssrdc": {"wm-2", "w/m2"},
}


def _levels(levels: Sequence[int]) -> tuple[int, ...]:
    result = tuple(levels)
    if (
        not result
        or any(type(p) is not int or p not in ERA5_SYNOPTIC_LEVELS_DEFAULT for p in result)
        or len(set(result)) != len(result)
    ):
        raise ConfigError("levels must be a non-empty, unique subset of (500, 850) in hPa.")
    return result


def build_exogenous_synoptic_schema(
    *,
    levels: Sequence[int] = ERA5_SYNOPTIC_LEVELS_DEFAULT,
    feedback_prone: tuple[str, ...] = ("blh",),
) -> CausalMetSchema:
    """Declare only the requested ERA5 fields as candidate instruments.

    Supply the local responses separately in the station table. Relevance
    and exclusion must be assessed for the site and pollutant of interest.
    """
    if not feedback_prone:
        raise ConfigError("At least one feedback_prone station column is required.")
    fields = tuple(f"{key}{p}" for p in _levels(levels) for key in _PRESSURE)
    return CausalMetSchema(exogenous_synoptic=(*fields, "ssrdc"), feedback_prone=feedback_prone)


def _unit(field: Any) -> str:
    return str(field.attrs.get("units", "")).lower().translate(str.maketrans("²⁻¹", "2-1", " *^"))


def _values(field: Any, time: str, key: str, seconds: float) -> np.ndarray:
    """Read exactly one time series without flattening unresolved axes."""
    if time not in field.dims or any(d != time and n != 1 for d, n in field.sizes.items()):
        raise DataError(f"{key} must contain one value per {time} at one grid point.")
    unit = _unit(field)
    if key == "z" and unit in {"m2s-2", "m2/s2"}:
        divisor = _G0
    elif key == "ssrdc" and unit in {"jm-2", "j/m2"}:
        divisor = seconds
    elif unit in _OUTPUT_UNITS[key]:
        if key == "ssrdc" and seconds != 3600:
            raise ConfigError("accumulation_seconds applies only to energy in J/m².")
        divisor = 1.0
    else:
        raise DataError(f"Missing or unsupported {key} units {field.attrs.get('units')!r}.")
    data = np.asarray(field.values, dtype=float).reshape(-1) / divisor
    if np.isinf(data).any():
        raise DataError(f"Infinite ERA5 values in {key}.")
    return data


def _times(ds: Any) -> tuple[str, pd.DatetimeIndex]:
    # A forecast can carry valid_time(time) alongside the earlier run time.
    # Never fall back to the run time when a validity coordinate is supplied.
    name = "valid_time" if "valid_time" in ds else "time"
    if name not in ds.coords or ds[name].ndim != 1:
        raise DataError(f"Expected a one-dimensional ERA5 {name} coordinate.")
    index = ds[name].to_index()
    if not isinstance(index, pd.DatetimeIndex):
        raise DataError("ERA5 time must be decoded to datetimes.")
    dates = _utc(index)
    if dates.empty or not dates.is_unique:
        raise DataError("ERA5 requires non-empty, unique UTC timestamps.")
    return ds[name].dims[0], dates


def _point(ds: Any, lat: float | None, lon: float | None) -> tuple[Any, tuple[float, ...]]:
    """Select a rectilinear point, accounting for 0..360 longitude grids."""
    coords = []
    for names, target in [(("latitude", "lat"), lat), (("longitude", "lon"), lon)]:
        name = next((n for n in names if n in ds.coords), None)
        if name is None:
            if target is not None:
                raise DataError(f"Missing ERA5 {names[0]} coordinate.")
            continue
        coord = ds[name]
        values = np.atleast_1d(np.asarray(coord.values, dtype=float))
        if coord.dims not in ((), (name,)) or not values.size or not np.isfinite(values).all():
            raise DataError(f"Invalid ERA5 {name} coordinate.")
        if target is None and values.size > 1:
            raise ConfigError("Specify lat and lon to select a point from a grid.")
        distance = values - (target if target is not None else 0)
        if names[0] == "longitude":
            distance = (distance + 180) % 360 - 180
            values = (values + 180) % 360 - 180
        i = int(np.argmin(np.abs(distance)))
        if np.count_nonzero(np.abs(distance) == abs(distance[i])) != 1:
            raise DataError(f"Ambiguous nearest ERA5 {name} grid point.")
        if target is not None and abs(distance[i]) > 0.125001:
            raise DataError(f"Site outside the ERA5 quarter-degree {name} grid.")
        if coord.dims:
            ds = ds.isel({name: i})
        coords.append(float(values[i]))
    if len(coords) == 1:
        raise DataError("ERA5 latitude and longitude must be supplied together.")
    return ds, tuple(coords)


def parse_era5_synoptic_dataset(
    pressure: Any,
    single: Any | None = None,
    *,
    levels: Sequence[int] = ERA5_SYNOPTIC_LEVELS_DEFAULT,
    lat: float | None = None,
    lon: float | None = None,
    accumulation_seconds: float = 3600.0,
) -> pd.DataFrame:
    """Read xarray Datasets or local NetCDF paths into a single UTC station frame.

    Pass a combined dataset or separate pressure and single-level inputs.
    The two products must cover the same instants and grid point. Give
    both coordinates for a quarter-degree grid, or omit both for point data.
    Output z is geopotential height (m), u/v are m/s, w is pressure velocity
    (Pa/s) and ssrdc is mean W/m² over the interval ending at the timestamp.
    Energy must be per interval, never a running total. The default is
    hourly ERA5 even when the series has gaps. Missing cells stay NaN.
    """
    selected = _levels(levels)
    if (
        isinstance(accumulation_seconds, bool)
        or not isinstance(accumulation_seconds, (float, int))
        or not np.isfinite(accumulation_seconds)
        or accumulation_seconds <= 0
    ):
        raise ConfigError("accumulation_seconds must be finite and positive.")
    if (lat is None) != (lon is None) or (
        lat is not None and lon is not None and not (-90 <= lat <= 90 and -180 <= lon <= 180)
    ):
        raise ConfigError("Supply both lat and lon in [-90, 90] and [-180, 180], or neither.")

    xr = require("xarray", hint="pip install xarray")
    with ExitStack() as stack:

        def dataset(source: Any) -> Any:
            if isinstance(source, xr.Dataset):
                return source
            if not isinstance(source, (str, Path)):
                raise ConfigError("Expected an xarray Dataset or local NetCDF path.")
            require("netCDF4", hint="pip install netCDF4")
            return stack.enter_context(xr.open_dataset(Path(source), engine="netcdf4"))

        pl, point = _point(dataset(pressure), lat, lon)
        sl, surface = (pl, point) if single is None else _point(dataset(single), lat, lon)
        if point != surface:
            raise DataError("ERA5 pressure and radiation grid points differ.")
        time, dates = _times(pl)
        stime, sdates = _times(sl)
        if not dates.sort_values().equals(sdates.sort_values()):
            raise DataError("ERA5 pressure and radiation UTC timestamps differ.")
        axes = [n for n in ("pressure_level", "level", "isobaricInhPa") if n in pl.coords]
        if len(axes) != 1:
            raise DataError("Expected exactly one ERA5 pressure level coordinate.")
        level = axes[0]
        if pl[level].ndim == 0:
            pl = pl.expand_dims(level)
        if pl[level].dims != (level,):
            raise DataError("Expected a one-dimensional ERA5 pressure level axis.")
        units = _unit(pl[level])
        if units not in {"", "hpa", "millibars", "mbar", "pa"}:
            raise DataError(f"Unsupported pressure units {units!r}.")
        hpa = np.asarray(pl[level].values, dtype=float) / (100 if units == "pa" else 1)
        data = {}
        for p in selected:
            indices = np.flatnonzero(hpa == p)
            if indices.size != 1:
                raise DataError(f"Expected exactly one {p} hPa level.")
            for key, long_name in _PRESSURE.items():
                name = key if key in pl.data_vars else long_name
                if name not in pl.data_vars or level not in pl[name].dims:
                    raise DataError(f"Missing ERA5 {key} on {level}.")
                field = pl[name].isel({level: int(indices[0])})
                data[f"{key}{p}"] = _values(field, time, key, accumulation_seconds)
        name = "ssrdc" if "ssrdc" in sl.data_vars else _CLEAR_SKY
        if name not in sl.data_vars:
            raise DataError("Missing clear-sky ssrdc in the ERA5 single levels.")
        radiation = _values(sl[name], stime, "ssrdc", accumulation_seconds)
        data["ssrdc"] = radiation[sdates.get_indexer(dates)]
    return pd.DataFrame(data, index=dates).sort_index().reset_index()


def fetch_era5_synoptic(
    *,
    sites: pd.DataFrame | Mapping[str, tuple[float, float]],
    date_from: str | pd.Timestamp,
    date_to: str | pd.Timestamp,
    levels: Sequence[int] = ERA5_SYNOPTIC_LEVELS_DEFAULT,
    client: Any | None = None,
) -> pd.DataFrame:
    """Fetch inclusive UTC days of hourly ERA5 from CDS, split by station and month.

    Supply a site-to-(latitude, longitude) mapping or a site/lat/lon table.
    A configured cdsapi client is created only if no client was supplied.
    The output adds site and the requested lat/lon to the parsed fields.
    """
    selected = _levels(levels)
    locations = _coerce_sites(sites)
    if (
        locations.empty
        or not locations.columns.is_unique
        or not all(isinstance(s, str) and s and s.strip() == s for s in locations.site)
        or not locations.site.is_unique
        or not locations.lat.between(-90, 90).fillna(False).all()
        or not locations.lon.between(-180, 180).fillna(False).all()
    ):
        raise ConfigError("Provide unique sites with valid lat and lon.")
    start, end = _utc([date_from, date_to])
    if start > end or start != start.normalize() or end != end.normalize():
        raise ConfigError("Expected ordered UTC dates at midnight.")
    require("xarray", hint="pip install xarray")
    require("netCDF4", hint="pip install netCDF4")
    if client is None:
        client = require("cdsapi", hint="pip install cdsapi").Client()

    days = pd.date_range(start, end, freq="D")
    results = []
    for site, lat, lon in locations.itertuples(index=False, name=None):
        # CDS regular ERA5 grid centres. A point request avoids downloading a regional cube.
        y, x = round(lat * 4) / 4, round(lon * 4) / 4
        for group in days.groupby(days.strftime("%Y-%m")).values():
            dates = pd.DatetimeIndex(group)
            year, number = dates[0].strftime("%Y-%m").split("-")
            request = {
                "product_type": ["reanalysis"],
                "year": [year],
                "month": [number],
                "day": dates.strftime("%d").tolist(),
                "time": [f"{hour:02d}:00" for hour in range(24)],
                "area": [y, x, y, x],
                "data_format": "netcdf",
                "download_format": "unarchived",
            }
            with tempfile.TemporaryDirectory() as tmp:
                pl, sl = Path(tmp) / "pressure.nc", Path(tmp) / "surface.nc"
                client.retrieve(
                    "reanalysis-era5-pressure-levels",
                    {
                        **request,
                        "variable": list(_PRESSURE.values()),
                        "pressure_level": [str(p) for p in selected],
                    },
                    str(pl),
                )
                client.retrieve(
                    "reanalysis-era5-single-levels",
                    {**request, "variable": [_CLEAR_SKY]},
                    str(sl),
                )
                frame = parse_era5_synoptic_dataset(pl, sl, levels=selected, lat=lat, lon=lon)
            expected = pd.date_range(dates[0], periods=24 * len(dates), freq="h")
            if not expected.equals(pd.DatetimeIndex(frame.date)):
                raise DataError("CDS response does not match the requested UTC hours.")
            results.append(frame.assign(site=site, lat=lat, lon=lon))
    return pd.concat(results, ignore_index=True)
