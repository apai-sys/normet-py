"""Column-name classifiers for meteorological variables and pollutants."""

from __future__ import annotations

__all__ = ["MET_NAMES", "POLLUTANTS", "is_met", "is_pollutant"]

MET_NAMES: frozenset[str] = frozenset(
    {
        "ws",
        "wd",
        "u10",
        "v10",
        "ws10",
        "wd10",
        "wspd",
        "wdir",
        "wspm",
        "wind_speed",
        "windspeed",
        "wind_speed_10m",
        "wind_dir",
        "winddir",
        "wind_direction",
        "wind_direction_10m",
        "t2m",
        "temp",
        "temperature",
        "temperature_2m",
        "air_temp",
        "air_temperature",
        "d2m",
        "dewp",
        "dewpoint",
        "dew_point",
        "dew_point_2m",
        "rh",
        "rh2m",
        "humidity",
        "relative_humidity",
        "relative_humidity_2m",
        "blh",
        "pblh",
        "boundary_layer_height",
        "mixdepth",
        "sp",
        "msl",
        "slp",
        "pres",
        "pressure",
        "surface_pressure",
        "atmos_pres",
        "ssr",
        "ssrd",
        "srad",
        "solar",
        "shortwave_radiation",
        "tcc",
        "cloud",
        "cloud_cover",
        "ceil_hgt",
        "visibility",
        "tp",
        "rain",
        "rainfall",
        "precip",
        "precipitation",
    }
)
POLLUTANTS: frozenset[str] = frozenset(
    {
        "PM2.5",
        "PM25",
        "PM2_5",
        "PM10",
        "NO2",
        "NO",
        "NOX",
        "NOXASNO2",
        "O3",
        "SO2",
        "CO",
        "NH3",
        "BC",
        "OX",
    }
)
_MET_SUFFIXES = ("_era5",)
_POLLUTANT_SUFFIXES = ("_obs", "_observed", "_dw", "_conc", "_ugm3", "_ug_m3", "_ppb", "_ppm")


def _stem(name: str, suffixes: tuple[str, ...]) -> str:
    for suffix in suffixes:
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def is_met(column: str) -> bool:
    """Return True if *column* is named like a meteorological variable."""
    return _stem(str(column).lower(), _MET_SUFFIXES) in MET_NAMES


def is_pollutant(column: str) -> bool:
    """Return True if *column* is named like a pollutant."""
    return _stem(str(column).lower(), _POLLUTANT_SUFFIXES).upper() in POLLUTANTS
