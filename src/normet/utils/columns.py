"""What a column's name says it holds: meteorology, a pollutant, or neither.

The macOS app, the window and the assistant's readings preselect predictors and
targets from these names, so a name is added here once and all three know it.
Names are matched whole and without regard to case: a fragment match reads ``co``
in ``cloud_cover`` and ``sp`` in ``species``.
"""

from __future__ import annotations

__all__ = ["MET_NAMES", "POLLUTANTS", "is_met", "is_pollutant"]

#: Meteorological column names, in lower case: ERA5 short names, the long names of
#: the Open-Meteo and CDS fields, and those common in station tables.
MET_NAMES: frozenset[str] = frozenset(
    {
        # wind
        *("ws", "wd", "u10", "v10", "ws10", "wd10", "wspd", "wdir", "wspm"),
        *("wind_speed", "windspeed", "wind_speed_10m"),
        *("wind_dir", "winddir", "wind_direction", "wind_direction_10m"),
        # temperature and humidity
        *("t2m", "temp", "temperature", "temperature_2m", "air_temp", "air_temperature"),
        *("d2m", "dewp", "dewpoint", "dew_point", "dew_point_2m"),
        *("rh", "rh2m", "humidity", "relative_humidity", "relative_humidity_2m"),
        # boundary layer and pressure
        *("blh", "pblh", "boundary_layer_height", "mixdepth"),
        *("sp", "msl", "slp", "pres", "pressure", "surface_pressure", "atmos_pres"),
        # sky and rain
        *("ssr", "ssrd", "srad", "solar", "shortwave_radiation"),
        *("tcc", "cloud", "cloud_cover", "ceil_hgt", "visibility"),
        *("tp", "rain", "rainfall", "precip", "precipitation"),
    }
)

#: Pollutant column names, in upper case.
POLLUTANTS: frozenset[str] = frozenset(
    {
        *("PM2.5", "PM25", "PM2_5", "PM10", "NO2", "NO", "NOX", "NOXASNO2"),
        *("O3", "SO2", "CO", "NH3", "BC", "OX"),
    }
)

#: Endings that say where a series came from or what unit it is in, not what it is.
_MET_SUFFIXES = ("_era5",)
_POLLUTANT_SUFFIXES = ("_obs", "_observed", "_dw", "_conc", "_ugm3", "_ug_m3", "_ppb", "_ppm")


def _stem(name: str, suffixes: tuple[str, ...]) -> str:
    for suffix in suffixes:
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def is_met(column: str) -> bool:
    """Whether *column* is named like a meteorological variable.

    Examples
    --------
    >>> is_met("atmos_pres"), is_met("temp_era5"), is_met("species")
    (True, True, False)
    """
    return _stem(str(column).lower(), _MET_SUFFIXES) in MET_NAMES


def is_pollutant(column: str) -> bool:
    """Whether *column* is named like a pollutant.

    Examples
    --------
    >>> is_pollutant("PM2.5"), is_pollutant("NO2_obs"), is_pollutant("count")
    (True, True, False)
    """
    return _stem(str(column).lower(), _POLLUTANT_SUFFIXES).upper() in POLLUTANTS
