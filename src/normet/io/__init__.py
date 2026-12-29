"""I/O adapters: data sources, table time-series reader, and HYSPLIT trajectories."""

from .eea import EEA_POLLUTANT_CODES, fetch_eea_data
from .era5 import ERA5_AQ_VARIABLES_DEFAULT, fetch_era5_timeseries
from .era5_synoptic import (
    ERA5_SYNOPTIC_LEVELS_DEFAULT,
    build_exogenous_synoptic_schema,
    fetch_era5_synoptic,
    parse_era5_synoptic_dataset,
)
from .gdas import ARL_GDAS1_BASE_URL, fetch_gdas1, gdas1_filenames
from .openaq import fetch_openaq_measurements, openaq_locations, openaq_sensors
from .openmeteo import (
    OPENMETEO_HOURLY_DEFAULT,
    OPENMETEO_VINTAGE_DEFAULT,
    fetch_openmeteo_timeseries,
    fetch_openmeteo_vintage_forecasts,
)
from .profilers import align_profiler_to_station, read_blh_profiler
from .tables import (
    TABLE_SUFFIXES,
    clock_to_utc,
    find_dates,
    on_clock,
    parse_dates,
    read_table,
    read_time_series,
    utc_to_clock,
)
from .trajectory import (
    ALL_DIAGNOSTICS,
    TRAJ_QC_SUFFIXES,
    build_trajectory_features,
    is_trajectory_qc_column,
    join_trajectory_features,
    load_source_regions,
    read_trajectory_endpoints,
    read_trajectory_tdump,
    run_back_trajectories,
    trajectory_endpoint_weights,
    trajectory_features,
)
from .ukaq import UKAQ_SOURCES, fetch_ukaq_measurements, list_ukaq_stations

__all__ = [
    "TABLE_SUFFIXES",
    "read_table",
    "read_time_series",
    "find_dates",
    "parse_dates",
    "on_clock",
    "clock_to_utc",
    "utc_to_clock",
    "fetch_openaq_measurements",
    "openaq_locations",
    "openaq_sensors",
    "fetch_era5_timeseries",
    "ERA5_AQ_VARIABLES_DEFAULT",
    "fetch_openmeteo_timeseries",
    "fetch_openmeteo_vintage_forecasts",
    "OPENMETEO_HOURLY_DEFAULT",
    "OPENMETEO_VINTAGE_DEFAULT",
    "EEA_POLLUTANT_CODES",
    "fetch_eea_data",
    "UKAQ_SOURCES",
    "fetch_ukaq_measurements",
    "list_ukaq_stations",
    "read_trajectory_tdump",
    "read_trajectory_endpoints",
    "trajectory_endpoint_weights",
    "trajectory_features",
    "build_trajectory_features",
    "join_trajectory_features",
    "run_back_trajectories",
    "load_source_regions",
    "is_trajectory_qc_column",
    "TRAJ_QC_SUFFIXES",
    "ALL_DIAGNOSTICS",
    "ARL_GDAS1_BASE_URL",
    "gdas1_filenames",
    "fetch_gdas1",
    "ERA5_SYNOPTIC_LEVELS_DEFAULT",
    "fetch_era5_synoptic",
    "parse_era5_synoptic_dataset",
    "build_exogenous_synoptic_schema",
    "read_blh_profiler",
    "align_profiler_to_station",
]
