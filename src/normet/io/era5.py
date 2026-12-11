"""ERA5 single-point timeseries adapter via Copernicus CDS (``cdsapi``)."""

from __future__ import annotations

import hashlib
import tempfile
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from ..utils._lazy import require
from ..utils.logging import get_logger

log = get_logger(__name__)
__all__ = ["ERA5_AQ_VARIABLES_DEFAULT", "fetch_era5_timeseries"]

ERA5_AQ_VARIABLES_DEFAULT: list[str] = [
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "2m_temperature",
    "2m_dewpoint_temperature",
    "surface_pressure",
    "boundary_layer_height",
    "total_cloud_cover",
    "total_precipitation",
    "surface_solar_radiation_downwards",
]


def _coerce_sites(
    sites: pd.DataFrame | Mapping[str, tuple[float, float]] | Sequence[Mapping[str, Any]],
    *,
    site_col: str = "site",
    lat_col: str = "lat",
    lon_col: str = "lon",
) -> pd.DataFrame:
    if isinstance(sites, pd.DataFrame):
        if missing := [c for c in (site_col, lat_col, lon_col) if c not in sites.columns]:
            raise ValueError(f"sites DataFrame missing columns: {missing}")
        return sites[[site_col, lat_col, lon_col]].copy()
    if isinstance(sites, Mapping):
        return pd.DataFrame(
            [
                {site_col: name, lat_col: float(la), lon_col: float(lo)}
                for name, (la, lo) in sites.items()
            ]
        )
    if isinstance(sites, Sequence):
        return pd.DataFrame(list(sites))
    raise TypeError(f"Unsupported sites type: {type(sites).__name__}")


def fetch_era5_timeseries(
    *,
    sites: pd.DataFrame | Mapping[str, tuple[float, float]],
    date_from: str | pd.Timestamp,
    date_to: str | pd.Timestamp,
    variables: Sequence[str] | None = None,
    cache_dir: str | Path | None = None,
    site_col: str = "site",
    lat_col: str = "lat",
    lon_col: str = "lon",
    date_col: str = "date",
    cds_url: str | None = None,
    cds_key: str | None = None,
) -> pd.DataFrame:
    """Query Copernicus CDS single-point ERA5 time-series into a tidy long DataFrame."""
    cdsapi = require("cdsapi", hint="pip install cdsapi")
    sites_df = _coerce_sites(sites, site_col=site_col, lat_col=lat_col, lon_col=lon_col)
    d_from, d_to = (
        pd.to_datetime(date_from).strftime("%Y-%m-%d"),
        pd.to_datetime(date_to).strftime("%Y-%m-%d"),
    )
    cds_vars = list(variables or ERA5_AQ_VARIABLES_DEFAULT)
    cache_path = Path(cache_dir) if cache_dir else None
    if cache_path:
        cache_path.mkdir(parents=True, exist_ok=True)
    client, results = None, []

    for _, row in sites_df.iterrows():
        s_name, s_lat, s_lon = str(row[site_col]), float(row[lat_col]), float(row[lon_col])
        site_target = None
        if cache_path:
            key = hashlib.sha1(
                f"{s_lat:.6f}|{s_lon:.6f}|{','.join(sorted(map(str, cds_vars)))}".encode()
            ).hexdigest()[:10]
            site_target = cache_path / f"era5_timeseries_{s_name}_{d_from}_{d_to}_{key}.csv"
        if site_target and site_target.exists():
            log.info("Reusing cached ERA5 timeseries CSV for site %s: %s", s_name, site_target)
            df_site = pd.read_csv(site_target)
        else:
            if client is None:
                client = (
                    cdsapi.Client(url=cds_url, key=cds_key)
                    if (cds_url or cds_key)
                    else cdsapi.Client()
                )
            req = {
                "variable": cds_vars,
                "location": {"longitude": s_lon, "latitude": s_lat},
                "date": [f"{d_from}/{d_to}"],
                "data_format": "csv",
            }
            log.info(
                "Submitting CDS point timeseries request for site %s (lat=%f, lon=%f)",
                s_name,
                s_lat,
                s_lon,
            )
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_zip = str(Path(tmpdir) / "era5.zip")
                client.retrieve("reanalysis-era5-single-levels-timeseries", req, tmp_zip)
                if zipfile.is_zipfile(tmp_zip):
                    with zipfile.ZipFile(tmp_zip) as zf:
                        members = zf.namelist()
                        csv_members = [n for n in members if n.lower().endswith(".csv")]
                        if not csv_members and len(members) != 1:
                            raise RuntimeError(
                                f"CDS response zip has no single CSV member: {members}"
                            )
                        with zf.open(csv_members[0] if csv_members else members[0]) as f:
                            df_site = pd.read_csv(f)
                else:
                    df_site = pd.read_csv(tmp_zip)
            if site_target:
                df_site.to_csv(site_target, index=False)

        col_map = {
            "date": date_col,
            "time": date_col,
            "timestamp": date_col,
            "valid_time": date_col,
            "lat": lat_col,
            "latitude": lat_col,
            "lon": lon_col,
            "longitude": lon_col,
        }
        df_site = df_site.rename(
            columns={c: col_map[c.lower()] for c in df_site.columns if c.lower() in col_map}
        )
        df_site[site_col] = s_name
        if lat_col not in df_site.columns:
            df_site[lat_col] = s_lat
        if lon_col not in df_site.columns:
            df_site[lon_col] = s_lon
        if date_col in df_site.columns:
            df_site[date_col] = pd.to_datetime(df_site[date_col])
        meta_cols = [site_col, date_col, lat_col, lon_col]
        results.append(df_site[meta_cols + [c for c in df_site.columns if c not in meta_cols]])

    if not results:
        return pd.DataFrame()
    df_all = pd.concat(results, ignore_index=True)
    sort_cols = [c for c in (site_col, date_col) if c in df_all.columns]
    return df_all.sort_values(sort_cols).reset_index(drop=True) if sort_cols else df_all
