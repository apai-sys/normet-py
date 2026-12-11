"""European Environment Agency (EEA) Parquet download and station-discovery adapter."""

from __future__ import annotations

import io
import json as _json
import re
from collections.abc import Iterable
from typing import Any

import pandas as pd

from ..utils._lazy import require
from ..utils.logging import get_logger
from ._http import request_with_retry

log = get_logger(__name__)
__all__ = ["EEA_POLLUTANT_CODES", "fetch_eea_data", "list_eea_stations", "fetch_eea_station"]

EEA_POLLUTANT_CODES = {"PM2.5": 6001, "PM10": 5, "NO2": 8, "O3": 7, "SO2": 1, "CO": 10}
_STATION_POLLUTANT_CODES: dict[str, int] = {**EEA_POLLUTANT_CODES, "NO": 20, "NOXasNO2": 9}
_NOTATION_BY_CODE = {code: name for name, code in _STATION_POLLUTANT_CODES.items()}
_MISSING_BULK, _MISSING_BLOB = -99.0, -999.0
_DOWNLOAD_API = "https://eeadmz1-downloads-api-appservice.azurewebsites.net/ParquetFile/dynamic"
_DATASET = 1
_STATIONS_MAP = (
    "https://air.discomap.eea.europa.eu/arcgis/rest/services/AirQuality/"
    "AirQualityDownloadServiceEUMonitoringStations/MapServer/0/query"
)
_ARCGIS_PAGE = 2000
_BLOB_LINE = re.compile(r'href="([^"]+\.parquet)"[^>]*>([^<]*)</a>[^()]*\((\d{4})\s*-\s*(\d{4})\)')
_NOTATION_BY_ANCHOR = {
    "pm2.5": "PM2.5",
    "pm10": "PM10",
    "no2": "NO2",
    "no": "NO",
    "nox as no2": "NOXasNO2",
    "o3": "O3",
    "so2": "SO2",
    "co": "CO",
}
_TIDY_COLS = ["date", "site", "country", "pollutant", "value", "unit", "aggregation", "validity"]


def _month_windows(year_from: int, year_to: int) -> list[tuple[str, str]]:
    starts = pd.date_range(f"{int(year_from):04d}-01-01", f"{int(year_to):04d}-12-01", freq="MS")
    return [
        (
            s.strftime("%Y-%m-%dT00:00:00"),
            (s + pd.offsets.MonthEnd(1)).strftime("%Y-%m-%dT23:59:59"),
        )
        for s in starts
    ]


def _resolve_pollutant_notation(
    pollutant: str | int,
    *,
    codes: dict[str, int] = EEA_POLLUTANT_CODES,
    aliases: dict[str, str] | None = None,
) -> str:
    if isinstance(pollutant, int) and not isinstance(pollutant, bool):
        notation = {code: name for name, code in codes.items()}.get(pollutant)
    else:
        key = " ".join(str(pollutant).lower().split())
        notation = {name.lower(): name for name in codes}.get(key) or (aliases or {}).get(key)
    if notation is None:
        raise ValueError(f"Unknown pollutant '{pollutant}'. Known: {', '.join(codes)}")
    return notation


def _tidy(raw: pd.DataFrame, country: str) -> pd.DataFrame:
    values = pd.to_numeric(raw["Value"], errors="coerce").astype(float)
    return pd.DataFrame(
        {
            "date": pd.to_datetime(raw["Start"], utc=True, errors="coerce"),
            "site": raw["Samplingpoint"].astype(str),
            "country": country.upper(),
            "pollutant": pd.to_numeric(raw["Pollutant"])
            .astype(int)
            .map(lambda c: _NOTATION_BY_CODE.get(c, str(c))),
            "value": values.mask(values.isin((_MISSING_BULK, _MISSING_BLOB))),
            "unit": raw["Unit"].astype(str),
            "aggregation": raw["AggType"].astype(str),
            "validity": pd.to_numeric(raw["Validity"], errors="coerce").astype("Int64"),
        }
    )


def fetch_eea_data(
    *,
    country: str,
    pollutant: str | int,
    year_from: int,
    year_to: int,
    station: str | None = None,
    source: str = "All",
    keep_columns: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Fetch country-level hourly measurements from the EEA Parquet download service."""
    notation = _resolve_pollutant_notation(pollutant)
    windows = _month_windows(year_from, year_to)
    log.info(
        "Querying the EEA download service for %s %s %d-%d (%d monthly request(s))",
        country,
        notation,
        year_from,
        year_to,
        len(windows),
    )
    require("pyarrow", hint="pip install 'normet[data]' -- the EEA service answers in Parquet")

    frames: list[pd.DataFrame] = []
    for t0, t1 in windows:
        body: dict[str, Any] = {
            "countries": [country.upper()],
            "cities": [],
            "pollutants": [notation],
            "dataset": _DATASET,
            "dateTimeStart": t0,
            "dateTimeEnd": t1,
            "compress": False,
        }
        if source and source.upper() != "ALL":
            body["source"] = source
        resp = request_with_retry(_DOWNLOAD_API, json=body, timeout=300.0, source="EEA")
        if resp.content and resp.content.startswith(b"PAR1"):
            raw = pd.read_parquet(io.BytesIO(resp.content))
            if not raw.empty:
                frames.append(_tidy(raw, country))
    if not frames:
        log.warning("EEA returned no rows for %s %s %d-%d.", country, notation, year_from, year_to)
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    if station:
        df = df[df["site"].str.contains(str(station), case=False, regex=False)]
    df = df.sort_values(["site", "date"])
    cols = list(keep_columns) if keep_columns else [c for c in _TIDY_COLS if c in df.columns]
    return df[cols].reset_index(drop=True)


def _notation_for_anchor(text: str) -> str | None:
    return _NOTATION_BY_ANCHOR.get(" ".join(text.lower().split()))


def _list_features(country: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    offset = 0
    while True:
        params = {
            "where": f"CountryCode='{country.upper()}'",
            "outFields": "*",
            "f": "geojson",
            "outSR": "4326",
            "resultOffset": offset,
            "resultRecordCount": _ARCGIS_PAGE,
        }
        feats = (
            _json.loads(
                request_with_retry(
                    _STATIONS_MAP, params=params, timeout=120.0, source="EEA:stations"
                ).text
            ).get("features")
            or []
        )
        rows.extend(feats)
        offset += len(feats)
        if len(feats) < _ARCGIS_PAGE:
            break
    return rows


def _parse_feature(f: dict[str, Any], country: str) -> dict[str, Any] | None:
    a = f.get("properties") or f.get("attributes") or {}
    code = a.get("AirQualityStationEoICode") or a.get("AirQualityStation") or ""
    if not code:
        return None
    g = f.get("geometry") or {}
    lon, lat = g["coordinates"][:2] if "coordinates" in g else (g.get("x"), g.get("y"))
    if lat is None or lon is None:
        return None
    pollutants: dict[str, str] = {}
    years: dict[str, tuple[int, int]] = {}
    for m in _BLOB_LINE.finditer(a.get("PopupInfo") or ""):
        norm = _notation_for_anchor(m.group(2))
        if norm and norm not in pollutants:
            pollutants[norm], years[norm] = m.group(1), (int(m.group(3)), int(m.group(4)))
    return {
        "site": a.get("AQStationName") or str(code),
        "code": str(code),
        "site_type": "",
        "country": country.upper(),
        "lat": float(lat),
        "lon": float(lon),
        "pollutants": pollutants,
        "years": years,
    }


def list_eea_stations(*, country: str, pollutants: Iterable[str] | None = None) -> pd.DataFrame:
    """List EEA stations for ``country`` from the ArcGIS map service."""
    pol_list = list(pollutants) if pollutants else []
    rows = []
    for f in _list_features(country):
        p = _parse_feature(f, country)
        if p is None:
            continue
        have = [k for k in pol_list if k in p["pollutants"]]
        if pol_list and not have:
            continue
        rows.append(
            {
                "site": p["site"],
                "code": p["code"],
                "site_type": p["site_type"],
                "country": p["country"],
                "pollutants": ", ".join(have) if have else "see links",
                "n": len(have) if have else len(p["pollutants"]),
                "from": "",
                "to": "",
                "lat": p["lat"],
                "lon": p["lon"],
                "links": _json.dumps(
                    {
                        k: {"url": u, "from": p["years"][k][0], "to": p["years"][k][1]}
                        for k, u in p["pollutants"].items()
                    }
                ),
            }
        )
    df = pd.DataFrame(rows)
    return (
        df.sort_values(["n", "site"], ascending=[False, True]).reset_index(drop=True)
        if not df.empty
        else df
    )


def fetch_eea_station(*, station: str, country: str, pollutant: str | int) -> pd.DataFrame:
    """Download one EEA station's full Parquet history for a single pollutant."""
    notation = _resolve_pollutant_notation(
        pollutant, codes=_STATION_POLLUTANT_CODES, aliases=_NOTATION_BY_ANCHOR
    )
    site_name, links, lat, lon = "", {}, None, None
    for f in _list_features(country):
        p = _parse_feature(f, country)
        if p is not None and p["code"].upper() == str(station).upper():
            site_name, links, lat, lon = p["site"], p["pollutants"], p["lat"], p["lon"]
            break
    if not links:
        raise RuntimeError(f"No EEA station {station!r} found for country {country!r}.")
    if (url := links.get(notation)) is None:
        raise RuntimeError(
            f"EEA station {station} ({site_name}) reports no {notation} blob. Its pollutants: {', '.join(links) or 'none'}."
        )
    resp = request_with_retry(url, timeout=300.0, source="EEA:blob")
    require("pyarrow", hint="pip install 'normet[data]' -- the EEA service answers in Parquet")
    raw = pd.read_parquet(io.BytesIO(resp.content))
    if raw.empty:
        return pd.DataFrame()
    df = _tidy(raw, country)
    df = df[df["pollutant"] == notation].copy()
    df["site"], df["lat"], df["lon"] = site_name or str(station), lat, lon
    return df[[*_TIDY_COLS, "lat", "lon"]].reset_index(drop=True)
