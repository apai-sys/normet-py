"""OpenAQ v3 air-quality locations, sensors, and hourly measurements adapter."""

from __future__ import annotations

import os
from collections.abc import Iterable
from typing import Any

import pandas as pd

from ..utils._time import to_datetime_coerced
from ..utils.logging import get_logger
from ._http import get_json

log = get_logger(__name__)
__all__ = ["fetch_openaq_measurements", "openaq_locations", "openaq_sensors"]

_BASE = "https://api.openaq.org/v3"
_PARAMETER_IDS: dict[str, tuple[int, ...]] = {
    "pm25": (2,),
    "pm10": (1,),
    "o3": (3, 10, 32),
    "co": (4, 8, 102),
    "no2": (5, 7, 15),
    "so2": (6, 9, 101),
}


def _resolve_parameter_ids(parameter: str | int) -> tuple[int, ...]:
    if isinstance(parameter, int):
        return (parameter,)
    if (ids := _PARAMETER_IDS.get(parameter.lower())) is not None:
        return ids
    try:
        return (int(parameter),)
    except (TypeError, ValueError) as e:
        raise ValueError(
            f"Unknown OpenAQ parameter {parameter!r}; pass a known slug ({sorted(_PARAMETER_IDS)}) or a numeric parameters_id."
        ) from e


def _resolve_key(api_key: str | None) -> str:
    if key := (api_key or os.environ.get("OPENAQ_API_KEY")):
        return key
    raise RuntimeError(
        "OpenAQ requires an API key. Pass `api_key=` or set OPENAQ_API_KEY. "
        "Register a free key at https://explore.openaq.org/register."
    )


def _get(
    url: str, params: dict[str, Any], headers: dict[str, str], retries: int = 3
) -> dict[str, Any]:
    return get_json(url, params=params, headers=headers, retries=retries, source="OpenAQ")


def openaq_locations(
    *,
    country: str | None = None,
    city: str | None = None,
    bbox: tuple[float, float, float, float] | None = None,
    parameter: str | None = None,
    parameters: Iterable[str] | None = None,
    limit: int = 1000,
    api_key: str | None = None,
) -> pd.DataFrame:
    """List OpenAQ v3 monitoring locations matching country, city, bbox, or pollutant filters."""
    headers = {"X-API-Key": _resolve_key(api_key)}
    want = int(limit)
    page_size = min(want, 1000)
    params: dict[str, Any] = {"limit": page_size}
    if country:
        params["iso"] = country
    if city:
        params["city"] = city
    if parameter or parameters:
        raw_p = ([parameter] if parameter else []) + list(parameters or [])
        params["parameters_id"] = list(
            dict.fromkeys(i for p in raw_p for i in _resolve_parameter_ids(p))
        )
    if bbox:
        params["bbox"] = ",".join(f"{float(x):.4f}" for x in bbox)

    rows: list[dict[str, Any]] = []
    page = 1
    while True:
        chunk = (
            _get(
                f"{_BASE}/locations", dict(params, page=page) if page > 1 else params, headers
            ).get("results")
            or []
        )
        for r in chunk:
            coords = r.get("coordinates") or {}
            sensors = r.get("sensors") or []
            loc_val = r.get("locality")
            rows.append(
                {
                    "id": r.get("id"),
                    "name": r.get("name"),
                    "city": loc_val.get("name") if isinstance(loc_val, dict) else loc_val,
                    "country": (r.get("country") or {}).get("code"),
                    "lat": coords.get("latitude"),
                    "lon": coords.get("longitude"),
                    "parameters": [
                        p for s in sensors if (p := (s.get("parameter") or {}).get("name"))
                    ],
                    "sensors": [
                        {
                            "id": s.get("id"),
                            "name": s.get("name"),
                            "parameter_id": (pi := s.get("parameter") or {}).get("id"),
                            "parameter_name": pi.get("name"),
                            "parameter_units": pi.get("units"),
                        }
                        for s in sensors
                    ],
                    "provider": (r.get("provider") or {}).get("name"),
                    "owner": (r.get("owner") or {}).get("name"),
                    "last_updated": (r.get("datetimeLast") or {}).get("utc"),
                }
            )
        if len(chunk) < page_size or len(rows) >= want:
            break
        page += 1
    return pd.DataFrame(rows[:want])


def _resolve_sensor(
    loc: int, parameter_ids: tuple[int, ...], headers: dict[str, str]
) -> tuple[int | None, float | None, float | None]:
    results = _get(f"{_BASE}/locations/{loc}", {}, headers).get("results") or []
    if not results:
        return None, None, None
    r = results[0]
    coords = r.get("coordinates") or {}
    by_id = {(s.get("parameter") or {}).get("id"): s.get("id") for s in (r.get("sensors") or [])}
    for pid in parameter_ids:
        if by_id.get(pid) is not None:
            return by_id[pid], coords.get("latitude"), coords.get("longitude")
    return None, coords.get("latitude"), coords.get("longitude")


def fetch_openaq_measurements(
    *,
    location_id: int | Iterable[int],
    parameter: str,
    date_from: str | pd.Timestamp,
    date_to: str | pd.Timestamp,
    page_limit: int = 1000,
    api_key: str | None = None,
) -> pd.DataFrame:
    """Pull hourly measurements from OpenAQ v3 for one or more location IDs."""
    headers = {"X-API-Key": _resolve_key(api_key)}
    locs = [location_id] if isinstance(location_id, int) else list(location_id)
    parameter_ids = _resolve_parameter_ids(parameter)
    df_from, df_to = pd.to_datetime(date_from, utc=True), pd.to_datetime(date_to, utc=True)

    rows: list[dict[str, Any]] = []
    for raw_loc in locs:
        loc = int(raw_loc)
        sensor_id, lat, lon = _resolve_sensor(loc, parameter_ids, headers)
        if sensor_id is None:
            log.debug(
                "OpenAQ location %s has no sensor for parameter %s (ids %s); skipping.",
                loc,
                parameter,
                parameter_ids,
            )
            continue
        page = 1
        while True:
            params = {
                "datetime_from": df_from.isoformat(),
                "datetime_to": df_to.isoformat(),
                "limit": int(page_limit),
                "page": page,
            }
            chunk = (
                _get(f"{_BASE}/sensors/{sensor_id}/measurements", params, headers).get("results")
                or []
            )
            if not chunk:
                break
            for r in chunk:
                coords = r.get("coordinates") or {}
                p_obj = r.get("parameter") or {}
                rows.append(
                    {
                        "date": ((r.get("period") or {}).get("datetimeFrom") or {}).get("utc"),
                        "site": loc,
                        "parameter": p_obj.get("name") or parameter,
                        "value": r.get("value"),
                        "unit": p_obj.get("units"),
                        "lat": coords["latitude"] if coords.get("latitude") is not None else lat,
                        "lon": coords["longitude"] if coords.get("longitude") is not None else lon,
                    }
                )
            if len(chunk) < page_limit:
                break
            page += 1
    out = pd.DataFrame(rows)
    if not out.empty:
        out["date"] = to_datetime_coerced(out["date"], utc=True)
        out = out.sort_values(["site", "date"]).reset_index(drop=True)
    return out


def openaq_sensors(
    *, location_id: int, limit: int = 100, api_key: str | None = None
) -> pd.DataFrame:
    """List active sensors at an OpenAQ monitoring location."""
    data = _get(
        f"{_BASE}/locations/{int(location_id)}/sensors",
        {"limit": int(limit)},
        {"X-API-Key": _resolve_key(api_key)},
    )
    return pd.DataFrame(
        [
            {
                "id": r.get("id"),
                "name": r.get("name"),
                "parameter_id": (param := r.get("parameter") or {}).get("id"),
                "parameter_name": param.get("name"),
                "parameter_units": param.get("units"),
                "parameter_display_name": param.get("displayName"),
                "datetime_first": (r.get("datetimeFirst") or {}).get("utc"),
                "datetime_last": (r.get("datetimeLast") or {}).get("utc"),
            }
            for r in (data.get("results") or [])
        ]
    )
