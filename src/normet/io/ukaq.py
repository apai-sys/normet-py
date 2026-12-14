"""UK air-quality network adapter (openair ``.RData`` archives + DEFRA ``aurn_live`` SOS API)."""

from __future__ import annotations

import functools
import gzip
import html
import re
import warnings
from collections.abc import Iterable
from typing import Any

import pandas as pd

from ..utils._lazy import require
from ..utils.logging import get_logger
from ._http import get_json, request_with_retry

log = get_logger(__name__)
__all__ = ["UKAQ_SOURCES", "fetch_ukaq_measurements", "list_ukaq_stations"]

UKAQ_SOURCES: dict[str, dict[str, str]] = {
    "aurn": {
        "data": "https://uk-air.defra.gov.uk/openair/R_data/",
        "meta": "https://uk-air.defra.gov.uk/openair/R_data/AURN_metadata.RData",
    },
    "aqe": {
        "data": "https://airqualityengland.co.uk/assets/openair/R_data/",
        "meta": "https://airqualityengland.co.uk/assets/openair/R_data/AQE_metadata.RData",
    },
    "saqn": {
        "data": "https://www.scottishairquality.scot/openair/R_data/",
        "meta": "https://www.scottishairquality.scot/openair/R_data/SCOT_metadata.RData",
    },
    "waqn": {
        "data": "https://airquality.gov.wales/sites/default/files/openair/R_data/",
        "meta": "https://airquality.gov.wales/sites/default/files/openair/R_data/WAQ_metadata.RData",
    },
    "ni": {
        "data": "https://www.airqualityni.co.uk/openair/R_data/",
        "meta": "https://www.airqualityni.co.uk/openair/R_data/NI_metadata.RData",
    },
    "local": {
        "data": "https://uk-air.defra.gov.uk/openair/LMAM/R_data/",
        "meta": "https://uk-air.defra.gov.uk/openair/LMAM/R_data/LMAM_metadata.RData",
    },
}
_META_RENAME = {
    "site_id": "code",
    "site_name": "site",
    "location_type": "site_type",
    "parameter": "variable",
}
_META_CACHE: dict[str, pd.DataFrame] = {}
_LIVE_SOURCES = frozenset({"aurn_live"})
_AURN_LIVE_API_BASE = "https://uk-air.defra.gov.uk/sos-ukair/api/v1"
_AURN_NETWORK_INFO_URL = "https://uk-air.defra.gov.uk/networks/network-info"
_AURN_LIVE_POLLUTANT_CODES: dict[str, int] = {
    "PM2.5": 6001,
    "PM10": 5,
    "NO2": 8,
    "NOXasNO2": 9,
    "NO": 20,
    "O3": 7,
    "SO2": 1,
    "CO": 10,
    "BENZENE": 24,
}
_AURN_LIVE_POLLUTANT_CODES_LOWER = {k.lower(): v for k, v in _AURN_LIVE_POLLUTANT_CODES.items()}


def _check_source(source: str) -> str:
    src = source.lower().strip()
    if src not in UKAQ_SOURCES and src not in _LIVE_SOURCES:
        raise ValueError(
            f"Unknown source '{source}'. Valid sources: {', '.join((*UKAQ_SOURCES, *_LIVE_SOURCES))}"
        )
    return src


def _handle_missing(msg: str, on_missing: str, exc: Exception | None = None) -> None:
    if on_missing == "raise":
        raise RuntimeError(msg) from exc
    if on_missing == "warn":
        log.warning(msg)


def _aurn_live_resolve_pollutant_code(pollutant: str | int) -> int:
    if isinstance(pollutant, int):
        return pollutant
    if (code := _AURN_LIVE_POLLUTANT_CODES_LOWER.get(pollutant.lower())) is None:
        raise ValueError(
            f"Unknown pollutant '{pollutant}'. Known: {', '.join(_AURN_LIVE_POLLUTANT_CODES)}"
        )
    return code


def _aurn_live_request(url: str, params: dict[str, Any] | None = None, retries: int = 3) -> Any:
    return get_json(url, params=params or {}, retries=retries, source="UK-AQ (aurn_live)")


@functools.lru_cache(maxsize=1)
def _aurn_live_site_codes() -> dict[str, str]:
    try:
        resp = request_with_retry(
            _AURN_NETWORK_INFO_URL, params={"view": "aurn"}, source="UK-AQ (aurn_live)"
        )
        match = re.search(r'<select id="site_id"[^>]*>(.*?)</select>', resp.text, re.S)
        if not match:
            raise ValueError("could not find the #site_id <select> on the network-info page")
        options = re.findall(r'<option value="([^"]*)"[^>]*>([^<]*)</option>', match.group(1))
        codes = {html.unescape(name).strip(): code for code, name in options if code}
        log.info("Fetched %d AURN site codes from UK-AIR.", len(codes))
        return codes
    except Exception as e:
        log.warning("Could not fetch AURN site codes (%s) -- the 'code' column will be blank.", e)
        return {}


def _aurn_live_split_label(label: str) -> str:
    return str(label).rsplit("-", 1)[0].strip()


def _aurn_live_point(geometry: Any) -> tuple[float | None, float | None]:
    coords = (geometry or {}).get("coordinates") or []
    try:
        return float(coords[0]), float(coords[1])
    except (IndexError, KeyError, TypeError, ValueError):
        return None, None


def _live_station_row(
    lowered_codes: dict[str, str],
    site: str,
    lat: float | None,
    lon: float | None,
    variable: str | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "code": lowered_codes.get(site.lower()),
        "site": site,
        "site_type": pd.NA,
        "latitude": lat,
        "longitude": lon,
        "start_date": pd.NaT,
        "end_date": pd.NaT,
        "network": "aurn_live",
    }
    if variable is not None:
        row["variable"] = variable
    return row


def _aurn_live_list_stations(
    *,
    pollutant: str | Iterable[str] | None,
    site_type: str | Iterable[str] | None,
    all_variables: bool,
) -> pd.DataFrame:
    if site_type is not None:
        raise ValueError(
            "site_type filtering is not supported for source='aurn_live': the SOS API has no station classification. Use an archive source instead."
        )
    lowered_codes = {name.lower(): code for name, code in _aurn_live_site_codes().items()}
    rows: list[dict[str, Any]] = []
    if pollutant is not None or all_variables:
        wanted = (
            list(_AURN_LIVE_POLLUTANT_CODES)
            if pollutant is None
            else ([pollutant] if isinstance(pollutant, str) else list(pollutant))
        )
        for pol in wanted:
            code = _aurn_live_resolve_pollutant_code(pol)
            for ts in _aurn_live_request(
                f"{_AURN_LIVE_API_BASE}/timeseries", {"phenomenon": str(code), "limit": 5000}
            ):
                st = ts.get("station") or {}
                lat, lon = _aurn_live_point(st.get("geometry") or {})
                site = _aurn_live_split_label(
                    (st.get("properties") or {}).get("label", ts.get("label", ""))
                )
                rows.append(_live_station_row(lowered_codes, site, lat, lon, pol))
        out = pd.DataFrame(rows)
        if not all_variables:
            out = out.drop(columns="variable").drop_duplicates(subset="site")
        return out.reset_index(drop=True)

    seen: set[str] = set()
    for s in _aurn_live_request(f"{_AURN_LIVE_API_BASE}/stations", {"limit": 5000}):
        site = _aurn_live_split_label(s["properties"]["label"])
        if site not in seen:
            seen.add(site)
            lat, lon = _aurn_live_point(s.get("geometry") or {})
            rows.append(_live_station_row(lowered_codes, site, lat, lon))
    return pd.DataFrame(rows).reset_index(drop=True)


def _aurn_live_fetch_measurements(
    codes: list[str],
    years: list[int],
    *,
    pollutant: str | Iterable[str] | None,
    meta: bool,
    on_missing: str,
) -> pd.DataFrame:
    code_to_name = {c.lower(): n for n, c in _aurn_live_site_codes().items()}
    wanted_sites: dict[str, str] = {}
    for code in codes:
        if (name := code_to_name.get(code.lower())) is None:
            _handle_missing(
                f"aurn_live: unknown AURN code '{code}' (not in the network-info site list)",
                on_missing,
            )
        else:
            wanted_sites[code] = name
    if not wanted_sites:
        log.warning("aurn_live: no requested codes could be resolved to a site name.")
        return pd.DataFrame()

    pollutants = (
        list(_AURN_LIVE_POLLUTANT_CODES)
        if pollutant is None
        else ([pollutant] if isinstance(pollutant, str) else list(pollutant))
    )
    if pollutant is None:
        log.info(
            "aurn_live: pollutant=None -- fetching all %d known species sequentially from the live API; this is slower than an archive fetch.",
            len(pollutants),
        )

    long_rows: list[dict[str, Any]] = []
    for pol in pollutants:
        pcode = _aurn_live_resolve_pollutant_code(pol)
        ts_by_site = {
            _aurn_live_split_label(
                ((ts.get("station") or {}).get("properties") or {}).get(
                    "label", ts.get("label", "")
                )
            ).lower(): ts["id"]
            for ts in _aurn_live_request(
                f"{_AURN_LIVE_API_BASE}/timeseries", {"phenomenon": str(pcode), "limit": 5000}
            )
        }
        for code, name in wanted_sites.items():
            if (ts_id := ts_by_site.get(name.lower())) is None:
                _handle_missing(
                    f"aurn_live: no '{pol}' timeseries found for {code} ({name})", on_missing
                )
                continue
            for yr in years:
                try:
                    data = _aurn_live_request(
                        f"{_AURN_LIVE_API_BASE}/timeseries/{ts_id}/getData",
                        {"timespan": f"{yr}-01-01T00:00:00Z/{yr}-12-31T23:59:59Z"},
                    )
                except Exception as e:
                    _handle_missing(
                        f"aurn_live: fetching {pol} for {code} in {yr} failed ({e})", on_missing, e
                    )
                    continue
                for v in data.get("values") or []:
                    if v.get("timestamp") is not None and v.get("value") is not None:
                        long_rows.append(
                            {
                                "date": pd.Timestamp(v["timestamp"], unit="ms", tz="UTC"),
                                "code": code,
                                "site": name,
                                "variable": pol,
                                "value": float(v["value"]),
                            }
                        )

    if not long_rows:
        log.warning("aurn_live: no data fetched for any of %s.", list(wanted_sites))
        return pd.DataFrame()
    out = (
        pd.DataFrame(long_rows)
        .pivot_table(
            index=["date", "code", "site"], columns="variable", values="value", aggfunc="first"
        )
        .reset_index()
    )
    out.columns.name = None
    out["network"] = "aurn_live"
    if meta:
        stations = _aurn_live_list_stations(pollutant=None, site_type=None, all_variables=False)
        out = out.merge(
            stations[
                [c for c in ("code", "site_type", "latitude", "longitude") if c in stations.columns]
            ],
            on="code",
            how="left",
        )
    return out.sort_values(["code", "date"]).reset_index(drop=True)


def _read_rdata(url: str, *, timeout: float = 120.0) -> dict[str, Any]:
    rdata = require("rdata", hint="pip install rdata  (pure-Python .RData reader; no R needed)")
    payload = request_with_retry(url, timeout=timeout, source="UK-AQ").content
    if payload[:2] == b"\x1f\x8b":
        payload = gzip.decompress(payload)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return dict(rdata.conversion.convert(rdata.parser.parse_data(payload)))


def _to_datetime(col: pd.Series) -> pd.Series:
    return (
        pd.to_datetime(col, unit="s", utc=True)
        if pd.api.types.is_numeric_dtype(col)
        else pd.to_datetime(col, utc=True)
    )


def list_ukaq_stations(
    source: str = "aurn",
    *,
    pollutant: str | Iterable[str] | None = None,
    site_type: str | Iterable[str] | None = None,
    all_variables: bool = False,
) -> pd.DataFrame:
    """List monitoring stations for a UK archive network or ``aurn_live``."""
    src = _check_source(source)
    if src in _LIVE_SOURCES:
        return _aurn_live_list_stations(
            pollutant=pollutant, site_type=site_type, all_variables=all_variables
        )
    if src not in _META_CACHE:
        frames = [
            v
            for v in _read_rdata(UKAQ_SOURCES[src]["meta"]).values()
            if isinstance(v, pd.DataFrame)
        ]
        if not frames:
            raise RuntimeError(f"no data frame found in {src} metadata archive")
        meta = max(frames, key=len).rename(columns=_META_RENAME)
        meta["network"] = src
        _META_CACHE[src] = meta
    out = _META_CACHE[src].copy()
    for col, filt in (("variable", pollutant), ("site_type", site_type)):
        if filt is not None and col in out.columns:
            lowered = {w.lower() for w in ({filt} if isinstance(filt, str) else set(filt))}
            out = out[out[col].astype(str).str.lower().isin(lowered)]
    if not all_variables:
        out = out.drop(
            columns=[c for c in ("variable", "Parameter_name", "ratified_to") if c in out.columns]
        ).drop_duplicates(subset="code")
    return out.reset_index(drop=True)


def fetch_ukaq_measurements(
    site: str | Iterable[str],
    year: int | Iterable[int],
    *,
    source: str = "aurn",
    pollutant: str | Iterable[str] | None = None,
    meta: bool = False,
    on_missing: str = "warn",
) -> pd.DataFrame:
    """Fetch hourly measurements for one or more UK network stations and calendar years."""
    src = _check_source(source)
    if on_missing not in {"warn", "raise", "ignore"}:
        raise ValueError("on_missing must be one of 'warn', 'raise', 'ignore'")
    codes = [str(s).upper().strip() for s in ([site] if isinstance(site, str) else list(site))]
    years = [year] if isinstance(year, int) else [int(y) for y in year]
    if not codes or not years:
        raise ValueError("both `site` and `year` must be non-empty")
    if src in _LIVE_SOURCES:
        return _aurn_live_fetch_measurements(
            codes, years, pollutant=pollutant, meta=meta, on_missing=on_missing
        )

    base, frames, missing = UKAQ_SOURCES[src]["data"], [], []
    for code in codes:
        for yr in years:
            url, key = f"{base}{code}_{yr}.RData", f"{code}_{yr}"
            try:
                objs = _read_rdata(url)
            except Exception as e:
                missing.append(key)
                if on_missing == "raise":
                    raise RuntimeError(f"could not fetch {url}: {e}") from e
                if on_missing == "warn":
                    log.warning("No %s data for %s in %d (%s).", src.upper(), code, yr, e)
                continue
            df = objs.get(key)
            if not isinstance(df, pd.DataFrame):
                cands = [
                    v
                    for k, v in objs.items()
                    if isinstance(v, pd.DataFrame) and not k.endswith(("_mean", "_24hour_mean"))
                ]
                if not cands:
                    missing.append(key)
                    continue
                df = max(cands, key=len)
            df = df.copy()
            if "date" in df.columns:
                df["date"] = _to_datetime(df["date"])
            frames.append(df)
    if not frames:
        log.warning("No %s data fetched for any of %s.", src.upper(), codes)
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True, sort=False)
    out["network"] = src
    if pollutant is not None:
        lowered = {
            w.lower() for w in ({pollutant} if isinstance(pollutant, str) else set(pollutant))
        }
        keep_always = {"date", "code", "site", "network"}
        if unmatched := lowered - {c.lower() for c in out.columns}:
            log.warning(
                "Requested pollutant(s) not present in %s data: %s. Available: %s",
                src.upper(),
                sorted(unmatched),
                sorted(c for c in out.columns if c not in keep_always),
            )
        out = out[[c for c in out.columns if c in keep_always or c.lower() in lowered]]
    if meta:
        stations = list_ukaq_stations(src)
        out = out.merge(
            stations[
                [c for c in ("code", "site_type", "latitude", "longitude") if c in stations.columns]
            ],
            on="code",
            how="left",
        )
    if sort_cols := [c for c in ("code", "date") if c in out.columns]:
        out = out.sort_values(sort_cols).reset_index(drop=True)
    if missing:
        log.info("%d station-year archive(s) unavailable: %s", len(missing), ", ".join(missing))
    return out
