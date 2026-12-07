"""Station search and download for the air-quality networks.

One pick-a-station -> fetch-address flow behind three providers: the six UK
openair networks, the EEA reporting network, and OpenAQ. The macOS app's
Data Studio and the Qt Data window both drive it; this module is the part
they share and therefore stays free of Qt imports.

The merged output is the wide ``date + pollutants + met`` table the modelling
steps expect: hourly measurements at the station's coordinates, outer-joined
with hourly meteorology (Open-Meteo's ERA5 archive by default, Copernicus CDS
optionally).
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import pandas as pd

log = logging.getLogger(__name__)

# Column names as they appear in BOTH the archives and the metadata
# ``variable`` column -- the two agree exactly, so no name mapping is needed.
# NOx is "NOXasNO2" here, not "NOX": that is the archive's own name for it
# and what the merged table's column will be called.
POLLUTANTS = ["PM2.5", "PM10", "NO2", "NOXasNO2", "NO", "O3", "SO2", "CO"]
DEFAULT_POLLUTANTS = {"PM2.5", "NO2", "O3"}

# The six UK networks: picker label -> normet.io.ukaq source key. AURN first
# so it stays the default.
NETWORKS: dict[str, str] = {
    "AURN — UK national network": "aurn",
    "AQE — Air Quality England": "aqe",
    "SAQN — Scotland": "saqn",
    "WAQN — Wales": "waqn",
    "NI — Northern Ireland": "ni",
    "LMAM — DEFRA locally managed": "local",
}

# The non-UK networks: one entry per family, picked the same way as a UK one.
EEA_NETWORK = "EEA — European Environment Agency (all of Europe)"
OPENAQ_NETWORK = "OpenAQ (most of the world, needs a free key)"

# Provider keys: dispatch the find/fetch to the right adapter module.
PROV_UK, PROV_EEA, PROV_OPENAQ = "uk", "eea", "openaq"

# normet notation -> OpenAQ v3 parameter slug. Only the parameters the
# adapter's `parameters_id` table can resolve -- OpenAQ v3 does not serve
# NO or NOx separately, so those tick them off in the other networks only.
_OPENAQ_SLUG = {
    "PM2.5": "pm25",
    "PM10": "pm10",
    "NO2": "no2",
    "O3": "o3",
    "SO2": "so2",
    "CO": "co",
}

MET_OPEN_METEO = "Open-Meteo (ERA5, no key needed)"
MET_CDS = "Copernicus CDS (needs ~/.cdsapirc)"


def network_meta(text: str) -> tuple[str, str | None]:
    """(provider, ukaq source) for a Network combo text; source is UK-only."""
    if text in NETWORKS:
        return PROV_UK, NETWORKS[text]
    if text == EEA_NETWORK:
        return PROV_EEA, None
    if text == OPENAQ_NETWORK:
        return PROV_OPENAQ, None
    raise ValueError(f"Unknown network {text!r}")


def find_stations(
    provider: str, source: str | None, country: str, pollutants: list[str], api_key: str | None
) -> pd.DataFrame:
    """One row per station measuring any of *pollutants*, for *provider*.

    Columns (identical across providers): ``site``, ``code``, ``site_type``,
    ``pollutants`` (which of the ticked ones it reports), ``n``, ``from``/
    ``to`` (the covered period; blank when the source does not state one),
    ``lat``, ``lon``. The picker and the fetch both read off these columns.
    """
    if provider == PROV_UK:
        return _find_stations_uk(pollutants, source or "aurn")
    if provider == PROV_EEA:
        return _find_stations_eea(country, pollutants)
    if provider == PROV_OPENAQ:
        return _find_stations_openaq(country, pollutants, api_key)
    raise ValueError(f"Unknown provider {provider!r}")


def _find_stations_uk(pollutants: list[str], source: str) -> pd.DataFrame:
    """One row per station in *source* measuring any of *pollutants*.

    Columns: ``site``, ``code``, ``site_type``, ``pollutants`` (which of the
    ticked ones it reports), ``from``/``to`` (the period the archive covers,
    from the network metadata), ``lat``, ``lon``.

    ``end_date`` is blank in the metadata for a station still operating, so
    a missing value is shown as today rather than as an empty cell -- an
    empty "to" would otherwise read as "no data".
    """
    from normet import list_ukaq_stations

    meta = list_ukaq_stations(source, all_variables=True)
    if meta.empty:
        return pd.DataFrame(
            columns=["site", "code", "site_type", "pollutants", "n", "from", "to", "lat", "lon"]
        )

    wanted = set(pollutants)
    sub = meta[meta["variable"].astype(str).isin(wanted)]
    log.info("%s: %d station-species rows match %s", source.upper(), len(sub), sorted(wanted))
    if sub.empty:
        return pd.DataFrame(
            columns=["site", "code", "site_type", "pollutants", "n", "from", "to", "lat", "lon"]
        )

    # Parse the two date columns once for the whole frame, not per group:
    # doing it inside the loop made pandas re-infer the format on every one
    # of ~1500 groups and emit a UserWarning each time. The metadata uses
    # ISO dates, so the format is stated rather than guessed.
    sub = sub.copy()
    for col in ("start_date", "end_date"):
        sub[col] = (
            pd.to_datetime(sub[col], format="%Y-%m-%d", errors="coerce")
            if col in sub.columns
            else pd.NaT
        )

    today = pd.Timestamp.today().normalize()
    rows = []
    for code, g in sub.groupby("code", sort=False):
        have = [p for p in pollutants if p in set(g["variable"].astype(str))]
        starts = g["start_date"]
        ends = g["end_date"]
        t0 = starts.min() if starts.notna().any() else pd.NaT
        # Any still-open series means the station is still reporting.
        t1 = today if ends.isna().any() else ends.max()
        rows.append(
            {
                "site": str(g["site"].iloc[0]),
                "code": str(code),
                "site_type": str(g["site_type"].iloc[0]) if "site_type" in g else "",
                "pollutants": ", ".join(have),
                "n": len(have),
                "from": t0.strftime("%Y-%m-%d") if pd.notna(t0) else "",
                "to": t1.strftime("%Y-%m-%d") if pd.notna(t1) else "",
                "lat": g["latitude"].iloc[0] if "latitude" in g else None,
                "lon": g["longitude"].iloc[0] if "longitude" in g else None,
            }
        )
    df = pd.DataFrame(rows).sort_values(["n", "site"], ascending=[False, True])
    return df.reset_index(drop=True)


def _find_stations_eea(country: str, pollutants: list[str]) -> pd.DataFrame:
    """EEA stations from the ArcGIS layer, in the shared picker columns.

    The per-pollutant ``from``/``to`` coverage is not per-station but is what
    the layer's popup states for each pollutant, so the picker shows the
    union across the ticked pollutants it reports.
    """
    from normet.io.eea import list_eea_stations

    df = list_eea_stations(country=country, pollutants=pollutants)
    if df.empty:
        return df
    import json

    spans = df["links"].map(
        lambda s: {k: v for k, v in json.loads(s).items() if k in set(pollutants)}
    )
    lo = spans.map(lambda m: min((v["from"] for v in m.values()), default=None))
    hi = spans.map(lambda m: max((v["to"] for v in m.values()), default=None))
    # The layer dates its blobs by year; the full dates let the picker reuse
    # its usual "from-to" snap logic unchanged.
    df["from"] = [f"{y:04d}-01-01" if y is not None else "" for y in lo]
    df["to"] = [f"{y:04d}-12-31" if y is not None else "" for y in hi]
    return df.drop(columns=["links"])


def _find_stations_openaq(country: str, pollutants: list[str], api_key: str | None) -> pd.DataFrame:
    """OpenAQ locations for *country*, filtered to the ticked parameters.

    The ticked slugs go to the server as a union filter, so a big country is
    narrowed before paging rather than fetched whole and cut down client-side.
    """
    from normet.io.openaq import openaq_locations

    slugs = [s for s in (_OPENAQ_SLUG.get(p) for p in pollutants) if s]
    unserved = [p for p in pollutants if p not in _OPENAQ_SLUG]
    if unserved:
        log.info("OpenAQ does not serve %s -- skipped", ", ".join(unserved))
    locs = (
        openaq_locations(country=country or None, parameters=slugs, limit=5000, api_key=api_key)
        if slugs
        else pd.DataFrame()
    )
    if locs.empty:
        return pd.DataFrame(
            columns=["site", "code", "site_type", "pollutants", "n", "from", "to", "lat", "lon"]
        )
    slug_by_notation = _OPENAQ_SLUG
    rows = []
    for _, r in locs.iterrows():
        have = [p for p in pollutants if slug_by_notation.get(p) in set(r.get("parameters", []))]
        if not have:
            continue
        rows.append(
            {
                "site": str(r.get("name") or r.get("id")),
                "code": str(r.get("id")),
                "site_type": str(r.get("provider") or ""),
                "pollutants": ", ".join(have),
                "n": len(have),
                "from": "",
                "to": str(r.get("last_updated") or "")[:10],
                "lat": r.get("lat"),
                "lon": r.get("lon"),
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values(["n", "site"], ascending=[False, True]).reset_index(drop=True)


def _fetch_uk(
    site: dict, pollutants: list[str], t0: pd.Timestamp, t1: pd.Timestamp, source: str
) -> pd.DataFrame:
    """UK networks via the openair archives -- one file per station-year."""
    from normet import fetch_ukaq_measurements

    years = list(range(t0.year, t1.year + 1))
    log.info(
        "Fetching %s at %s (%s) for %d-%d…",
        ", ".join(pollutants),
        site["site"],
        site["code"],
        years[0],
        years[-1],
    )
    aq = fetch_ukaq_measurements(
        site["code"], years, source=source, pollutant=pollutants, on_missing="warn"
    )
    if aq.empty:
        raise RuntimeError(
            f"No data returned for {site['site']} ({site['code']}) in "
            f"{years[0]}–{years[-1]} — try a different station or date range."
        )
    aq["date"] = pd.to_datetime(aq["date"], utc=True).dt.tz_localize(None)
    return aq[(aq["date"] >= t0) & (aq["date"] <= t1 + pd.Timedelta(hours=23, minutes=59))]


def _fetch_eea(
    site: dict, pollutants: list[str], t0: pd.Timestamp, t1: pd.Timestamp, country: str
) -> pd.DataFrame:
    """EEA via one public Parquet blob per station and pollutant.

    Each blob is the station's whole record (2013 to now), so a single
    download per pollutant is the cheapest pull; the range is trimmed off
    here, the same way the UK path trims its station-year files.
    """
    from normet.io.eea import fetch_eea_station

    wide: dict[str, pd.Series] = {}
    for pol in pollutants:
        try:
            one = fetch_eea_station(station=site["code"], country=country, pollutant=pol)
        except RuntimeError:
            log.info("EEA: no %s blob for %s -- skipped", pol, site["site"])
            continue
        if one.empty:
            continue
        s = pd.to_datetime(one["date"], utc=True).dt.tz_localize(None)
        wide[pol] = pd.Series(one["value"].to_numpy(), index=s)
    if not wide:
        raise RuntimeError(
            f"EEA returned no blobs for {site['site']} ({site['code']}) — "
            "try a different station or pollutant."
        )
    aq = pd.DataFrame(wide)
    aq = aq.reset_index().rename(columns={"index": "date"})
    return aq[(aq["date"] >= t0) & (aq["date"] <= t1 + pd.Timedelta(hours=23, minutes=59))]


def _fetch_openaq(
    site: dict, pollutants: list[str], t0: pd.Timestamp, t1: pd.Timestamp, api_key: str | None
) -> pd.DataFrame:
    """OpenAQ via the per-sensor measurements endpoint (keyed)."""
    from normet.io.openaq import fetch_openaq_measurements

    wide: dict[str, pd.Series] = {}
    for pol in pollutants:
        slug = _OPENAQ_SLUG.get(pol)
        if slug is None:
            log.info("OpenAQ does not serve %s -- skipped at %s", pol, site["site"])
            continue
        one = fetch_openaq_measurements(
            location_id=int(site["code"]),
            parameter=slug,
            date_from=t0,
            date_to=t1,
            api_key=api_key,
        )
        if one.empty:
            continue
        d = pd.to_datetime(one["date"], utc=True)
        wide[pol] = pd.Series(one["value"].to_numpy(), index=d.dt.tz_localize(None))
    if not wide:
        raise RuntimeError(
            f"OpenAQ returned nothing for {site['site']} ({site['code']}) — "
            "check the key and date range, or try a different location."
        )
    aq = pd.DataFrame(wide)
    aq = aq.reset_index().rename(columns={"index": "date"})
    return aq


def fetch_and_merge(
    site: dict,
    pollutants: list[str],
    date_from: str,
    date_to: str,
    met_source: str,
    provider: str,
    source: str | None,
    country: str,
    api_key: str | None,
) -> pd.DataFrame:
    """Download AQ + met for one site and outer-join on the hourly timestamp.

    *provider* selects the air-quality adapter; the meteorology half is
    shared (the station carries coordinates for every provider).
    """
    t0 = pd.Timestamp(date_from)
    t1 = pd.Timestamp(date_to)
    aq: pd.DataFrame
    if provider == PROV_UK:
        aq = _fetch_uk(site, pollutants, t0, t1, source or "aurn")
    elif provider == PROV_EEA:
        aq = _fetch_eea(site, pollutants, t0, t1, country)
    elif provider == PROV_OPENAQ:
        aq = _fetch_openaq(site, pollutants, t0, t1, api_key)
    else:
        raise ValueError(f"Unknown provider {provider!r}")

    pol_cols = [c for c in pollutants if c in aq.columns]
    if not pol_cols or aq.empty:
        raise RuntimeError(
            f"No air-quality data came back for {site['site']} in "
            f"{t0:%Y-%m-%d} to {t1:%Y-%m-%d} — try different pollutants or dates."
        )
    dropped = [p for p in pollutants if p not in pol_cols]
    if dropped:
        log.info("%s does not report %s -- skipped", site["site"], ", ".join(dropped))
    # Already wide (one column per species); collapse any duplicate hours.
    merged = aq.groupby("date")[pol_cols].mean().sort_index()

    if met_source == MET_OPEN_METEO:
        from normet import fetch_openmeteo_timeseries

        met = fetch_openmeteo_timeseries(
            sites={site["site"]: (float(site["lat"]), float(site["lon"]))},
            date_from=date_from,
            date_to=date_to,
        )
        met = met.drop(columns=["site", "lat", "lon"]).set_index("date")
        merged = merged.join(met, how="left")
    elif met_source == MET_CDS:
        from normet import fetch_era5_timeseries

        met = fetch_era5_timeseries(
            sites={site["site"]: (float(site["lat"]), float(site["lon"]))},
            date_from=date_from,
            date_to=date_to,
        )
        met["date"] = pd.to_datetime(met["date"])
        if met["date"].dt.tz is not None:
            met["date"] = met["date"].dt.tz_localize(None)
        met = met.drop(columns=[c for c in ("site", "lat", "lon") if c in met], errors="ignore")
        merged = merged.join(met.set_index("date"), how="left")

    merged = merged.reset_index().rename(columns={"index": "date"})
    merged.insert(1, "site", site["site"])
    merged["lat"] = site["lat"]
    merged["lon"] = site["lon"]
    return merged


def fetch_stations(
    stations: list[dict],
    pollutants: list[str],
    date_from: str,
    date_to: str,
    met_source: str,
    provider: str,
    source: str | None,
    country: str,
    api_key: str | None,
    *,
    merge: Callable[..., pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Fetch *stations* one by one and stack them into one table (a panel).

    Each station gets its own measurements and its own meteorology (at its
    coordinates), and the frames carry their ``site`` column, so the stack is
    the long-format panel the modelling steps expect. A station that returns
    nothing (closed, no coverage in the range) is logged and skipped rather
    than aborting the batch; the batch fails only if every one of them does.

    *merge* is the per-station downloader; it exists so the window can keep
    its own monkeypatch seam over ``fetch_and_merge``.
    """
    merge = merge or fetch_and_merge
    frames: list[pd.DataFrame] = []
    failures: list[str] = []
    for st in stations:
        try:
            frames.append(
                merge(
                    st,
                    pollutants,
                    date_from,
                    date_to,
                    met_source,
                    provider,
                    source,
                    country,
                    api_key,
                )
            )
        except Exception as exc:  # noqa: BLE001 - one station, not the batch
            failures.append(f"{st.get('site', st.get('code', '?'))}: {exc}")
            log.warning("Data Studio: skipped %s — %s", st.get("site"), exc)
    if not frames:
        detail = "; ".join(failures[:3])
        raise RuntimeError(
            f"None of the {len(stations)} selected stations returned data"
            + (f" — {detail}" if detail else ".")
        )
    if failures:
        log.warning("Data Studio: %d of %d stations skipped", len(failures), len(stations))
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(["site", "date"], kind="stable").reset_index(drop=True)
