"""Shared UK/EEA/OpenAQ station discovery and AQ+meteorology download workflow."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable

import pandas as pd

log = logging.getLogger(__name__)

POLLUTANTS = ["PM2.5", "PM10", "NO2", "NOXasNO2", "NO", "O3", "SO2", "CO"]
DEFAULT_POLLUTANTS = {"PM2.5", "NO2", "O3"}
NETWORKS: dict[str, str] = {
    "AURN — UK national network": "aurn",
    "AQE — Air Quality England": "aqe",
    "SAQN — Scotland": "saqn",
    "WAQN — Wales": "waqn",
    "NI — Northern Ireland": "ni",
    "LMAM — DEFRA locally managed": "local",
}
EEA_NETWORK = "EEA — European Environment Agency (all of Europe)"
OPENAQ_NETWORK = "OpenAQ (most of the world, needs a free key)"
PROV_UK, PROV_EEA, PROV_OPENAQ = "uk", "eea", "openaq"
_OPENAQ_SLUG = {"PM2.5": "pm25", "PM10": "pm10", "NO2": "no2", "O3": "o3", "SO2": "so2", "CO": "co"}
MET_OPEN_METEO = "Open-Meteo (ERA5, no key needed)"
MET_CDS = "Copernicus CDS (needs ~/.cdsapirc)"
_PICKER_COLS = ["site", "code", "site_type", "pollutants", "n", "from", "to", "lat", "lon"]


def network_meta(text: str) -> tuple[str, str | None]:
    """Map a UI network label to ``(provider, ukaq_source)``."""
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
    """List stations for *provider* reporting any of *pollutants* in a shared picker schema."""
    if provider == PROV_UK:
        return _find_stations_uk(pollutants, source or "aurn")
    if provider == PROV_EEA:
        return _find_stations_eea(country, pollutants)
    if provider == PROV_OPENAQ:
        return _find_stations_openaq(country, pollutants, api_key)
    raise ValueError(f"Unknown provider {provider!r}")


def _find_stations_uk(pollutants: list[str], source: str) -> pd.DataFrame:
    from normet import list_ukaq_stations

    meta = list_ukaq_stations(source, all_variables=True)
    if meta.empty:
        return pd.DataFrame(columns=_PICKER_COLS)
    wanted = set(pollutants)
    sub = meta[meta["variable"].astype(str).isin(wanted)].copy()
    log.info("%s: %d station-species rows match %s", source.upper(), len(sub), sorted(wanted))
    if sub.empty:
        return pd.DataFrame(columns=_PICKER_COLS)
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
        t0 = g["start_date"].min() if g["start_date"].notna().any() else pd.NaT
        t1 = today if g["end_date"].isna().any() else g["end_date"].max()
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
    return (
        pd.DataFrame(rows)
        .sort_values(["n", "site"], ascending=[False, True])
        .reset_index(drop=True)
    )


def _find_stations_eea(country: str, pollutants: list[str]) -> pd.DataFrame:
    from normet.io.eea import list_eea_stations

    df = list_eea_stations(country=country, pollutants=pollutants)
    if df.empty:
        return df
    wanted = set(pollutants)
    spans = df["links"].map(lambda s: {k: v for k, v in json.loads(s).items() if k in wanted})
    lo = spans.map(lambda m: min((v["from"] for v in m.values()), default=None))
    hi = spans.map(lambda m: max((v["to"] for v in m.values()), default=None))
    df["from"] = [f"{y:04d}-01-01" if y is not None else "" for y in lo]
    df["to"] = [f"{y:04d}-12-31" if y is not None else "" for y in hi]
    return df.drop(columns=["links"])


def _find_stations_openaq(country: str, pollutants: list[str], api_key: str | None) -> pd.DataFrame:
    from normet.io.openaq import openaq_locations

    slugs = [s for p in pollutants if (s := _OPENAQ_SLUG.get(p))]
    if unserved := [p for p in pollutants if p not in _OPENAQ_SLUG]:
        log.info("OpenAQ does not serve %s -- skipped", ", ".join(unserved))
    locs = (
        openaq_locations(country=country or None, parameters=slugs, limit=5000, api_key=api_key)
        if slugs
        else pd.DataFrame()
    )
    if locs.empty:
        return pd.DataFrame(columns=_PICKER_COLS)
    rows = []
    for _, r in locs.iterrows():
        if not (
            have := [p for p in pollutants if _OPENAQ_SLUG.get(p) in set(r.get("parameters", []))]
        ):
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
    return (
        df
        if df.empty
        else df.sort_values(["n", "site"], ascending=[False, True]).reset_index(drop=True)
    )


def _fetch_uk(
    site: dict, pollutants: list[str], t0: pd.Timestamp, t1: pd.Timestamp, source: str
) -> pd.DataFrame:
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
            f"No data returned for {site['site']} ({site['code']}) in {years[0]}–{years[-1]} — try a different station or date range."
        )
    aq["date"] = pd.to_datetime(aq["date"], utc=True).dt.tz_localize(None)
    return aq[(aq["date"] >= t0) & (aq["date"] <= t1 + pd.Timedelta(hours=23, minutes=59))]


def _fetch_eea(
    site: dict, pollutants: list[str], t0: pd.Timestamp, t1: pd.Timestamp, country: str
) -> pd.DataFrame:
    from normet.io.eea import fetch_eea_station

    wide: dict[str, pd.Series] = {}
    for pol in pollutants:
        try:
            one = fetch_eea_station(station=site["code"], country=country, pollutant=pol)
        except RuntimeError:
            log.info("EEA: no %s blob for %s -- skipped", pol, site["site"])
            continue
        if not one.empty:
            wide[pol] = pd.Series(
                one["value"].to_numpy(),
                index=pd.to_datetime(one["date"], utc=True).dt.tz_localize(None),
            )
    if not wide:
        raise RuntimeError(
            f"EEA returned no blobs for {site['site']} ({site['code']}) — try a different station or pollutant."
        )
    aq = pd.DataFrame(wide).reset_index().rename(columns={"index": "date"})
    return aq[(aq["date"] >= t0) & (aq["date"] <= t1 + pd.Timedelta(hours=23, minutes=59))]


def _fetch_openaq(
    site: dict, pollutants: list[str], t0: pd.Timestamp, t1: pd.Timestamp, api_key: str | None
) -> pd.DataFrame:
    from normet.io.openaq import fetch_openaq_measurements

    wide: dict[str, pd.Series] = {}
    for pol in pollutants:
        if (slug := _OPENAQ_SLUG.get(pol)) is None:
            log.info("OpenAQ does not serve %s -- skipped at %s", pol, site["site"])
            continue
        one = fetch_openaq_measurements(
            location_id=int(site["code"]), parameter=slug, date_from=t0, date_to=t1, api_key=api_key
        )
        if not one.empty:
            wide[pol] = pd.Series(
                one["value"].to_numpy(),
                index=pd.to_datetime(one["date"], utc=True).dt.tz_localize(None),
            )
    if not wide:
        raise RuntimeError(
            f"OpenAQ returned nothing for {site['site']} ({site['code']}) — check the key and date range, or try a different location."
        )
    return pd.DataFrame(wide).reset_index().rename(columns={"index": "date"})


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
    """Download AQ measurements and meteorology for one site and join on hourly timestamps."""
    t0, t1 = pd.Timestamp(date_from), pd.Timestamp(date_to)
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
            f"No air-quality data came back for {site['site']} in {t0:%Y-%m-%d} to {t1:%Y-%m-%d} — try different pollutants or dates."
        )
    if dropped := [p for p in pollutants if p not in pol_cols]:
        log.info("%s does not report %s -- skipped", site["site"], ", ".join(dropped))
    merged = aq.groupby("date")[pol_cols].mean().sort_index()

    site_map = {site["site"]: (float(site["lat"]), float(site["lon"]))}
    if met_source == MET_OPEN_METEO:
        from normet import fetch_openmeteo_timeseries

        met = fetch_openmeteo_timeseries(sites=site_map, date_from=date_from, date_to=date_to)
        merged = merged.join(met.drop(columns=["site", "lat", "lon"]).set_index("date"), how="left")
    elif met_source == MET_CDS:
        from normet import fetch_era5_timeseries

        met = fetch_era5_timeseries(sites=site_map, date_from=date_from, date_to=date_to)
        met["date"] = pd.to_datetime(met["date"])
        if met["date"].dt.tz is not None:
            met["date"] = met["date"].dt.tz_localize(None)
        merged = merged.join(
            met.drop(
                columns=[c for c in ("site", "lat", "lon") if c in met], errors="ignore"
            ).set_index("date"),
            how="left",
        )

    merged = merged.reset_index().rename(columns={"index": "date"})
    merged.insert(1, "site", site["site"])
    merged["lat"], merged["lon"] = site["lat"], site["lon"]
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
    """Fetch multiple stations sequentially and stack them into a long-format panel."""
    merge = merge or fetch_and_merge
    frames, failures = [], []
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
        except Exception as exc:  # noqa: BLE001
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
    return (
        pd.concat(frames, ignore_index=True)
        .sort_values(["site", "date"], kind="stable")
        .reset_index(drop=True)
    )
