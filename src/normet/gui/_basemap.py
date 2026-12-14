"""Web Mercator basemap tile fetcher and mosaic stitcher for the station map."""

from __future__ import annotations

import io
import math
import os
from typing import Any

import numpy as np

PROVIDERS: dict[str, dict[str, str]] = {
    "OpenStreetMap": {
        "url": "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
        "subdomains": "",
        "credit": "© OpenStreetMap contributors",
        "slug": "osm",
        "max_zoom": "19",
    },
    "Esri Light Gray Canvas": {
        "url": "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
        "subdomains": "",
        "credit": "© Esri, HERE, Garmin, © OpenStreetMap contributors",
        "slug": "esri-light",
        "max_zoom": "19",
    },
    "Esri World Imagery": {
        "url": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        "subdomains": "",
        "credit": "© Esri, Maxar, Earthstar Geographics",
        "slug": "esri-imagery",
        "max_zoom": "19",
    },
}
DEFAULT_LIGHT, DEFAULT_DARK = "OpenStreetMap", "Esri World Imagery"
USER_AGENT = "normet-gui/1.0 (+https://github.com/apai-sys/normet-py)"
MAX_TILES_ROWS, MAX_TILES_COLS, MAX_LAT = 3, 8, 85.05112878
CACHE_DIR = os.environ.get(
    "NORMET_TILE_CACHE", os.path.join(os.path.expanduser("~"), ".normet", "osm_tiles")
)


def mercator(lat: float | np.ndarray) -> Any:
    return np.degrees(
        np.log(np.tan(np.pi / 4.0 + np.radians(np.clip(lat, -MAX_LAT, MAX_LAT)) / 2.0))
    )


def inverse_mercator(y: float | np.ndarray) -> Any:
    return np.degrees(2.0 * np.arctan(np.exp(np.radians(y))) - np.pi / 2.0)


def _tile_xy(lon: float, lat: float, zoom: int) -> tuple[float, float]:
    n, r = float(2**zoom), math.radians(float(np.clip(lat, -MAX_LAT, MAX_LAT)))
    return (lon + 180.0) / 360.0 * n, (
        1.0 - math.log(math.tan(r) + 1.0 / math.cos(r)) / math.pi
    ) / 2.0 * n


def _cached_path(provider: str, zoom: int, x: int, y: int) -> str:
    return os.path.join(
        CACHE_DIR, PROVIDERS.get(provider, {}).get("slug", "osm"), str(zoom), str(x), f"{y}.png"
    )


def _tile_url(provider: str, zoom: int, x: int, y: int) -> str:
    spec = PROVIDERS.get(provider) or PROVIDERS["OpenStreetMap"]
    url = spec["url"].replace("{z}", str(zoom)).replace("{x}", str(x)).replace("{y}", str(y))
    if "{s}" in url:
        subs = spec.get("subdomains") or ""
        url = url.replace("{s}", subs[(x + y) % len(subs)] if subs else "")
    return url


def _fetch(provider: str, zoom: int, x: int, y: int, session: Any) -> bytes:
    path = _cached_path(provider, zoom, x, y)
    try:
        with open(path, "rb") as fh:
            return fh.read()
    except OSError:
        pass
    resp = session.get(
        _tile_url(provider, zoom, x, y), headers={"User-Agent": USER_AGENT}, timeout=7.0
    )
    resp.raise_for_status()
    data = resp.content
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.part"
        with open(tmp, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    except OSError:
        pass
    return data


def tile_mosaic(
    lon0: float,
    lon1: float,
    lat0: float,
    lat1: float,
    *,
    width_px: float = 900.0,
    height_px: float = 400.0,
    provider: str = DEFAULT_LIGHT,
) -> tuple[np.ndarray, tuple[float, float, float, float]] | None:
    """Return ``(rgb_mosaic, (x0, x1, y0, y1))`` in Web Mercator degrees, or None on failure."""
    try:
        import requests
        from PIL import Image
    except ImportError:
        return None
    provider = provider if provider in PROVIDERS else DEFAULT_LIGHT
    (lon0, lon1), (lat0, lat1) = (
        sorted((float(lon0), float(lon1))),
        sorted((float(lat0), float(lat1))),
    )
    ratio, zoom = (
        max(float(width_px), 200.0) / max(float(height_px), 120.0),
        min(int(PROVIDERS[provider].get("max_zoom", "19")), 16),
    )
    while True:
        tx_lo, tx_hi = (
            math.floor(_tile_xy(lon0, lat0, zoom)[0]),
            math.floor(_tile_xy(lon1, lat1, zoom)[0]),
        )
        ty_lo, ty_hi = (
            math.floor(_tile_xy(lon0, lat1, zoom)[1]),
            math.floor(_tile_xy(lon0, lat0, zoom)[1]),
        )
        rows, cols = ty_hi - ty_lo + 1, tx_hi - tx_lo + 1
        want_rows, want_cols = rows, max(cols, math.ceil(rows * ratio))
        if want_rows <= MAX_TILES_ROWS and want_cols <= MAX_TILES_COLS:
            break
        if zoom <= 2:
            want_rows, want_cols = min(2, MAX_TILES_ROWS), min(2, MAX_TILES_COLS)
            break
        zoom -= 1
    want_rows, want_cols = min(want_rows, MAX_TILES_ROWS), min(want_cols, MAX_TILES_COLS)
    tx_lo, ty_lo, n = tx_lo - (want_cols - cols) // 2, ty_lo - (want_rows - rows) // 2, 2**zoom
    tx_lo, tx_hi = max(tx_lo, 0), min(tx_lo + want_cols - 1, n - 1)
    ty_lo, ty_hi = max(ty_lo, 0), min(ty_lo + want_rows - 1, n - 1)
    try:
        with requests.Session() as session:
            tiles = [
                [
                    np.asarray(
                        Image.open(io.BytesIO(_fetch(provider, zoom, tx, ty, session))).convert(
                            "RGB"
                        )
                    )
                    for tx in range(tx_lo, tx_hi + 1)
                ]
                for ty in range(ty_lo, ty_hi + 1)
            ]
    except Exception:  # noqa: BLE001
        return None
    return np.vstack([np.hstack(row) for row in tiles]), (
        tx_lo / n * 360.0 - 180.0,
        (tx_hi + 1) / n * 360.0 - 180.0,
        (1.0 - 2.0 * (ty_hi + 1) / n) * 180.0,
        (1.0 - 2.0 * ty_lo / n) * 180.0,
    )
