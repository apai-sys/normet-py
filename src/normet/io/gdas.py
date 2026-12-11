"""GDAS1 weekly ARL meteorology filename resolution and streaming downloader."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

from ..utils._lazy import require
from ..utils.logging import get_logger

log = get_logger(__name__)
__all__ = ["ARL_GDAS1_BASE_URL", "gdas1_filenames", "fetch_gdas1"]

ARL_GDAS1_BASE_URL = "https://www.ready.noaa.gov/data/archives/gdas1"
_GDAS_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_GDAS1_NAME = re.compile(r"gdas1\.([a-z]{3})(\d{2})\.w(\d)")


def _gdas1_week(day: int) -> int:
    return min((int(day) - 1) // 7 + 1, 5)


def _gdas1_file_range(path: str | Path) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """Approximate ``[start, end]`` UTC span of a GDAS1 weekly file from its filename."""
    m = _GDAS1_NAME.search(Path(path).name)
    if m is None or m.group(1) not in _GDAS_MONTHS:
        return None
    month_start = pd.Timestamp(
        year=2000 + int(m.group(2)), month=_GDAS_MONTHS.index(m.group(1)) + 1, day=1
    )
    week = int(m.group(3))
    start = month_start + pd.Timedelta(days=(week - 1) * 7)
    end = min(
        month_start + pd.Timedelta(days=week * 7) - pd.Timedelta(seconds=1),
        month_start + pd.offsets.MonthBegin(1) - pd.Timedelta(seconds=1),
    )
    return start, end


def gdas1_filenames(date_from: Any, date_to: Any) -> list[str]:
    """Return unique chronological weekly GDAS1 filenames covering ``[date_from, date_to]``."""
    d0, d1 = pd.Timestamp(date_from).normalize(), pd.Timestamp(date_to).normalize()
    if d1 < d0:
        d0, d1 = d1, d0
    return list(
        dict.fromkeys(
            f"gdas1.{_GDAS_MONTHS[ts.month - 1]}{ts.year % 100:02d}.w{_gdas1_week(ts.day)}"
            for ts in pd.date_range(d0, d1, freq="D")
        )
    )


def fetch_gdas1(
    date_from: Any,
    date_to: Any,
    cache_dir: str | Path,
    *,
    base_url: str = ARL_GDAS1_BASE_URL,
    overwrite: bool = False,
    on_missing: str = "error",
    chunk_size: int = 1 << 20,
    timeout: int = 60,
) -> list[str]:
    """Stream and cache weekly GDAS1 ARL files covering ``[date_from, date_to]``."""
    requests = require("requests", hint="pip install requests  (or: pip install normet[data])")
    cache = Path(cache_dir).expanduser()
    cache.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    for name in gdas1_filenames(date_from, date_to):
        dest = cache / name
        if dest.exists() and not overwrite:
            log.info("Reusing cached GDAS1 file: %s", dest)
            paths.append(str(dest))
            continue
        url = f"{base_url.rstrip('/')}/{name}"
        log.info("Downloading GDAS1 %s", url)
        tmp = dest.with_name(dest.name + ".part")
        with requests.get(url, stream=True, timeout=timeout) as r:
            if r.status_code == 404:
                msg = f"GDAS1 file not available in archive: {url}"
                if on_missing == "warn":
                    log.warning(msg)
                    continue
                raise FileNotFoundError(msg)
            r.raise_for_status()
            with open(tmp, "wb") as fh:
                for chunk in r.iter_content(chunk_size=chunk_size):
                    if chunk:
                        fh.write(chunk)
        tmp.rename(dest)
        log.info("Saved %s (%.0f MB)", dest, dest.stat().st_size / 1e6)
        paths.append(str(dest))
    return paths
