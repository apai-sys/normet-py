"""HYSPLIT back-trajectory reader, physical endpoint weighting, feature builder, and runner."""

from __future__ import annotations

import json
import numbers
import os
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from glob import glob
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from ..utils import progress
from ..utils._time import to_datetime_coerced
from ..utils.logging import get_logger
from .gdas import _gdas1_file_range, gdas1_filenames

log = get_logger(__name__)

__all__ = [
    "read_trajectory_tdump",
    "read_trajectory_endpoints",
    "trajectory_endpoint_weights",
    "trajectory_features",
    "build_trajectory_features",
    "join_trajectory_features",
    "run_back_trajectories",
    "load_source_regions",
    "is_trajectory_qc_column",
    "require_back_trajectory_ages",
    "TRAJ_QC_SUFFIXES",
    "ALL_DIAGNOSTICS",
]

TRAJ_QC_SUFFIXES = ("n_endpoints", "age_max_h")
_DIAG_RENAME = {
    "mixdepth": "blh",
    "relhumid": "rh",
    "air_temp": "temp",
    "rainfall": "rainfall",
    "pressure": "pressure",
}
_BASE_COLS = [
    "traj",
    "grid",
    "year",
    "month",
    "day",
    "hour",
    "minute",
    "fcast",
    "age",
    "lat",
    "lon",
    "height",
]
_START_LAT, _START_LON, _START_HEIGHT = "__start_lat", "__start_lon", "__start_height"
_SAME_PLACE_DEG, _MET_RECORD_PAD_H = 0.01, 3.0
_DIAG_SETUP_FLAGS = {
    "pressure": "tm_pres",
    "rainfall": "tm_rain",
    "blh": "tm_mixd",
    "rh": "tm_relh",
    "temp": "tm_tamb",
}
ALL_DIAGNOSTICS = tuple(_DIAG_SETUP_FLAGS)


def is_trajectory_qc_column(column: str, *, prefix: str = "traj_") -> bool:
    """Return True if *column* is a trajectory QC column rather than a predictor."""
    name = str(column)
    if not name.startswith(prefix):
        return False
    rest = name[len(prefix) :]
    if rest in TRAJ_QC_SUFFIXES:
        return True
    for s in TRAJ_QC_SUFFIXES:
        if rest.startswith(f"{s}_") and rest.endswith("m"):
            try:
                float(rest[len(s) + 1 : -1])
                return True
            except ValueError:
                continue
    return False


def read_trajectory_tdump(path: str | Path) -> pd.DataFrame:
    """Parse a HYSPLIT ``tdump`` trajectory file into a tidy DataFrame."""
    path = Path(path)
    lines = path.read_text().splitlines()
    i = 1 + int(lines[0].split()[0])
    i += 1 + int(lines[i].split()[0])
    parts = lines[i].split()
    cols = _BASE_COLS + [v.lower() for v in parts[1 : 1 + int(parts[0])]]
    rows = [
        r for ln in lines[i + 1 :] if ln.strip() and len(r := ln.split()[: len(cols)]) == len(cols)
    ]
    if not rows:
        raise ValueError(f"No trajectory data rows parsed from {path}")
    df = pd.DataFrame(rows, columns=cols).apply(pd.to_numeric, errors="coerce")
    yr = df["year"].astype(int).to_numpy()
    yr = np.where(yr < 50, 2000 + yr, np.where(yr < 100, 1900 + yr, yr))
    df["datetime"] = pd.to_datetime(
        {
            "year": yr,
            "month": df["month"].astype(int),
            "day": df["day"].astype(int),
            "hour": df["hour"].astype(int),
            "minute": df["minute"].astype(int),
        }
    )
    df["age_h"] = df["age"].astype(float)
    return df.rename(columns={k: v for k, v in _DIAG_RENAME.items() if k in df.columns})


def _haversine_km(lat1: Any, lon1: Any, lat2: Any, lon2: Any) -> Any:
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dl = (
        np.radians(np.asarray(lat2, dtype=float) - lat1),
        np.radians(np.asarray(lon2, dtype=float) - lon1),
    )
    return (
        2
        * 6371.0
        * np.arcsin(
            np.sqrt(
                np.clip(
                    np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2, 0.0, 1.0
                )
            )
        )
    )


def _bearing_deg(lat0: float, lon0: float, lat1: float, lon1: float) -> float:
    dl, p0, p1 = np.radians(lon1 - lon0), np.radians(lat0), np.radians(lat1)
    return float(
        (
            np.degrees(
                np.arctan2(
                    np.sin(dl) * np.cos(p1),
                    np.cos(p0) * np.sin(p1) - np.sin(p0) * np.cos(p1) * np.cos(dl),
                )
            )
            + 360
        )
        % 360
    )


def _bearings_unit_vec(
    lat0: float, lon0: float, lat1: np.ndarray, lon1: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    p0, p1, dl = (
        np.radians(lat0),
        np.radians(np.asarray(lat1, dtype=float)),
        np.radians(np.asarray(lon1, dtype=float) - lon0),
    )
    theta = np.arctan2(
        np.sin(dl) * np.cos(p1), np.cos(p0) * np.sin(p1) - np.sin(p0) * np.cos(p1) * np.cos(dl)
    )
    return np.sin(theta), np.cos(theta)


def _is_bbox(region: Any) -> bool:
    if isinstance(region, np.ndarray):
        return (
            region.ndim == 1
            and region.size == 4
            and np.issubdtype(region.dtype, np.number)
            and not np.issubdtype(region.dtype, np.bool_)
            and bool(np.all(np.isfinite(region)))
        )
    return (
        isinstance(region, tuple | list)
        and len(region) == 4
        and all(isinstance(v, numbers.Real) and not isinstance(v, bool) for v in region)
    )


def _lon_segments(lo: float, hi: float) -> list[tuple[float, float]]:
    return [(lo, hi)] if lo <= hi else [(lo, 180.0), (-180.0, hi)]


def _bbox_geometry(region: tuple[float, float, float, float]) -> Any:
    from shapely.geometry import box
    from shapely.ops import unary_union

    x0, y0, x1, y1 = (float(v) for v in region)
    return (
        box(x0, y0, x1, y1)
        if x0 <= x1
        else unary_union([box(x0, y0, 180.0, y1), box(-180.0, y0, x1, y1)])
    )


def _region_mask(region: Any, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    if _is_bbox(region):
        xmn, ymn, xmx, ymx = (float(v) for v in region)
        if xmn < xmx:
            lon_in = (lon >= xmn) & ((lon <= xmx) if xmx >= 180.0 else (lon < xmx))
        elif xmn > xmx:
            lon_in = (lon >= xmn) | ((lon <= xmx) if xmx >= 180.0 else (lon < xmx))
        else:
            lon_in = lon == xmn
        if ymn < ymx:
            lat_in = (lat >= ymn) & ((lat <= ymx) if ymx >= 90.0 else (lat < ymx))
        else:
            lat_in = lat == ymn
        return lon_in & lat_in
    from shapely import contains_xy

    return contains_xy(region, lon, lat)


def require_back_trajectory_ages(age_h: Any) -> None:
    """Reject endpoint ages that are not hours *before* arrival (``age_h <= 0``).

    The weights integrate along the path from each endpoint to the receptor: rain
    scavenges what an endpoint picked up only on the stretch between it and the
    receptor, so the endpoints are ordered by age, receptor first. HYSPLIT back
    trajectories carry ages 0, -1, -2, ...; a positive age is either "hours back"
    written with the other sign or a forward trajectory, and both silently invert
    that ordering (and the receptor taken as the first point). Neither is guessed.
    """
    a = np.asarray(age_h, dtype=float)
    if a.size and np.any(a[np.isfinite(a)] > 1e-9):
        raise ValueError(
            f"Trajectory ages must be hours before arrival, <= 0 (HYSPLIT's convention); got ages up "
            f"to {float(np.nanmax(a)):g}. If your table gives hours back as positive numbers, pass "
            "age_h = -hours_back. Forward trajectories do not describe a receptor's footprint."
        )


def _remainder_name(source_regions: Mapping[str, Any], remainder: str | None) -> str | None:
    if remainder is not None and str(remainder) in {str(k) for k in source_regions}:
        raise ValueError(
            f"remainder={remainder!r} is also the name of a source region; pick another name "
            "for the footprint outside every region, or None to drop it."
        )
    return None if remainder is None else str(remainder)


def _overlapping_regions(source_regions: Mapping[str, Any]) -> list[tuple[str, str]]:
    items = list(source_regions.items())
    pairs: list[tuple[str, str]] = []
    for i, (na, a) in enumerate(items):
        for nb, b in items[i + 1 :]:
            if _is_bbox(a) and _is_bbox(b):
                ax0, ay0, ax1, ay1 = (float(v) for v in a)
                bx0, by0, bx1, by1 = (float(v) for v in b)
                shared = (
                    any(
                        alo < bhi and blo < ahi
                        for alo, ahi in _lon_segments(ax0, ax1)
                        for blo, bhi in _lon_segments(bx0, bx1)
                    )
                    and ay0 < by1
                    and by0 < ay1
                )
            else:
                shared = (_bbox_geometry(a) if _is_bbox(a) else a).intersection(
                    _bbox_geometry(b) if _is_bbox(b) else b
                ).area > 0
            if shared:
                pairs.append((str(na), str(nb)))
    return pairs


def load_source_regions(path: str | Path) -> dict[str, Any]:
    """Load named source-region polygons from a GeoJSON or ESRI Shapefile."""
    from shapely.geometry import shape

    p = Path(path)
    if p.suffix.lower() == ".shp":
        import shapefile

        reader = shapefile.Reader(str(p))
        fields = [f[0] for f in reader.fields[1:]]
        name_col = next((f for f in ("name", "NAME", "Name", "id", "ID") if f in fields), None)
        return {
            (str(sr.record[name_col]) if name_col else f"region_{i}"): shape(
                sr.shape.__geo_interface__
            )
            for i, sr in enumerate(reader.shapeRecords())
        }
    gj = json.loads(p.read_text(encoding="utf-8"))
    feats = gj["features"] if gj.get("type") == "FeatureCollection" else [gj]
    return {
        str(
            (pr := f.get("properties") or {}).get("name")
            or pr.get("id")
            or pr.get("NAME")
            or f"region_{i}"
        ): shape(f["geometry"])
        for i, f in enumerate(feats)
    }


def _endpoint_dt_hours(age_h: Any) -> np.ndarray:
    a = np.asarray(age_h, dtype=float)
    n = a.size
    if n == 0:
        return np.empty(0, dtype=float)
    if n < 2 or not np.all(np.isfinite(a)):
        return np.ones(n, dtype=float)
    steps = np.abs(np.diff(a))
    pos = steps > 0
    if not np.all(pos):
        steps = np.where(pos, steps, float(np.median(steps[pos])) if np.any(pos) else 1.0)
    if np.allclose(steps, steps[0], rtol=1e-9, atol=1e-12):
        return np.full(n, float(steps[0]), dtype=float)
    w = np.empty_like(a)
    w[0], w[-1], w[1:-1] = steps[0] / 2.0, steps[-1] / 2.0, (steps[1:] + steps[:-1]) / 2.0
    return w


def _endpoint_weights(age_h: Any) -> np.ndarray | None:
    a = np.asarray(age_h, dtype=float)
    if a.size < 2 or not np.all(np.isfinite(a)):
        return None
    steps = np.abs(np.diff(a))
    return (
        None
        if (not np.all(steps > 0) or np.allclose(steps, steps[0], rtol=1e-9, atol=1e-12))
        else _endpoint_dt_hours(a)
    )


def _validate_weight_params(
    blh_factor: float, min_blh_m: float, decay_hours: float | None, scavenging_coeff: float | None
) -> None:
    if float(blh_factor) <= 0.0:
        raise ValueError(f"blh_factor must be positive, got {blh_factor}")
    if float(min_blh_m) <= 0.0:
        raise ValueError(f"min_blh_m must be positive, got {min_blh_m}")
    if decay_hours is not None and float(decay_hours) <= 0.0:
        raise ValueError(f"decay_hours must be positive, got {decay_hours}")
    if scavenging_coeff is not None and float(scavenging_coeff) < 0.0:
        raise ValueError(f"scavenging_coeff must be non-negative, got {scavenging_coeff}")


def _blh_sensitivity(
    h_s: np.ndarray,
    blh_s: np.ndarray | None,
    blh_coupled: bool,
    blh_factor: float,
    min_blh_m: float,
    fallback_height_m: float | None,
) -> np.ndarray:
    if not blh_coupled:
        return np.ones(h_s.size, dtype=float)
    if blh_s is not None:
        has_blh = np.isfinite(blh_s) & np.isfinite(h_s)
        h_eff = np.maximum(np.where(has_blh, blh_s, float(min_blh_m)), float(min_blh_m))
        sens = np.where(has_blh & (h_s <= float(blh_factor) * h_eff), 1000.0 / h_eff, 0.0)
        missing_blh = (~np.isfinite(blh_s)) & np.isfinite(h_s)
        if missing_blh.any():
            sens = np.where(
                missing_blh,
                np.where(h_s <= float(fallback_height_m), 1.0, 0.0)
                if fallback_height_m is not None
                else 1.0,
                sens,
            )
        return sens
    return (
        np.where(np.isfinite(h_s) & (h_s <= float(fallback_height_m)), 1.0, 0.0)
        if fallback_height_m is not None
        else np.ones(h_s.size, dtype=float)
    )


def _endpoint_weights_flat(
    age_h: np.ndarray,
    height: np.ndarray,
    blh: np.ndarray | None,
    rainfall: np.ndarray | None,
    codes: np.ndarray,
    *,
    blh_coupled: bool = True,
    blh_factor: float = 1.0,
    min_blh_m: float = 100.0,
    fallback_height_m: float | None = 1500.0,
    decay_hours: float | None = None,
    scavenging_coeff: float | None = None,
    exclude_receptor: bool = True,
) -> np.ndarray:
    """Vectorised bit-identical :func:`trajectory_endpoint_weights` over flat trajectory arrays."""
    n = age_h.size
    if n == 0:
        return np.empty(0, dtype=float)
    _validate_weight_params(blh_factor, min_blh_m, decay_hours, scavenging_coeff)
    require_back_trajectory_ages(age_h)
    age, hgt, codes = (
        np.asarray(age_h, dtype=float),
        np.asarray(height, dtype=float),
        np.asarray(codes, dtype=np.int64),
    )
    order = np.lexsort((np.where(np.isfinite(age), -age, np.inf), codes))
    age_s, h_s, codes_s = age[order], hgt[order], codes[order]

    change = np.empty(n, dtype=bool)
    change[0], change[1:] = True, codes_s[1:] != codes_s[:-1]
    starts = np.flatnonzero(change)
    bounds = np.r_[starts, n]
    counts, bounds_i = np.diff(bounds), [int(v) for v in bounds]
    bad_group = (np.add.reduceat((~np.isfinite(age_s)).astype(np.int64), starts) > 0) | (counts < 2)

    last_row = np.zeros(n, dtype=bool)
    last_row[bounds[1:] - 1] = True
    step_valid, steps = ~last_row, np.zeros(n, dtype=float)
    if n > 1:
        steps[:-1] = np.abs(np.diff(age_s))
    steps_corr = steps
    if (
        zero_any := np.add.reduceat((step_valid & (steps == 0.0)).astype(np.int64), starts) > 0
    ).any():
        steps_corr = steps.copy()
        for gz in np.flatnonzero(zero_any):
            s, e = bounds_i[int(gz)], bounds_i[int(gz) + 1]
            st = steps[s : e - 1]
            pos = st > 0.0
            steps_corr[s : e - 1] = np.where(
                pos, st, float(np.median(st[pos])) if np.any(pos) else 1.0
            )
    step0_b = np.repeat(steps_corr[starts].copy(), counts)
    uniform = (
        np.add.reduceat(
            ((np.abs(steps_corr - step0_b) <= 1e-12 + 1e-9 * np.abs(step0_b)) | ~step_valid).astype(
                np.int64
            ),
            starts,
        )
        == counts
    ) & ~bad_group

    prev = np.empty(n, dtype=float)
    prev[0], prev[1:] = 0.0, steps_corr[:-1]
    first_mask = np.zeros(n, dtype=bool)
    first_mask[starts] = True
    prev[first_mask] = 0.0
    trap_dt = (prev + steps_corr) / 2.0
    trap_dt[first_mask], trap_dt[last_row] = steps_corr[first_mask] / 2.0, prev[last_row] / 2.0
    # When the receptor endpoint (age == 0 at group start) is excluded, each older
    # endpoint k >= 1 represents the backward segment [u_{k-1}, u_k] of duration
    # prev[k] = u_k - u_{k-1}, conserving total trajectory duration u_m - u_0 on
    # non-uniform grids while matching step0_b identically on uniform grids.
    has_excluded_receptor = exclude_receptor & (counts > 1) & (age_s[starts] == 0.0)
    use_seg_dt = np.repeat(has_excluded_receptor & ~bad_group & ~uniform, counts)
    dt = np.where(
        np.repeat(bad_group, counts),
        1.0,
        np.where(np.repeat(uniform, counts), step0_b, np.where(use_seg_dt, prev, trap_dt)),
    )
    step_dt = np.where(np.repeat(bad_group, counts), 1.0, steps_corr)

    sens = _blh_sensitivity(
        h_s,
        np.asarray(blh, dtype=float)[order] if blh is not None else None,
        blh_coupled,
        blh_factor,
        min_blh_m,
        fallback_height_m,
    )
    decay = (
        np.where(np.isfinite(age_s), np.exp(-np.abs(age_s) / float(decay_hours)), 0.0)
        if decay_hours is not None
        else np.ones(n, dtype=float)
    )
    scav = np.ones(n, dtype=float)
    if scavenging_coeff is not None and float(scavenging_coeff) > 0.0 and rainfall is not None:
        with np.errstate(
            over="ignore"
        ):  # +inf rain is clipped to float max; x dt may overflow back to inf -> full washout
            rain_mm = (
                np.maximum(0.0, np.nan_to_num(np.asarray(rainfall, dtype=float)[order], nan=0.0))
                * step_dt
            )
        coef = float(scavenging_coeff)
        for gi in range(starts.size):
            s, e = bounds_i[gi], bounds_i[gi + 1]
            scav[s:e] = np.exp(
                -coef * np.concatenate((np.array([0.0]), np.cumsum(rain_mm[s : e - 1])))
            )

    w_sorted = np.where(np.isfinite(age_s), dt * sens * decay * scav, 0.0)
    if exclude_receptor:
        w_sorted = np.where(np.repeat(counts > 1, counts) & (age_s == 0.0), 0.0, w_sorted)
    out = np.empty(n, dtype=float)
    out[order] = np.maximum(0.0, w_sorted)
    return out


def _endpoint_weights_flat_frame(
    traj: pd.DataFrame,
    codes: np.ndarray,
    *,
    blh_coupled: bool = True,
    blh_factor: float = 1.0,
    min_blh_m: float = 100.0,
    fallback_height_m: float | None = 1500.0,
    decay_hours: float | None = None,
    scavenging_coeff: float | None = None,
    exclude_receptor: bool = True,
) -> np.ndarray:
    """Convert flat endpoint columns once and compute physical weights for all rows."""
    return _endpoint_weights_flat(
        pd.to_numeric(traj["age_h"], errors="coerce").to_numpy(dtype=float),
        pd.to_numeric(traj["height"], errors="coerce").to_numpy(dtype=float),
        pd.to_numeric(traj["blh"], errors="coerce").to_numpy(dtype=float)
        if "blh" in traj.columns
        else None,
        pd.to_numeric(traj["rainfall"], errors="coerce").to_numpy(dtype=float)
        if "rainfall" in traj.columns
        else None,
        codes,
        blh_coupled=blh_coupled,
        blh_factor=blh_factor,
        min_blh_m=min_blh_m,
        fallback_height_m=fallback_height_m,
        decay_hours=decay_hours,
        scavenging_coeff=scavenging_coeff,
        exclude_receptor=exclude_receptor,
    )


def trajectory_endpoint_weights(
    traj: pd.DataFrame,
    *,
    blh_coupled: bool = True,
    blh_factor: float = 1.0,
    min_blh_m: float = 100.0,
    fallback_height_m: float | None = 1500.0,
    decay_hours: float | None = None,
    scavenging_coeff: float | None = None,
    exclude_receptor: bool = True,
) -> np.ndarray:
    """Compute physical surface-exposure weights (dt × BLH dilution × decay × causal rain scavenging).

    An endpoint inside the mixed layer weighs ``dt * 1000 / blh`` (hours per km of
    mixing depth), so a region's summed weight ``F`` turns its mean surface flux
    ``E`` (ug m-2 h-1) into ``E * F / 1000`` ug m-3 at the receptor. Where ``blh``
    is missing the dilution term is 1, i.e. a 1000 m mixed layer is assumed, for
    endpoints at or below ``fallback_height_m``. Ages must be <= 0 (hours before
    arrival).
    """
    if traj is None or traj.empty:
        return np.empty(0, dtype=float)
    return _endpoint_weights_flat_frame(
        traj,
        np.zeros(len(traj), dtype=np.int64),
        blh_coupled=blh_coupled,
        blh_factor=blh_factor,
        min_blh_m=min_blh_m,
        fallback_height_m=fallback_height_m,
        decay_hours=decay_hours,
        scavenging_coeff=scavenging_coeff,
        exclude_receptor=exclude_receptor,
    )


def trajectory_features(
    traj: pd.DataFrame,
    *,
    source_regions: Mapping[str, tuple[float, float, float, float] | Any] | None = None,
    prefix: str = "traj_",
    physics: bool = False,
    min_hours: float | None = None,
    blh_coupled: bool = True,
    blh_factor: float = 1.0,
    min_blh_m: float = 100.0,
    fallback_height_m: float | None = 1500.0,
    decay_hours: float | None = None,
    scavenging_coeff: float | None = None,
    horizons_h: Sequence[tuple[float, float]] | None = None,
    remainder: str | None = "other",
) -> dict[str, float]:
    """Collapse one back-trajectory into a fixed-length feature dict.

    With ``physics`` and ``source_regions``, ``{prefix}footprint_{remainder}`` holds
    the footprint of the endpoints in no region, so the region footprints plus it
    account for the whole trajectory (pass ``remainder=None`` to leave it out).
    """
    if traj is None or traj.empty:
        return {}
    rem_name = _remainder_name(source_regions, remainder) if source_regions else None
    require_back_trajectory_ages(pd.to_numeric(traj["age_h"], errors="coerce"))
    for pair in horizons_h or ():
        if len(pair) != 2 or not (0.0 <= float(pair[0]) < float(pair[1])):
            raise ValueError(f"Each horizon window must satisfy 0 <= h0 < h1, got {pair!r}")

    t = traj.sort_values("age_h", ascending=False)
    age_arr, lat_arr, lon_arr, h_arr = (
        pd.to_numeric(t[c], errors="coerce").to_numpy(dtype=float)
        for c in ("age_h", "lat", "lon", "height")
    )
    dt = _endpoint_dt_hours(age_arr)
    lat0, lon0, latn, lonn = (
        float(lat_arr[0]),
        float(lon_arr[0]),
        float(lat_arr[-1]),
        float(lon_arr[-1]),
    )
    step = _haversine_km(lat_arr[:-1], lon_arr[:-1], lat_arr[1:], lon_arr[1:])
    path_len, span_h = float(np.nansum(step)), float(abs(age_arr[-1] - age_arr[0]))
    dist_km, inflow_deg = (
        float(_haversine_km(lat0, lon0, latn, lonn)),
        _bearing_deg(lat0, lon0, latn, lonn),
    )

    non_rec = age_arr != 0.0
    if not non_rec.any():
        non_rec = np.zeros_like(age_arr, dtype=bool)
        if len(age_arr) > 1:
            non_rec[1:] = True
    mean_b_sin = mean_b_cos = 0.0
    if non_rec.any():
        b_sin, b_cos = _bearings_unit_vec(lat0, lon0, lat_arr[non_rec], lon_arr[non_rec])
        vw = dt[non_rec] * np.maximum(
            np.nan_to_num(
                np.asarray(
                    _haversine_km(lat0, lon0, lat_arr[non_rec], lon_arr[non_rec]), dtype=float
                ),
                nan=0.0,
            ),
            1e-6,
        )
        sx, cx = float(np.nansum(vw * b_sin)), float(np.nansum(vw * b_cos))
        if (norm := float(np.hypot(sx, cx))) > 0.0:
            mean_b_sin, mean_b_cos = sx / norm, cx / norm

    f: dict[str, float] = {
        f"{prefix}n_endpoints": float(len(t)),
        f"{prefix}age_max_h": span_h,
        f"{prefix}dist_km": dist_km,
        f"{prefix}pathlen_km": path_len,
        f"{prefix}speed_kmh": path_len / span_h if span_h > 0 else np.nan,
        f"{prefix}inflow_deg": inflow_deg,
        f"{prefix}height_mean": float(t["height"].mean()),
        f"{prefix}height_min": float(t["height"].min()),
    }
    if physics:
        inflow_rad = float(np.radians(inflow_deg))
        f[f"{prefix}straightness"] = (
            float(np.clip(dist_km / path_len, 0.0, 1.0)) if path_len > 0.0 else 1.0
        )
        f[f"{prefix}inflow_sin"] = float(np.sin(inflow_rad)) if len(t) > 1 else 0.0
        f[f"{prefix}inflow_cos"] = float(np.cos(inflow_rad)) if len(t) > 1 else 0.0
        f[f"{prefix}mean_bearing_sin"], f[f"{prefix}mean_bearing_cos"] = mean_b_sin, mean_b_cos

    phys_w = (
        trajectory_endpoint_weights(
            t,
            blh_coupled=blh_coupled,
            blh_factor=blh_factor,
            min_blh_m=min_blh_m,
            fallback_height_m=fallback_height_m,
            decay_hours=decay_hours,
            scavenging_coeff=scavenging_coeff,
        )
        if (physics and (source_regions or horizons_h is not None))
        else None
    )
    region_masks: dict[str, np.ndarray] = {}
    if source_regions:
        weights = _endpoint_weights(age_arr)
        for name, region in source_regions.items():
            inside = np.asarray(_region_mask(region, lon_arr, lat_arr), dtype=bool)
            region_masks[name] = inside
            f[f"{prefix}resid_{name}"] = (
                float(inside.mean())
                if weights is None
                else float(weights[inside].sum() / weights.sum())
            )
            if physics:
                assert phys_w is not None
                f[f"{prefix}footprint_{name}"] = float(phys_w[inside].sum())
        if physics and rem_name is not None:
            assert phys_w is not None
            # An endpoint with no position lies in no known region, not outside them all.
            known = np.zeros(lon_arr.shape, dtype=bool)
            for inside in region_masks.values():
                known |= inside
            region_masks[rem_name] = ~known & np.isfinite(lon_arr) & np.isfinite(lat_arr)
            f[f"{prefix}footprint_{rem_name}"] = float(phys_w[region_masks[rem_name]].sum())

    if "rainfall" in t:
        rain_raw = pd.to_numeric(t["rainfall"], errors="coerce").to_numpy(dtype=float)
        f[f"{prefix}rain_sum"] = float(t["rainfall"].sum())
        if physics:
            rm = non_rec & np.isfinite(rain_raw)
            f[f"{prefix}rain_mm"] = (
                float(np.sum(np.maximum(0.0, rain_raw[rm]) * dt[rm]))
                if rm.any()
                else float(np.sum(np.maximum(0.0, np.nan_to_num(rain_raw, nan=0.0)) * dt))
            )
    if "blh" in t:
        blh_raw = pd.to_numeric(t["blh"], errors="coerce").to_numpy(dtype=float)
        f[f"{prefix}blh_mean"] = float(t["blh"].mean())
        if physics:
            c_mask = (
                (non_rec if non_rec.any() else np.ones(len(t), dtype=bool))
                & np.isfinite(blh_raw)
                & np.isfinite(h_arr)
            )
            f[f"{prefix}blh_contact_frac"] = (
                float(
                    dt[c_mask][
                        h_arr[c_mask]
                        <= float(blh_factor) * np.maximum(blh_raw[c_mask], float(min_blh_m))
                    ].sum()
                    / dt[c_mask].sum()
                )
                if c_mask.any() and dt[c_mask].sum() > 0
                else np.nan
            )
    for diag in ("rh", "pressure", "temp"):
        if diag in t:
            f[f"{prefix}{diag}_mean"] = float(t[diag].mean())

    if horizons_h is not None:
        abs_age = np.abs(age_arr)
        blh_vals = (
            pd.to_numeric(t["blh"], errors="coerce").to_numpy(dtype=float) if "blh" in t else None
        )
        r_vals = (
            pd.to_numeric(t["rainfall"], errors="coerce").to_numpy(dtype=float)
            if (physics and "rainfall" in t)
            else None
        )
        for h0, h1 in horizons_h:
            tag = f"{float(h0):g}_{float(h1):g}h"
            band = np.isfinite(abs_age) & (abs_age > float(h0)) & (abs_age <= float(h1))
            has = bool(band.any())
            f[f"{prefix}pathlen_km_{tag}"] = (
                (float(np.nansum(step[band[1:]])) if len(step) > 0 else 0.0) if has else np.nan
            )
            hm = band & np.isfinite(h_arr)
            f[f"{prefix}height_mean_{tag}"] = (
                float(np.average(h_arr[hm], weights=dt[hm]))
                if (has and hm.any() and dt[hm].sum() > 0)
                else np.nan
            )
            if blh_vals is not None:
                bm = band & np.isfinite(blh_vals)
                f[f"{prefix}blh_mean_{tag}"] = (
                    float(np.average(blh_vals[bm], weights=dt[bm]))
                    if (has and bm.any() and dt[bm].sum() > 0)
                    else np.nan
                )
            if r_vals is not None:
                rm = band & np.isfinite(r_vals)
                f[f"{prefix}rain_mm_{tag}"] = (
                    (float(np.sum(np.maximum(0.0, r_vals[rm]) * dt[rm])) if rm.any() else 0.0)
                    if has
                    else np.nan
                )
            if physics:
                assert phys_w is not None
                for name, inside in region_masks.items():
                    f[f"{prefix}footprint_{name}_{tag}"] = (
                        float(phys_w[band & inside].sum()) if has else np.nan
                    )

    if min_hours is not None and span_h < min_hours - 1e-6:
        quality = {f"{prefix}n_endpoints", f"{prefix}age_max_h"}
        f = {k: (v if k in quality else np.nan) for k, v in f.items()}
    return f


def _resolve_tdump_paths(tdumps: str | Iterable[str | Path]) -> list[str]:
    paths = sorted(glob(tdumps)) if isinstance(tdumps, str) else [str(p) for p in tdumps]
    if not paths:
        raise ValueError(f"No tdump files matched: {tdumps!r}")
    return paths


def _iter_tdump_groups(tdumps: str | Iterable[str | Path]) -> Iterator[pd.DataFrame]:
    for p in _resolve_tdump_paths(tdumps):
        try:
            traj = read_trajectory_tdump(p)
        except Exception as exc:
            log.warning("Skipping trajectory file %s: %s", p, exc)
            continue
        for _, g in traj.groupby("traj"):
            yield g


def read_trajectory_endpoints(
    tdumps: str | Iterable[str | Path], *, min_hours: float | None = None, site: str | None = None
) -> pd.DataFrame:
    """Read HYSPLIT ``tdump`` files into a tidy receptor-stamped endpoints table."""
    chunks, n_short = [], 0
    for g in _iter_tdump_groups(tdumps):
        gs = g.sort_values("age_h", ascending=False).copy()
        age_vals = pd.to_numeric(gs["age_h"], errors="coerce").to_numpy(dtype=float)
        span_h = float(abs(age_vals[-1] - age_vals[0])) if len(age_vals) else 0.0
        if min_hours is not None and span_h < float(min_hours) - 1e-6:
            n_short += 1
            continue
        sr = gs.loc[gs["age_h"].abs().idxmin()]
        gs["receptor_date"] = pd.Timestamp(cast(Any, sr["datetime"]))
        gs["start_lat"], gs["start_lon"] = float(sr["lat"]), float(sr["lon"])
        gs["start_height"], gs["traj_id"] = round(float(sr["height"]), 1), int(sr["traj"])
        chunks.append(gs)
    if n_short:
        log.warning("Dropped %d truncated trajectories reaching back < %g h.", n_short, min_hours)
    if not chunks:
        return pd.DataFrame()
    raw = pd.concat(chunks, ignore_index=True).drop_duplicates(
        subset=["receptor_date", "start_lat", "start_lon", "start_height", "traj_id", "age_h"],
        keep="last",
    )
    if site is not None:
        raw["site"] = str(site)
    front = [
        "receptor_date",
        *(["site"] if site is not None else []),
        "start_lat",
        "start_lon",
        "start_height",
        "traj_id",
        "datetime",
        "age_h",
        "lat",
        "lon",
        "height",
    ]
    diag_cols = [c for c in ("pressure", "rainfall", "blh", "rh", "temp") if c in raw.columns]
    extra = [
        c for c in raw.columns if c not in front and c not in diag_cols and c not in _BASE_COLS
    ]
    return (
        raw[front + diag_cols + extra]
        .sort_values(["receptor_date", "start_height", "age_h"], ascending=[True, True, False])
        .reset_index(drop=True)
    )


def _check_one_receptor(frame: pd.DataFrame) -> None:
    if (
        frame[_START_LAT].max() - frame[_START_LAT].min() <= _SAME_PLACE_DEG
        and frame[_START_LON].max() - frame[_START_LON].min() <= _SAME_PLACE_DEG
    ):
        return
    places = frame[[_START_LAT, _START_LON]].round(2).drop_duplicates()
    shown = ", ".join(f"({a:g}, {b:g})" for a, b in places.head(4).itertuples(index=False))
    raise ValueError(
        f"The trajectories start from {len(places)} different places ({shown}{', ...' if len(places) > 4 else ''}): "
        "build each receptor's features on its own, tagged with a 'site' column if they are to be joined together."
    )


def build_trajectory_features(
    tdumps: str | Iterable[str | Path],
    *,
    source_regions: Mapping[str, tuple[float, float, float, float] | Any] | None = None,
    prefix: str = "traj_",
    physics: bool = False,
    date_col: str = "date",
    min_hours: float | None = None,
    blh_coupled: bool = True,
    blh_factor: float = 1.0,
    min_blh_m: float = 100.0,
    fallback_height_m: float | None = 1500.0,
    decay_hours: float | None = None,
    scavenging_coeff: float | None = None,
    horizons_h: Sequence[tuple[float, float]] | None = None,
    remainder: str | None = "other",
) -> pd.DataFrame:
    """Build a receptor-time feature table from HYSPLIT ``tdump`` files."""
    if source_regions and (overlaps := _overlapping_regions(source_regions)):
        log.warning(
            "Source regions overlap (%s): residence fractions may sum > 1.",
            ", ".join(f"{a} & {b}" for a, b in overlaps),
        )
    rows: list[dict[str, Any]] = []
    for g in _iter_tdump_groups(tdumps):
        start = g.loc[g["age_h"].abs().idxmin()]
        feats = trajectory_features(
            g,
            source_regions=source_regions,
            prefix=prefix,
            physics=physics,
            min_hours=min_hours,
            blh_coupled=blh_coupled,
            blh_factor=blh_factor,
            min_blh_m=min_blh_m,
            fallback_height_m=fallback_height_m,
            decay_hours=decay_hours,
            scavenging_coeff=scavenging_coeff,
            horizons_h=horizons_h,
            remainder=remainder,
        )
        rows.append(
            {
                date_col: pd.Timestamp(cast(Any, start["datetime"])),
                _START_LAT: float(start["lat"]),
                _START_LON: float(start["lon"]),
                _START_HEIGHT: round(float(start["height"]), 1),
                **feats,
            }
        )
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    _check_one_receptor(frame)
    frame = frame.drop(columns=[_START_LAT, _START_LON]).drop_duplicates(
        subset=[date_col, _START_HEIGHT], keep="last"
    )
    if (
        min_hours is not None
        and f"{prefix}age_max_h" in frame
        and (n_short := int((frame[f"{prefix}age_max_h"] < min_hours - 1e-6).sum()))
    ):
        log.warning(
            "%d of %d trajectories reach back < %g h (truncated); their features are NaN.",
            n_short,
            len(frame),
            min_hours,
        )
    heights = sorted(frame[_START_HEIGHT].unique())
    if len(heights) > 1:
        out = pd.concat(
            [
                part.drop(columns=_START_HEIGHT).set_index(date_col).add_suffix(f"_{h:g}m")
                for h, part in frame.groupby(_START_HEIGHT)
            ],
            axis=1,
        ).sort_index()
        log.info(
            "Trajectories start at %d heights (%s m): suffixed by height.",
            len(heights),
            ", ".join(f"{h:g}" for h in heights),
        )
    else:
        out = frame.drop(columns=_START_HEIGHT).set_index(date_col).sort_index()
    log.info("Built trajectory features: %d receptors × %d columns", len(out), out.shape[1])
    return out


def _naive_utc(values: Any) -> pd.Series:
    s = pd.Series(values).reset_index(drop=True)
    if not pd.api.types.is_datetime64_any_dtype(s):
        s = to_datetime_coerced(s, utc=True)
    if s.dt.tz is not None:
        s = s.dt.tz_convert("UTC").dt.tz_localize(None)
    return s.astype("datetime64[ns]")


def _release_interval(times: pd.Series, sites: pd.Series) -> pd.Timedelta | None:
    steps = (
        pd.DataFrame({"t": times.to_numpy(), "s": sites.to_numpy()})
        .sort_values(["s", "t"])
        .groupby("s")["t"]
        .diff()
        .dropna()
    )
    steps = steps[steps > pd.Timedelta(0)]
    return pd.Timedelta(steps.mode().iloc[0]) if len(steps) else None


def _apply_asof(
    left_df: pd.DataFrame,
    right_df: pd.DataFrame,
    tol: pd.Timedelta | None,
    by_col: str | None,
    pos: np.ndarray,
) -> None:
    matched = pd.merge_asof(
        left_df.sort_values("_t", kind="stable"),
        right_df.sort_values("_t", kind="stable"),
        on="_t",
        by=by_col,
        direction="backward",
        tolerance=tol - pd.Timedelta(1, "ns") if tol is not None else pd.Timedelta(0),
    )
    hit = matched["_pos"].notna().to_numpy()
    pos[matched["_row"].to_numpy()[hit]] = matched["_pos"].to_numpy()[hit].astype(np.int64)


def _hours(td: pd.Timedelta) -> str:
    return f"{td / pd.Timedelta(hours=1):g} h"


def join_trajectory_features(
    df: pd.DataFrame,
    features: pd.DataFrame,
    *,
    date_col: str = "date",
    site_col: str = "site",
    tolerance: str | pd.Timedelta | None = None,
) -> pd.DataFrame:
    """Backward-join receptor trajectory features onto a time-series panel within ``tolerance``."""
    when = (
        _naive_utc(df[date_col])
        if date_col in df.columns
        else (_naive_utc(df.index) if isinstance(df.index, pd.DatetimeIndex) else None)
    )
    if when is None:
        raise KeyError(f"df has no {date_col!r} column and no DatetimeIndex")
    ftimes = (
        _naive_utc(features[date_col])
        if date_col in features.columns
        else (
            _naive_utc(features.index)
            if isinstance(features.index, pd.DatetimeIndex) or features.index.dtype == object
            else None
        )
    )
    if ftimes is None:
        raise KeyError(f"features have no {date_col!r} column and no DatetimeIndex")
    cols = [c for c in features.columns if c not in (date_col, site_col)]
    if not cols:
        raise ValueError("features hold no feature columns")

    fsite = (
        features[site_col].astype(str).reset_index(drop=True)
        if site_col in features.columns
        else pd.Series("", index=ftimes.index)
    )
    by_site, feature_sites = (
        site_col in features.columns and site_col in df.columns,
        sorted(set(fsite)),
    )
    if site_col in features.columns and not by_site and len(feature_sites) > 1:
        raise ValueError(
            f"features hold {len(feature_sites)} sites ({', '.join(feature_sites)}) but df has no {site_col!r} column to match them on"
        )
    known = ftimes.notna()
    dup = pd.DataFrame({"t": ftimes, "s": fsite})[known].duplicated()
    if dup.any():
        raise ValueError(
            f"features hold {int(dup.sum())} more row(s) for a receptor time already given (e.g. {ftimes[known][dup].iloc[0]}{' at one site' if by_site else ''}); keep one per time"
        )

    tol: pd.Timedelta | None = None
    tol_by_site: dict[str, pd.Timedelta | None] | None = None
    if tolerance is not None:
        tol = pd.Timedelta(tolerance)
        if not tol > pd.Timedelta(0):
            raise ValueError(f"tolerance must be positive, got {tolerance!r}")
    elif by_site:
        tol_by_site = {
            s: _release_interval(ftimes[(fsite == s) & known], fsite[(fsite == s) & known])
            for s in feature_sites
        }
    else:
        tol = _release_interval(ftimes[known], fsite[known])

    left = pd.DataFrame({"_t": when.to_numpy(), "_row": np.arange(len(df))})
    right = pd.DataFrame({"_t": ftimes.to_numpy(), "_pos": np.arange(len(features))})
    if by_site:
        left["_site"], right["_site"] = df[site_col].astype(str).to_numpy(), fsite.to_numpy()
    left_known, right_known = left[left["_t"].notna()], right[right["_t"].notna()]
    pos = np.full(len(df), -1, dtype=np.int64)
    if tol_by_site is not None:
        for site_name, lpart in left_known.groupby("_site"):
            rpart = right_known[right_known["_site"] == str(site_name)]
            if not rpart.empty:
                _apply_asof(lpart, rpart, tol_by_site.get(str(site_name)), None, pos)
    else:
        _apply_asof(left_known, right_known, tol, "_site" if by_site else None, pos)

    in_scope = (
        df[site_col].astype(str).isin(feature_sites).to_numpy()
        if by_site
        else np.ones(len(df), dtype=bool)
    )
    block = features[cols].reset_index(drop=True).reindex(pos)
    out, replaced = df.copy(), [c for c in cols if c in df.columns]
    for c in cols:
        values = block[c].to_numpy()
        out[c] = (
            values
            if in_scope.all()
            else np.where(
                in_scope, values, out[c].to_numpy() if c in replaced else np.full(len(out), np.nan)
            )
        )

    n_hit, n_scope = int((pos >= 0).sum()), int(in_scope.sum())
    gap = (
        f"less than {_hours(tol)} before"
        if tol is not None
        else (
            "less than its site's release interval before"
            if tol_by_site is not None
            else "at the same time as"
        )
    )
    log.info(
        "Joined %d trajectory feature column(s): %d of %d rows took a trajectory (%s).",
        len(cols),
        n_hit,
        n_scope,
        f"the latest to arrive, if {gap} the row"
        if (tol is not None or tol_by_site is not None)
        else "one arriving with it",
    )
    if replaced:
        log.info("Replaced column(s) the panel already had: %s", ", ".join(replaced))
    if (
        site_col in df.columns
        and site_col not in features.columns
        and (n_sites := df[site_col].nunique()) > 1
    ):
        log.warning(
            "The features have no %r column, so the rows of all %d of the panel's sites took the same trajectories.",
            site_col,
            n_sites,
        )
    if by_site and (absent := [s for s in feature_sites if s not in set(left["_site"])]):
        log.warning(
            "No rows of site(s) %s in the panel's %r column; their trajectories were not used.",
            ", ".join(absent),
            site_col,
        )
    if not n_hit:
        log.warning(
            "No row took a trajectory: none arrived %s any of the panel's times (%s → %s); they arrive %s → %s.",
            gap,
            when.min(),
            when.max(),
            ftimes.min(),
            ftimes.max(),
        )
    return out


def _filter_met_files(
    paths: list[str],
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
    *,
    pad_h: float = _MET_RECORD_PAD_H,
) -> list[str]:
    pad = pd.Timedelta(hours=pad_h)
    lo, hi = window_start - pad, window_end + pad
    return [
        p
        for p in paths
        if (span := _gdas1_file_range(p)) is None or (span[1] >= lo and span[0] <= hi)
    ]


def _missing_gdas1_files(
    paths: list[str],
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
    *,
    pad_h: float = _MET_RECORD_PAD_H,
) -> list[str] | None:
    if any(_gdas1_file_range(p) is None for p in paths):
        return None
    pad, have = pd.Timedelta(hours=pad_h), {Path(p).name for p in paths}
    return [n for n in gdas1_filenames(window_start - pad, window_end + pad) if n not in have]


def _control_text(
    time: pd.Timestamp,
    lat: float,
    lon: float,
    height_m: float | Sequence[float],
    hours_back: int,
    met_files: list[str],
    tdump_name: str,
    *,
    top_of_model: float,
    vert_motion: int,
) -> str:
    ts = pd.Timestamp(time)
    heights = (
        [float(h) for h in height_m]
        if isinstance(height_m, Sequence) and not isinstance(height_m, str | bytes)
        else [float(height_m)]
    )
    lines = [
        ts.strftime("%y %m %d %H %M" if ts.minute else "%y %m %d %H"),
        str(len(heights)),
        *(f"{float(lat):.4f} {float(lon):.4f} {h:.1f}" for h in heights),
        str(-abs(int(hours_back))),
        str(int(vert_motion)),
        f"{float(top_of_model):.1f}",
        str(len(met_files)),
    ]
    for mf in met_files:
        ab = os.path.abspath(os.path.expanduser(str(mf)))
        lines.extend([os.path.dirname(ab) + os.sep, os.path.basename(ab)])
    lines.extend(["./", tdump_name])
    return "\n".join(lines) + "\n"


def _setup_cfg_text(diagnostics: Iterable[str]) -> str:
    wanted = set(diagnostics)
    if unknown := wanted - set(_DIAG_SETUP_FLAGS):
        raise ValueError(f"Unknown diagnostic(s) {sorted(unknown)}; choose from {ALL_DIAGNOSTICS}")
    return (
        "\n".join(
            [
                "&SETUP",
                *(
                    f"{flag} = {1 if name in wanted else 0},"
                    for name, flag in _DIAG_SETUP_FLAGS.items()
                ),
                "/",
            ]
        )
        + "\n"
    )


def _utc(ts: pd.Timestamp) -> pd.Timestamp:
    return ts.tz_convert("UTC").tz_localize(None) if ts.tzinfo is not None else ts


def _run_hyts(
    exe: str, work: Path, timeout: float, stop: threading.Event | None
) -> subprocess.CompletedProcess[str] | None:
    proc = subprocess.Popen(
        [exe],
        cwd=work,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.monotonic() + timeout
    while True:
        left = deadline - time.monotonic()
        try:
            out, err = proc.communicate(
                timeout=max(0.0, min(left, 0.2) if stop is not None else left)
            )
        except subprocess.TimeoutExpired:
            if stop is not None and stop.is_set():
                proc.kill()
                proc.communicate()
                return None
            if time.monotonic() >= deadline:
                proc.kill()
                proc.communicate()
                raise
            continue
        return subprocess.CompletedProcess([exe], proc.returncode, out, err)


def run_back_trajectories(
    times: Iterable[Any],
    lat: float,
    lon: float,
    *,
    met_files: str | Iterable[str],
    hysplit_exec: str | Path,
    height_m: float = 500.0,
    heights_m: Sequence[float] | None = None,
    hours_back: int = 72,
    work_dir: str | Path | None = None,
    top_of_model: float = 10000.0,
    vert_motion: int = 0,
    diagnostics: Iterable[str] = ALL_DIAGNOSTICS,
    source_regions: Mapping[str, tuple[float, float, float, float] | Any] | None = None,
    prefix: str = "traj_",
    physics: bool = False,
    min_hours: float | None = None,
    blh_coupled: bool = True,
    blh_factor: float = 1.0,
    min_blh_m: float = 100.0,
    fallback_height_m: float | None = 1500.0,
    decay_hours: float | None = None,
    scavenging_coeff: float | None = None,
    horizons_h: Sequence[tuple[float, float]] | None = None,
    n_workers: int = 1,
    timeout: int = 600,
    stop: threading.Event | None = None,
) -> pd.DataFrame:
    """Orchestrate HYSPLIT ``hyts_std`` back-trajectory runs and build receptor features."""
    exe = os.path.abspath(os.path.expanduser(str(hysplit_exec)))
    if not os.access(exe, os.X_OK):
        raise FileNotFoundError(f"hyts_std not found or not executable: {exe}")
    start_heights: float | list[float]
    if heights_m is not None:
        h_list = [float(h) for h in heights_m]
        if not h_list or any((not np.isfinite(h) or h <= 0.0) for h in h_list):
            raise ValueError(f"heights_m must contain positive finite altitudes, got {heights_m!r}")
        start_heights = h_list[0] if len(h_list) == 1 else h_list
    else:
        start_heights = float(height_m)
    workers = int(n_workers)
    if workers < 1:
        raise ValueError(f"n_workers must be >= 1, got {n_workers}")

    mets = [
        os.path.abspath(os.path.expanduser(str(m)))
        for m in ([met_files] if isinstance(met_files, str | Path) else list(met_files))
    ]
    if not mets:
        raise ValueError("No met files given")
    if missing := [m for m in mets if not os.path.exists(m)]:
        raise FileNotFoundError(f"Met file(s) not found: {missing}")

    work = Path(work_dir).expanduser() if work_dir else Path(tempfile.mkdtemp(prefix="nm_traj_"))
    work.mkdir(parents=True, exist_ok=True)
    if not (work / "ASCDATA.CFG").exists():
        ascdata = Path(exe).resolve().parents[1] / "bdyfiles" / "ASCDATA.CFG"
        if ascdata.exists():
            shutil.copy(ascdata, work / "ASCDATA.CFG")
        else:
            log.warning("ASCDATA.CFG not found at %s; hyts_std may abort (sfcinp).", ascdata)
    (work / "SETUP.CFG").write_text(_setup_cfg_text(diagnostics))

    stamps = list(dict.fromkeys(ts for t in times if not pd.isna(ts := _utc(pd.Timestamp(t)))))
    window, tdumps, uncovered, stopped, every = (
        pd.Timedelta(hours=abs(hours_back)),
        [],
        [],
        False,
        max(1, len(stamps) // 10),
    )

    def _run_one(ts: pd.Timestamp, run_dir: Path, cleanup: bool) -> str | None:
        nonlocal stopped
        if stop is not None and stop.is_set():
            stopped = True
            return None
        name = "tdump_" + ts.strftime("%Y%m%d%H%M" if ts.minute else "%Y%m%d%H")
        run_mets = _filter_met_files(mets, ts - window, ts)
        if not run_mets:
            uncovered.append(ts)
            return None
        out = work / name
        out.unlink(missing_ok=True)
        if cleanup:
            run_dir.mkdir(parents=True, exist_ok=True)
            for cfg_name in ("ASCDATA.CFG", "SETUP.CFG"):
                if (src_cfg := work / cfg_name).exists():
                    shutil.copy(src_cfg, run_dir / cfg_name)
        try:
            (run_dir / "CONTROL").write_text(
                _control_text(
                    ts,
                    lat,
                    lon,
                    start_heights,
                    hours_back,
                    run_mets,
                    name,
                    top_of_model=top_of_model,
                    vert_motion=vert_motion,
                )
            )
            try:
                r = _run_hyts(exe, run_dir, timeout, stop)
            except subprocess.TimeoutExpired:
                log.warning("hyts_std timed out (%ds) for receptor %s", timeout, ts)
                return None
            if r is None:
                stopped = True
                return None
            if r.returncode == 137:
                raise RuntimeError(
                    f"hyts_std was killed (exit 137) — likely macOS Gatekeeper quarantine.\n  xattr -dr com.apple.quarantine {Path(exe).parents[1]}"
                )
            produced = run_dir / name
            if not produced.exists():
                log.warning(
                    "No tdump for %s (hyts_std rc=%s): %s",
                    ts,
                    r.returncode,
                    (r.stderr or r.stdout or "").strip().replace("\n", " ")[:200],
                )
                return None
            if cleanup:
                shutil.move(str(produced), str(out))
            return str(out)
        finally:
            if cleanup:
                shutil.rmtree(run_dir, ignore_errors=True)

    if workers == 1 or len(stamps) <= 1:
        for i, ts in enumerate(stamps, 1):
            if stop is not None and stop.is_set():
                stopped = True
                break
            progress.report(i - 1, len(stamps))
            if (res_path := _run_one(ts, work, False)) is not None:
                tdumps.append(res_path)
            if i % every == 0 and i < len(stamps):
                log.info("hyts_std: %d of %d receptor times run", i, len(stamps))
    else:
        progress.report(0, len(stamps))
        ordered: list[str | None] = [None] * len(stamps)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for done_cnt, (i, fut) in enumerate(
                [
                    (i, pool.submit(_run_one, ts, work / f".run_{i}", True))
                    for i, ts in enumerate(stamps)
                ],
                start=1,
            ):
                ordered[i] = fut.result()
                progress.report(done_cnt, len(stamps))
        tdumps = [p for p in ordered if p is not None]

    if uncovered:
        spans = [sp for sp in map(_gdas1_file_range, mets) if sp is not None]
        log.warning(
            "%d of %d receptor times skipped: no met file covers their %d-h window (e.g. %s); met spans %s → %s.",
            len(uncovered),
            len(stamps),
            abs(hours_back),
            uncovered[0],
            min(sp[0] for sp in spans),
            max(sp[1] for sp in spans),
        )
    if stopped:
        log.warning("Stopped after %d of %d receptor times.", len(tdumps), len(stamps))
        if not tdumps:
            return pd.DataFrame()
    if not tdumps:
        raise RuntimeError(
            "No trajectories produced. "
            + (
                "No met file covers the receptor times' backward windows."
                if uncovered and len(uncovered) == len(stamps)
                else "Check met coverage of the backward window, the CONTROL settings, and the hyts_std path."
            )
        )
    log.info("Ran %d back-trajectories -> %s", len(tdumps), work)
    feats = build_trajectory_features(
        tdumps,
        source_regions=source_regions,
        prefix=prefix,
        physics=physics,
        min_hours=min_hours,
        blh_coupled=blh_coupled,
        blh_factor=blh_factor,
        min_blh_m=min_blh_m,
        fallback_height_m=fallback_height_m,
        decay_hours=decay_hours,
        scavenging_coeff=scavenging_coeff,
        horizons_h=horizons_h,
    )
    age_col = f"{prefix}age_max_h"
    if (
        min_hours is None
        and age_col in feats
        and (n_short := int((feats[age_col] < abs(hours_back) - 1e-6).sum()))
    ):
        log.warning(
            "%d of %d trajectories stopped short of hours_back=%d; see %s, or pass min_hours.",
            n_short,
            len(feats),
            abs(hours_back),
            age_col,
        )
    return feats
