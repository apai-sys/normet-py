# src/normet/causal/spatial.py
"""Spatial diagnostics, SUTVA donor screening, and donut-hole sensitivity for SCM."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..utils.logging import get_logger
from ._common import _resolve_std_backend

log = get_logger(__name__)

__all__ = [
    "bearing",
    "donut_hole_sensitivity",
    "donor_spatial_summary",
    "haversine",
    "screen_donors",
    "spatial_summary",
]

_SECTOR_LABELS_8 = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")


def haversine(
    lat1: float | np.ndarray,
    lon1: float | np.ndarray,
    lat2: float | np.ndarray,
    lon2: float | np.ndarray,
) -> np.ndarray:
    """Great-circle distance in km between ``(lat1, lon1)`` and ``(lat2, lon2)`` (degrees)."""
    r1, r2 = np.asarray(lat1, dtype=float), np.asarray(lat2, dtype=float)
    l1, l2 = np.asarray(lon1, dtype=float), np.asarray(lon2, dtype=float)
    phi1, phi2 = np.radians(r1), np.radians(r2)
    a = (
        np.sin(np.radians(r2 - r1) / 2.0) ** 2
        + np.cos(phi1) * np.cos(phi2) * np.sin(np.radians(l2 - l1) / 2.0) ** 2
    )
    return 6371.0 * 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))


def bearing(
    lat1: float | np.ndarray,
    lon1: float | np.ndarray,
    lat2: float | np.ndarray,
    lon2: float | np.ndarray,
) -> np.ndarray:
    """Initial great-circle bearing in degrees ``[0, 360)`` from ``(lat1, lon1)`` to ``(lat2, lon2)``."""
    r1, r2 = np.radians(np.asarray(lat1, dtype=float)), np.radians(np.asarray(lat2, dtype=float))
    dlambda = np.radians(np.asarray(lon2, dtype=float)) - np.radians(np.asarray(lon1, dtype=float))
    theta = np.arctan2(
        np.sin(dlambda) * np.cos(r2),
        np.cos(r1) * np.sin(r2) - np.sin(r1) * np.cos(r2) * np.cos(dlambda),
    )
    return np.degrees((theta + 2.0 * np.pi) % (2.0 * np.pi))


def _unit_coordinates(
    df: pd.DataFrame, *, unit_col: str, lat_col: str, lon_col: str
) -> pd.DataFrame:
    """Return one median ``(lat, lon)`` coordinate row per unit."""
    if lat_col not in df.columns or lon_col not in df.columns:
        raise ValueError(f"`df` must contain the coordinate columns {lat_col!r} and {lon_col!r}.")
    coords = df[[unit_col, lat_col, lon_col]].copy()
    coords[lat_col] = pd.to_numeric(coords[lat_col], errors="coerce")
    coords[lon_col] = pd.to_numeric(coords[lon_col], errors="coerce")
    coords = coords.dropna(subset=[lat_col, lon_col])
    if coords.empty:
        raise ValueError(f"No unit in `df` has finite {lat_col!r}/{lon_col!r} values.")
    return coords.groupby(unit_col, as_index=True)[[lat_col, lon_col]].median()


def _sector_label(bearing_deg: float, n_sectors: int) -> str:
    """Name the compass sector a bearing falls in; sector ``k`` is centred on ``k * 360/n``.

    A compass point names the arc around it: "N" is 337.5-22.5 degrees, not
    0-45, so a donor due east (a same-latitude leg starts a fraction of a degree
    north of 90) reads "E", and ``exclude_sectors=["NE"]`` drops the arc around
    north-east. The wind rose bins directions the same way.
    """
    width = 360.0 / n_sectors
    idx = int(((float(bearing_deg) % 360.0) + width / 2.0) // width) % n_sectors
    return _SECTOR_LABELS_8[idx] if n_sectors == 8 else str(idx)


def donor_spatial_summary(
    df: pd.DataFrame,
    donors: list[str],
    treated_unit: str,
    *,
    unit_col: str = "unit",
    lat_col: str = "lat",
    lon_col: str = "lon",
    n_sectors: int = 8,
    weights: pd.Series | None = None,
) -> pd.DataFrame:
    """Compute each donor's great-circle distance, compass bearing, and sector from ``treated_unit``."""
    coords = _unit_coordinates(df, unit_col=unit_col, lat_col=lat_col, lon_col=lon_col)
    if treated_unit not in coords.index:
        raise ValueError(f"`treated_unit` {treated_unit!r} has no coordinate in `df`.")
    tlat, tlon = (
        float(np.asarray(coords.loc[treated_unit, lat_col])),
        float(np.asarray(coords.loc[treated_unit, lon_col])),
    )

    rows = []
    for d in donors:
        if d in coords.index:
            dlat, dlon = (
                float(np.asarray(coords.loc[d, lat_col])),
                float(np.asarray(coords.loc[d, lon_col])),
            )
            brg = float(np.asarray(bearing(tlat, tlon, dlat, dlon)))
            rows.append(
                {
                    "donor": d,
                    "distance_km": float(np.asarray(haversine(tlat, tlon, dlat, dlon))),
                    "bearing_deg": brg,
                    "sector": _sector_label(brg, n_sectors),
                }
            )
        else:
            rows.append({"donor": d, "distance_km": np.nan, "bearing_deg": np.nan, "sector": "?"})
    out = pd.DataFrame(rows, columns=["donor", "distance_km", "bearing_deg", "sector"]).set_index(
        "donor"
    )
    if weights is not None:
        w = pd.Series(weights, dtype=float)
        out["weight"] = out.index.map(lambda d: float(w[d]) if d in w.index else np.nan)
    return out


def spatial_summary(
    donor_df: pd.DataFrame, *, n_donors: int | None = None, n_sectors: int = 8
) -> dict[str, Any]:
    """Pool-level centroid offset, bearing, and compass-sector coverage from :func:`donor_spatial_summary`."""
    placed = donor_df.dropna(subset=["distance_km"])
    n_placed = int(len(placed))
    n_missing = max(int((n_donors if n_donors is not None else n_placed) - n_placed), 0)
    if n_placed == 0:
        return {
            "centroid_offset_km": np.nan,
            "centroid_bearing_deg": np.nan,
            "sector_coverage": [],
            "sector_fraction": 0.0,
            "n_donors_placed": 0,
            "n_donors_missing": n_missing,
        }

    rad = np.deg2rad(placed["bearing_deg"].to_numpy(dtype=float))
    d = placed["distance_km"].to_numpy(dtype=float)
    east_vec, north_vec = d * np.sin(rad), d * np.cos(rad)
    pool_east, pool_north = float(np.mean(east_vec)), float(np.mean(north_vec))
    pool_offset_km = float(np.hypot(pool_east, pool_north))
    pool_bearing_deg = float(
        np.degrees((np.arctan2(pool_east, pool_north) + 2.0 * np.pi) % (2.0 * np.pi))
    )

    east, north = pool_east, pool_north
    if "weight" in placed.columns:
        w_abs = np.abs(
            pd.to_numeric(placed["weight"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        )
        w_sum = float(np.sum(w_abs))
        if np.isfinite(w_sum) and w_sum > 1e-12:
            w_norm = w_abs / w_sum
            east = float(np.sum(w_norm * east_vec))
            north = float(np.sum(w_norm * north_vec))

    counts = placed["sector"].value_counts()
    sectors = sorted(
        counts.index, key=lambda s: float(placed.loc[placed["sector"] == s, "bearing_deg"].min())
    )
    out: dict[str, Any] = {
        "centroid_offset_km": float(np.hypot(east, north)),
        "centroid_bearing_deg": float(
            np.degrees((np.arctan2(east, north) + 2.0 * np.pi) % (2.0 * np.pi))
        ),
        "sector_coverage": [(s, int(counts[s])) for s in sectors],
        "sector_fraction": len(sectors) / float(n_sectors) if n_sectors else np.nan,
        "n_donors_placed": n_placed,
        "n_donors_missing": n_missing,
    }
    if "weight" in placed.columns:
        out["pool_centroid_offset_km"] = pool_offset_km
        out["pool_centroid_bearing_deg"] = pool_bearing_deg
    return out


def screen_donors(
    df: pd.DataFrame,
    donors: list[str],
    treated_unit: str,
    *,
    unit_col: str = "unit",
    lat_col: str = "lat",
    lon_col: str = "lon",
    min_distance_km: float | None = None,
    max_distance_km: float | None = None,
    exclude_sectors: Sequence[str] | None = None,
    n_sectors: int = 8,
    endpoints: pd.DataFrame | None = None,
    transport_mode: str = "donor_back",
    transport_radius_km: float = 50.0,
    max_exposure_frac: float = 0.10,
    blh_coupled: bool = True,
    site_col: str = "site",
    transport_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Screen donors for spatial donut-hole proximity, excluded compass sectors, and trajectory spillover."""
    if min_distance_km is not None and float(min_distance_km) < 0.0:
        raise ValueError(f"min_distance_km must be >= 0, got {min_distance_km}")
    if max_distance_km is not None and float(max_distance_km) <= 0.0:
        raise ValueError(f"max_distance_km must be > 0, got {max_distance_km}")
    if (
        min_distance_km is not None
        and max_distance_km is not None
        and float(min_distance_km) > float(max_distance_km)
    ):
        raise ValueError("min_distance_km cannot exceed max_distance_km.")

    summary = donor_spatial_summary(
        df,
        donors,
        treated_unit,
        unit_col=unit_col,
        lat_col=lat_col,
        lon_col=lon_col,
        n_sectors=n_sectors,
    )
    excl_sec = set(exclude_sectors) if exclude_sectors else set()
    reasons: dict[str, list[str]] = {d: [] for d in donors}
    for d in donors:
        dist, sec = float(np.asarray(summary.loc[d, "distance_km"])), str(summary.loc[d, "sector"])
        if min_distance_km is not None and np.isfinite(dist) and dist < float(min_distance_km):
            reasons[d].append("within_donut")
        if max_distance_km is not None and np.isfinite(dist) and dist > float(max_distance_km):
            reasons[d].append("beyond_max_distance")
        if excl_sec and sec in excl_sec:
            reasons[d].append("excluded_sector")

    if endpoints is not None:
        from ..analysis.transport import screen_donor_transport

        coords = _unit_coordinates(df, unit_col=unit_col, lat_col=lat_col, lon_col=lon_col)
        placed = [d for d in donors if d in coords.index]
        donor_coords_df = pd.DataFrame(
            {
                "unit": placed,
                "lat": [float(np.asarray(coords.loc[d, lat_col])) for d in placed],
                "lon": [float(np.asarray(coords.loc[d, lon_col])) for d in placed],
            }
        )
        tr_df = screen_donor_transport(
            endpoints,
            float(np.asarray(coords.loc[treated_unit, lat_col])),
            float(np.asarray(coords.loc[treated_unit, lon_col])),
            donor_coords_df,
            mode=transport_mode,
            unit_col="unit",
            lat_col="lat",
            lon_col="lon",
            site_col=site_col,
            radius_km=transport_radius_km,
            blh_coupled=blh_coupled,
            max_exposure_frac=max_exposure_frac,
            **(transport_kwargs or {}),
        )
        if not tr_df.empty:
            tr_idx = tr_df.set_index("unit").reindex(donors)
            for col in ("hit_frac", "mean_footprint", "role"):
                summary[col] = tr_idx[col]
            flagged_ser = tr_idx["flagged"].fillna(False).astype(bool)
            summary["transport_flagged"] = flagged_ser
            for d in donors:
                if bool(flagged_ser.loc[d]):
                    reasons[d].append("transport_spillover")
        else:
            summary["hit_frac"] = summary["mean_footprint"] = np.nan
            summary["role"], summary["transport_flagged"] = pd.NA, False

    summary["kept"] = [not reasons[d] for d in donors]
    summary["drop_reason"] = [",".join(reasons[d]) if reasons[d] else "" for d in donors]
    return {
        "kept_donors": [d for d in donors if not reasons[d]],
        "dropped_donors": [d for d in donors if reasons[d]],
        "reasons": {d: r for d, r in reasons.items() if r},
        "summary": summary,
    }


def donut_hole_sensitivity(
    df: pd.DataFrame,
    *,
    date_col: str,
    unit_col: str,
    outcome_col: str,
    treated_unit: str,
    cutoff_date: str,
    donors: list[str] | None = None,
    lat_col: str = "lat",
    lon_col: str = "lon",
    radii_km: Sequence[float] = (0.0, 25.0, 50.0, 100.0),
    endpoints: pd.DataFrame | None = None,
    transport_mode: str = "donor_back",
    transport_radius_km: float = 50.0,
    max_exposure_frac: float = 0.10,
    blh_coupled: bool = True,
    site_col: str = "site",
    scm_backend: str = "ascm",
    min_donors: int = 3,
    **scm_kwargs: Any,
) -> pd.DataFrame:
    """Assess ATT sensitivity across spatial donut-hole exclusion radii and optional trajectory screening."""
    from .diagnostics import scm_diagnostics
    from .run_scm import run_scm

    all_units = sorted(pd.unique(df[unit_col]))
    base_donors = [u for u in (donors if donors is not None else all_units) if u != treated_unit]
    if not base_donors:
        raise ValueError("No valid donor units available for sensitivity analysis.")

    backend_eff = (scm_backend or "ascm").lower()
    fit_fn = _resolve_std_backend(backend_eff)
    if fit_fn is None and backend_eff != "mlscm":
        raise ValueError(f"Unsupported scm_backend: {scm_backend}")

    specs: list[tuple[str, float | None, bool]] = []
    seen_specs: set[str] = set()
    for r in radii_km:
        r_val = float(r)
        name = "all" if r_val <= 0.0 else f"donut>={r_val:g}km"
        if name not in seen_specs:
            specs.append((name, r_val if r_val > 0.0 else None, False))
            seen_specs.add(name)
    if endpoints is not None:
        specs.append(("transport_screened", None, True))

    rows, fits = [], {}
    for spec_name, min_r, use_tp in specs:
        scr = screen_donors(
            df,
            base_donors,
            treated_unit,
            unit_col=unit_col,
            lat_col=lat_col,
            lon_col=lon_col,
            min_distance_km=min_r,
            endpoints=endpoints if use_tp else None,
            transport_mode=transport_mode,
            transport_radius_km=transport_radius_km,
            max_exposure_frac=max_exposure_frac,
            blh_coupled=blh_coupled,
            site_col=site_col,
        )
        kept, n_dropped = scr["kept_donors"], len(scr["dropped_donors"])
        row: dict[str, Any] = {
            "spec": spec_name,
            "radius_km": 0.0 if min_r is None else float(min_r),
            "transport_screened": bool(use_tp),
            "n_donors": len(kept),
            "n_dropped": n_dropped,
        }
        if len(kept) < int(min_donors):
            log.warning(
                "donut_hole_sensitivity[%s]: only %d donor(s) remain (< min_donors=%d); skipping.",
                spec_name,
                len(kept),
                int(min_donors),
            )
            row.update(
                {
                    k: float("nan")
                    for k in (
                        "att",
                        "att_cum",
                        "pre_rmse",
                        "pre_r2",
                        "pre_trend_p",
                        "effective_n_donors",
                    )
                }
            )
            rows.append(row)
            continue

        common = {
            "df": df,
            "date_col": date_col,
            "unit_col": unit_col,
            "outcome_col": outcome_col,
            "treated_unit": treated_unit,
            "cutoff_date": cutoff_date,
            "donors": kept,
            **scm_kwargs,
        }
        fit_res = fit_fn(**common) if fit_fn is not None else run_scm(scm_backend="mlscm", **common)
        diag = scm_diagnostics(fit_res, cutoff_date)
        fits[spec_name] = fit_res
        row.update(
            att=float(diag["att"]),
            att_cum=float(diag["att_cum"]),
            pre_rmse=float(diag["pre_rmse"]),
            pre_r2=float(diag["pre_r2"]),
            pre_trend_p=float(diag["pre_trend"]["p_slope"]),
            effective_n_donors=float(diag["effective_n_donors"]),
        )
        rows.append(row)

    out_df = pd.DataFrame(rows)
    out_df.attrs["fits"] = fits
    return out_df
