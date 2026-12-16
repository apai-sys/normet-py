# src/normet/analysis/transport.py
"""Lagrangian transport analysis: receptor grids (WPSCF/WCWT), footprint inversion, clustering, and donor screening."""

from __future__ import annotations

import re
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..core.exceptions import ConfigError
from ..io.trajectory import (
    _endpoint_weights_flat_frame,
    _haversine_km,
    _naive_utc,
    _overlapping_regions,
    _region_mask,
    _remainder_name,
    is_trajectory_qc_column,
    require_back_trajectory_ages,
)
from ..utils.logging import get_logger

log = get_logger(__name__)

__all__ = [
    "ReceptorGridResult",
    "FootprintInversionResult",
    "MultisiteInversionResult",
    "TrajectoryClusterResult",
    "gridded_receptor_model",
    "wpscf",
    "wcwt",
    "build_footprint_matrix",
    "invert_source_footprints",
    "invert_multisite_footprints",
    "cluster_trajectories",
    "screen_donor_transport",
]

_KM_PER_DEG_LAT = 111.195
_HORIZON_SUFFIX_RE = re.compile(r"_\d+(?:\.\d+)?_\d+(?:\.\d+)?h$")


@dataclass
class ReceptorGridResult:
    """Output of gridded trajectory receptor models (:func:`wpscf`, :func:`wcwt`)."""

    method: str
    lon_edges: np.ndarray
    lat_edges: np.ndarray
    lon_centers: np.ndarray
    lat_centers: np.ndarray
    field: np.ndarray
    weighted: np.ndarray
    weight_matrix: np.ndarray
    exposure: np.ndarray
    count: np.ndarray
    receptor_lat: float
    receptor_lon: float
    threshold: float | None
    n_matched_trajectories: int

    def to_dataframe(self) -> pd.DataFrame:
        """Non-empty grid cells as a long DataFrame sorted by weighted intensity."""
        cols = ["lat", "lon", "value", "weighted", "weight", "exposure", "count"]
        vi, vj = np.nonzero(self.count > 0)
        if not len(vi):
            return pd.DataFrame(columns=cols)
        rows = [
            {
                "lat": float(self.lat_centers[i]),
                "lon": float(self.lon_centers[j]),
                "value": float(self.field[i, j]),
                "weighted": float(self.weighted[i, j]),
                "weight": float(self.weight_matrix[i, j]),
                "exposure": float(self.exposure[i, j]),
                "count": int(self.count[i, j]),
            }
            for i, j in zip(vi, vj, strict=True)
        ]
        return (
            pd.DataFrame(rows, columns=cols)
            .sort_values(["weighted", "exposure"], ascending=[False, False], na_position="last")
            .reset_index(drop=True)
        )


@dataclass
class FootprintInversionResult:
    """Result of regularized source-region footprint inversion."""

    intercept: float
    regions: pd.DataFrame
    contributions: pd.DataFrame
    alpha: float
    r2: float
    rmse: float
    n_obs: int
    rolling_beta: pd.DataFrame | None = None
    effective_rank: int = 0
    condition_number: float = float("nan")
    identifiable: bool = True


@dataclass
class MultisiteInversionResult:
    """Result of multi-receptor joint footprint inversion."""

    intercepts: dict[str, float]
    regions: pd.DataFrame
    site_metrics: pd.DataFrame
    contributions: pd.DataFrame
    alpha: float
    spatial_alpha: float
    r2: float
    rmse: float
    n_obs: int
    effective_rank: int = 0
    condition_number: float = float("nan")
    identifiable: bool = True


@dataclass
class TrajectoryClusterResult:
    """Result of hierarchical back-trajectory clustering."""

    labels: pd.Series
    centroids: pd.DataFrame
    summary: pd.DataFrame
    tsv: pd.DataFrame
    n_clusters: int


def _resolve_series_frame(
    series: pd.Series | pd.DataFrame, *, value_col: str | None = None, date_col: str = "date"
) -> pd.DataFrame:
    """Normalise a target Series/DataFrame into tidy ``[_t, _y]`` sorted by UTC time."""
    if isinstance(series, pd.Series):
        if not isinstance(series.index, pd.DatetimeIndex):
            raise TypeError("Target Series must have a DatetimeIndex.")
        times = _naive_utc(series.index)
        vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    elif isinstance(series, pd.DataFrame):
        if date_col in series.columns:
            times = _naive_utc(series[date_col])
        elif isinstance(series.index, pd.DatetimeIndex):
            times = _naive_utc(series.index)
        else:
            raise KeyError(f"series has no {date_col!r} column and no DatetimeIndex.")
        col = value_col
        if col is None:
            col = next(
                (
                    c
                    for c in ("normalised", "emi_total", "value", "observed")
                    if c in series.columns and pd.api.types.is_numeric_dtype(series[c])
                ),
                None,
            )
        if col is None:
            num_cols = [
                c
                for c in series.columns
                if c != date_col and pd.api.types.is_numeric_dtype(series[c])
            ]
            if len(num_cols) != 1:
                raise ValueError(
                    f"Could not infer `value_col` uniquely; pass it explicitly (numeric columns: {num_cols[:8]})."
                )
            col = num_cols[0]
        if col not in series.columns:
            raise KeyError(f"Column {col!r} not found in series.")
        vals = pd.to_numeric(series[col], errors="coerce").to_numpy(dtype=float)
    else:
        raise TypeError(f"series must be a Series or DataFrame, got {type(series).__name__}.")

    df = pd.DataFrame({"_t": times.to_numpy(), "_y": vals})
    df = df[df["_t"].notna() & np.isfinite(df["_y"])]
    if df.empty:
        raise ValueError("No finite dated observations in `series`.")
    return df.groupby("_t", as_index=False)["_y"].mean().sort_values("_t").reset_index(drop=True)


def _normalise_endpoints_frame(endpoints: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(endpoints, pd.DataFrame) or endpoints.empty:
        raise ValueError("`endpoints` must be a non-empty DataFrame.")
    work = endpoints.copy()
    if "receptor_date" not in work.columns:
        if "date" in work.columns:
            work["receptor_date"] = work["date"]
        else:
            raise KeyError("`endpoints` must contain 'receptor_date' (or 'date').")
    for req in ("age_h", "lat", "lon", "height"):
        if req not in work.columns:
            raise KeyError(f"`endpoints` missing required column {req!r}.")
    require_back_trajectory_ages(pd.to_numeric(work["age_h"], errors="coerce"))
    work["start_height"] = (
        pd.to_numeric(work["start_height"], errors="coerce").fillna(0.0)
        if "start_height" in work.columns
        else 0.0
    )
    work["traj_id"] = (
        pd.to_numeric(work["traj_id"], errors="coerce").fillna(1).astype(int)
        if "traj_id" in work.columns
        else 1
    )
    work["_t"] = _naive_utc(work["receptor_date"]).to_numpy()
    work = work[work["_t"].notna()].copy()
    if work.empty:
        raise ValueError("`endpoints` contains no valid receptor timestamps.")
    return work


def _trajectory_codes(frame: pd.DataFrame) -> np.ndarray:
    codes = frame.groupby(["_t", "start_height", "traj_id"], sort=False).ngroup()
    if codes.isna().any():
        raise ValueError("trajectory grouping keys must be non-null")
    return codes.to_numpy(dtype=np.int64)


def _match_timestamps(
    target_times: pd.Series, ref_df: pd.DataFrame, *, tolerance: str | pd.Timedelta | None = None
) -> np.ndarray:
    tol = pd.Timedelta(0) if tolerance is None else pd.Timedelta(tolerance)
    if tol < pd.Timedelta(0):
        raise ValueError(f"tolerance must be non-negative, got {tolerance!r}")
    left = pd.DataFrame({"_t": target_times.to_numpy(), "_pos": np.arange(len(target_times))})
    matched = pd.merge_asof(
        left.sort_values("_t", kind="stable"),
        ref_df[["_t", "_y"]].sort_values("_t", kind="stable"),
        on="_t",
        direction="nearest",
        tolerance=tol,
    )
    out = np.full(len(target_times), np.nan, dtype=float)
    out[matched["_pos"].to_numpy(dtype=int)] = matched["_y"].to_numpy(dtype=float)
    return out


def _polissar_weights(count: np.ndarray) -> np.ndarray:
    """Polissar confidence weights (1.0, 0.7, 0.42, 0.05) with strict ``>`` mean-count tiers."""
    non_empty = count >= 1
    if not non_empty.any():
        return np.full(count.shape, np.nan, dtype=float)
    mean_n = float(count[non_empty].mean())
    return np.where(
        count > 3.0 * mean_n,
        1.0,
        np.where(
            count > 1.5 * mean_n,
            0.7,
            np.where(count > mean_n, 0.42, np.where(count >= 1, 0.05, np.nan)),
        ),
    )


def _grid_edges(
    vals: np.ndarray,
    user_edges: Sequence[float] | np.ndarray | None,
    res_deg: float,
    pad_deg: float,
    bounds: tuple[float, float] | None = None,
) -> np.ndarray:
    if user_edges is not None:
        return np.asarray(user_edges, dtype=float)
    lo = np.floor((float(np.min(vals)) - pad_deg) / res_deg) * res_deg
    hi = np.ceil((float(np.max(vals)) + pad_deg) / res_deg) * res_deg
    if bounds is not None:
        lo, hi = max(bounds[0], lo), min(bounds[1], hi)
    edges = np.arange(lo, hi + 0.5 * res_deg, res_deg, dtype=float)
    return edges if edges.size >= 2 else np.array([lo, lo + res_deg], dtype=float)


def gridded_receptor_model(
    endpoints: pd.DataFrame,
    series: pd.Series | pd.DataFrame,
    *,
    method: str = "wcwt",
    value_col: str | None = None,
    date_col: str = "date",
    tolerance: str | pd.Timedelta | None = None,
    grid_res: float = 0.5,
    lon_edges: Sequence[float] | np.ndarray | None = None,
    lat_edges: Sequence[float] | np.ndarray | None = None,
    pad_deg: float = 0.5,
    threshold: float | None = None,
    threshold_quantile: float = 0.75,
    blh_coupled: bool = True,
    blh_factor: float = 1.0,
    min_blh_m: float = 100.0,
    fallback_height_m: float | None = 1500.0,
    decay_hours: float | None = None,
    scavenging_coeff: float | None = None,
    exclude_receptor: bool = True,
    min_dist_km: float = 0.0,
    min_count: int = 1,
    weighting: str = "polissar",
) -> ReceptorGridResult:
    """Physical BLH-weighted WPSCF / WCWT gridded trajectory receptor model."""
    meth = {"pscf": "wpscf", "wpscf": "wpscf", "cwt": "wcwt", "wcwt": "wcwt"}.get(method.lower())
    if meth is None:
        raise ValueError(f"method must be 'wcwt' or 'wpscf', got {method!r}")
    if weighting not in ("polissar", "none"):
        raise ValueError(f"weighting must be 'polissar' or 'none', got {weighting!r}")
    if float(grid_res) <= 0.0:
        raise ValueError(f"grid_res must be positive, got {grid_res}")
    if not (0.0 < float(threshold_quantile) < 1.0):
        raise ValueError(f"threshold_quantile must lie in (0, 1), got {threshold_quantile}")

    ep = _normalise_endpoints_frame(endpoints)
    obs_df = _resolve_series_frame(series, value_col=value_col, date_col=date_col)
    grp_cols = ["_t", "start_height", "traj_id"]
    keys_df = ep[grp_cols].drop_duplicates().sort_values(grp_cols).reset_index(drop=True)
    keys_df["_y"] = _match_timestamps(keys_df["_t"], obs_df, tolerance=tolerance)
    keys_df = keys_df[np.isfinite(keys_df["_y"])].reset_index(drop=True)
    if keys_df.empty:
        raise ValueError("No trajectory receptor timestamps matched `series` within `tolerance`.")
    keys_df["_traj_idx"] = np.arange(len(keys_df), dtype=np.int64)

    ep_m = ep.merge(keys_df, on=grp_cols, how="inner").reset_index(drop=True)
    thr = (
        (
            float(threshold)
            if threshold is not None
            else float(
                np.nanquantile(keys_df["_y"].to_numpy(dtype=float), float(threshold_quantile))
            )
        )
        if meth == "wpscf"
        else None
    )
    anchor_i = int(
        np.nanargmin(np.abs(pd.to_numeric(ep_m["age_h"], errors="coerce").to_numpy(dtype=float)))
    )
    lon_ep = pd.to_numeric(ep_m["lon"], errors="coerce").to_numpy(dtype=float)
    lat_ep = pd.to_numeric(ep_m["lat"], errors="coerce").to_numpy(dtype=float)
    rec_lat = (
        float(ep_m["start_lat"].median())
        if "start_lat" in ep_m.columns
        else float(lat_ep[anchor_i])
    )
    rec_lon = (
        float(ep_m["start_lon"].median())
        if "start_lon" in ep_m.columns
        else float(lon_ep[anchor_i])
    )
    fin = np.isfinite(lon_ep) & np.isfinite(lat_ep)
    if not fin.any():
        raise ValueError("No finite trajectory coordinates available.")

    x_edges = _grid_edges(lon_ep[fin], lon_edges, float(grid_res), float(pad_deg))
    y_edges = _grid_edges(
        lat_ep[fin], lat_edges, float(grid_res), float(pad_deg), bounds=(-90.0, 90.0)
    )
    n_lon, n_lat = len(x_edges) - 1, len(y_edges) - 1
    if n_lon < 1 or n_lat < 1:
        raise ValueError("lon_edges and lat_edges must each have at least 2 boundary points.")

    w_all = _endpoint_weights_flat_frame(
        ep_m,
        ep_m["_traj_idx"].to_numpy(dtype=np.int64),
        blh_coupled=blh_coupled,
        blh_factor=blh_factor,
        min_blh_m=min_blh_m,
        fallback_height_m=fallback_height_m,
        decay_hours=decay_hours,
        scavenging_coeff=scavenging_coeff,
        exclude_receptor=exclude_receptor,
    )
    if float(min_dist_km) > 0.0:
        w_all = np.where(
            np.asarray(_haversine_km(rec_lat, rec_lon, lat_ep, lon_ep), dtype=float)
            >= float(min_dist_km),
            w_all,
            0.0,
        )

    li = np.searchsorted(y_edges, lat_ep, side="right") - 1
    lj = np.searchsorted(x_edges, lon_ep, side="right") - 1
    keep = fin & (w_all > 0.0) & (li >= 0) & (li < n_lat) & (lj >= 0) & (lj < n_lon)
    exposure, num, count = (
        np.zeros((n_lat, n_lon)),
        np.zeros((n_lat, n_lon)),
        np.zeros((n_lat, n_lon), dtype=np.int64),
    )
    if keep.any():
        cell_flat = li[keep].astype(np.int64) * n_lon + lj[keep].astype(np.int64)
        w_k, y_k, t_k = (
            w_all[keep],
            ep_m["_y"].to_numpy(dtype=float)[keep],
            ep_m["_traj_idx"].to_numpy(dtype=np.int64)[keep],
        )
        np.add.at(exposure.ravel(), cell_flat, w_k)
        if meth == "wpscf":
            assert thr is not None
            if (hi_mask := y_k > thr).any():
                np.add.at(num.ravel(), cell_flat[hi_mask], w_k[hi_mask])
        else:
            np.add.at(num.ravel(), cell_flat, w_k * y_k)
        n_cells = np.int64(n_lat * n_lon)
        np.add.at(count.ravel(), np.unique(t_k * n_cells + cell_flat) % n_cells, 1)

    with np.errstate(divide="ignore", invalid="ignore"):
        field = np.where(exposure > 0.0, num / exposure, np.nan)
    non_empty = count >= 1
    w_mat = (
        _polissar_weights(count)
        if (weighting == "polissar" and non_empty.any())
        else np.where(non_empty, 1.0, np.nan)
    )
    return ReceptorGridResult(
        method=meth,
        lon_edges=x_edges,
        lat_edges=y_edges,
        lon_centers=0.5 * (x_edges[:-1] + x_edges[1:]),
        lat_centers=0.5 * (y_edges[:-1] + y_edges[1:]),
        field=field,
        weighted=np.where(count >= int(min_count), field * w_mat, np.nan),
        weight_matrix=w_mat,
        exposure=exposure,
        count=count,
        receptor_lat=rec_lat,
        receptor_lon=rec_lon,
        threshold=thr,
        n_matched_trajectories=len(keys_df),
    )


def wpscf(
    endpoints: pd.DataFrame, series: pd.Series | pd.DataFrame, **kwargs: Any
) -> ReceptorGridResult:
    """Weighted Potential Source Contribution Function (:func:`gridded_receptor_model`)."""
    kwargs.pop("method", None)
    return gridded_receptor_model(endpoints, series, method="wpscf", **kwargs)


def wcwt(
    endpoints: pd.DataFrame, series: pd.Series | pd.DataFrame, **kwargs: Any
) -> ReceptorGridResult:
    """Weighted Concentration Weighted Trajectory field (:func:`gridded_receptor_model`)."""
    kwargs.pop("method", None)
    return gridded_receptor_model(endpoints, series, method="wcwt", **kwargs)


def build_footprint_matrix(
    endpoints: pd.DataFrame,
    source_regions: Mapping[str, tuple[float, float, float, float] | Any],
    *,
    blh_coupled: bool = True,
    blh_factor: float = 1.0,
    min_blh_m: float = 100.0,
    fallback_height_m: float | None = 1500.0,
    decay_hours: float | None = None,
    scavenging_coeff: float | None = None,
    exclude_receptor: bool = True,
    remainder: str | None = "other",
) -> pd.DataFrame:
    """Aggregate per-endpoint physical weights into a ``(time x region)`` footprint matrix.

    Each column is ``F_r = sum of endpoint weights inside region r`` (hours per km of
    mixing depth; see :func:`~normet.io.trajectory.trajectory_endpoint_weights`),
    averaged over the trajectories that arrive at the same time. Inverted as
    ``y = b0 + F beta``, ``beta_r * 1000`` is region r's mean surface flux in
    ug m-2 h-1.

    ``remainder`` names one more column: the footprint of located endpoints that lie
    in no region. Emissions there still reach the receptor, and their footprint
    moves with the regions' (all of them scale with 1/BLH), so leaving it out of an
    inversion biases every region's beta and folds the rest of the domain into the
    intercept. Pass ``None`` only when the regions cover every endpoint.
    """
    if not source_regions:
        raise ValueError("`source_regions` must be a non-empty mapping.")
    rem_name = _remainder_name(source_regions, remainder)
    if overlaps := _overlapping_regions(source_regions):
        log.warning(
            "Source regions overlap (%s): an endpoint in both counts toward both footprints, "
            "so their betas are no longer the regions' own fluxes.",
            ", ".join(f"{a} & {b}" for a, b in overlaps),
        )
    ep = _normalise_endpoints_frame(endpoints).reset_index(drop=True)
    reg_names = [str(k) for k in source_regions] + ([rem_name] if rem_name is not None else [])
    w_all = _endpoint_weights_flat_frame(
        ep,
        _trajectory_codes(ep),
        blh_coupled=blh_coupled,
        blh_factor=blh_factor,
        min_blh_m=min_blh_m,
        fallback_height_m=fallback_height_m,
        decay_hours=decay_hours,
        scavenging_coeff=scavenging_coeff,
        exclude_receptor=exclude_receptor,
    )
    lon_all = pd.to_numeric(ep["lon"], errors="coerce").to_numpy(dtype=float)
    lat_all = pd.to_numeric(ep["lat"], errors="coerce").to_numpy(dtype=float)
    masks = {
        str(name): np.asarray(_region_mask(region, lon_all, lat_all), dtype=bool)
        for name, region in source_regions.items()
    }
    if rem_name is not None:
        # An endpoint with no position lies in no known region, not outside them all.
        known = np.zeros(lon_all.shape, dtype=bool)
        for inside in masks.values():
            known |= inside
        masks[rem_name] = ~known & np.isfinite(lon_all) & np.isfinite(lat_all)
    rows = [
        {
            "date": t_stamp,
            "_h": start_h,
            **{name: float(w_all[pos][mask[pos]].sum()) for name, mask in masks.items()},
        }
        for (t_stamp, start_h, _), g in ep.groupby(["_t", "start_height", "traj_id"], sort=True)
        for pos in (g.index.to_numpy(),)
    ]
    out = pd.DataFrame(rows).groupby("date", as_index=True)[reg_names].mean().sort_index()
    out.index = pd.DatetimeIndex(out.index, name="date")
    return out


def _prepare_footprint_frame(fp_raw: pd.DataFrame, date_col: str, label: str) -> pd.DataFrame:
    fp = fp_raw.copy()
    if date_col in fp.columns:
        fp_times = _naive_utc(fp[date_col])
        fp = fp.drop(columns=[date_col])
    elif isinstance(fp.index, pd.DatetimeIndex):
        fp_times = _naive_utc(fp.index)
    else:
        raise KeyError(f"{label} has no {date_col!r} column and no DatetimeIndex.")
    fp.index = pd.DatetimeIndex(fp_times.to_numpy(), name="date")
    return fp.loc[np.asarray(fp_times.notna().to_numpy(), dtype=bool)].sort_index()


def _infer_region_cols(fp: pd.DataFrame) -> list[str]:
    fp_pref = [c for c in fp.columns if str(c).startswith("traj_footprint_")]
    if fp_pref:
        return [c for c in fp_pref if not _HORIZON_SUFFIX_RE.search(str(c))] or fp_pref
    return [
        str(c)
        for c in fp.columns
        if pd.api.types.is_numeric_dtype(fp[c]) and not is_trajectory_qc_column(str(c))
    ]


def _display_names(r_cols: list[str]) -> list[str]:
    stripped = [
        c[len("traj_footprint_") :] if c.startswith("traj_footprint_") else c for c in r_cols
    ]
    return stripped if len(set(stripped)) == len(stripped) else list(r_cols)


def _solve_joint_centered(
    Fc: np.ndarray,
    yc: np.ndarray,
    alpha: float,
    non_negative: bool,
    spatial_reg: np.ndarray | None = None,
) -> np.ndarray:
    p = Fc.shape[1]
    if non_negative:
        blocks_A, blocks_b = [Fc], [yc]
        if alpha > 0.0:
            blocks_A.append(np.sqrt(float(alpha)) * np.eye(p))
            blocks_b.append(np.zeros(p))
        if spatial_reg is not None and spatial_reg.size > 0:
            blocks_A.append(spatial_reg)
            blocks_b.append(np.zeros(spatial_reg.shape[0]))
        from scipy import optimize as sp_opt

        return np.asarray(
            sp_opt.nnls(
                np.vstack(blocks_A) if len(blocks_A) > 1 else blocks_A[0],
                np.concatenate(blocks_b) if len(blocks_b) > 1 else blocks_b[0],
            )[0],
            dtype=float,
        )
    gram = Fc.T @ Fc + (float(alpha) + 1e-12) * np.eye(p)
    if spatial_reg is not None and spatial_reg.size > 0:
        gram = gram + spatial_reg.T @ spatial_reg
    rhs = Fc.T @ yc
    try:
        return np.asarray(np.linalg.solve(gram, rhs), dtype=float)
    except np.linalg.LinAlgError:
        return np.asarray(np.linalg.lstsq(gram, rhs, rcond=None)[0], dtype=float)


def _solve_centered_ridge(
    F: np.ndarray, y: np.ndarray, alpha: float, non_negative: bool
) -> tuple[float, np.ndarray]:
    f_mean, y_mean = F.mean(axis=0), float(y.mean())
    beta = _solve_joint_centered(F - f_mean, y - y_mean, alpha, non_negative)
    return y_mean - float(f_mean @ beta), beta


def _ridge_batch(
    F: np.ndarray,
    y: np.ndarray,
    row_sets: list[np.ndarray],
    alphas: Sequence[float],
    non_negative: bool,
    *,
    center: bool,
    spatial_reg: np.ndarray | None = None,
) -> list[tuple[float, np.ndarray]]:
    """Solve ``(b0, beta)`` on each row subset: one Rust batch, scipy/numpy per declined task."""
    from ..core.rust_accel import rust_ridge_batch

    has_reg = spatial_reg is not None and spatial_reg.size > 0
    fast = rust_ridge_batch(
        F,
        y,
        row_sets,
        np.asarray(alphas, dtype=float),
        non_negative=non_negative,
        center=center,
        spatial_gram=spatial_reg.T @ spatial_reg if has_reg else None,  # type: ignore[union-attr]
    )
    out: list[tuple[float, np.ndarray]] = []
    for k, (idx, a) in enumerate(zip(row_sets, alphas, strict=True)):
        if fast is not None and fast[2][k]:
            out.append((float(fast[1][k]), fast[0][k]))
        elif center:
            out.append(_solve_centered_ridge(F[idx], y[idx], float(a), non_negative))
        else:
            out.append(
                (0.0, _solve_joint_centered(F[idx], y[idx], float(a), non_negative, spatial_reg))
            )
    return out


def _resolve_alpha_candidates(
    alpha: float | Sequence[float] | str, F_scale: np.ndarray
) -> np.ndarray:
    if isinstance(alpha, str):
        if alpha.lower() != "auto":
            raise ValueError(f"alpha string must be 'auto', got {alpha!r}")
        return max(float(np.mean(np.var(F_scale, axis=0))), 1e-6) * np.logspace(-3, 3, 13)
    if isinstance(alpha, Sequence):
        cand = np.asarray([float(a) for a in alpha], dtype=float)
        if cand.size == 0 or np.any(cand < 0.0):
            raise ValueError("alpha sequence must contain non-negative floats.")
        return cand
    val = float(alpha)
    if val < 0.0:
        raise ValueError(f"alpha must be non-negative, got {alpha}")
    return np.array([val], dtype=float)


def _select_alpha_blocked_cv(
    F: np.ndarray,
    y: np.ndarray,
    alphas: np.ndarray,
    non_negative: bool,
    *,
    precentered: bool = False,
    spatial_reg: np.ndarray | None = None,
) -> float:
    if len(alphas) == 1:
        return float(alphas[0])
    n, p = F.shape
    n_folds = min(5, max(2, n // max(8, p + 2)))
    if n < 2 * n_folds:
        return float(alphas[len(alphas) // 2])
    splits = np.array_split(np.arange(n), n_folds)
    tasks: list[tuple[int, np.ndarray]] = []
    row_sets: list[np.ndarray] = []
    for ai in range(len(alphas)):
        for val_idx in splits:
            if val_idx.size == 0:
                continue
            mask = np.ones(n, dtype=bool)
            mask[val_idx] = False
            if mask.sum() <= p:
                continue
            tasks.append((ai, val_idx))
            row_sets.append(np.flatnonzero(mask))
    fits = _ridge_batch(
        F,
        y,
        row_sets,
        [float(alphas[ai]) for ai, _ in tasks],
        non_negative,
        center=not precentered,
        spatial_reg=spatial_reg if precentered else None,
    )
    sq_errs: list[list[np.ndarray]] = [[] for _ in alphas]
    for (ai, val_idx), (b0, b) in zip(tasks, fits, strict=True):
        pred = F[val_idx] @ b if precentered else b0 + F[val_idx] @ b
        sq_errs[ai].append((y[val_idx] - pred) ** 2)
    best_alpha, best_mse = float(alphas[0]), np.inf
    for ai, a in enumerate(alphas):
        if sq_errs[ai] and (mse := float(np.mean(np.concatenate(sq_errs[ai])))) < best_mse:
            best_mse, best_alpha = mse, float(a)
    return best_alpha


def _bootstrap_beta_ci(
    fit_batch: Callable[[list[np.ndarray]], np.ndarray],
    n: int,
    p: int,
    n_bootstrap: int,
    block_length: int | None,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if int(n_bootstrap) <= 0 or n < 4:
        return np.full(p, np.nan), np.full(p, np.nan)
    L = min(n, max(1, int(block_length) if block_length is not None else round(n ** (1.0 / 3.0))))
    max_start, n_draws = max(1, n - L + 1), int(np.ceil(n / L))
    rng = np.random.default_rng(int(seed))
    offsets = np.arange(L)
    idx_list = [
        (rng.integers(0, max_start, size=n_draws)[:, None] + offsets).ravel()[:n]
        for _ in range(int(n_bootstrap))
    ]
    boot_betas = np.asarray(fit_batch(idx_list), dtype=float).reshape(int(n_bootstrap), p)
    return np.percentile(boot_betas, 2.5, axis=0), np.percentile(boot_betas, 97.5, axis=0)


def _design_rank_diagnostics(Fc: np.ndarray) -> tuple[int, float, bool]:
    """Return ``(effective_rank, condition_number, identifiable)`` of centered footprints ``Fc``."""
    p = int(Fc.shape[1]) if Fc.ndim == 2 else 0
    if p == 0 or Fc.shape[0] == 0:
        return 0, float("nan"), False
    s = np.linalg.svd(Fc, compute_uv=False)
    if s.size == 0 or float(s[0]) <= 1e-12:
        return 0, float("inf"), False
    tol = 1e-8 * float(s[0]) * max(Fc.shape)
    eff_rank = int(np.sum(s > tol))
    s_min = float(s[-1]) if s.size == p else 0.0
    cond = float(s[0] / s_min) if s_min > tol else float("inf")
    identifiable = (eff_rank == p) and (cond <= 1e4)
    return eff_rank, cond, identifiable


def _warn_if_collinear_footprints(eff_rank: int, p: int, cond: float) -> None:
    if eff_rank < p or cond > 1e4:
        warnings.warn(
            f"Centered footprint matrix is rank-deficient or ill-conditioned "
            f"(effective_rank={eff_rank}/{p}, condition_number={cond:.3g}), e.g. because "
            "total footprint across all regions is nearly constant. Background intercept "
            "and absolute regional betas cannot be uniquely separated by the data alone "
            "and are anchored by regularization / non-negativity constraints.",
            UserWarning,
            stacklevel=3,
        )


def _demean_multisite_subset(
    F_all: np.ndarray, y_all: np.ndarray, s_codes: np.ndarray, n_sites: int, idx: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Demean ``(F_all[idx], y_all[idx])`` per site using subset site means."""
    F_sub, y_sub, sc = F_all[idx], y_all[idx], s_codes[idx]
    counts = np.bincount(sc, minlength=n_sites).astype(float)
    safe_c = np.maximum(counts, 1.0)
    y_sum = np.bincount(sc, weights=y_sub, minlength=n_sites)
    y_mu = y_sum / safe_c
    f_mu = np.column_stack(
        [
            np.bincount(sc, weights=F_sub[:, j], minlength=n_sites) / safe_c
            for j in range(F_all.shape[1])
        ]
    )
    return F_sub - f_mu[sc], y_sub - y_mu[sc], f_mu, y_mu, counts > 0.0


def _select_alpha_multisite_cv(
    F_all: np.ndarray,
    y_all: np.ndarray,
    s_codes: np.ndarray,
    n_sites: int,
    time_groups: list[np.ndarray],
    alphas: np.ndarray,
    non_negative: bool,
    spatial_reg: np.ndarray | None,
) -> float:
    """Blocked CV over unique timestamps with within-fold per-site centering."""
    if len(alphas) == 1:
        return float(alphas[0])
    n_times, p = len(time_groups), F_all.shape[1]
    n_folds = min(5, max(2, n_times // max(8, p + 2)))
    if n_times < 2 * n_folds:
        return float(alphas[len(alphas) // 2])
    t_splits = np.array_split(np.arange(n_times), n_folds)
    fold_tr_fc: list[np.ndarray] = []
    fold_tr_yc: list[np.ndarray] = []
    fold_meta: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = []
    for val_t in t_splits:
        if val_t.size == 0:
            continue
        t_mask = np.ones(n_times, dtype=bool)
        t_mask[val_t] = False
        tr_t = np.flatnonzero(t_mask)
        if tr_t.size == 0:
            continue
        tr_rows = np.concatenate([time_groups[i] for i in tr_t])
        val_rows = np.concatenate([time_groups[i] for i in val_t])
        if tr_rows.size <= p or val_rows.size == 0:
            continue
        Fc_tr, yc_tr, f_mu, y_mu, seen = _demean_multisite_subset(
            F_all, y_all, s_codes, n_sites, tr_rows
        )
        global_f_mu, global_y_mu = F_all[tr_rows].mean(axis=0), float(y_all[tr_rows].mean())
        f_mu_eff = np.where(seen[:, None], f_mu, global_f_mu[None, :])
        y_mu_eff = np.where(seen, y_mu, global_y_mu)
        fold_tr_fc.append(Fc_tr)
        fold_tr_yc.append(yc_tr)
        fold_meta.append((val_rows, f_mu_eff, y_mu_eff, seen, global_y_mu))
    if not fold_tr_fc:
        return float(alphas[0])

    F_cat = np.vstack(fold_tr_fc)
    y_cat = np.concatenate(fold_tr_yc)
    offsets = np.cumsum([0, *[len(x) for x in fold_tr_fc]])
    fold_slices = [np.arange(offsets[i], offsets[i + 1]) for i in range(len(fold_tr_fc))]
    tasks: list[tuple[int, int]] = []
    row_sets: list[np.ndarray] = []
    for ai in range(len(alphas)):
        for fi in range(len(fold_slices)):
            tasks.append((ai, fi))
            row_sets.append(fold_slices[fi])
    fits = _ridge_batch(
        F_cat,
        y_cat,
        row_sets,
        [float(alphas[ai]) for ai, _ in tasks],
        non_negative,
        center=False,
        spatial_reg=spatial_reg,
    )
    sq_errs: list[list[np.ndarray]] = [[] for _ in alphas]
    for (ai, fi), (_, b) in zip(tasks, fits, strict=True):
        val_rows, f_mu_eff, y_mu_eff, _, _ = fold_meta[fi]
        b0_site = y_mu_eff - f_mu_eff @ b
        pred = b0_site[s_codes[val_rows]] + F_all[val_rows] @ b
        sq_errs[ai].append((y_all[val_rows] - pred) ** 2)
    best_alpha, best_mse = float(alphas[0]), np.inf
    for ai, a in enumerate(alphas):
        if sq_errs[ai] and (mse := float(np.mean(np.concatenate(sq_errs[ai])))) < best_mse:
            best_mse, best_alpha = mse, float(a)
    return best_alpha


def _bootstrap_multisite_beta_ci(
    F_all: np.ndarray,
    y_all: np.ndarray,
    s_codes: np.ndarray,
    n_sites: int,
    time_groups: list[np.ndarray],
    alpha: float,
    non_negative: bool,
    spatial_reg: np.ndarray | None,
    n_bootstrap: int,
    block_length: int | None,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Moving-block bootstrap over unique timestamps with within-resample site centering."""
    p = F_all.shape[1]
    n_times = len(time_groups)
    if int(n_bootstrap) <= 0 or n_times < 4:
        return np.full(p, np.nan), np.full(p, np.nan)
    L = min(
        n_times,
        max(1, int(block_length) if block_length is not None else round(n_times ** (1.0 / 3.0))),
    )
    max_start, n_draws = max(1, n_times - L + 1), int(np.ceil(n_times / L))
    rng = np.random.default_rng(int(seed))
    offsets = np.arange(L)
    t_idx_list = [
        (rng.integers(0, max_start, size=n_draws)[:, None] + offsets).ravel()[:n_times]
        for _ in range(int(n_bootstrap))
    ]
    nb = int(n_bootstrap)
    boot_betas = np.empty((nb, p), dtype=float)
    chunk = 32
    for c0 in range(0, nb, chunk):
        c1 = min(nb, c0 + chunk)
        fc_blocks: list[np.ndarray] = []
        yc_blocks: list[np.ndarray] = []
        for t_idx in t_idx_list[c0:c1]:
            rows_b = np.concatenate([time_groups[int(ti)] for ti in t_idx])
            fc_b, yc_b, *_ = _demean_multisite_subset(F_all, y_all, s_codes, n_sites, rows_b)
            fc_blocks.append(fc_b)
            yc_blocks.append(yc_b)
        F_cat = np.vstack(fc_blocks)
        y_cat = np.concatenate(yc_blocks)
        offs = np.cumsum([0, *[len(x) for x in fc_blocks]])
        r_sets = [np.arange(offs[i], offs[i + 1]) for i in range(len(fc_blocks))]
        fits = _ridge_batch(
            F_cat,
            y_cat,
            r_sets,
            [float(alpha)] * len(r_sets),
            non_negative,
            center=False,
            spatial_reg=spatial_reg,
        )
        for i, (_, b) in enumerate(fits):
            boot_betas[c0 + i] = b
    return np.percentile(boot_betas, 2.5, axis=0), np.percentile(boot_betas, 97.5, axis=0)


def _r2_rmse(y: np.ndarray, pred: np.ndarray) -> tuple[float, float]:
    resid = y - pred
    rmse = float(np.sqrt(np.mean(resid * resid)))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return (float(1.0 - np.sum(resid * resid) / ss_tot) if ss_tot > 0.0 else float("nan")), rmse


def _region_summary_df(
    display_names: list[str],
    beta: np.ndarray,
    ci_lo: np.ndarray,
    ci_hi: np.ndarray,
    F: np.ndarray,
    y: np.ndarray,
) -> pd.DataFrame:
    mean_fp = F.mean(axis=0)
    mean_contrib = beta * mean_fp
    total_tr, mean_y = float(np.sum(mean_contrib)), float(np.mean(y))
    return pd.DataFrame(
        [
            {
                "region": name,
                "beta": float(beta[j]),
                "beta_ci_low": float(ci_lo[j]),
                "beta_ci_high": float(ci_hi[j]),
                "mean_footprint": float(mean_fp[j]),
                "mean_contribution": float(mean_contrib[j]),
                "share_of_transport": float(mean_contrib[j] / total_tr)
                if total_tr != 0.0
                else np.nan,
                "share_of_total": float(mean_contrib[j] / mean_y) if mean_y != 0.0 else np.nan,
            }
            for j, name in enumerate(display_names)
        ]
    )


def invert_source_footprints(
    footprints: pd.DataFrame,
    series: pd.Series | pd.DataFrame,
    *,
    value_col: str | None = None,
    date_col: str = "date",
    region_cols: Sequence[str] | None = None,
    alpha: float | Sequence[float] | str = "auto",
    non_negative: bool = True,
    n_bootstrap: int = 200,
    block_length: int | None = None,
    seed: int = 7_654_321,
    window_days: float | None = None,
    step_days: float | None = None,
    min_window_obs: int = 20,
) -> FootprintInversionResult:
    """Invert source-region unit intensities and contributions from physical footprints."""
    if not isinstance(footprints, pd.DataFrame) or footprints.empty:
        raise ValueError("`footprints` must be a non-empty DataFrame.")
    fp = _prepare_footprint_frame(footprints, date_col, "`footprints`")
    if region_cols is not None:
        r_cols = [str(c) for c in region_cols]
        if missing := [c for c in r_cols if c not in fp.columns]:
            raise KeyError(f"region_cols absent from `footprints`: {missing}")
    else:
        r_cols = _infer_region_cols(fp)
    if not r_cols:
        raise ValueError("No region footprint columns found in `footprints`.")
    display_names = _display_names(r_cols)

    obs_df = _resolve_series_frame(series, value_col=value_col, date_col=date_col)
    obs_s = pd.Series(obs_df["_y"].to_numpy(), index=pd.DatetimeIndex(obs_df["_t"]))
    joined = (
        fp[r_cols]
        .apply(pd.to_numeric, errors="coerce")
        .groupby(level=0)
        .mean()
        .join(obs_s.rename("_y"), how="inner")
        .dropna()
    )
    if len(joined) < max(3, len(r_cols) + 1):
        raise ValueError(
            f"Need at least {max(3, len(r_cols) + 1)} finite aligned rows for inversion, got {len(joined)}."
        )

    F, y = joined[r_cols].to_numpy(dtype=float), joined["_y"].to_numpy(dtype=float)
    n, p = F.shape
    eff_rank, cond_num, identifiable = _design_rank_diagnostics(F - F.mean(axis=0, keepdims=True))
    _warn_if_collinear_footprints(eff_rank, p, cond_num)
    chosen_alpha = _select_alpha_blocked_cv(F, y, _resolve_alpha_candidates(alpha, F), non_negative)
    beta0, beta = _solve_centered_ridge(F, y, chosen_alpha, non_negative)
    pred = beta0 + F @ beta
    r2, rmse = _r2_rmse(y, pred)
    ci_lo, ci_hi = _bootstrap_beta_ci(
        lambda idx_list: np.vstack(
            [
                b
                for _, b in _ridge_batch(
                    F, y, idx_list, [chosen_alpha] * len(idx_list), non_negative, center=True
                )
            ]
        ),
        n,
        p,
        n_bootstrap,
        block_length,
        seed,
    )

    comp_mat = F * beta[None, :]
    contrib_df = pd.DataFrame(
        {
            "observed": y,
            "predicted": pred,
            "background": np.full(n, beta0, dtype=float),
            **{name: comp_mat[:, j] for j, name in enumerate(display_names)},
            "transport_total": comp_mat.sum(axis=1),
            "residual": y - pred,
        },
        index=joined.index,
    )

    rolling_df: pd.DataFrame | None = None
    if window_days is not None:
        win_td = pd.Timedelta(days=float(window_days))
        step_td = pd.Timedelta(
            days=float(step_days) if step_days is not None else max(1.0, float(window_days) / 4.0)
        )
        t_idx, t_cur, t_last = joined.index, joined.index[0], joined.index[-1]
        win_rows: list[dict[str, Any]] = []
        windows: list[tuple[pd.Timestamp, np.ndarray]] = []
        while t_cur + win_td <= t_last + pd.Timedelta(seconds=1):
            w_mask = (t_idx >= t_cur) & (t_idx < t_cur + win_td)
            if int(w_mask.sum()) >= int(min_window_obs) and np.max(np.std(F[w_mask], axis=0)) > 0.0:
                windows.append((t_cur, np.flatnonzero(w_mask)))
            t_cur += step_td
        win_fits = _ridge_batch(
            F, y, [w for _, w in windows], [chosen_alpha] * len(windows), non_negative, center=True
        )
        for (t_w, w_idx), (b0_w, b_w) in zip(windows, win_fits, strict=True):
            r2_w, _ = _r2_rmse(y[w_idx], b0_w + F[w_idx] @ b_w)
            win_rows.append(
                {
                    "date": t_w + win_td / 2,
                    "n_obs": int(w_idx.size),
                    "intercept": float(b0_w),
                    "r2": r2_w,
                    **{name: float(b_w[j]) for j, name in enumerate(display_names)},
                }
            )
        if win_rows:
            rolling_df = pd.DataFrame(win_rows).set_index("date").sort_index()

    return FootprintInversionResult(
        intercept=float(beta0),
        regions=_region_summary_df(display_names, beta, ci_lo, ci_hi, F, y),
        contributions=contrib_df,
        alpha=float(chosen_alpha),
        r2=r2,
        rmse=rmse,
        n_obs=n,
        rolling_beta=rolling_df,
        effective_rank=eff_rank,
        condition_number=cond_num,
        identifiable=identifiable,
    )


def _build_spatial_reg_factor(
    region_names: Sequence[str],
    display_names: Sequence[str],
    region_coords: Mapping[str, tuple[float, float]] | pd.DataFrame | None,
    spatial_alpha: float,
    spatial_scale_km: float,
) -> np.ndarray | None:
    if region_coords is None or float(spatial_alpha) <= 0.0:
        return None
    if isinstance(region_coords, pd.DataFrame):
        nc = "region" if "region" in region_coords.columns else region_coords.columns[0]
        coord_map = {
            str(r[nc]): (float(r["lat"]), float(r["lon"])) for _, r in region_coords.iterrows()
        }
    else:
        coord_map = {str(k): (float(v[0]), float(v[1])) for k, v in region_coords.items()}
    coords = [
        coord_map.get(d) or coord_map.get(r)
        for r, d in zip(region_names, display_names, strict=True)
    ]
    p, scale = len(region_names), max(float(spatial_scale_km), 1e-3)
    W = np.zeros((p, p), dtype=float)
    for i in range(p):
        if coords[i] is None:
            continue
        for j in range(i + 1, p):
            if coords[j] is not None:
                W[i, j] = W[j, i] = float(
                    np.exp(-float(_haversine_km(*coords[i], *coords[j])) / scale)  # type: ignore[misc]
                )
    if float(W.sum()) <= 0.0:
        return None
    eigvals, eigvecs = np.linalg.eigh(np.diag(W.sum(axis=1)) - W)
    keep = eigvals > 1e-12
    return (
        None
        if not np.any(keep)
        else np.sqrt(float(spatial_alpha) * eigvals[keep])[:, None] * eigvecs[:, keep].T
    )


def invert_multisite_footprints(
    footprints_by_site: Mapping[str, pd.DataFrame],
    series_by_site: Mapping[str, pd.Series | pd.DataFrame],
    *,
    value_col: str | None = None,
    date_col: str = "date",
    region_cols: Sequence[str] | None = None,
    region_coords: Mapping[str, tuple[float, float]] | pd.DataFrame | None = None,
    alpha: float | Sequence[float] | str = "auto",
    spatial_alpha: float = 0.0,
    spatial_scale_km: float = 100.0,
    non_negative: bool = True,
    n_bootstrap: int = 200,
    block_length: int | None = None,
    seed: int = 7_654_321,
) -> MultisiteInversionResult:
    """Joint multi-receptor regularized source-footprint inversion with optional spatial smoothness."""
    if not footprints_by_site or not series_by_site:
        raise ValueError("`footprints_by_site` and `series_by_site` must be non-empty.")
    if float(spatial_alpha) < 0.0:
        raise ValueError(f"`spatial_alpha` must be non-negative, got {spatial_alpha}")
    sites = [str(s) for s in footprints_by_site if str(s) in series_by_site]
    if not sites:
        raise ValueError(
            "No overlapping site keys between `footprints_by_site` and `series_by_site`."
        )

    r_cols: list[str] | None = [str(c) for c in region_cols] if region_cols is not None else None
    site_data: list[tuple[str, pd.DatetimeIndex, np.ndarray, np.ndarray]] = []
    for site in sites:
        fp_raw = footprints_by_site[site]
        if not isinstance(fp_raw, pd.DataFrame) or fp_raw.empty:
            continue
        fp = _prepare_footprint_frame(fp_raw, date_col, f"`footprints_by_site[{site!r}]`")
        if r_cols is None:
            r_cols = _infer_region_cols(fp)
        if missing_r := [c for c in r_cols if c not in fp.columns]:
            raise KeyError(f"region_cols absent from site {site!r}: {missing_r}")
        obs_df = _resolve_series_frame(series_by_site[site], value_col=value_col, date_col=date_col)
        obs_s = pd.Series(obs_df["_y"].to_numpy(), index=pd.DatetimeIndex(obs_df["_t"]))
        joined = (
            fp[r_cols]
            .apply(pd.to_numeric, errors="coerce")
            .groupby(level=0)
            .mean()
            .join(obs_s.rename("_y"), how="inner")
            .dropna()
        )
        if not joined.empty:
            site_data.append(
                (
                    site,
                    pd.DatetimeIndex(joined.index),
                    joined[r_cols].to_numpy(dtype=float),
                    joined["_y"].to_numpy(dtype=float),
                )
            )

    if not site_data or not r_cols:
        raise ValueError("No aligned multi-receptor observations available for inversion.")
    p = len(r_cols)
    display_names = _display_names(r_cols)
    spatial_reg = _build_spatial_reg_factor(
        r_cols, display_names, region_coords, float(spatial_alpha), float(spatial_scale_km)
    )

    site_means = {site: (F_s.mean(axis=0), float(y_s.mean())) for site, _, F_s, y_s in site_data}
    Fc_all = np.vstack([F_s - site_means[s][0] for s, _, F_s, _ in site_data])
    yc_all = np.concatenate([y_s - site_means[s][1] for s, _, _, y_s in site_data])
    F_all = np.vstack([F_s for _, _, F_s, _ in site_data])
    y_all = np.concatenate([y_s for _, _, _, y_s in site_data])
    t_all = np.concatenate([idx_s.to_numpy() for _, idx_s, _, _ in site_data])
    s_all = np.concatenate([np.full(len(y_s), site, dtype=object) for site, _, _, y_s in site_data])
    n_tot = len(y_all)
    if n_tot < max(3, p + 1):
        raise ValueError(f"Need at least {max(3, p + 1)} total aligned rows, got {n_tot}.")

    n_sites = len(site_data)
    s_codes = np.concatenate(
        [np.full(len(y_s), si, dtype=np.int64) for si, (_, _, _, y_s) in enumerate(site_data)]
    )
    eff_rank, cond_num, identifiable = _design_rank_diagnostics(Fc_all)
    _warn_if_collinear_footprints(eff_rank, p, cond_num)

    ord_t = np.argsort(t_all, kind="stable")
    t_sorted = t_all[ord_t]
    t_breaks = np.r_[0, np.flatnonzero(t_sorted[1:] != t_sorted[:-1]) + 1, n_tot]
    time_groups = [ord_t[t_breaks[i] : t_breaks[i + 1]] for i in range(len(t_breaks) - 1)]

    chosen_alpha = _select_alpha_multisite_cv(
        F_all,
        y_all,
        s_codes,
        n_sites,
        time_groups,
        _resolve_alpha_candidates(alpha, Fc_all),
        non_negative,
        spatial_reg,
    )
    beta = _solve_joint_centered(Fc_all, yc_all, chosen_alpha, non_negative, spatial_reg)
    intercepts = {
        site: float(y_mu - float(f_mu @ beta)) for site, (f_mu, y_mu) in site_means.items()
    }

    pred_all, b0_vec, site_metric_rows, cursor = np.empty(n_tot), np.empty(n_tot), [], 0
    for site, _, F_s, y_s in site_data:
        m_s, b0_s = len(y_s), intercepts[site]
        p_s = b0_s + F_s @ beta
        r2_s, rmse_s = _r2_rmse(y_s, p_s)
        pred_all[cursor : cursor + m_s], b0_vec[cursor : cursor + m_s] = p_s, b0_s
        site_metric_rows.append(
            {"site": site, "n_obs": m_s, "intercept": b0_s, "rmse": rmse_s, "r2": r2_s}
        )
        cursor += m_s

    r2_all, rmse_all = _r2_rmse(y_all, pred_all)
    ci_lo, ci_hi = _bootstrap_multisite_beta_ci(
        F_all,
        y_all,
        s_codes,
        n_sites,
        time_groups,
        chosen_alpha,
        non_negative,
        spatial_reg,
        n_bootstrap,
        block_length,
        seed,
    )
    comp_mat = F_all * beta[None, :]
    contrib_df = (
        pd.DataFrame(
            {
                "site": s_all,
                "date": pd.DatetimeIndex(t_all),
                "observed": y_all,
                "predicted": pred_all,
                "background": b0_vec,
                **{name: comp_mat[:, j] for j, name in enumerate(display_names)},
                "transport_total": comp_mat.sum(axis=1),
                "residual": y_all - pred_all,
            }
        )
        .sort_values(["site", "date"])
        .reset_index(drop=True)
    )

    return MultisiteInversionResult(
        intercepts=intercepts,
        regions=_region_summary_df(display_names, beta, ci_lo, ci_hi, F_all, y_all),
        site_metrics=pd.DataFrame(site_metric_rows),
        contributions=contrib_df,
        alpha=float(chosen_alpha),
        spatial_alpha=float(spatial_alpha),
        r2=r2_all,
        rmse=rmse_all,
        n_obs=n_tot,
        effective_rank=eff_rank,
        condition_number=cond_num,
        identifiable=identifiable,
    )


def _auto_tsv_elbow(tsv: np.ndarray) -> int:
    m = len(tsv)
    if m <= 2:
        return m
    y_span = float(tsv[0] - tsv[-1])
    if y_span <= 0.0:
        return min(2, m)
    dist = np.abs(1.0 - np.linspace(0.0, 1.0, m) - (tsv - tsv[-1]) / y_span)
    return int(np.argmax(dist[1:-1])) + 2


def _angle_distance_matrix(dx: np.ndarray, dy: np.ndarray, backend: str = "python") -> np.ndarray:
    """Sirois-Bottenheim mean directional-angle distances (Python or Safe-Rust backend)."""
    vx, vy = dx[:, 1:], dy[:, 1:]
    norms = np.hypot(vx, vy)
    n_traj = int(vx.shape[0])
    if backend == "rust":
        from ..utils._rust import call_reducing, rust_core

        flat = call_reducing(
            rust_core().angle_distances,
            np.ascontiguousarray(vx, dtype=float),
            np.ascontiguousarray(vy, dtype=float),
            np.ascontiguousarray(norms, dtype=float),
        )
        return np.asarray(flat, dtype=float).reshape(n_traj, n_traj)

    dmat = np.zeros((n_traj, n_traj), dtype=float)
    for i in range(n_traj):
        for j in range(i + 1, n_traj):
            denom = norms[i] * norms[j]
            valid = denom > 1e-9
            d = (
                float(
                    np.mean(
                        np.arccos(
                            np.clip(
                                (vx[i, valid] * vx[j, valid] + vy[i, valid] * vy[j, valid])
                                / denom[valid],
                                -1.0,
                                1.0,
                            )
                        )
                        / np.pi
                    )
                )
                if valid.any()
                else 0.0
            )
            dmat[i, j] = dmat[j, i] = d
    return dmat


def cluster_trajectories(
    endpoints: pd.DataFrame,
    *,
    n_clusters: int | None = None,
    max_clusters: int = 8,
    n_points: int | None = None,
    z_scale: float = 0.0,
    metric: str = "euclidean",
    backend: str = "python",
    series: pd.Series | pd.DataFrame | None = None,
    value_col: str | None = None,
    date_col: str = "date",
    tolerance: str | pd.Timedelta | None = None,
    min_hours: float | None = None,
) -> TrajectoryClusterResult:
    """Cluster back-trajectories in tangent-plane coordinates with TSV elbow selection."""
    if metric not in ("euclidean", "angle"):
        raise ValueError(f"metric must be 'euclidean' or 'angle', got {metric!r}")
    if backend not in ("python", "rust"):
        raise ConfigError(f"`backend` must be 'python' or 'rust', got {backend!r}.")
    if backend == "rust" and metric != "angle":
        raise ConfigError(
            "`backend='rust'` accelerates only `metric='angle'`; the Euclidean path is scipy's Ward linkage."
        )
    if float(z_scale) < 0.0:
        raise ValueError(f"z_scale must be non-negative, got {z_scale}")
    if n_clusters is not None and int(n_clusters) < 2:
        raise ValueError(f"n_clusters must be >= 2, got {n_clusters}")

    ep = _normalise_endpoints_frame(endpoints)
    trajs, rec_times, spans, counts = [], [], [], []
    for (t_stamp, _, _), g in ep.groupby(["_t", "start_height", "traj_id"], sort=True):
        gs = g.sort_values("age_h", ascending=False).reset_index(drop=True)
        located = np.isfinite(
            pd.to_numeric(gs["lat"], errors="coerce").to_numpy(dtype=float)
        ) & np.isfinite(pd.to_numeric(gs["lon"], errors="coerce").to_numpy(dtype=float))
        if float(z_scale) > 0.0:
            located &= np.isfinite(
                pd.to_numeric(gs["height"], errors="coerce").to_numpy(dtype=float)
            )
        if not located.all():
            gs = gs[located].reset_index(drop=True)
        if len(gs) < 2:
            continue
        ages = pd.to_numeric(gs["age_h"], errors="coerce").to_numpy(dtype=float)
        if not np.all(np.isfinite(ages)):
            continue
        span = float(abs(ages[-1] - ages[0]))
        if min_hours is not None and span < float(min_hours) - 1e-6:
            continue
        trajs.append(gs)
        rec_times.append(pd.Timestamp(t_stamp))
        spans.append(span)
        counts.append(len(gs))

    n_traj = len(trajs)
    if n_traj < 2:
        raise ValueError(f"Need at least 2 multi-point trajectories to cluster, got {n_traj}.")
    common_span = min(spans)
    if common_span <= 0.0:
        raise ValueError("Trajectories have zero time span.")
    m_pts = int(n_points) if n_points is not None else max(3, min(counts))
    age_grid = np.linspace(0.0, -common_span, m_pts, dtype=float)
    abs_grid = np.abs(age_grid)

    lat0 = float(np.median([float(t["lat"].iloc[0]) for t in trajs]))
    lon0 = float(np.median([float(t["lon"].iloc[0]) for t in trajs]))
    cos_lat0 = max(float(np.cos(np.radians(lat0))), 0.1)
    dx, dy, h_grid = np.empty((n_traj, m_pts)), np.empty((n_traj, m_pts)), np.empty((n_traj, m_pts))
    for i, tr in enumerate(trajs):
        abs_a = np.abs(tr["age_h"].to_numpy(dtype=float))
        order_a = np.argsort(abs_a)
        la = pd.to_numeric(tr["lat"], errors="coerce").to_numpy(dtype=float)
        lo_unw = np.degrees(
            np.unwrap(
                np.radians(
                    (
                        (
                            pd.to_numeric(tr["lon"], errors="coerce").to_numpy(dtype=float)
                            - lon0
                            + 180.0
                        )
                        % 360.0
                    )
                    - 180.0
                )
            )
        )
        hg = pd.to_numeric(tr["height"], errors="coerce").to_numpy(dtype=float)
        dy[i] = (np.interp(abs_grid, abs_a[order_a], la[order_a]) - lat0) * _KM_PER_DEG_LAT
        dx[i] = np.interp(abs_grid, abs_a[order_a], lo_unw[order_a]) * _KM_PER_DEG_LAT * cos_lat0
        h_grid[i] = np.interp(abs_grid, abs_a[order_a], hg[order_a])

    X = np.hstack(
        [dx, dy, (h_grid - h_grid[:, :1]) / 1000.0 * float(z_scale)]
        if float(z_scale) > 0.0
        else [dx, dy]
    )

    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    Z = (
        linkage(X, method="ward")
        if metric == "euclidean"
        else linkage(
            squareform(_angle_distance_matrix(dx, dy, backend=backend), checks=False),
            method="average",
        )
    )
    k_max_eff = max(
        min(2, n_traj),
        min(int(max_clusters), n_traj),
        min(int(n_clusters), n_traj) if n_clusters is not None else 0,
    )
    tsv_arr = np.asarray(
        [
            sum(
                float(np.sum((sub - sub.mean(axis=0)) ** 2))
                for cid in np.unique(lbl)
                for sub in (X[lbl == cid],)
            )
            for k in range(1, k_max_eff + 1)
            for lbl in (
                fcluster(Z, t=k, criterion="maxclust") if k > 1 else np.ones(n_traj, dtype=int),
            )
        ],
        dtype=float,
    )
    pct_chg = np.full(len(tsv_arr), np.nan)
    if len(tsv_arr) > 1:
        with np.errstate(divide="ignore", invalid="ignore"):
            pct_chg[1:] = np.where(
                tsv_arr[:-1] > 0.0, 100.0 * (tsv_arr[:-1] - tsv_arr[1:]) / tsv_arr[:-1], 0.0
            )
    tsv_df = pd.DataFrame(
        {"k": np.arange(1, k_max_eff + 1, dtype=int), "tsv": tsv_arr, "pct_change": pct_chg}
    )

    chosen_k = max(
        1, min(int(n_clusters) if n_clusters is not None else _auto_tsv_elbow(tsv_arr), n_traj)
    )
    raw_lbl = (
        fcluster(Z, t=chosen_k, criterion="maxclust")
        if chosen_k > 1
        else np.ones(n_traj, dtype=int)
    )
    order_c = sorted(np.unique(raw_lbl), key=lambda cid: (-int(np.sum(raw_lbl == cid)), int(cid)))
    remap = {old: new for new, old in enumerate(order_c, start=1)}
    lbl_arr = np.asarray([remap[int(c)] for c in raw_lbl], dtype=int)
    found_k = len(order_c)
    if found_k < chosen_k:
        log.info(
            "fcluster returned %d distinct cluster(s), not the %d requested.", found_k, chosen_k
        )

    y_traj = (
        _match_timestamps(
            pd.Series(rec_times),
            _resolve_series_frame(series, value_col=value_col, date_col=date_col),
            tolerance=tolerance,
        )
        if series is not None
        else None
    )
    centroid_rows, summary_rows = [], []
    for k_id in range(1, found_k + 1):
        sel = lbl_arr == k_id
        cnt, freq = int(sel.sum()), float(sel.sum() / n_traj)
        dx_m, dy_m, h_m = dx[sel].mean(axis=0), dy[sel].mean(axis=0), h_grid[sel].mean(axis=0)
        c_lat = lat0 + dy_m / _KM_PER_DEG_LAT
        c_lon = ((lon0 + dx_m / (_KM_PER_DEG_LAT * cos_lat0) + 180.0) % 360.0) - 180.0
        for p_idx in range(m_pts):
            centroid_rows.append(
                {
                    "cluster": k_id,
                    "age_h": float(age_grid[p_idx]),
                    "lat": float(c_lat[p_idx]),
                    "lon": float(c_lon[p_idx]),
                    "height": float(h_m[p_idx]),
                    "n_trajectories": cnt,
                    "freq": freq,
                }
            )
        s_row: dict[str, Any] = {
            "cluster": k_id,
            "n_trajectories": cnt,
            "freq": freq,
            "mean_dist_km": float(np.hypot(dx_m[-1], dy_m[-1])),
            "mean_inflow_deg": float((np.degrees(np.arctan2(dx_m[-1], dy_m[-1])) + 360.0) % 360.0),
            "mean_height_m": float(h_m.mean()),
        }
        if y_traj is not None:
            fin_y = y_traj[sel][np.isfinite(y_traj[sel])]
            s_row.update(
                {
                    "target_mean": float(np.mean(fin_y)) if fin_y.size else np.nan,
                    "target_median": float(np.median(fin_y)) if fin_y.size else np.nan,
                    "target_p90": float(np.percentile(fin_y, 90)) if fin_y.size else np.nan,
                }
            )
        summary_rows.append(s_row)

    labels_s = (
        pd.DataFrame({"date": pd.DatetimeIndex(rec_times), "cluster": lbl_arr})
        .groupby("date")["cluster"]
        .agg(lambda s: int(s.value_counts().index[0]))
        .sort_index()
    )
    labels_s.name = "traj_cluster"
    return TrajectoryClusterResult(
        labels=labels_s,
        centroids=pd.DataFrame(centroid_rows),
        summary=pd.DataFrame(summary_rows),
        tsv=tsv_df,
        n_clusters=found_k,
    )


def screen_donor_transport(
    endpoints: pd.DataFrame,
    treated_lat: float,
    treated_lon: float,
    donors: pd.DataFrame,
    *,
    mode: str = "donor_back",
    unit_col: str = "unit",
    lat_col: str = "lat",
    lon_col: str = "lon",
    site_col: str = "site",
    radius_km: float = 50.0,
    blh_coupled: bool = True,
    blh_factor: float = 1.0,
    min_blh_m: float = 100.0,
    fallback_height_m: float | None = 1500.0,
    max_exposure_frac: float = 0.10,
) -> pd.DataFrame:
    """Screen synthetic-control donor units for physical air-mass spillover coupling."""
    if mode not in ("donor_back", "treated_back"):
        raise ValueError(f"mode must be 'donor_back' or 'treated_back', got {mode!r}")
    if float(radius_km) <= 0.0:
        raise ValueError(f"radius_km must be positive, got {radius_km}")
    if not (0.0 <= float(max_exposure_frac) <= 1.0):
        raise ValueError(f"max_exposure_frac must be in [0, 1], got {max_exposure_frac}")
    for c in (unit_col, lat_col, lon_col):
        if c not in donors.columns:
            raise KeyError(f"`donors` missing required column {c!r}.")

    ep = _normalise_endpoints_frame(endpoints).reset_index(drop=True)
    rad, rows = float(radius_km), []
    w_kw: dict[str, Any] = {
        "blh_coupled": blh_coupled,
        "blh_factor": blh_factor,
        "min_blh_m": min_blh_m,
        "fallback_height_m": fallback_height_m,
        "exclude_receptor": True,
    }

    def _hit_row(
        unit: str, w_arr: np.ndarray, d_arr: np.ndarray, pos_list: list[np.ndarray], role: str
    ) -> dict[str, Any]:
        fps = [
            float(w_arr[pos][(d_arr[pos] <= rad) & (w_arr[pos] > 0.0)].sum()) for pos in pos_list
        ]
        n_t = len(fps)
        frac = float(sum(v > 0.0 for v in fps) / n_t) if n_t else np.nan
        return {
            "unit": unit,
            "n_trajectories": n_t,
            "hit_frac": frac,
            "mean_footprint": float(np.mean(fps)) if fps else np.nan,
            "role": role,
            "flagged": bool(n_t > 0 and frac > float(max_exposure_frac)),
        }

    if mode == "donor_back":
        if site_col not in ep.columns:
            raise KeyError(f"mode='donor_back' requires {site_col!r} column in `endpoints`.")
        ep[site_col] = ep[site_col].astype(str)
        for _, drow in donors.iterrows():
            unit = str(drow[unit_col])
            sub = ep[ep[site_col] == unit].reset_index(drop=True)
            if sub.empty:
                rows.append(
                    {
                        "unit": unit,
                        "n_trajectories": 0,
                        "hit_frac": np.nan,
                        "mean_footprint": np.nan,
                        "role": "downwind_spillover",
                        "flagged": False,
                    }
                )
                continue
            w_sub = _endpoint_weights_flat_frame(sub, _trajectory_codes(sub), **w_kw)
            d_sub = np.asarray(
                _haversine_km(
                    float(treated_lat),
                    float(treated_lon),
                    pd.to_numeric(sub["lat"], errors="coerce").to_numpy(dtype=float),
                    pd.to_numeric(sub["lon"], errors="coerce").to_numpy(dtype=float),
                ),
                dtype=float,
            )
            pos_list = [
                g.index.to_numpy()
                for _, g in sub.groupby(["_t", "start_height", "traj_id"], sort=False)
            ]
            rows.append(_hit_row(unit, w_sub, d_sub, pos_list, "downwind_spillover"))
    else:
        w_all = _endpoint_weights_flat_frame(ep, _trajectory_codes(ep), **w_kw)
        lat_all = pd.to_numeric(ep["lat"], errors="coerce").to_numpy(dtype=float)
        lon_all = pd.to_numeric(ep["lon"], errors="coerce").to_numpy(dtype=float)
        pos_list = [
            g.index.to_numpy() for _, g in ep.groupby(["_t", "start_height", "traj_id"], sort=False)
        ]
        for _, drow in donors.iterrows():
            d_all = np.asarray(
                _haversine_km(float(drow[lat_col]), float(drow[lon_col]), lat_all, lon_all),
                dtype=float,
            )
            rows.append(_hit_row(str(drow[unit_col]), w_all, d_all, pos_list, "upwind_coupled"))

    cols = ["unit", "n_trajectories", "hit_frac", "mean_footprint", "role", "flagged"]
    if not rows:
        return pd.DataFrame(columns=cols)
    return (
        pd.DataFrame(rows, columns=cols)
        .sort_values(["hit_frac", "mean_footprint"], ascending=[False, False], na_position="last")
        .reset_index(drop=True)
    )
