# src/normet/analysis/pdp.py
"""Partial dependence and accumulated local effects (:func:`pdp`, :func:`ale`)."""

from __future__ import annotations

import numbers
from typing import Any

import numpy as np
import pandas as pd

from ..backends import backend_registry
from ..model.predict import ml_predict
from ..utils._config import resolve_workers
from ..utils.features import extract_features
from ..utils.logging import get_logger

log = get_logger(__name__)
__all__ = ["pdp", "ale"]

_PDP_COLS = ["variable", "value", "pdp_mean", "pdp_std"]
_ALE_COLS = ["variable", "value", "ale", "bin_low", "bin_high", "n_bin"]


def _validate_back_transform(back_transform: str, smearing_factor: float) -> float:
    if back_transform not in ("arithmetic", "smearing", "geometric"):
        raise ValueError(
            f"`back_transform` must be 'arithmetic', 'smearing', or 'geometric', got {back_transform!r}."
        )
    sf_obj: object = smearing_factor
    if (
        isinstance(sf_obj, bool)
        or not isinstance(sf_obj, numbers.Real)
        or not np.isfinite(float(sf_obj))
        or float(sf_obj) <= 0.0
    ):
        raise ValueError(f"`smearing_factor` must be a positive finite float, got {sf_obj!r}.")
    return float(sf_obj)


def _back_transform_preds(
    yhat: np.ndarray, *, log_transform: bool, back_transform: str, smearing_factor: float
) -> np.ndarray:
    if not log_transform:
        return yhat
    if back_transform == "smearing":
        return np.clip(smearing_factor * np.exp(yhat) - 1.0, 0.0, None)
    return np.clip(np.expm1(yhat), 0.0, None)


def _training_rows(df: pd.DataFrame, training_only: bool) -> pd.DataFrame:
    if "set" in df.columns and training_only:
        sub = df.loc[df["set"] == "training"]
        if not sub.empty:
            return sub
    return df


def _value_grid(
    series: pd.Series, quantile_range: tuple[float, float], grid_points: int
) -> np.ndarray | None:
    s = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    fin = s[np.isfinite(s)]
    if fin.size == 0:
        return None
    lo, hi = np.quantile(fin, quantile_range)
    if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
        v = lo if np.isfinite(lo) else hi
        return None if not np.isfinite(v) else np.array([float(v)])
    return np.linspace(float(lo), float(hi), int(max(2, grid_points)))


def _validate_quantile_range(quantile_range: tuple[float, float]) -> tuple[float, float]:
    if len(quantile_range) != 2:
        raise ValueError(f"`quantile_range` must have length 2, got {quantile_range!r}.")
    q_lo, q_hi = float(quantile_range[0]), float(quantile_range[1])
    if not (np.isfinite(q_lo) and np.isfinite(q_hi) and 0.0 <= q_lo < q_hi <= 1.0):
        raise ValueError(
            f"`quantile_range` must satisfy 0 <= q_lo < q_hi <= 1, got {quantile_range!r}."
        )
    return q_lo, q_hi


def _accumulate_ale(
    var: str,
    edges: np.ndarray,
    bin_idx: np.ndarray,
    diffs: np.ndarray,
    *,
    z_lo: np.ndarray | None = None,
    z_hi: np.ndarray | None = None,
) -> pd.DataFrame:
    deltas, lows, highs, vals, counts = [], [], [], [], []
    use_geom = z_lo is not None and z_hi is not None
    for k in range(len(edges) - 1):
        mask_k = bin_idx == k
        n_k = int(mask_k.sum())
        if n_k == 0:
            continue
        if use_geom:
            assert z_lo is not None and z_hi is not None
            zlo_k, zhi_k = z_lo[mask_k], z_hi[mask_k]
            fin_k = np.isfinite(zlo_k) & np.isfinite(zhi_k)
            if not np.any(fin_k):
                continue
            mz_lo = float(np.mean(zlo_k[fin_k]))
            mz_hi = float(np.mean(zhi_k[fin_k]))
            delta_k = max(0.0, float(np.expm1(mz_hi))) - max(0.0, float(np.expm1(mz_lo)))
        else:
            if not np.isfinite(diffs[mask_k]).any():
                continue
            delta_k = float(np.nanmean(diffs[mask_k]))
        lo_k, hi_k = float(edges[k]), float(edges[k + 1])
        deltas.append(delta_k)
        lows.append(lo_k)
        highs.append(hi_k)
        vals.append(0.5 * (lo_k + hi_k))
        counts.append(n_k)
    if not deltas:
        return pd.DataFrame(columns=_ALE_COLS)
    f_edge = np.concatenate([[0.0], np.cumsum(np.asarray(deltas, dtype=float))])
    ale_raw = 0.5 * (f_edge[:-1] + f_edge[1:])
    n_arr = np.asarray(counts, dtype=float)
    return pd.DataFrame(
        {
            "variable": var,
            "value": vals,
            "ale": ale_raw - float(np.sum(n_arr * ale_raw) / np.sum(n_arr)),
            "bin_low": lows,
            "bin_high": highs,
            "n_bin": counts,
        }
    )


def _wm_setup(
    df: pd.DataFrame,
    model: Any,
    var_list: list[str] | None,
    target: str | None,
    training_only: bool,
) -> tuple[pd.DataFrame, list[str], list[str], int, np.ndarray, np.ndarray]:
    from ..world_model._common import _ensure_datetime_frame

    model._require_fitted()
    df_s = _ensure_datetime_frame(_training_rows(df, training_only))
    all_met = [c for c in model._met_cols if c in df_s.columns]
    vars_eval = all_met if var_list is None else [v for v in var_list if v in all_met]
    sp_idx = (
        list(model._species).index(target)
        if (target is not None and target in model._species)
        else 0
    )
    if not vars_eval or df_s.empty:
        return df_s, all_met, [], sp_idx, np.empty((0, 0)), np.empty((0, 0))
    # The design fills a missing met value with a constant; such rows are no weather to average over.
    df_s = model._complete_pool(df_s)
    X_cal = model._calendar_basis(pd.DatetimeIndex(df_s.index))
    X_met, X_met_raw = model._build_met_features(df_s, fit_state=False)
    base_lat, _ = model._predict_latent_components(X_cal, X_met, X_met_raw)
    return df_s, all_met, vars_eval, sp_idx, X_cal, base_lat


def _wm_pdp(
    df: pd.DataFrame,
    model: Any,
    *,
    var_list: list[str] | None,
    grid_points: int,
    quantile_range: tuple[float, float],
    target: str | None,
    training_only: bool,
    verbose: bool,
) -> pd.DataFrame:
    """Fast Partial Dependence for :class:`~normet.world_model.SeparableWorldModel`."""
    df_s, all_met, vars_eval, sp_idx, X_cal, base_lat = _wm_setup(
        df, model, var_list, target, training_only
    )
    if not vars_eval:
        return pd.DataFrame(columns=_PDP_COLS)
    pieces: list[pd.DataFrame] = []
    work = df_s[all_met].copy()
    for var in vars_eval:
        grid = _value_grid(df_s[var], quantile_range, grid_points)
        if grid is None:
            continue
        orig_col = work[var].copy()
        means: list[float] = []
        stds: list[float] = []
        for gval in grid:
            work[var] = float(gval)
            X_m, X_mr = model._build_met_features(work, fit_state=False)
            _, met_lat = model._predict_latent_components(X_cal, X_m, X_mr)
            y_phys = model.decode(base_lat + met_lat)[:, sp_idx]
            has_fin = y_phys.size > 0 and np.isfinite(y_phys).any()
            means.append(float(np.nanmean(y_phys)) if has_fin else np.nan)
            stds.append(float(np.nanstd(y_phys)) if has_fin else np.nan)
        work[var] = orig_col
        pieces.append(
            pd.DataFrame({"variable": var, "value": grid, "pdp_mean": means, "pdp_std": stds})
        )
    return pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(columns=_PDP_COLS)


def _wm_ale(
    df: pd.DataFrame,
    model: Any,
    *,
    var_list: list[str] | None,
    n_bins: int,
    quantile_range: tuple[float, float],
    target: str | None,
    training_only: bool,
    verbose: bool,
) -> pd.DataFrame:
    """Fast Accumulated Local Effects for :class:`~normet.world_model.SeparableWorldModel`."""
    df_s, all_met, vars_eval, sp_idx, X_cal_all, base_lat_all = _wm_setup(
        df, model, var_list, target, training_only
    )
    if not vars_eval:
        return pd.DataFrame(columns=_ALE_COLS)
    q_lo, q_hi = float(quantile_range[0]), float(quantile_range[1])
    pieces: list[pd.DataFrame] = []
    for var in vars_eval:
        s = pd.to_numeric(df_s[var], errors="coerce").to_numpy(dtype=float)
        valid_mask = np.isfinite(s)
        if int(valid_mask.sum()) < 2:
            continue
        edges = np.unique(np.quantile(s[valid_mask], np.linspace(q_lo, q_hi, n_bins + 1)))
        if len(edges) < 2:
            continue
        in_range = valid_mask & (s >= edges[0]) & (s <= edges[-1])
        if not np.any(in_range):
            continue
        sub_df = df_s.loc[in_range, all_met]
        bin_idx = np.clip(np.searchsorted(edges, s[in_range], side="left") - 1, 0, len(edges) - 2)
        m_in = len(sub_df)
        X_pair = pd.concat([sub_df, sub_df], ignore_index=True)
        pair_vals = X_pair[var].to_numpy(dtype=float, copy=True)
        pair_vals[:m_in], pair_vals[m_in:] = edges[bin_idx], edges[bin_idx + 1]
        X_pair[var] = pair_vals
        ph_in = (
            model._frame_phase(df_s.loc[in_range]) if getattr(model, "_season_on", False) else None
        )
        Xm_pair, Xmr_pair = model._build_met_features(
            X_pair,
            fit_state=False,
            tau=None if ph_in is None else np.concatenate([ph_in, ph_in]),
        )
        x_cal_in, base_in = X_cal_all[in_range], base_lat_all[in_range]
        _, met_pair = model._predict_latent_components(
            np.vstack([x_cal_in, x_cal_in]), Xm_pair, Xmr_pair
        )
        y_pair = model.decode(np.vstack([base_in, base_in]) + met_pair)[:, sp_idx]
        piece = _accumulate_ale(var, edges, bin_idx, y_pair[m_in:] - y_pair[:m_in])
        if not piece.empty:
            pieces.append(piece)
    return pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(columns=_ALE_COLS)


def _resolve_model_and_data(
    df: pd.DataFrame, model: object, var_list: list[str] | None, training_only: bool, verbose: bool
) -> tuple[pd.DataFrame, list[str]]:
    model_type = getattr(model, "backend", None)
    if not model_type or not backend_registry.has(model_type):
        raise TypeError(
            f"Unsupported model backend '{model_type}'. Expected one of: {', '.join(backend_registry.available)}"
        )
    try:
        feature_names = [str(c) for c in extract_features(model)]
    except Exception as exc:
        if var_list:
            feature_names = [str(c) for c in var_list if str(c) in df.columns]
        else:
            raise ValueError("Cannot infer model features; please provide `var_list`.") from exc
    feature_names = [c for c in feature_names if c in df.columns]
    if not feature_names:
        raise ValueError("No valid model features present in `df`.")
    if var_list is None:
        vars_for_eval = feature_names
    else:
        vars_for_eval = [v for v in var_list if v in feature_names]
        missing = [v for v in var_list if v not in feature_names]
        if missing:
            (log.info if verbose else log.debug)(
                "Skipping vars not present in features: %s", missing
            )
    return _training_rows(df, training_only)[feature_names].copy(), vars_for_eval


def pdp(
    df: pd.DataFrame,
    model: object,
    *,
    var_list: list[str] | None = None,
    training_only: bool = True,
    n_cores: int | None = None,
    grid_points: int = 50,
    quantile_range: tuple[float, float] = (0.01, 0.99),
    log_transform: bool = False,
    back_transform: str = "geometric",
    smearing_factor: float = 1.0,
    verbose: bool = False,
    target: str | None = None,
    n_anchors: int = 8,
    horizon: int | None = None,
) -> pd.DataFrame:
    """Compute Partial Dependence profiles (``variable``, ``value``, ``pdp_mean``, ``pdp_std``)."""
    gp_obj: object = grid_points
    if isinstance(gp_obj, bool) or not isinstance(gp_obj, numbers.Integral) or int(gp_obj) < 1:
        raise ValueError(f"`grid_points` must be a positive integer, got {grid_points!r}.")
    grid_points = int(gp_obj)
    quantile_range = _validate_quantile_range(quantile_range)

    from ..world_model.latent_wm import SeparableWorldModel

    if isinstance(model, SeparableWorldModel):
        return _wm_pdp(
            df,
            model,
            var_list=var_list,
            grid_points=grid_points,
            quantile_range=quantile_range,
            target=target,
            training_only=training_only,
            verbose=verbose,
        )

    model_type = getattr(model, "backend", None)
    if not model_type or not backend_registry.has(model_type):
        from ..foundation.estimator import ChronosEstimator, to_indexed_frame
        from ..foundation.operators import chronos_pdp

        if isinstance(model, ChronosEstimator):
            work = df if isinstance(df.index, pd.DatetimeIndex) else to_indexed_frame(df)
            target_col = (
                target or model.target_col or ("value" if "value" in work.columns else None)
            )
            if target_col is None or target_col not in work.columns:
                raise ValueError(
                    "Cannot infer target column for ChronosEstimator PDP; pass `target=`."
                )
            return chronos_pdp(
                model,
                work,
                target_col,
                var_list=var_list,
                grid_points=grid_points,
                quantile_range=quantile_range,
                n_anchors=n_anchors,
                horizon=horizon,
            )
        raise TypeError(
            f"Unsupported model backend '{model_type}'. Expected one of: {', '.join(backend_registry.available)}"
        )

    sf = _validate_back_transform(back_transform, smearing_factor)
    X_df, vars_for_pdp = _resolve_model_and_data(df, model, var_list, training_only, verbose)
    n_cores_eff = resolve_workers(n_cores)

    from ..core.rust_accel import extract_tree_ensemble, load_rust, rust_exact_pdp_one
    from ..model.predict import ml_predict as _orig_ml_predict

    if ml_predict is _orig_ml_predict and load_rust() is not None:
        ens = extract_tree_ensemble(model)
        if ens is not None and (x_mat := ens.prepare_matrix(X_df)) is not None:
            bt_mode = {"geometric": 2, "smearing": 3}.get(back_transform, 1) if log_transform else 0
            feat_index = {name: idx for idx, name in enumerate(ens.feature_names)}
            rust_pieces: list[pd.DataFrame] = []
            for var in vars_for_pdp:
                grid = _value_grid(X_df[var], quantile_range, grid_points)
                if grid is None or len(grid) == 0:
                    continue
                v_idx = feat_index.get(var)
                out_pair = (
                    None
                    if v_idx is None
                    else rust_exact_pdp_one(
                        ens,
                        x_mat,
                        v_idx,
                        np.ascontiguousarray(grid, dtype=np.float64),
                        back_transform_mode=bt_mode,
                        smearing_factor=float(sf),
                    )
                )
                if out_pair is None:
                    rust_pieces = []
                    break
                rust_pieces.append(
                    pd.DataFrame(
                        {
                            "variable": var,
                            "value": grid,
                            "pdp_mean": out_pair[0],
                            "pdp_std": out_pair[1],
                        }
                    )
                )
            else:
                return (
                    pd.concat(rust_pieces, ignore_index=True)
                    if rust_pieces
                    else pd.DataFrame(columns=_PDP_COLS)
                )

    def _one(var: str) -> pd.DataFrame:
        grid = _value_grid(X_df[var], quantile_range, grid_points)
        if grid is None or len(grid) == 0:
            (log.info if verbose else log.debug)(
                "Variable '%s' has insufficient numeric spread; skipping.", var
            )
            return pd.DataFrame(columns=_PDP_COLS)
        n = len(X_df)
        per_block = max(1, 1_000_000 // max(n, 1))
        means, stds = [], []
        for start in range(0, len(grid), per_block):
            g = grid[start : start + per_block]
            X_stack = pd.concat([X_df] * len(g), ignore_index=True)
            X_stack[var] = np.repeat(g, n)
            yhat = np.asarray(ml_predict(model, X_stack, num_threads=1), dtype=float)
            if log_transform and back_transform != "geometric":
                yhat = _back_transform_preds(
                    yhat, log_transform=True, back_transform=back_transform, smearing_factor=sf
                )
            for j in range(len(g)):
                by = yhat[j * n : (j + 1) * n]
                if by.size == 0 or not np.isfinite(by).any():
                    means.append(np.nan)
                    stds.append(np.nan)
                elif log_transform and back_transform == "geometric":
                    mz, sz = float(np.nanmean(by)), float(np.nanstd(by))
                    means.append(max(0.0, float(np.expm1(mz))) if np.isfinite(mz) else np.nan)
                    stds.append(
                        float(np.exp(mz) * sz) if (np.isfinite(mz) and np.isfinite(sz)) else np.nan
                    )
                else:
                    means.append(float(np.nanmean(by)))
                    stds.append(float(np.nanstd(by)))
        return pd.DataFrame({"variable": var, "value": grid, "pdp_mean": means, "pdp_std": stds})

    from joblib import Parallel, delayed

    pieces = [
        p
        for p in Parallel(n_jobs=n_cores_eff, prefer="threads")(
            delayed(_one)(v) for v in vars_for_pdp
        )
        if not p.empty
    ]
    return pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(columns=_PDP_COLS)


def ale(
    df: pd.DataFrame,
    model: object,
    *,
    var_list: list[str] | None = None,
    training_only: bool = True,
    n_bins: int = 20,
    quantile_range: tuple[float, float] = (0.01, 0.99),
    log_transform: bool = False,
    back_transform: str = "geometric",
    smearing_factor: float = 1.0,
    n_cores: int | None = None,
    verbose: bool = False,
    target: str | None = None,
) -> pd.DataFrame:
    """Compute first-order Accumulated Local Effects (Apley & Zhu 2020)."""
    sf = _validate_back_transform(back_transform, smearing_factor)
    nb_obj: object = n_bins
    if isinstance(nb_obj, bool) or not isinstance(nb_obj, numbers.Integral) or int(nb_obj) < 1:
        raise ValueError(f"`n_bins` must be a positive integer, got {n_bins!r}.")
    n_bins_int = int(nb_obj)
    q_lo, q_hi = _validate_quantile_range(quantile_range)

    from ..world_model.latent_wm import SeparableWorldModel

    if isinstance(model, SeparableWorldModel):
        return _wm_ale(
            df,
            model,
            var_list=var_list,
            n_bins=n_bins_int,
            quantile_range=(q_lo, q_hi),
            target=target,
            training_only=training_only,
            verbose=verbose,
        )

    X_df, vars_for_ale = _resolve_model_and_data(df, model, var_list, training_only, verbose)
    n_cores_eff = resolve_workers(n_cores)

    def _one(var: str) -> pd.DataFrame:
        s = pd.to_numeric(X_df[var], errors="coerce").to_numpy(dtype=float)
        valid_mask = np.isfinite(s)
        if int(valid_mask.sum()) < 2:
            (log.info if verbose else log.debug)(
                "Variable '%s' has fewer than 2 finite values; skipping.", var
            )
            return pd.DataFrame(columns=_ALE_COLS)
        edges = np.unique(np.quantile(s[valid_mask], np.linspace(q_lo, q_hi, n_bins_int + 1)))
        if len(edges) < 2:
            (log.info if verbose else log.debug)(
                "Variable '%s' has degenerate quantile edges; skipping.", var
            )
            return pd.DataFrame(columns=_ALE_COLS)
        in_range = valid_mask & (s >= edges[0]) & (s <= edges[-1])
        X_in = X_df.loc[in_range].copy()
        if X_in.empty:
            return pd.DataFrame(columns=_ALE_COLS)
        bin_idx = np.clip(np.searchsorted(edges, s[in_range], side="left") - 1, 0, len(edges) - 2)
        X_lo, X_hi = X_in.copy(), X_in.copy()
        X_lo[var], X_hi[var] = edges[bin_idx], edges[bin_idx + 1]
        is_geom_log = bool(log_transform and back_transform == "geometric")
        diffs_chunks: list[np.ndarray] = []
        zlo_chunks: list[np.ndarray] = []
        zhi_chunks: list[np.ndarray] = []
        for start in range(0, len(X_in), 500_000):
            end = min(len(X_in), start + 500_000)
            m = end - start
            raw_pair = np.asarray(
                ml_predict(
                    model,
                    pd.concat([X_lo.iloc[start:end], X_hi.iloc[start:end]], ignore_index=True),
                    num_threads=1,
                ),
                dtype=float,
            )
            if is_geom_log:
                zlo_chunks.append(raw_pair[:m])
                zhi_chunks.append(raw_pair[m:])
                diffs_chunks.append(raw_pair[m:] - raw_pair[:m])
            else:
                yhat_pair = _back_transform_preds(
                    raw_pair,
                    log_transform=log_transform,
                    back_transform=back_transform,
                    smearing_factor=sf,
                )
                diffs_chunks.append(yhat_pair[m:] - yhat_pair[:m])
        return _accumulate_ale(
            var,
            edges,
            bin_idx,
            np.concatenate(diffs_chunks),
            z_lo=np.concatenate(zlo_chunks) if is_geom_log else None,
            z_hi=np.concatenate(zhi_chunks) if is_geom_log else None,
        )

    from joblib import Parallel, delayed

    pieces = [
        p
        for p in Parallel(n_jobs=n_cores_eff, prefer="threads")(
            delayed(_one)(v) for v in vars_for_ale
        )
        if not p.empty
    ]
    return pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(columns=_ALE_COLS)
