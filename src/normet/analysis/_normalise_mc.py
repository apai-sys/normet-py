"""Unified Python Monte Carlo streaming executor and normalise_auto wrapper."""

from __future__ import annotations

import gc
import sys
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..core.exceptions import ConfigError, ModelError
from ..utils import progress
from ..utils.logging import get_logger
from ..utils.prepare import process_date
from ._normalise_shared import (
    NormaliseConfig,
    _back_transform_values,
    _by_date,
    _format_quantiles_df,
    _geom_back,
    _geom_derivative,
    _quantile_column_names,
    _reduce_date_means,
)
from ._resampling import _cycle_factor, _stacked_columns, generate_resampled

log = get_logger(__name__)


def _cv_adjustment(
    cv_spec: tuple[list[str], np.ndarray, np.ndarray] | None,
    source: Mapping[str, np.ndarray] | pd.DataFrame,
    n_draws: int,
    n_rows_blk: int,
) -> np.ndarray | None:
    if cv_spec is None:
        return None
    cv_cols, beta, mu_x = cv_spec
    x_cols = []
    for j, col in enumerate(cv_cols):
        arr_c = pd.to_numeric(source[col], errors="coerce")
        vec = (
            arr_c.to_numpy(dtype=np.float64)
            if hasattr(arr_c, "to_numpy")
            else np.asarray(arr_c, dtype=np.float64)
        )
        x_cols.append(np.where(np.isfinite(vec), vec, np.tile(mu_x[:, j], n_draws)))
    return ((np.column_stack(x_cols) - np.tile(mu_x, (n_draws, 1))) @ beta).reshape(
        n_draws, n_rows_blk
    )


def _wide_draws_frame(
    obs_arr: np.ndarray,
    dates_arr: np.ndarray,
    seeds_arr: np.ndarray,
    z_2d: np.ndarray,
    _cfg: NormaliseConfig,
    *,
    phi: float,
    is_log_arith: bool,
    is_log_geom: bool,
) -> pd.DataFrame:
    observed = (
        _by_date(
            obs_arr,
            dates_arr,
            log_scale=is_log_arith or is_log_geom,
            geometric=is_log_geom,
        )
        .rename("observed")
        .to_frame()
    )
    seed_order = np.argsort(seeds_arr, kind="mergesort")
    sorted_seeds = pd.Index([int(s) for s in seeds_arr[seed_order]], name="seed")
    z_sorted = z_2d[seed_order]
    y_2d = _back_transform_values(z_sorted, smearing_factor=phi) if is_log_arith else z_sorted
    if pd.Index(dates_arr).is_unique:
        date_order = np.argsort(dates_arr, kind="stable")
        mat = y_2d[:, date_order].T
        if is_log_geom:
            mat = _geom_back(mat)
        wide = pd.DataFrame(mat, index=observed.index, columns=sorted_seeds)
    else:
        wide = (
            pd.DataFrame(y_2d.T, index=pd.Index(dates_arr, name="date"), columns=sorted_seeds)
            .groupby(level=0)
            .mean()
        )
        if is_log_geom:
            wide = pd.DataFrame(
                _geom_back(wide.to_numpy(dtype=float)), index=wide.index, columns=sorted_seeds
            )
    if _cfg.return_quantiles:
        log.debug(
            "`return_quantiles` ignored when aggregate=False (wide table already exposes all seeds)."
        )
    return pd.concat([observed, wide], axis=1)


def _run_python_mc(
    df: pd.DataFrame,
    resample_df: pd.DataFrame,
    variables_resample: list[str],
    draw_arrays: Sequence[tuple[int, list[str], np.ndarray, np.ndarray | None]],
    pool_strata_map: Mapping[int, np.ndarray],
    knn_map: Mapping[int, tuple[np.ndarray, np.ndarray | None]],
    z_pool_map: Mapping[int, np.ndarray | None] | None,
    df_strata: np.ndarray | None,
    random_seeds: np.ndarray,
    draw_cycle_cache: dict[tuple[Any, ...], Any],
    cv_spec: tuple[list[str], np.ndarray, np.ndarray] | None,
    model: object,
    _cfg: NormaliseConfig,
    *,
    phi: float,
    is_log_arith: bool,
    is_log_geom: bool,
    n_cores_eff: int,
    predict_fn: Any,
) -> pd.DataFrame:
    """Single streaming reducer for all Python Monte Carlo execution modes."""
    n_rows = len(df)
    obs_arr, dates_arr = df["value"].to_numpy(dtype=float), df["date"].to_numpy()
    base_pos_offset = int(_cfg.sample_offset)

    def _run_threaded_seeds() -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        from joblib import Parallel, delayed

        def process_one(
            sample_pos: int, seed_i: int
        ) -> tuple[int, np.ndarray, np.ndarray | None] | None:
            try:
                df_res = generate_resampled(
                    df,
                    variables_resample,
                    _cfg.replace,
                    int(seed_i),
                    resample_df,
                    resample_pools=_cfg.resample_pools,
                    df_strata=df_strata,
                    pool_strata_map=pool_strata_map,
                    knn_map=knn_map or None,
                    sampling=_cfg.sampling,
                    block_hours=_cfg.block_hours,
                    block_mode=_cfg.block_mode,
                    z_pool_map=z_pool_map,
                    base_seed=_cfg.seed,
                    sample_pos=int(sample_pos),
                    cycle_cache=draw_cycle_cache,
                )
                z_1d = np.asarray(predict_fn(model, df_res, num_threads=1), dtype=np.float64)
                adj = _cv_adjustment(cv_spec, df_res, 1, n_rows)
                return int(seed_i), z_1d, (adj[0] if adj is not None else None)
            except Exception:
                log.exception("Error in seed %d", seed_i)
                return None

        results_raw = Parallel(n_jobs=n_cores_eff, prefer="threads")(
            delayed(process_one)(base_pos_offset + pos, int(s))
            for pos, s in enumerate(random_seeds)
        )
        valid = [r for r in results_raw if r is not None]
        if not valid:
            raise ModelError("No successful resamples produced results.")
        if len(valid) != len(results_raw) and (_cfg.sampling == "balanced" or _cfg._auto_batch):
            raise ModelError("Missing draws invalidate the requested sampling design.")
        if n_failed := len(results_raw) - len(valid):
            log.warning(
                "%d/%d resample seeds failed and were dropped; aggregate is based on %d samples instead of %d.",
                n_failed,
                _cfg.n_samples,
                len(valid),
                _cfg.n_samples,
            )
        seeds_v = np.array([r[0] for r in valid], dtype=np.int64)
        z_mat = np.vstack([r[1] for r in valid])
        adj_mat = (
            np.vstack([r[2] for r in valid])  # type: ignore[misc]
            if (cv_spec is not None and valid[0][2] is not None)
            else None
        )
        return seeds_v, z_mat, adj_mat

    if not _cfg.aggregate:
        if _cfg.memory_save:
            seeds_v, z_2d, _ = _run_threaded_seeds()
        else:
            df_all = pd.DataFrame(
                _stacked_columns(
                    df,
                    draw_arrays,
                    random_seeds,
                    _cfg.replace,
                    df_strata=df_strata,
                    knn_map=knn_map or None,
                    base_seed=_cfg.seed,
                    sample_positions=list(
                        range(base_pos_offset, base_pos_offset + int(_cfg.n_samples))
                    ),
                    sampling=_cfg.sampling,
                    block_hours=_cfg.block_hours,
                    block_mode=_cfg.block_mode,
                    z_pool_map=z_pool_map,
                )
            )
            z_2d = np.asarray(
                predict_fn(model, df_all, num_threads=n_cores_eff), dtype=np.float64
            ).reshape(int(_cfg.n_samples), n_rows)
            seeds_v = np.asarray(random_seeds, dtype=np.int64)
        return _wide_draws_frame(
            obs_arr,
            dates_arr,
            seeds_v,
            z_2d,
            _cfg,
            phi=phi,
            is_log_arith=is_log_arith,
            is_log_geom=is_log_geom,
        )

    dates_unique = bool(pd.Index(dates_arr).is_unique)
    sum_norm, n_completed, w_count = np.zeros(n_rows, dtype=np.float64), 0, 0
    inv_date_idx: np.ndarray | None = None
    date_counts: np.ndarray | None = None
    w_mean = w_m2 = np.empty(0, dtype=np.float64)
    if _cfg.return_mc_se:
        if dates_unique:
            w_mean, w_m2 = np.zeros(n_rows, dtype=np.float64), np.zeros(n_rows, dtype=np.float64)
        else:
            u_dates, inv_date_idx = np.unique(dates_arr, return_inverse=True)
            date_counts = np.bincount(inv_date_idx).astype(np.float64)
            w_mean, w_m2 = (
                np.zeros(len(u_dates), dtype=np.float64),
                np.zeros(len(u_dates), dtype=np.float64),
            )

    q_buf = np.empty((_cfg.n_samples, n_rows), dtype=np.float64) if _cfg.return_quantiles else None
    sum_cv_adj = (
        np.zeros(n_rows, dtype=np.float64)
        if (
            _cfg.return_quantiles
            and not _cfg.log_transform
            and _cfg.control_variates
            and cv_spec is not None
        )
        else None
    )

    def _accumulate(batch_z_2d: np.ndarray, cv_adj: np.ndarray | None) -> None:
        nonlocal n_completed, w_count, w_mean, w_m2
        b_size = batch_z_2d.shape[0]
        if q_buf is not None:
            q_buf[n_completed : n_completed + b_size] = batch_z_2d
        batch_y_2d = (
            _back_transform_values(batch_z_2d, smearing_factor=phi) if is_log_arith else batch_z_2d
        )
        if cv_adj is not None:
            batch_y_2d = batch_y_2d - cv_adj
            if sum_cv_adj is not None:
                sum_cv_adj[:] += cv_adj.sum(axis=0)
        sum_norm[:] += batch_y_2d.sum(axis=0)
        if _cfg.return_mc_se:
            if dates_unique:
                w_data = batch_y_2d
            else:
                assert inv_date_idx is not None and date_counts is not None
                w_data = np.zeros((b_size, len(date_counts)), dtype=np.float64)
                np.add.at(w_data.T, inv_date_idx, batch_y_2d.T)
                w_data /= date_counts[None, :]
            b_mean = w_data.mean(axis=0)
            b_m2 = ((w_data - b_mean) ** 2).sum(axis=0)
            if w_count == 0:
                w_mean, w_m2, w_count = b_mean, b_m2, b_size
            else:
                new_count, delta = w_count + b_size, b_mean - w_mean
                w_mean = w_mean + delta * (b_size / new_count)
                w_m2 = w_m2 + b_m2 + (delta**2) * (w_count * b_size / new_count)
                w_count = new_count
        n_completed += b_size

    if _cfg.memory_save:
        _, z_mat, adj_mat = _run_threaded_seeds()
        _accumulate(z_mat, adj_mat)
    else:
        if _cfg.batch_size is None:
            eff_batch_size = int(
                max(
                    1,
                    min(
                        (400 * 1024**2) // max(int(df.memory_usage(deep=True).sum()), 1),
                        _cfg.n_samples,
                    ),
                )
            )
        else:
            b_req = int(_cfg.batch_size)
            eff_batch_size = int(_cfg.n_samples) if b_req <= 0 else b_req
        seeds_batched = [
            random_seeds[i : i + eff_batch_size] for i in range(0, _cfg.n_samples, eff_batch_size)
        ]
        sample_offset = 0
        for b_idx, batch_seeds in enumerate(seeds_batched):
            progress.report(b_idx, len(seeds_batched))
            b_size = len(batch_seeds)
            df_batch_dict = _stacked_columns(
                df,
                draw_arrays,
                batch_seeds,
                _cfg.replace,
                df_strata=df_strata,
                knn_map=knn_map or None,
                base_seed=_cfg.seed,
                sample_positions=list(
                    range(base_pos_offset + sample_offset, base_pos_offset + sample_offset + b_size)
                ),
                sampling=_cfg.sampling,
                block_hours=_cfg.block_hours,
                block_mode=_cfg.block_mode,
                z_pool_map=z_pool_map,
            )
            batch_z_2d = np.asarray(
                predict_fn(model, pd.DataFrame(df_batch_dict), num_threads=n_cores_eff),
                dtype=np.float64,
            ).reshape(b_size, n_rows)
            cv_adj = _cv_adjustment(cv_spec, df_batch_dict, b_size, n_rows)
            _accumulate(batch_z_2d, cv_adj)
            sample_offset += b_size
            del df_batch_dict, batch_z_2d, cv_adj
            if len(seeds_batched) > 1:
                gc.collect()

    df_out, dates_unique, order, mean_z = _reduce_date_means(
        obs_arr,
        sum_norm / n_completed,
        dates_arr,
        log_transform=bool(_cfg.log_transform),
        is_log_geom=is_log_geom,
    )
    if _cfg.return_mc_se:
        if n_completed >= 2:
            se_vals = np.sqrt(np.clip(w_m2 / (n_completed - 1), 0.0, None) / n_completed)
            if dates_unique and order is not None:
                se_vals = se_vals[order]
            df_out["mc_se"] = _geom_derivative(mean_z) * se_vals if mean_z is not None else se_vals
        else:
            df_out["mc_se"] = np.full(len(df_out), np.nan, dtype=float)
    if q_buf is not None:
        q_slice = q_buf[:n_completed]
        q_arr = sorted({float(q) for q in (_cfg.return_quantiles or ())})
        mean_cv_adj = (sum_cv_adj / float(n_completed)) if sum_cv_adj is not None else None
        q_log_after = bool(_cfg.log_transform)
        if mean_cv_adj is not None and not dates_unique:
            mean_cv_adj = (
                pd.Series(mean_cv_adj).groupby(dates_arr).transform("mean").to_numpy(dtype=float)
            )
        q_vals = q_slice if q_log_after or mean_cv_adj is None else q_slice - mean_cv_adj[None, :]
        if dates_unique and order is not None:
            q_mat = np.quantile(q_vals[:, order], q_arr, axis=0)
            if q_log_after:
                q_mat = _geom_back(q_mat)
            for qi, q_col in enumerate(_quantile_column_names(q_arr)):
                df_out[q_col] = q_mat[qi]
        else:
            q_df = (
                pd.DataFrame({"date": np.tile(dates_arr, n_completed), "_pred": q_vals.ravel()})
                .groupby("date", as_index=True)["_pred"]
                .quantile(np.asarray(q_arr))
                .unstack(level=-1)
            )
            df_out = df_out.join(_format_quantiles_df(q_df, q_log_after), how="left")
        del q_buf
        if sum_cv_adj is not None:
            del sum_cv_adj
        gc.collect()
    return df_out


def normalise_auto(
    df: pd.DataFrame,
    model: object,
    *,
    covariates: list[str] | None = None,
    variables_resample: list[str] | None = None,
    resample_df: pd.DataFrame | None = None,
    convergence_metric: str = "series",
    convergence_tol: float | str | None = None,
    rse_percentile: float = 95.0,
    stability_streak: int | None = None,
    batch_size: int = 100,
    max_samples: int = 5000,
    seed: int = 7_654_321,
    verbose: bool = True,
    return_history: bool = False,
    return_mc_se: bool = False,
    return_discretisation_band: bool = False,
    **normalise_kwargs: Any,
) -> dict[str, Any]:
    """Run Monte Carlo meteorological normalisation in batches until series RSE or global mean converges."""
    norm_fn = sys.modules["normet.analysis.normalise"].normalise
    normalise_kwargs.pop("seed", None)
    metric = (convergence_metric or "series").lower()
    if metric not in ("series", "global"):
        raise ConfigError(
            f"convergence_metric must be 'series' or 'global', got {convergence_metric!r}."
        )
    if convergence_tol is None:
        convergence_tol = "3%" if metric == "series" else "0.5%"
    if isinstance(convergence_tol, str):
        convergence_tol = (
            float(convergence_tol.replace("%", "").strip()) / 100.0
            if "%" in convergence_tol
            else float(convergence_tol)
        )
    if stability_streak is None:
        stability_streak = 3 if metric == "series" else 5

    if int(batch_size) < 1:
        raise ConfigError(f"`batch_size` must be at least 1, got {batch_size!r}.")
    if int(max_samples) < 1:
        raise ConfigError(f"`max_samples` must be at least 1, got {max_samples!r}.")

    df_dated = process_date(df)
    resample_df = df if resample_df is None else resample_df
    opts = dict(normalise_kwargs)
    if opts.get("aggregate", True) is False:
        raise ConfigError("normalise_auto requires aggregate=True")
    opts.pop("aggregate", None)
    if opts.get("method", "mc") not in ("auto", "mc"):
        raise ConfigError("normalise_auto requires Monte Carlo sampling (method='mc' or 'auto').")
    opts["method"] = "mc"
    offset = int(opts.pop("sample_offset", 0))
    geom = (
        bool(opts.get("log_transform")) and opts.get("back_transform", "geometric") == "geometric"
    )
    batch_opts: dict[str, Any] = dict(
        opts, paired=False, return_quantiles=None, return_mc_se=True, _auto_batch=True
    )
    if geom:
        batch_opts["log_transform"] = False
    total_n = n_batches = stable_count = 0
    converged = False
    history: list[dict[str, Any]] = []
    global_batches: list[tuple[int, np.ndarray]] = []
    mean = m2 = se = np.empty(0)
    alternative = np.zeros(1)
    while total_n < max_samples:
        size = min(int(batch_size), int(max_samples) - total_n)
        batch = norm_fn(
            df_dated,
            model,
            covariates=covariates,
            variables_resample=variables_resample,
            resample_df=resample_df,
            n_samples=size,
            seed=seed,
            sample_offset=offset + total_n,
            **batch_opts,
        )
        bm = batch["normalised"].to_numpy(dtype=float)
        within = (
            batch["mc_se"].to_numpy(dtype=float) ** 2 * size * (size - 1)
            if size > 1
            else np.zeros_like(bm)
        )
        if total_n == 0:
            mean, m2 = bm.copy(), within
        else:
            delta = bm - mean
            mean += delta * (size / (total_n + size))
            m2 += within + delta**2 * (total_n * size / (total_n + size))
        if "_replicate" in batch:
            alternative = alternative + (
                batch["_replicate"].to_numpy(dtype=float) - alternative
            ) * size / (total_n + size)
        total_n += size
        n_batches += 1
        if metric == "global" and "_cycle_width" not in batch and "_replicate" not in batch:
            global_batches.append((size, bm.copy() if geom else np.array([bm.mean()])))
        if total_n < 2:
            continue
        se = np.sqrt(np.maximum(m2, 0.0) / (total_n * (total_n - 1)))
        if "_cycle_width" in batch:
            se *= _cycle_factor(batch["_cycle_width"].to_numpy(), total_n, offset)
        level = _geom_back(mean) if geom else mean
        derivative = _geom_derivative(mean) if geom else np.ones_like(mean)
        se *= derivative
        if "_replicate" in batch:
            se = abs(level - (_geom_back(alternative) if geom else alternative)) / np.sqrt(2.0)
        if n_batches < 2:
            continue
        gm = float(np.mean(level))
        if metric == "series":
            ok = abs(level) > 1e-12
            metric_value = (
                float(np.percentile(se[ok] / abs(level[ok]), rse_percentile))
                if ok.any()
                else float("inf")
            )
        else:
            if "_cycle_width" in batch or "_replicate" in batch:
                se_global = float(se.mean())
            else:
                ss = sum(
                    n * float(np.mean(derivative * (b - mean))) ** 2 for n, b in global_batches
                )
                se_global = float(np.sqrt(ss / ((n_batches - 1) * total_n)))
            metric_value = se_global / abs(gm) if abs(gm) > 1e-12 else float("inf")
        stable_count = stable_count + 1 if metric_value < convergence_tol else 0
        history.append(
            dict(n=total_n, metric=metric_value, global_mean=gm, stable_count=stable_count)
        )
        if stable_count >= stability_streak:
            converged = True
            break
    if not converged:
        warnings.warn(
            f"normalise_auto reached max_samples={max_samples} without strict convergence.",
            stacklevel=2,
        )
    if opts.get("return_quantiles") or opts.get("paired") or geom:
        result = norm_fn(
            df_dated,
            model,
            covariates=covariates,
            variables_resample=variables_resample,
            resample_df=resample_df,
            n_samples=total_n,
            seed=seed,
            sample_offset=offset,
            return_mc_se=return_mc_se,
            **opts,
        )
    else:
        result = batch[["observed"]].assign(normalised=mean)
        if return_mc_se:
            result["mc_se"] = se if total_n >= 2 else batch["mc_se"]
    if return_discretisation_band:
        result["discretisation_band"] = 0.0
    res_df = result.sort_index().reset_index().rename(columns={"index": "date"})
    out: dict[str, Any] = {
        "best_n": total_n,
        "converged": converged,
        "res": res_df,
    }
    if return_history:
        out["history"] = pd.DataFrame(history)
    return out


normalise_auto.__module__ = "normet.analysis.normalise"
