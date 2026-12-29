# src/normet/analysis/rolling.py
"""Rolling-window weather normalisation for trend analysis."""

from __future__ import annotations

import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..core.engine import EngineFit, check_options
from ..core.exceptions import ConfigError
from ..model.engines import engine_for, non_default_options
from ..model.engines import fit_regression as build_model
from ..model.predict import ml_predict
from ..utils import progress
from ..utils._config import DEFAULT_SEED, resolve_config, resolve_workers
from ..utils.features import extract_features
from ..utils.logging import _progress_str, get_logger
from ..utils.prepare import add_date_variables, log1p_target, process_date
from .normalise import (
    _check_world_model_selection,
    _compute_paired_series,
    _geom_back,
    _is_time_feature,
    _resolve_paired_mode,
    normalise,
)

_DEFAULT_NORMALISE = normalise
_DEFAULT_ML_PREDICT = ml_predict
log = get_logger(__name__)
_WINDOW_COLUMN = re.compile(r"window_\d+")


def window_column(i: int, total: int) -> str:
    """Zero-padded column name for 1-based window *i* of *total*."""
    return f"window_{i:0{max(2, len(str(total)))}d}"


def window_columns(df: pd.DataFrame) -> list[str]:
    """Return window columns of a :func:`rolling` result in window order."""
    return [c for c in df.columns if isinstance(c, str) and _WINDOW_COLUMN.fullmatch(c)]


@dataclass
class RollingConfig:
    """Configuration for :func:`rolling`."""

    target: str = "value"
    backend: str = "flaml"
    covariates: list[str] | None = None
    variables_resample: list[str] | None = None
    split_method: str = "random"
    train_fraction: float = 0.75
    model_config: dict[str, Any] | None = None
    n_samples: int = 300
    window_days: int = 14
    rolling_every: int = 7
    seed: int = DEFAULT_SEED
    n_cores: int | None = None
    memory_save: bool = False
    verbose: bool = False
    log_transform: bool = False
    input_is_log1p: bool | None = None
    back_transform: str = "geometric"
    smearing_factor: float | None = None
    stratify_by: str | Sequence[str] | None = None
    conditional_k: int | None = None
    conditional_on: Mapping[str, Any] | None = None
    resample_pools: Mapping[str, pd.DataFrame] | None = None
    sampling: str = "iid"
    block_hours: int | None = None
    cache: str | Path | None = None
    paired: bool | str = False
    include_summary: bool = False
    refit_per_window: bool = False
    min_pool_rows: int = 30


def _resolve_rolling_config(config: RollingConfig | None = None, **kwargs: Any) -> RollingConfig:
    return resolve_config(RollingConfig, config, **kwargs)


def _window_schedule(
    dates: pd.Series, window_days: int, rolling_every: int
) -> tuple[pd.Series, pd.DatetimeIndex]:
    if int(window_days) < 1:
        raise ValueError(f"`window_days` must be >= 1, got {window_days}.")
    if int(rolling_every) < 1:
        raise ValueError(f"`rolling_every` must be >= 1, got {rolling_every}.")
    d_floor = dates.dt.floor("D")
    min_day, max_day = d_floor.min(), d_floor.max()
    last_start = max_day - pd.Timedelta(days=int(window_days) - 1)
    if last_start < min_day:
        raise ValueError("Window is larger than the entire time span of `df`.")
    return d_floor, pd.date_range(min_day, last_start, freq=f"{int(rolling_every)}D")


def _finalize_rolling(
    result: pd.DataFrame, small_pools: int, total: int, cfg: RollingConfig
) -> pd.DataFrame:
    if small_pools:
        log.warning(
            "%d/%d rolling window(s) had fewer than min_pool_rows=%d rows in their local resample pool.",
            small_pools,
            total,
            int(cfg.min_pool_rows),
        )
    result = result.sort_index()
    if cfg.include_summary:
        win_cols = window_columns(result)
        if win_cols:
            vals_df = result[win_cols]
            result["rolling_mean"] = vals_df.mean(axis=1, skipna=True)
            result["rolling_std"] = vals_df.std(axis=1, skipna=True)
            result["n_windows"] = vals_df.notna().sum(axis=1).astype(int)
        else:
            result["rolling_mean"] = float("nan")
            result["rolling_std"] = float("nan")
            result["n_windows"] = 0
    return result


def rolling(
    df: pd.DataFrame | None = None,
    model: object | None = None,
    *,
    config: RollingConfig | None = None,
    target: str | None = None,
    backend: str | None = None,
    covariates: list[str] | None = None,
    variables_resample: list[str] | None = None,
    split_method: str | None = None,
    train_fraction: float | None = None,
    model_config: dict[str, Any] | None = None,
    n_samples: int | None = None,
    window_days: int | None = None,
    rolling_every: int | None = None,
    seed: int | None = None,
    n_cores: int | None = None,
    memory_save: bool | None = None,
    verbose: bool | None = None,
    log_transform: bool | None = None,
    input_is_log1p: bool | None = None,
    back_transform: str | None = None,
    smearing_factor: float | None = None,
    stratify_by: str | Sequence[str] | None = None,
    conditional_k: int | None = None,
    conditional_on: Mapping[str, Any] | None = None,
    resample_pools: Mapping[str, pd.DataFrame] | None = None,
    sampling: str | None = None,
    block_hours: int | None = None,
    cache: str | Path | None = None,
    paired: bool | str | None = None,
    include_summary: bool | None = None,
    refit_per_window: bool | None = None,
    min_pool_rows: int | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Apply weather normalisation over sliding windows.

    Set input_is_log1p explicitly when the target scale marker was lost during
    serialisation. By default use the marker, falling back to raw concentrations.
    """
    loc = locals()
    overrides = {f.name: loc[f.name] for f in fields(RollingConfig) if f.name in loc}
    check_options("rolling", kwargs, RollingConfig)
    _cfg = _resolve_rolling_config(config=config or RollingConfig(), **overrides, **kwargs)

    if df is None:
        raise ValueError("`df` must be provided.")
    if _cfg.target is None:
        raise ValueError("`target` (target column name) must be provided.")
    if int(_cfg.min_pool_rows) < 2:
        raise ValueError(f"`min_pool_rows` must be >= 2, got {_cfg.min_pool_rows}.")
    if "date" not in df.columns:
        df = process_date(df)
    df = df[df["date"].notna()].sort_values("date").reset_index(drop=True)
    if _cfg.target not in df.columns:
        raise ValueError(f"`df` does not contain the target column '{_cfg.target}'.")

    engine = engine_for(_cfg.backend, model)
    if engine.name not in ("tree", "world_model"):
        raise ConfigError(
            f"rolling is not available for the {'chronos' if engine.name == 'icn' else engine.name} backend."
        )

    pre_logged_cols = set(df.attrs.get("_normet_log1p_cols", ()))
    if _cfg.input_is_log1p and not _cfg.log_transform:
        raise ConfigError("input_is_log1p=True requires log_transform=True")
    input_is_prelogged = bool(
        _cfg.log_transform
        and (
            str(_cfg.target) in pre_logged_cols
            if _cfg.input_is_log1p is None
            else _cfg.input_is_log1p
        )
    )

    df_work = df.copy()
    if _cfg.target != "value":
        df_work = df_work.rename(columns={_cfg.target: "value"})

    if _cfg.covariates is not None:
        need = [
            v
            for v in ("date_unix", "day_julian", "weekday", "hour")
            if v in _cfg.covariates and v not in df_work.columns
        ]
        if need:
            try:
                df_work = add_date_variables(df_work)
            except Exception:
                (log.info if _cfg.verbose else log.debug)(
                    "Missing time features not generated: %s", need
                )

    result = df_work.set_index("date")[["value"]].rename(columns={"value": "observed"})
    if input_is_prelogged:
        result["observed"] = np.expm1(result["observed"].to_numpy(dtype=float))

    if engine.name == "world_model":
        unsupported = non_default_options(
            _cfg,
            (
                "stratify_by",
                "conditional_k",
                "conditional_on",
                "resample_pools",
                "sampling",
                "block_hours",
                "back_transform",
                "smearing_factor",
            ),
        )
        if _cfg.log_transform and not input_is_prelogged:
            unsupported.append("log_transform")
        if not isinstance(_cfg.paired, bool):
            unsupported.append("non-boolean paired")
        if unsupported:
            raise ConfigError(f"World-model rolling does not support {unsupported}.")
        if input_is_prelogged:
            # SeparableWorldModel always models physical-scale concentrations directly.
            df_work["value"] = np.expm1(df_work["value"].to_numpy(dtype=float))
            if "_normet_log1p_cols" in df_work.attrs:
                df_work.attrs["_normet_log1p_cols"] = tuple(
                    c
                    for c in df_work.attrs["_normet_log1p_cols"]
                    if c not in ("value", str(_cfg.target))
                )
        if not pd.api.types.is_datetime64_any_dtype(df_work["date"]):
            df_work = (
                df_work.assign(date=pd.to_datetime(df_work["date"]))
                .sort_values("date")
                .reset_index(drop=True)
            )
            result = df_work.set_index("date")[["value"]].rename(columns={"value": "observed"})
        wm_model: Any = model
        if model is None:
            if not _cfg.covariates:
                raise ValueError("When `model` is None you must provide `covariates` for training.")
            met_cols_wm = [f for f in _cfg.covariates if not _is_time_feature(f)]
            if not _cfg.refit_per_window:
                wm_model = engine.fit(
                    df_work.set_index("date"),
                    "value",
                    covariates=met_cols_wm,
                    model_config=_cfg.model_config,
                    seed=int(_cfg.seed),
                ).model
        else:
            if len(wm_model._species) != 1:
                raise ConfigError("rolling requires a world model of one species.")
            met_cols_wm = list(wm_model._met_cols)
        _check_world_model_selection(_cfg.variables_resample, met_cols_wm)

        d_floor, start_days = _window_schedule(
            df_work["date"], _cfg.window_days, _cfg.rolling_every
        )
        total, small_pools = len(start_days), 0
        for i, start_day in enumerate(start_days, start=1):
            progress.report(i - 1, total)
            end_excl = start_day + pd.Timedelta(days=_cfg.window_days)
            dfa = df_work.loc[(d_floor >= start_day) & (d_floor < end_excl)]
            name = window_column(i, total)
            if _cfg.refit_per_window and len(dfa) < max(20, int(_cfg.min_pool_rows)):
                raise ConfigError(f"{name} has too few rows for refit_per_window ({len(dfa)}).")
            if len(dfa) < 2:
                continue
            small_pools += int(len(dfa) < int(_cfg.min_pool_rows))
            try:
                dfa_idx = dfa.set_index("date")
                win_wm = (
                    engine.fit(
                        dfa_idx,
                        "value",
                        covariates=met_cols_wm,
                        model_config=_cfg.model_config,
                        seed=int(_cfg.seed + i * 997),
                    ).model
                    if _cfg.refit_per_window
                    else wm_model
                )
                species = win_wm._species[0]
                if species not in dfa_idx:
                    dfa_idx = dfa_idx.assign(**{species: dfa_idx["value"]})
                result[name] = engine.intervene(
                    EngineFit(dfa_idx, win_wm), paired=_cfg.paired, method="exact"
                ).df["paired" if _cfg.paired else "normalised"]
            except (TypeError, ConfigError):
                raise
            except Exception as e:
                if _cfg.refit_per_window:
                    raise
                log.warning(
                    "%s: error in %s [%s..%s]: %s",
                    pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                    name,
                    start_day.strftime("%Y-%m-%d"),
                    (end_excl - pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                    e,
                )
        return _finalize_rolling(result, small_pools, total, _cfg)

    if _cfg.log_transform and not input_is_prelogged:
        df_work = log1p_target(df_work, "value")
    if model is None and not _cfg.covariates:
        raise ValueError("When `model` is None you must provide `covariates` for training.")
    if model is None and not _cfg.refit_per_window:
        df_work, model = build_model(
            df=df_work,
            target="value",
            backend=_cfg.backend,
            covariates=_cfg.covariates,
            split_method=_cfg.split_method,
            train_fraction=_cfg.train_fraction,
            model_config=_cfg.model_config,
            seed=_cfg.seed,
            verbose=_cfg.verbose,
            cache=_cfg.cache,
        )

    covariates_resolved = _cfg.covariates
    if covariates_resolved is None:
        try:
            covariates_resolved = extract_features(model)
        except Exception as exc:
            raise ValueError(
                "`covariates` must be provided, or the model must expose features via extract_features()."
            ) from exc
    variables_resample_resolved = (
        _cfg.variables_resample
        if _cfg.variables_resample is not None
        else [f for f in covariates_resolved if not _is_time_feature(f)]
    )
    n_cores_eff = resolve_workers(_cfg.n_cores)
    d_floor, start_days = _window_schedule(df_work["date"], _cfg.window_days, _cfg.rolling_every)
    t0, total, small_pools = time.time(), len(start_days), 0

    is_log_arith = bool(_cfg.log_transform and _cfg.back_transform in ("arithmetic", "smearing"))
    is_log_geom = bool(_cfg.log_transform and _cfg.back_transform == "geometric")
    paired_mode = _resolve_paired_mode(_cfg.paired, log_transform=bool(_cfg.log_transform))
    from ..core.rust_accel import extract_tree_ensemble, load_rust, rust_exact_rolling

    if (
        normalise is _DEFAULT_NORMALISE
        and ml_predict is _DEFAULT_ML_PREDICT
        and not _cfg.refit_per_window
        and not is_log_arith
        and _cfg.sampling == "iid"
        and not _cfg.stratify_by
        and _cfg.conditional_k is None
        and _cfg.conditional_on is None
        and _cfg.resample_pools is None
        and _cfg.block_hours is None
        and not df_work["date"].duplicated().any()
        and load_rust() is not None
    ):
        ens = extract_tree_ensemble(model)
        if ens is not None and (x_mat := ens.prepare_matrix(df_work)) is not None:
            d_vals = d_floor.to_numpy()
            win_starts: list[int] = []
            win_ends: list[int] = []
            win_names: list[str] = []
            for i, start_day in enumerate(start_days, start=1):
                lo = int(np.searchsorted(d_vals, np.datetime64(start_day), side="left"))
                hi = int(
                    np.searchsorted(
                        d_vals,
                        np.datetime64(start_day + pd.Timedelta(days=_cfg.window_days)),
                        side="left",
                    )
                )
                if hi - lo < 2:
                    continue
                small_pools += int(hi - lo < int(_cfg.min_pool_rows))
                win_starts.append(lo)
                win_ends.append(hi)
                win_names.append(window_column(i, total))
            if win_starts:
                res_set = set(variables_resample_resolved)
                is_res = np.array(
                    [1 if c in res_set else 0 for c in ens.feature_names], dtype=np.uint8
                )
                mat = rust_exact_rolling(
                    ens,
                    x_mat,
                    x_mat,
                    is_res,
                    np.asarray(win_starts, dtype=np.int64),
                    np.asarray(win_ends, dtype=np.int64),
                )
                if mat is not None:
                    if is_log_geom:
                        mat = _geom_back(mat)
                    obs_orig: np.ndarray | None = None
                    fact_orig: np.ndarray | None = None
                    if paired_mode is not None:
                        raw_obs = df_work["value"].to_numpy(dtype=float)
                        obs_orig = np.expm1(raw_obs) if _cfg.log_transform else raw_obs
                        fact_raw = np.asarray(
                            ml_predict(model, df_work, num_threads=n_cores_eff), dtype=float
                        )
                        fact_orig = _geom_back(fact_raw) if is_log_geom else fact_raw
                    win_data: dict[str, np.ndarray] = {}
                    for w_i, (lo, hi, name) in enumerate(
                        zip(win_starts, win_ends, win_names, strict=True)
                    ):
                        col = np.full(len(df_work), np.nan, dtype=np.float64)
                        seg = mat[lo:hi, w_i]
                        if (
                            paired_mode is not None
                            and obs_orig is not None
                            and fact_orig is not None
                        ):
                            seg = _compute_paired_series(
                                obs_orig[lo:hi],
                                fact_orig[lo:hi],
                                seg,
                                mode=paired_mode,
                                floor=1e-6,
                            )
                        col[lo:hi] = seg
                        win_data[name] = col
                    # Keyed by date, not by row: build_model drops rows with no target, so
                    # df_work can be shorter than the observed frame `result` was built from.
                    result = result.join(
                        pd.DataFrame(win_data, index=pd.DatetimeIndex(df_work["date"])),
                        how="left",
                    )
                    return _finalize_rolling(result, small_pools, total, _cfg)
            small_pools = 0

    for i, start_day in enumerate(start_days, start=1):
        progress.report(i - 1, total)
        end_excl = start_day + pd.Timedelta(days=_cfg.window_days)
        dfa = df_work.loc[(d_floor >= start_day) & (d_floor < end_excl)]
        name = window_column(i, total)
        if _cfg.refit_per_window and len(dfa) < max(20, int(_cfg.min_pool_rows)):
            raise ConfigError(f"{name} has too few rows for refit_per_window ({len(dfa)}).")
        if len(dfa) < 2:
            (log.info if _cfg.verbose else log.debug)(
                "%s: %s skipped (not enough rows).",
                pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                name,
            )
            continue
        small_pools += int(len(dfa) < int(_cfg.min_pool_rows))
        try:
            win_model = model
            if _cfg.refit_per_window:
                # Keep both training and imputation local to the requested interval.
                dfa, win_model = build_model(
                    df=dfa,
                    target="value",
                    backend=_cfg.backend,
                    covariates=covariates_resolved,
                    split_method=_cfg.split_method,
                    train_fraction=_cfg.train_fraction,
                    model_config=_cfg.model_config,
                    seed=_cfg.seed + (i * 997),
                    n_cores=n_cores_eff,
                    verbose=False,
                )
            with progress.part(i - 1, total):
                df_norm = normalise(
                    df=dfa,
                    model=win_model,
                    covariates=covariates_resolved,
                    variables_resample=variables_resample_resolved,
                    n_samples=_cfg.n_samples,
                    aggregate=True,
                    seed=_cfg.seed + (i * 997),
                    n_cores=n_cores_eff,
                    resample_df=dfa,
                    memory_save=_cfg.memory_save,
                    log_transform=_cfg.log_transform,
                    back_transform=_cfg.back_transform,
                    smearing_factor=_cfg.smearing_factor,
                    stratify_by=_cfg.stratify_by,
                    conditional_k=_cfg.conditional_k,
                    conditional_on=_cfg.conditional_on,
                    resample_pools=_cfg.resample_pools,
                    sampling=_cfg.sampling,
                    block_hours=_cfg.block_hours,
                    cache=_cfg.cache,
                    paired=_cfg.paired,
                )
            if _cfg.paired and "paired" not in df_norm:
                raise ConfigError("The selected engine did not produce paired estimates.")
            result[name] = df_norm["paired" if _cfg.paired else "normalised"]
        except (TypeError, ConfigError):
            raise
        except Exception as e:
            if _cfg.refit_per_window:
                raise
            log.warning(
                "%s: error in %s [%s..%s]: %s",
                pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                name,
                start_day.strftime("%Y-%m-%d"),
                (end_excl - pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                e,
            )
        if i == 1 or i % 10 == 0 or i == total:
            (log.info if _cfg.verbose else log.debug)(
                "window %d/%d [%s..%s] %s",
                i,
                total,
                start_day.strftime("%Y-%m-%d"),
                (end_excl - pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                _progress_str(i, total, t0),
            )

    return _finalize_rolling(result, small_pools, total, _cfg)
