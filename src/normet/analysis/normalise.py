# src/normet/analysis/normalise.py
"""Monte Carlo, fast quantized, cross-fit, and DML meteorological normalisation."""

from __future__ import annotations

import gc
import numbers
import warnings
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from dataclasses import replace as dataclass_replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..core.exceptions import ConfigError, DataError, ModelError
from ..model.predict import ml_predict
from ..utils import progress
from ..utils._config import DEFAULT_SEED, resolve_config, resolve_workers
from ..utils.logging import get_logger
from ..utils.metrics import _DEFAULT_STATS, _stats_from_arrays
from ..utils.prepare import (
    add_date_variables,
    check_data,
    compute_duan_smearing,
    impute_values,
    log1p_target,
    prepare_data,
    process_date,
)
from ._normalise_fast import (
    _anchor_projection,
    _choose_anchors,
    _leave_one_stratum_out_se,
    _stratified_band,
    _tail_refined_edges,
    _weighted_quantiles_interp,
)

__all__ = [
    "NormaliseConfig",
    "CrossFitNormaliseResult",
    "DMLNormaliseResult",
    "generate_resampled",
    "normalise",
    "normalise_auto",
    "crossfit_normalise",
    "dml_normalise",
    "_stratified_band",
]

log = get_logger(__name__)
_CROSSFIT_DEFAULT_EMBARGO = 24
_DML_SLOW_TIME_COVARIATES: frozenset[str] = frozenset({"date_unix", "year", "day_julian"})
_DML_ANNUAL_CALENDAR_COVARIATES: frozenset[str] = frozenset(
    {
        "dayofyear",
        "day_of_year",
        "month",
        "doy_sin",
        "doy_cos",
        "month_sin",
        "month_cos",
        "day_julian_sin",
        "day_julian_cos",
    }
)
_TIME_VARS_EXACT: frozenset[str] = frozenset(
    {
        "date_unix",
        "day_julian",
        "weekday",
        "hour",
        "month",
        "year",
        "dayofyear",
        "dayofweek",
        "day_of_year",
        "day_of_week",
        "doy",
        "dow",
        "week",
        "quarter",
        "season",
        "trend",
        "time_trend",
    }
)
_TIME_VARS_CYCLICAL: frozenset[str] = frozenset(
    {
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "doy_sin",
        "doy_cos",
        "weekday_sin",
        "weekday_cos",
        "day_julian_sin",
        "day_julian_cos",
        "month_sin",
        "month_cos",
        "week_sin",
        "week_cos",
    }
)


def _is_time_feature(col: str) -> bool:
    low = str(col).strip().lower()
    return low in _TIME_VARS_EXACT or low in _TIME_VARS_CYCLICAL


def _world_model_met_cols(
    df: pd.DataFrame, covariates: Sequence[str] | None, variables_resample: Sequence[str] | None
) -> list[str]:
    weather = [
        str(c) for c in (covariates or []) if c in df.columns and not _is_time_feature(str(c))
    ]
    if variables_resample is None:
        return weather
    chosen = [str(c) for c in variables_resample]
    if absent := [c for c in chosen if c not in df.columns]:
        raise ConfigError(
            f"`variables_resample` names {absent}, which `df` does not hold. The world model "
            "builds its calendar terms from the timestamps and does not resample them."
        )
    if held := [c for c in weather if c not in chosen]:
        raise ConfigError(
            f"backend='world_model' resamples all of its meteorological predictors together, so {held} "
            "cannot be held at their observed values. Leave `variables_resample` unset, or take them out of `covariates`."
        )
    return chosen


def _check_world_model_selection(
    variables_resample: Sequence[str] | None, met_cols: Sequence[str]
) -> None:
    if variables_resample is None:
        return
    chosen = {str(c) for c in variables_resample}
    held, unknown = [c for c in met_cols if c not in chosen], sorted(chosen - set(met_cols))
    if held or unknown:
        raise ConfigError(
            f"A SeparableWorldModel resamples all of its meteorological predictors together: `variables_resample` "
            f"must be None or exactly {list(met_cols)}. Left out: {held}; not a predictor of the model: {unknown}."
        )


def _back_transform_values(z: np.ndarray, *, smearing_factor: float = 1.0) -> np.ndarray:
    """log1p-scale predictions back to concentrations, floored at zero.

    A concentration cannot be negative, so neither can its conditional mean; a
    tree ensemble fitted on ``log1p(y) >= 0`` can still predict a little below
    zero near the floor. Each prediction is floored, as the Rust kernels do, so
    the Python and Rust tracks return the same estimate.
    """
    arr = np.asarray(z, dtype=float)
    out = np.expm1(arr) if smearing_factor == 1.0 else float(smearing_factor) * np.exp(arr) - 1.0
    return np.maximum(out, 0.0)


def _geom_back(z: np.ndarray) -> np.ndarray:
    """``expm1`` of a log1p-scale mean or quantile, floored at zero.

    The geometric back-transform of an average over draws (and over rows sharing a
    date). Its estimand ``expm1(E[log1p Y])`` is non-negative for ``Y >= 0``; a model
    fitted on ``log1p(y) >= 0`` can still average a little below zero.
    """
    return np.maximum(np.expm1(np.asarray(z, dtype=float)), 0.0)


def _geom_derivative(z: np.ndarray) -> np.ndarray:
    """Right derivative at the kink, zero on the flat side."""
    return np.where(z < 0.0, 0.0, np.exp(z))


def _by_date(
    values: np.ndarray,
    dates: np.ndarray,
    *,
    log_scale: bool,
    geometric: bool,
    smearing_factor: float = 1.0,
) -> pd.Series:
    """Average rows sharing a date on the scale ``normalised`` is averaged on.

    ``values`` are on the model's scale (``log1p`` when ``log_scale``). Geometric
    back-transform: mean on the log1p scale, then :func:`_geom_back`. Arithmetic or
    smearing: back-transform each row, then the mean. Without a log scale: the plain
    mean. Every path uses this, so ``observed``, ``factual`` and ``normalised`` of a
    date with several rows are averaged the same way whichever path runs.
    """
    vals = np.asarray(values, dtype=float)
    idx = pd.Index(np.asarray(dates), name="date")
    if log_scale and geometric:
        z = pd.Series(vals, index=idx).groupby(level=0).mean()
        return pd.Series(_geom_back(z.to_numpy(dtype=float)), index=z.index)
    if log_scale:
        vals = _back_transform_values(vals, smearing_factor=smearing_factor)
    return pd.Series(vals, index=idx).groupby(level=0).mean()


def _resolve_paired_mode(paired: bool | str, *, log_transform: bool) -> str | None:
    if paired is False or paired is None:
        return None
    if paired is True:
        return "log_ratio" if log_transform else "additive"
    mode = str(paired).lower().strip()
    if mode not in {"additive", "ratio", "log_ratio"}:
        raise ConfigError(
            f"`paired` must be False, True, 'additive', 'ratio', or 'log_ratio', got {paired!r}."
        )
    return mode


def _compute_paired_series(
    obs_orig: np.ndarray, fact_orig: np.ndarray, norm_orig: np.ndarray, *, mode: str, floor: float
) -> np.ndarray:
    if mode == "additive":
        return obs_orig - (fact_orig - norm_orig)
    if mode == "ratio":
        safe = np.where(np.abs(fact_orig) > floor, fact_orig, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            return obs_orig * (norm_orig / safe)
    z_obs, z_fact, z_norm = (np.log1p(np.maximum(a, 0.0)) for a in (obs_orig, fact_orig, norm_orig))
    return np.maximum(np.expm1(z_obs - (z_fact - z_norm)), 0.0)


@dataclass
class NormaliseConfig:
    """Consolidated configuration for :func:`normalise`."""

    covariates: list[str] | None = None
    variables_resample: list[str] | None = None
    n_samples: int = 300
    replace: bool = True
    aggregate: bool = True
    seed: int = 7_654_321
    n_cores: int | None = None
    resample_df: pd.DataFrame | None = None
    memory_save: bool = False
    verbose: bool = False
    return_quantiles: Sequence[float] | None = None
    conditional_on: Mapping[str, Any] | None = None
    batch_size: int | None = None
    cache: str | Path | None = None
    resample_pools: Mapping[str, pd.DataFrame] | None = None
    log_transform: bool = False
    stratify_by: str | Sequence[str] | None = None
    conditional_k: int | None = None
    conditional_cols: str | Sequence[str] | None = None
    back_transform: str = "geometric"
    smearing_factor: float | None = None
    return_mc_se: bool = False
    return_discretisation_band: bool = False
    paired: bool | str = False
    paired_floor: float = 1e-6
    sampling: str = "iid"
    block_hours: int | None = None
    block_mode: str = "independent"
    control_variates: bool = False
    method: str = "auto"
    n_strata: int = 160
    n_anchors: int = 24
    sample_offset: int = 0
    _auto_batch: bool = False


def _resolve_normalise_config(
    config: NormaliseConfig | None = None, **kwargs: Any
) -> NormaliseConfig:
    return resolve_config(NormaliseConfig, config, **kwargs)


def _format_quantile_name(q: float) -> str:
    if not (0.0 <= float(q) <= 1.0):
        raise ValueError(f"Quantile must be in [0,1]: got {q}")
    return f"q{int(round(float(q) * 1000)):03d}"


def _quantile_column_names(quantiles: Sequence[float]) -> list[str]:
    names: list[str] = []
    seen: dict[str, float] = {}
    for raw in quantiles:
        q = float(raw)
        name = _format_quantile_name(q)
        if (prev := seen.get(name)) is not None and prev != q:
            raise ValueError(
                f"Quantiles {prev!r} and {q!r} both format to the column name {name!r} "
                "(quantile names keep three decimals of a percent). Request quantiles at least 0.001 apart."
            )
        seen[name] = q
        names.append(name)
    return names


def _conditional_mask(pool: pd.DataFrame, conditional_on: Mapping[str, Any]) -> pd.Series:
    mask = pd.Series(True, index=pool.index)
    for col, cond in conditional_on.items():
        if col not in pool.columns:
            raise ValueError(
                f"`conditional_on` column {col!r} was not found in the resampling pool "
                f"(pool columns: {list(pool.columns)[:8]})."
            )
        s = pool[col]
        mask &= (
            s.map(cond).astype(bool)
            if callable(cond)
            else (
                s.isin(list(cond))
                if isinstance(cond, list | tuple | set | pd.Series | np.ndarray)
                else s == cond
            )
        )
    return mask


def _carry_condition_columns(
    pool: pd.DataFrame, source: pd.DataFrame, conditional_on: Mapping[str, Any] | None
) -> pd.DataFrame:
    if not conditional_on:
        return pool
    missing = [col for col in conditional_on if col not in pool.columns and col in source.columns]
    if not missing:
        return pool
    pool = pool.copy()
    for col in missing:
        pool[col] = source[col].to_numpy()
    return pool


def _apply_conditional_filter(
    pool: pd.DataFrame, conditional_on: Mapping[str, Any]
) -> pd.DataFrame:
    return pool.loc[np.asarray(_conditional_mask(pool, conditional_on), dtype=bool)]


def _condition_key(cond: Any) -> Any:
    from ..utils.cache import callable_hash, dataframe_hash

    if callable(cond):
        return callable_hash(cond)
    if isinstance(cond, set | frozenset):
        return sorted(repr(v) for v in cond)
    if isinstance(cond, list | tuple | pd.Series | np.ndarray):
        try:
            return dataframe_hash(pd.DataFrame({"v": list(cond)}), include_index=False)
        except (TypeError, ValueError):
            return [repr(v) for v in cond]
    return cond


def _split_across_pools(
    variables_resample: Sequence[str],
    resample_df: pd.DataFrame,
    resample_pools: Mapping[str, pd.DataFrame] | None,
) -> list[tuple[int, list[str], pd.DataFrame]]:
    if resample_pools is None:
        resample_pools = {}
    if not isinstance(resample_pools, Mapping):
        raise ConfigError("`resample_pools` must be a mapping of name -> DataFrame.")
    claimed: dict[str, str] = {}
    extra: list[tuple[int, list[str], pd.DataFrame]] = []
    for name in sorted(resample_pools, key=str):
        pool = resample_pools[name]
        if not isinstance(pool, pd.DataFrame):
            raise ConfigError(
                f"resample pool {name!r} must be a DataFrame, got {type(pool).__name__}."
            )
        if not (cols := [c for c in variables_resample if c in pool.columns]):
            continue
        if len(pool) == 0:
            raise DataError(f"resample pool {name!r} has no rows to draw from.")
        for c in cols:
            if c in claimed:
                raise ConfigError(
                    f"variable {c!r} is a column of two resample pools ({claimed[c]!r} and {name!r}); each variable is drawn from exactly one pool."
                )
            claimed[c] = name
        extra.append((zlib.crc32(str(name).encode("utf-8")) or 1, cols, pool))
    base = [c for c in variables_resample if c not in claimed]
    return ([(0, base, resample_df)] if base else []) + extra


def _parse_stratify_by(stratify_by: str | Sequence[str] | None) -> tuple[str, ...]:
    if stratify_by is None:
        return ()
    if isinstance(stratify_by, str):
        return (s,) if (s := stratify_by.strip()) else ()
    return tuple(str(c).strip() for c in stratify_by if str(c).strip())


def _extract_strata(frame: pd.DataFrame, strat_cols: tuple[str, ...], *, label: str) -> np.ndarray:
    parts: list[np.ndarray] = []
    dates_s: pd.Series | None = None
    for col in strat_cols:
        if col in frame.columns:
            vals: np.ndarray = frame[col].astype(object).to_numpy()
        elif col in ("month", "season", "hour", "weekday"):
            if dates_s is None:
                if "date" in frame.columns:
                    dates_s = pd.to_datetime(frame["date"], errors="coerce")
                elif isinstance(frame.index, pd.DatetimeIndex):
                    dates_s = pd.Series(frame.index, index=frame.index)
                else:
                    raise ConfigError(
                        f"stratify_by column {col!r} requires a 'date' column or DatetimeIndex in {label}."
                    )
            if dates_s.isna().any():
                raise ConfigError(f"{label} contains missing dates needed for stratify_by={col!r}.")
            raw_v = (
                dates_s.dt.month.to_numpy()
                if col == "month"
                else ((dates_s.dt.month.to_numpy() % 12) // 3).astype(int)
                if col == "season"
                else dates_s.dt.hour.to_numpy()
                if col == "hour"
                else dates_s.dt.dayofweek.to_numpy() + 1
            )
            vals = np.asarray(raw_v, dtype=object)
        else:
            raise ConfigError(
                f"stratify_by column {col!r} not found in {label} (available: {list(frame.columns)[:8]})."
            )
        parts.append(vals)
    if len(parts) == 1:
        return np.asarray([str(v) for v in parts[0]], dtype=object)
    return np.asarray(
        ["\x1f".join(str(p[i]) for p in parts) for i in range(len(frame))], dtype=object
    )


def _prepare_resample_context(
    df: pd.DataFrame,
    covariates: list[str],
    variables_resample: list[str] | None,
    *,
    resample_df: pd.DataFrame | None,
    resample_pools: Mapping[str, pd.DataFrame] | None,
    conditional_on: Mapping[str, Any] | None,
    stratify_by: str | Sequence[str] | None,
    conditional_cols: str | Sequence[str] | None = None,
    verbose: bool = False,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    list[str],
    tuple[str, ...],
    np.ndarray | None,
    dict[int, np.ndarray],
    list[tuple[int, list[str], pd.DataFrame]],
]:
    """Validate/filter pools, split variables across streams, and extract strata."""
    df_dated = process_date(df)
    strat_cols = _parse_stratify_by(stratify_by)
    df_strata = _extract_strata(df_dated, strat_cols, label="df") if strat_cols else None
    df_checked = check_data(df_dated, covariates, "value")
    if "date" not in df_checked.columns:
        raise DataError("`df` must contain a 'date' column.")
    res_df = (
        _carry_condition_columns(df_checked, df_dated, conditional_on)
        if resample_df is None
        else resample_df
    )
    if conditional_cols:
        extra_c = (
            [conditional_cols]
            if isinstance(conditional_cols, str)
            else [str(c) for c in conditional_cols]
        )
        miss_df = [c for c in extra_c if c not in df_checked.columns and c in df_dated.columns]
        if miss_df:
            df_checked = df_checked.copy()
            for c in miss_df:
                df_checked[c] = df_dated[c].to_numpy()
        if resample_df is None:
            miss_res = [c for c in extra_c if c not in res_df.columns and c in df_dated.columns]
            if miss_res:
                res_df = res_df.copy()
                for c in miss_res:
                    res_df[c] = df_dated[c].to_numpy()
    base_strata_source = df_dated if resample_df is None else res_df
    vars_res = (
        variables_resample
        if variables_resample is not None
        else [c for c in covariates if not _is_time_feature(c)]
    )
    if conditional_on:
        before = len(res_df)
        cond_mask = np.asarray(_conditional_mask(res_df, conditional_on), dtype=bool)
        res_df = res_df.loc[cond_mask]
        base_strata_source = base_strata_source.loc[cond_mask] if resample_df is None else res_df
        if res_df.empty:
            raise DataError(
                f"`conditional_on` filter left no rows in the resample pool (was {before}). Loosen the condition or pass a wider resample_df."
            )
        (log.info if verbose else log.debug)(
            "conditional_on filter: %d → %d rows in resample pool.", before, len(res_df)
        )
    for name, pool in (resample_pools or {}).items():
        if isinstance(pool, pd.DataFrame) and not set(pool.columns) & set(covariates):
            raise ConfigError(
                f"resample pool {name!r} has no covariate among its columns ({list(pool.columns)[:6]}); a pool's columns name the variables drawn from it."
            )
    draws = _split_across_pools(vars_res, res_df, resample_pools)
    base_cols = draws[0][1] if draws and draws[0][0] == 0 else []
    if missing := [c for c in base_cols if c not in res_df.columns]:
        raise DataError(f"`resample_df` is missing columns required for resampling: {missing}")
    pool_strata_map: dict[int, np.ndarray] = {}
    if strat_cols:
        pool_strata_map[0] = _extract_strata(base_strata_source, strat_cols, label="resample_df")
        for name, pool in (resample_pools or {}).items():
            if isinstance(pool, pd.DataFrame):
                pool_strata_map[zlib.crc32(str(name).encode("utf-8")) or 1] = _extract_strata(
                    pool, strat_cols, label=f"resample_pools[{name!r}]"
                )
    return df_dated, df_checked, res_df, vars_res, strat_cols, df_strata, pool_strata_map, draws


def _mc_seeds(seed: int, size: int, offset: int = 0) -> np.ndarray:
    """Share identical PCG64 positions across batches and decomposition coalitions."""
    bitgen = np.random.PCG64(seed)
    bitgen.advance(int(offset))
    return np.random.Generator(bitgen).integers(0, 2**63, size=int(size), dtype=np.int64)


def _balanced_cycle_pick(
    width: int,
    n_rows: int,
    sample_pos: int,
    seed_seq: list[int],
    cache_key: tuple[Any, ...],
    cycle_cache: dict[tuple[Any, ...], Any] | None,
) -> np.ndarray:
    pos_in_cycle = int(sample_pos) % width
    cached = cycle_cache.get(cache_key) if cycle_cache is not None else None
    if cached is None:
        rng = np.random.default_rng(seed_seq)
        cached = (rng.permutation(width), rng.integers(0, width, size=n_rows, dtype=np.int64))
        if cycle_cache is not None:
            cycle_cache[cache_key] = cached
    perm, offsets = cached
    return perm[(offsets + pos_in_cycle) % width]


def _draw_rows(stream: int, seed: int, n_pool: int, n_rows: int, replace: bool) -> np.ndarray:
    if not replace and n_rows > n_pool:
        raise ConfigError(
            f"`replace=False` needs a resampling pool of at least as many rows as the frame: "
            f"the pool has {n_pool} row(s) but {n_rows} row(s) are drawn per sample."
        )
    return np.random.default_rng(seed if stream == 0 else [seed, stream]).choice(
        n_pool, size=n_rows, replace=replace
    )


def _draw_rows_balanced(
    stream: int,
    base_seed: int,
    sample_pos: int,
    n_pool: int,
    n_rows: int,
    *,
    cycle_cache: dict[tuple[Any, ...], Any] | None = None,
) -> np.ndarray:
    cycle = int(sample_pos) // n_pool
    return _balanced_cycle_pick(
        n_pool,
        n_rows,
        sample_pos,
        [base_seed, stream, cycle, 1340],
        ("plain", stream, cycle, n_pool, n_rows),
        cycle_cache,
    )


def _stratified_draw_plan(
    stream: int,
    df_strata: np.ndarray,
    pool_strata: np.ndarray,
    *,
    cycle_cache: dict[tuple[Any, ...], Any] | None = None,
    log_missing: bool = True,
) -> list[tuple[int, np.ndarray, np.ndarray]]:
    key = ("stratified_plan", stream, id(df_strata), id(pool_strata))
    if cycle_cache is not None and key in cycle_cache:
        return cycle_cache[key]  # type: ignore[no-any-return]
    pool_idx = {s: np.flatnonzero(pool_strata == s) for s in sorted(set(pool_strata))}
    full_pool = np.arange(len(pool_strata), dtype=np.int64)
    missing_keys, groups = [], []
    for s_idx, stratum in enumerate(sorted(set(df_strata))):
        pos = np.flatnonzero(df_strata == stratum)
        cands = pool_idx.get(stratum)
        if cands is None or cands.size == 0:
            missing_keys.append(str(stratum))
            cands = full_pool
        groups.append((s_idx, pos, cands))
    if missing_keys and stream in (0, 1) and log_missing:
        log.warning(
            "stratify_by: %d stratum value(s) absent from pool (%s); fell back to full pool.",
            len(missing_keys),
            ", ".join(missing_keys[:4]),
        )
    if cycle_cache is not None:
        cycle_cache[key] = groups
    return groups


def _draw_rows_stratified(
    stream: int,
    seed: int,
    df_strata: np.ndarray,
    pool_strata: np.ndarray,
    replace: bool,
    *,
    cycle_cache: dict[tuple[Any, ...], Any] | None = None,
) -> np.ndarray:
    rng = np.random.default_rng(seed if stream == 0 else [seed, stream])
    out = np.empty(len(df_strata), dtype=np.int64)
    for _, pos, cands in _stratified_draw_plan(
        stream, df_strata, pool_strata, cycle_cache=cycle_cache
    ):
        out[pos] = rng.choice(cands, size=len(pos), replace=replace or len(pos) > len(cands))
    return out


def _draw_rows_stratified_balanced(
    stream: int,
    base_seed: int,
    sample_pos: int,
    df_strata: np.ndarray,
    pool_strata: np.ndarray,
    *,
    cycle_cache: dict[tuple[Any, ...], Any] | None = None,
) -> np.ndarray:
    out = np.empty(len(df_strata), dtype=np.int64)
    for s_idx, pos, cands in _stratified_draw_plan(
        stream, df_strata, pool_strata, cycle_cache=cycle_cache, log_missing=int(sample_pos) == 0
    ):
        p_s, cycle = len(cands), int(sample_pos) // len(cands)
        out[pos] = cands[
            _balanced_cycle_pick(
                p_s,
                len(pos),
                sample_pos,
                [base_seed, stream, s_idx, cycle, 1339],
                ("strata", stream, s_idx, cycle),
                cycle_cache,
            )
        ]
    return out


def _standardize_pool_matrix(pool_values: np.ndarray) -> np.ndarray | None:
    if pool_values.ndim != 2 or pool_values.shape[0] == 0 or pool_values.shape[1] == 0:
        return None
    num = pd.DataFrame(pool_values).apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    keep = np.any(np.isfinite(num), axis=0)
    if not np.any(keep):
        return None
    mat = num[:, keep]
    mu = np.where(np.isfinite(m := np.nanmean(mat, axis=0)), m, 0.0)
    sd = np.where(np.isfinite(s := np.nanstd(mat, axis=0)) & (s > 1e-12), s, 1.0)
    return np.where(np.isfinite(mat), (mat - mu) / sd, 0.0)


def _pick_block_start(
    rng: np.random.Generator,
    choices: np.ndarray | int,
    *,
    use_markov: bool,
    z_pool: np.ndarray | None,
    ref_idx: int,
) -> int:
    if isinstance(choices, int):
        if use_markov and choices > 1 and z_pool is not None:
            k_b = min(choices, max(4, min(16, choices // 20)))
            if k_b < choices:
                top = np.argpartition(
                    np.sum((z_pool[:choices] - z_pool[ref_idx]) ** 2, axis=1), k_b - 1
                )[:k_b]
                return int(top[int(rng.integers(0, len(top)))])
        return int(rng.integers(0, choices))
    n_c = len(choices)
    if use_markov and n_c > 1 and z_pool is not None:
        k_b = min(n_c, max(4, min(16, n_c // 20)))
        bridge = (
            choices[
                np.argpartition(np.sum((z_pool[choices] - z_pool[ref_idx]) ** 2, axis=1), k_b - 1)[
                    :k_b
                ]
            ]
            if k_b < n_c
            else choices
        )
        return int(bridge[int(rng.integers(0, len(bridge)))])
    return int(choices[int(rng.integers(0, n_c))])


def _draw_rows_block(
    stream: int,
    seed: int,
    n_pool: int,
    n_rows: int,
    block_hours: int,
    *,
    df_strata: np.ndarray | None = None,
    pool_strata: np.ndarray | None = None,
    knn_spec: tuple[np.ndarray, np.ndarray | None] | None = None,
    z_pool: np.ndarray | None = None,
    block_mode: str = "independent",
    cycle_cache: dict[tuple[Any, ...], Any] | None = None,
) -> np.ndarray:
    rng, b_len, out = (
        np.random.default_rng(seed if stream == 0 else [seed, stream]),
        int(block_hours),
        np.empty(n_rows, dtype=np.int64),
    )
    pool_idx_map: dict[Any, np.ndarray] | None = None
    if knn_spec is None and df_strata is not None and pool_strata is not None:
        gkey = ("block_pool_map", stream, id(pool_strata))
        pool_idx_map = cycle_cache.get(gkey) if cycle_cache is not None else None
        if pool_idx_map is None:
            pool_idx_map = {s: np.flatnonzero(pool_strata == s) for s in sorted(set(pool_strata))}
            if cycle_cache is not None:
                cycle_cache[gkey] = pool_idx_map
    use_markov = block_mode == "markov" and z_pool is not None and len(z_pool) == n_pool
    for start_r in range(0, n_rows, b_len):
        end_r = min(n_rows, start_r + b_len)
        seg = end_r - start_r
        ref_idx = (int(out[start_r - 1]) + 1) % n_pool if start_r > 0 else 0
        cands: np.ndarray | None
        if knn_spec is not None:
            nbr_idx, valid_counts = knn_spec
            k_r = int(valid_counts[start_r]) if valid_counts is not None else int(nbr_idx.shape[1])
            cands = nbr_idx[start_r, :k_r]
        elif pool_idx_map is not None and df_strata is not None:
            cands = pool_idx_map.get(df_strata[start_r])
        else:
            cands = None
        if cands is not None and cands.size > 0:
            choices: np.ndarray | int = cands
        else:
            # Circular block bootstrap (Politis & Romano 1992): uniform starts across
            # 0..n_pool-1 guarantee exact 1/n_pool marginal weight on every pool row.
            choices = max(1, n_pool)
        start_p = _pick_block_start(
            rng, choices, use_markov=use_markov and start_r > 0, z_pool=z_pool, ref_idx=ref_idx
        )
        out[start_r:end_r] = (start_p + np.arange(seg, dtype=np.int64)) % n_pool
    return out


def _standardize_for_knn(
    df: pd.DataFrame, pool: pd.DataFrame, cond_cols: Sequence[str]
) -> tuple[np.ndarray, np.ndarray]:
    cols = list(cond_cols)
    x_pool = pool[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    x_df = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    mu = np.where(np.isfinite(m := np.nanmean(x_pool, axis=0)), m, 0.0)
    sd = np.where(np.isfinite(s := np.nanstd(x_pool, axis=0)) & (s > 1e-12), s, 1.0)
    return np.where(np.isfinite(x_df), (x_df - mu) / sd, 0.0), np.where(
        np.isfinite(x_pool), (x_pool - mu) / sd, 0.0
    )


def _build_knn_indices(
    df: pd.DataFrame,
    pool: pd.DataFrame,
    cond_cols: Sequence[str],
    k: int,
    *,
    df_strata: np.ndarray | None = None,
    pool_strata: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    from scipy.spatial import cKDTree

    n_rows, n_pool = len(df), len(pool)
    if n_pool == 0:
        raise DataError("Resample pool has no rows for conditional_k matching.")
    k_target = max(1, int(k))
    cols = list(cond_cols)
    x_pool_raw = pool[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    has_fin_col = np.any(np.isfinite(x_pool_raw), axis=0)
    pool_valid = (
        np.all(np.isfinite(x_pool_raw[:, has_fin_col]), axis=1)
        if np.any(has_fin_col)
        else np.ones(n_pool, dtype=bool)
    )
    valid_pool_idx = (
        np.flatnonzero(pool_valid) if np.any(pool_valid) else np.arange(n_pool, dtype=np.int64)
    )
    z_df, z_pool = _standardize_for_knn(df, pool, cols)

    if df_strata is not None and pool_strata is not None:
        width = min(k_target, len(valid_pool_idx))
        out, counts, need_counts = (
            np.zeros((n_rows, width), dtype=np.int64),
            np.full(n_rows, width, dtype=np.int64),
            False,
        )
        pool_idx_map = {
            str(key): np.flatnonzero((pool_strata == key) & pool_valid)
            for key in sorted(set(pool_strata))
        }
        full_tree: cKDTree | None = None
        for key in sorted(set(df_strata)):
            pos, cand = np.flatnonzero(df_strata == key), pool_idx_map.get(str(key))
            if cand is None or cand.size == 0:
                if full_tree is None:
                    full_tree = cKDTree(z_pool[valid_pool_idx])
                k_eff = min(width, len(valid_pool_idx))
                mapped: np.ndarray = valid_pool_idx[
                    np.asarray(full_tree.query(z_df[pos], k=k_eff)[1], dtype=np.int64).reshape(
                        len(pos), k_eff
                    )
                ]
            else:
                k_eff = min(width, cand.size)
                mapped = cand[
                    np.asarray(
                        cKDTree(z_pool[cand]).query(z_df[pos], k=k_eff)[1], dtype=np.int64
                    ).reshape(len(pos), k_eff)
                ]
            out[pos, :k_eff] = mapped
            if k_eff < width:
                counts[pos], need_counts = k_eff, True
        return out, (counts if need_counts else None)

    k_eff = min(k_target, len(valid_pool_idx))
    z_pool_valid = z_pool[valid_pool_idx]
    from ..core.rust_accel import load_rust

    if (rs := load_rust()) is not None and n_rows * len(valid_pool_idx) <= 200_000_000:
        idx = np.asarray(
            rs.knn_l2_indices(
                np.ascontiguousarray(z_df, dtype=np.float64),
                np.ascontiguousarray(z_pool_valid, dtype=np.float64),
                int(k_eff),
            ),
            dtype=np.int64,
        )
        return valid_pool_idx[idx.reshape(n_rows, k_eff)], None
    return valid_pool_idx[
        np.asarray(cKDTree(z_pool_valid).query(z_df, k=k_eff)[1], dtype=np.int64).reshape(
            n_rows, k_eff
        )
    ], None


def _draw_rows_knn(
    stream: int, seed: int, nbr_idx: np.ndarray, valid_counts: np.ndarray | None = None
) -> np.ndarray:
    n_rows = nbr_idx.shape[0]
    high: Any = valid_counts if valid_counts is not None else nbr_idx.shape[1]
    return nbr_idx[
        np.arange(n_rows),
        np.random.default_rng(seed if stream == 0 else [seed, stream]).integers(
            0, high, size=n_rows
        ),
    ]


def _draw_rows_knn_balanced(
    stream: int,
    base_seed: int,
    sample_pos: int,
    nbr_idx: np.ndarray,
    valid_counts: np.ndarray | None = None,
    *,
    cycle_cache: dict[tuple[Any, ...], Any] | None = None,
) -> np.ndarray:
    n_rows, width = int(nbr_idx.shape[0]), int(nbr_idx.shape[1])
    if valid_counts is None:
        cycle = int(sample_pos) // width
        return nbr_idx[
            np.arange(n_rows),
            _balanced_cycle_pick(
                width,
                n_rows,
                sample_pos,
                [base_seed, stream, cycle, 1337],
                ("knn", stream, width, cycle, n_rows),
                cycle_cache,
            ),
        ]
    pick_all = np.empty(n_rows, dtype=np.int64)
    for k_val in np.unique(valid_counts):
        k_int, pos = int(k_val), np.flatnonzero(valid_counts == int(k_val))
        cycle = int(sample_pos) // k_int
        pick_all[pos] = _balanced_cycle_pick(
            k_int,
            len(pos),
            sample_pos,
            [base_seed, stream, k_int, cycle, 1338],
            ("knn_var", stream, k_int, cycle, len(pos)),
            cycle_cache,
        )
    return nbr_idx[np.arange(n_rows), pick_all]


def _draw_sample_indices(
    stream: int,
    draw_seed: int,
    *,
    base_seed: int,
    sample_pos: int,
    n_pool: int,
    n_rows: int,
    replace: bool,
    sampling: str = "iid",
    block_hours: int | None = None,
    block_mode: str = "independent",
    z_pool: np.ndarray | None = None,
    df_strata: np.ndarray | None = None,
    p_strata: np.ndarray | None = None,
    knn_spec: tuple[np.ndarray, np.ndarray | None] | None = None,
    cycle_cache: dict[tuple[Any, ...], Any] | None = None,
) -> np.ndarray:
    if block_hours is not None and block_hours > 1:
        if sampling == "balanced":
            if block_mode == "markov":
                raise ConfigError(
                    "Markov bridges change the candidate set between draws and cannot use fixed balanced cycles."
                )
            # Draw cyclically balanced block starts using the same stratum/kNN
            # plan as individual draws, then advance within each circular block.
            starts = _draw_sample_indices(
                stream,
                draw_seed,
                base_seed=base_seed,
                sample_pos=sample_pos,
                n_pool=n_pool,
                n_rows=n_rows,
                replace=replace,
                sampling=sampling,
                df_strata=df_strata,
                p_strata=p_strata,
                knn_spec=knn_spec,
                cycle_cache=cycle_cache,
            )
            rows = np.arange(n_rows)
            offset = rows % block_hours
            return (starts[rows - offset] + offset) % n_pool
        return _draw_rows_block(
            stream,
            draw_seed,
            n_pool,
            n_rows,
            block_hours,
            df_strata=df_strata,
            pool_strata=p_strata,
            knn_spec=knn_spec,
            z_pool=z_pool,
            block_mode=block_mode,
            cycle_cache=cycle_cache,
        )
    if knn_spec is not None:
        return (
            _draw_rows_knn_balanced(
                stream, base_seed, sample_pos, knn_spec[0], knn_spec[1], cycle_cache=cycle_cache
            )
            if sampling == "balanced"
            else _draw_rows_knn(stream, draw_seed, knn_spec[0], knn_spec[1])
        )
    if df_strata is not None and p_strata is not None:
        return (
            _draw_rows_stratified_balanced(
                stream, base_seed, sample_pos, df_strata, p_strata, cycle_cache=cycle_cache
            )
            if sampling == "balanced"
            else _draw_rows_stratified(
                stream, draw_seed, df_strata, p_strata, replace, cycle_cache=cycle_cache
            )
        )
    return (
        _draw_rows_balanced(stream, base_seed, sample_pos, n_pool, n_rows, cycle_cache=cycle_cache)
        if sampling == "balanced"
        else _draw_rows(stream, draw_seed, n_pool, n_rows, replace)
    )


def _stacked_columns(
    df: pd.DataFrame,
    draws: Sequence[tuple[int, list[str], np.ndarray, np.ndarray | None]],
    seeds: Sequence[int] | np.ndarray,
    replace: bool,
    df_strata: np.ndarray | None = None,
    knn_map: Mapping[int, tuple[np.ndarray, np.ndarray | None]] | None = None,
    *,
    base_seed: int | None = None,
    sample_positions: Sequence[int] | None = None,
    sampling: str = "iid",
    block_hours: int | None = None,
    block_mode: str = "independent",
    z_pool_map: Mapping[int, np.ndarray | None] | None = None,
) -> dict[str, np.ndarray]:
    n_rows = len(df)
    b_seed = int(seeds[0]) if base_seed is None and len(seeds) else int(base_seed or 0)
    pos_list = list(sample_positions) if sample_positions is not None else list(range(len(seeds)))
    cycle_cache: dict[tuple[Any, ...], Any] = {}
    drawn: dict[str, np.ndarray] = {}
    for stream, cols, values, p_strata in draws:
        knn_spec = knn_map.get(stream) if knn_map is not None else None
        z_pool = z_pool_map.get(stream) if z_pool_map is not None else None
        idx = np.empty((len(seeds), n_rows), dtype=np.int64)
        for i, (s, pos) in enumerate(zip(seeds, pos_list, strict=True)):
            idx[i] = _draw_sample_indices(
                stream,
                int(s),
                base_seed=b_seed,
                sample_pos=int(pos),
                n_pool=len(values),
                n_rows=n_rows,
                replace=replace,
                sampling=sampling,
                block_hours=block_hours,
                block_mode=block_mode,
                z_pool=z_pool,
                df_strata=df_strata,
                p_strata=p_strata,
                knn_spec=knn_spec,
                cycle_cache=cycle_cache,
            )
        picked = values[idx.ravel()]
        for j, c in enumerate(cols):
            drawn[c] = picked[:, j]
    return {
        c: drawn[c] if c in drawn else np.tile(df[c].to_numpy(), len(seeds)) for c in df.columns
    }


def generate_resampled(
    df: pd.DataFrame,
    variables_resample: list[str],
    replace: bool,
    seed: int,
    resample_df: pd.DataFrame,
    resample_pools: Mapping[str, pd.DataFrame] | None = None,
    *,
    df_strata: np.ndarray | None = None,
    pool_strata_map: Mapping[int, np.ndarray] | None = None,
    knn_map: Mapping[int, tuple[np.ndarray, np.ndarray | None]] | None = None,
    sampling: str = "iid",
    block_hours: int | None = None,
    block_mode: str = "independent",
    z_pool_map: Mapping[int, np.ndarray | None] | None = None,
    base_seed: int | None = None,
    sample_pos: int = 0,
    cycle_cache: dict[tuple[Any, ...], Any] | None = None,
) -> pd.DataFrame:
    """Generate a single resampled copy of ``df`` with a ``seed`` column."""
    draws = _split_across_pools(variables_resample, resample_df, resample_pools)
    base = draws[0][1] if draws and draws[0][0] == 0 else []
    if missing := [c for c in base if c not in resample_df.columns]:
        raise ValueError(f"`resample_df` is missing columns: {missing}")
    b_seed, out = (
        int(seed) if base_seed is None else int(base_seed),
        df.copy(deep=False).reset_index(drop=True),
    )
    for stream, cols, pool in draws:
        z_pool = z_pool_map.get(stream) if z_pool_map is not None else None
        if (
            z_pool is None
            and block_mode == "markov"
            and block_hours is not None
            and block_hours > 1
        ):
            z_pool = _standardize_pool_matrix(pool[cols].to_numpy())
        idx = _draw_sample_indices(
            stream,
            int(seed),
            base_seed=b_seed,
            sample_pos=int(sample_pos),
            n_pool=len(pool),
            n_rows=len(df),
            replace=replace,
            sampling=sampling,
            block_hours=block_hours,
            block_mode=block_mode,
            z_pool=z_pool,
            df_strata=df_strata,
            p_strata=pool_strata_map.get(stream) if pool_strata_map is not None else None,
            knn_spec=knn_map.get(stream) if knn_map is not None else None,
            cycle_cache=cycle_cache,
        )
        out.loc[:, cols] = pool[cols].to_numpy()[idx]
    out.loc[:, "seed"] = seed
    return out


def _validate_normalise_config(_cfg: NormaliseConfig) -> None:
    count: object = _cfg.n_samples
    if isinstance(count, bool) or not isinstance(count, numbers.Integral) or int(count) < 1:
        raise ConfigError("n_samples must be a positive integer")
    if _cfg.resample_pools is not None and not isinstance(_cfg.resample_pools, Mapping):
        raise ConfigError("`resample_pools` must be a mapping of name -> DataFrame.")
    checks: tuple[tuple[str, object], ...] = (
        ("conditional_k", _cfg.conditional_k),
        ("block_hours", _cfg.block_hours),
    )
    for name, val in checks:
        if val is not None:
            if isinstance(val, bool) or not isinstance(val, numbers.Integral):
                raise ConfigError(f"`{name}` must be a positive integer or None, got {val!r}.")
            if int(val) < 1:
                raise ConfigError(f"`{name}` must be at least 1, got {val!r}.")
    if _cfg.back_transform not in ("arithmetic", "smearing", "geometric"):
        raise ConfigError(
            f"`back_transform` must be 'arithmetic', 'smearing', or 'geometric', got {_cfg.back_transform!r}."
        )
    if _cfg.smearing_factor is not None:
        sf: object = _cfg.smearing_factor
        if (
            isinstance(sf, bool)
            or not isinstance(sf, numbers.Real)
            or not np.isfinite(float(sf))
            or float(sf) <= 0.0
        ):
            raise ConfigError(
                f"`smearing_factor` must be a positive finite float or None, got {sf!r}."
            )
    _resolve_paired_mode(_cfg.paired, log_transform=bool(_cfg.log_transform))
    pf: object = _cfg.paired_floor
    if (
        isinstance(pf, bool)
        or not isinstance(pf, numbers.Real)
        or not np.isfinite(float(pf))
        or float(pf) <= 0.0
    ):
        raise ConfigError(f"`paired_floor` must be a positive finite float, got {pf!r}.")
    if _cfg.sampling not in ("iid", "balanced"):
        raise ConfigError(f"`sampling` must be 'iid' or 'balanced', got {_cfg.sampling!r}.")
    if _cfg.block_mode not in ("independent", "markov"):
        raise ConfigError(
            f"`block_mode` must be 'independent' or 'markov', got {_cfg.block_mode!r}."
        )
    if _cfg.sampling == "balanced" and _cfg.block_mode == "markov":
        raise ConfigError("Balanced cycles cannot use changing Markov bridge candidates.")
    if _cfg.block_mode == "markov" and (_cfg.block_hours is None or int(_cfg.block_hours) <= 1):
        raise ConfigError(
            "`block_mode='markov'` needs `block_hours` > 1; with None or 1 the draws are the same as independent resampling."
        )
    if _cfg.return_quantiles:
        _quantile_column_names([float(q) for q in _cfg.return_quantiles])
    method_norm = str(_cfg.method).strip().lower()
    if method_norm not in {"auto", "fast", "quantized", "exact", "mc"}:
        raise ConfigError(
            f"`method` must be 'auto', 'fast', 'quantized', 'exact', or 'mc', got {_cfg.method!r}."
        )
    _cfg.method = method_norm
    ns: object = _cfg.n_strata
    if isinstance(ns, bool) or not isinstance(ns, numbers.Integral) or int(ns) < 2:
        raise ConfigError(f"`n_strata` must be an integer >= 2, got {ns!r}.")
    _cfg.n_strata = int(ns)
    na: object = _cfg.n_anchors
    if isinstance(na, bool) or not isinstance(na, numbers.Integral) or int(na) < 0:
        raise ConfigError(f"`n_anchors` must be an integer >= 0, got {na!r}.")
    _cfg.n_anchors = int(na)
    so: object = _cfg.sample_offset
    if isinstance(so, bool) or not isinstance(so, numbers.Integral) or int(so) < 0:
        raise ConfigError(f"`sample_offset` must be an integer >= 0, got {so!r}.")
    _cfg.sample_offset = int(so)


def normalise(
    df: pd.DataFrame,
    model: object,
    *,
    config: NormaliseConfig | None = None,
    covariates: list[str] | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Meteorologically normalise a time series using a trained model (fast quantized, Rust exact, or MC).

    With ``log_transform=True`` every column is back-transformed to the original units
    and floored at 0. Rows that share a date are averaged on the scale ``back_transform``
    names: ``"geometric"`` takes the mean on the log1p scale and back-transforms it, as
    it does over the weather draws; ``"arithmetic"`` and ``"smearing"`` back-transform
    each row and take the mean. ``observed``, ``factual`` and ``normalised`` follow that
    rule on every execution path (fast, Rust, vectorised, batched, ``memory_save``,
    ``aggregate=False`` and :func:`normalise_auto`).
    """
    if covariates is not None:
        kwargs.setdefault("covariates", covariates)
    _cfg = _resolve_normalise_config(config=config, **kwargs)
    _validate_normalise_config(_cfg)

    from ..world_model.latent_wm import SeparableWorldModel

    if isinstance(model, SeparableWorldModel):
        if _cfg.return_mc_se:
            raise ConfigError("`return_mc_se=True` is not supported for SeparableWorldModel.")
        if not _cfg.aggregate:
            raise ConfigError("`aggregate=False` is not supported for SeparableWorldModel.")
        _check_world_model_selection(_cfg.variables_resample, model._met_cols)
        pool_df = _cfg.resample_df
        if _cfg.conditional_on:
            base_pool = df if pool_df is None else pool_df
            pool_df = base_pool.loc[
                np.asarray(_conditional_mask(base_pool, _cfg.conditional_on), dtype=bool)
            ]
            if pool_df.empty:
                raise DataError(
                    f"`conditional_on` filter left no rows in the resample pool (was {len(base_pool)})."
                )
        wm_method = (
            "mc"
            if _cfg.method == "mc"
            else ("exact" if _cfg.method in ("exact", "fast", "quantized") else "auto")
        )
        wm_res = model.normalise(
            df,
            n_samples=int(_cfg.n_samples),
            paired=bool(_cfg.paired),
            pool_df=pool_df,
            quantiles=_cfg.return_quantiles,
            seed=int(_cfg.seed),
            method=wm_method,
        )
        out = wm_res.to_normet_frame()
        first = wm_res.species[0]
        for part in ("observed", "normalised", "factual"):
            if part not in out.columns and (pref := f"{first}_{part}") in out.columns:
                out[part] = out[pref]
        out.index.name = "date"
        return out

    required_features: set[str] | None = None
    if _cfg.covariates is None:
        if model is None:
            raise ConfigError("`covariates` must be provided (either directly or via config).")
        try:
            from ..utils.features import extract_features

            _cfg.covariates = [str(c) for c in extract_features(model)]
            required_features = set(_cfg.covariates)
        except Exception as exc:
            raise ConfigError(
                "`covariates` must be provided (either directly or via config) -- it could not be auto-detected from `model`."
            ) from exc
    elif model is not None:
        try:
            from ..utils.features import extract_features

            required_features = {str(c) for c in extract_features(model)}
        except Exception:
            required_features = None
        if required_features is not None and (
            missing := sorted(required_features - set(_cfg.covariates))
        ):
            raise ConfigError(
                f"`covariates` is missing {missing}, which `model` requires for prediction. "
                "`covariates` must be a superset of the model's trained features."
            )

    if required_features:
        present = set(df.columns) | ({"date"} if isinstance(df.index, pd.DatetimeIndex) else set())
        if absent := sorted(required_features - present):
            raise ConfigError(f"`df` is missing {absent}, which `model` requires for prediction.")

    if _cfg.cache is None:
        return _normalise_uncached(df, model, _cfg)

    from ..utils.cache import (
        config_hash,
        dataframe_hash,
        dependency_versions,
        make_memory,
        model_hash,
        package_version,
    )

    strat_cols = _parse_stratify_by(_cfg.stratify_by)
    key_cols = sorted(set(_cfg.covariates) | {"value", "date"})
    df_dated_key = process_date(df.copy())
    df_keyed = check_data(df_dated_key, _cfg.covariates, "value")
    set_key = dataframe_hash(df_dated_key[["set"]]) if "set" in df_dated_key.columns else None
    resample_pool = (
        _carry_condition_columns(df_keyed, df_dated_key, _cfg.conditional_on)
        if _cfg.resample_df is None
        else _cfg.resample_df
    )
    derived_strata_cols = {"date"} if {"month", "season"} & set(strat_cols) else set()
    resample_key_cols = sorted(
        c
        for c in set(_cfg.variables_resample or key_cols)
        | set(_cfg.conditional_on or {})
        | set(strat_cols)
        | derived_strata_cols
        if c in resample_pool.columns
    )
    pool_key_cols = (
        set(_cfg.covariates)
        | set(_cfg.variables_resample or ())
        | set(strat_cols)
        | derived_strata_cols
    )
    pool_keys = [
        (str(name), dataframe_hash(pool[sorted(c for c in pool.columns if c in pool_key_cols)]))
        for name, pool in sorted((_cfg.resample_pools or {}).items(), key=lambda kv: str(kv[0]))
        if isinstance(pool, pd.DataFrame)
    ]
    strata_key = (
        dataframe_hash(
            pd.DataFrame({"_s": _extract_strata(df_dated_key, strat_cols, label="df")}),
            include_index=False,
        )
        if strat_cols
        else None
    )
    conditional_key = (
        {
            str(col): _condition_key(cond)
            for col, cond in sorted(_cfg.conditional_on.items(), key=lambda kv: str(kv[0]))
        }
        if _cfg.conditional_on
        else None
    )
    cache_key = config_hash(
        "mc-position-v2",
        _cfg._auto_batch,
        package_version(),
        dependency_versions(),
        *([pool_keys] if pool_keys else []),
        *([list(strat_cols), strata_key] if strat_cols else []),
        *([("conditional_k", int(_cfg.conditional_k))] if _cfg.conditional_k is not None else []),
        sorted(_cfg.covariates),
        sorted(_cfg.variables_resample) if _cfg.variables_resample is not None else None,
        _cfg.n_samples,
        _cfg.replace,
        _cfg.aggregate,
        _cfg.seed,
        _cfg.memory_save,
        list(_cfg.return_quantiles) if _cfg.return_quantiles else None,
        conditional_key,
        _cfg.batch_size,
        *(
            [("log_transform", _cfg.back_transform, _cfg.smearing_factor)]
            if _cfg.log_transform
            else []
        ),
        *([("set", set_key)] if set_key is not None else []),
        *([("mc_se", True)] if _cfg.return_mc_se else []),
        *([("discretisation_band", True)] if _cfg.return_discretisation_band else []),
        *([("paired", _cfg.paired, float(_cfg.paired_floor))] if _cfg.paired else []),
        *([("sampling", _cfg.sampling)] if _cfg.sampling != "iid" else []),
        *([("block_hours", int(_cfg.block_hours))] if _cfg.block_hours is not None else []),
        *([("block_mode", _cfg.block_mode)] if _cfg.block_mode != "independent" else []),
        *([("control_variates", True)] if _cfg.control_variates else []),
        *([("method", _cfg.method)] if _cfg.method != "auto" else []),
        *([("n_strata", int(_cfg.n_strata))] if int(_cfg.n_strata) != 160 else []),
        *([("n_anchors", int(_cfg.n_anchors))] if int(_cfg.n_anchors) != 24 else []),
        *([("sample_offset", int(_cfg.sample_offset))] if int(_cfg.sample_offset) != 0 else []),
        dataframe_hash(df_keyed[[c for c in key_cols if c in df_keyed.columns]]),
        dataframe_hash(resample_pool[resample_key_cols]),
        model_hash(model),
    )
    return make_memory(_cfg.cache).cache(_normalise_cached_call, ignore=["df", "model", "cfg"])(
        cache_key, df=df, model=model, cfg=_cfg
    )


def _normalise_cached_call(
    _cache_key: str, *, df: pd.DataFrame, model: object, cfg: NormaliseConfig
) -> pd.DataFrame:
    return _normalise_uncached(df, model, cfg)


def _resolve_smearing_factor(
    df_dated: pd.DataFrame,
    df_checked: pd.DataFrame,
    model: object,
    _cfg: NormaliseConfig,
    n_cores_eff: int,
) -> float:
    if not _cfg.log_transform or _cfg.back_transform != "smearing":
        return 1.0
    if _cfg.smearing_factor is not None:
        return float(_cfg.smearing_factor)
    sub = df_checked
    if "set" in df_dated.columns and len(df_dated) == len(df_checked):
        val_ok = pd.to_numeric(df_checked["value"], errors="coerce").notna().to_numpy()
        test_mask, train_mask = (
            (df_dated["set"].to_numpy() == "testing") & val_ok,
            (df_dated["set"].to_numpy() == "training") & val_ok,
        )
        sub = (
            df_checked.loc[test_mask]
            if int(test_mask.sum()) >= 10
            else (df_checked.loc[train_mask] if bool(train_mask.any()) else df_checked)
        )
    return compute_duan_smearing(sub["value"], ml_predict(model, sub, num_threads=n_cores_eff))


def _prepare_control_variate(
    df: pd.DataFrame,
    draw_arrays: Sequence[tuple[int, list[str], np.ndarray, np.ndarray | None]],
    model: object,
    *,
    n_cores_eff: int,
    is_log_arith: bool,
    phi: float,
    df_strata: np.ndarray | None,
    knn_map: Mapping[int, tuple[np.ndarray, np.ndarray | None]],
    block_hours: int | None = None,
) -> tuple[list[str], np.ndarray, np.ndarray] | None:
    n_rows = len(df)
    if n_rows < 3 or not draw_arrays:
        return None
    b_len = int(block_hours) if (block_hours is not None and int(block_hours) > 1) else 1
    cv_cols, mu_parts, df_cols = [], [], []
    for stream, cols, pool_vals, p_strata in draw_arrays:
        if len(pool_vals) == 0:
            continue
        n_pool = len(pool_vals)
        p_df, knn_spec = pd.DataFrame(pool_vals, columns=cols), knn_map.get(stream)
        pool_idx_map: dict[Any, np.ndarray] | None = None
        if b_len > 1 and knn_spec is None and df_strata is not None and p_strata is not None:
            pool_idx_map = {s: np.flatnonzero(p_strata == s) for s in sorted(set(p_strata))}
        for col in cols:
            if col not in df.columns or not pd.api.types.is_numeric_dtype(df[col]):
                continue
            p_num = pd.to_numeric(p_df[col], errors="coerce").to_numpy(dtype=np.float64)
            d_num = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
            p_fin = p_num[np.isfinite(p_num)]
            if p_fin.size == 0 or float(np.std(p_fin)) <= 1e-12:
                continue
            g_mean = float(np.mean(p_fin))
            d_filled = np.where(np.isfinite(d_num), d_num, g_mean)
            mu_col: np.ndarray
            if b_len > 1 and (
                knn_spec is not None or (df_strata is not None and p_strata is not None)
            ):
                mu_col = np.full(n_rows, g_mean, dtype=np.float64)
                for start_r in range(0, n_rows, b_len):
                    end_r = min(n_rows, start_r + b_len)
                    seg = end_r - start_r
                    cands_b: np.ndarray | None
                    if knn_spec is not None:
                        nbr_idx, valid_counts = knn_spec
                        k_r = (
                            int(valid_counts[start_r])
                            if valid_counts is not None
                            else int(nbr_idx.shape[1])
                        )
                        cands_b = nbr_idx[start_r, :k_r]
                    elif pool_idx_map is not None and df_strata is not None:
                        cands_b = pool_idx_map.get(df_strata[start_r])
                    else:
                        cands_b = None
                    if cands_b is not None and cands_b.size > 0:
                        shifted = (
                            cands_b[:, None] + np.arange(seg, dtype=np.int64)[None, :]
                        ) % n_pool
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", RuntimeWarning)
                            m_seg = np.nanmean(p_num[shifted], axis=0)
                        mu_col[start_r:end_r] = np.where(np.isfinite(m_seg), m_seg, g_mean)
            elif knn_spec is not None:
                nbr_idx, valid_counts = knn_spec
                if valid_counts is None:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        m_knn = np.nanmean(p_num[nbr_idx], axis=1)
                    mu_col = np.where(np.isfinite(m_knn), m_knn, g_mean)
                else:
                    mu_col = np.empty(n_rows, dtype=np.float64)
                    for k_val in np.unique(valid_counts):
                        k_int, pos = int(k_val), np.flatnonzero(valid_counts == int(k_val))
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", RuntimeWarning)
                            m_sub = np.nanmean(p_num[nbr_idx[pos, :k_int]], axis=1)
                        mu_col[pos] = np.where(np.isfinite(m_sub), m_sub, g_mean)
            elif df_strata is not None and p_strata is not None:
                mu_col = np.full(n_rows, g_mean, dtype=np.float64)
                s_means: dict[Any, float] = {}
                for k in set(p_strata):
                    vals_k = p_num[p_strata == k]
                    fin_k = vals_k[np.isfinite(vals_k)]
                    if fin_k.size > 0:
                        s_means[k] = float(np.mean(fin_k))
                for k in set(df_strata):
                    if k in s_means:
                        mu_col[df_strata == k] = s_means[k]
            else:
                mu_col = np.full(n_rows, g_mean, dtype=np.float64)
            cv_cols.append(col)
            mu_parts.append(mu_col)
            df_cols.append(d_filled)

    if not cv_cols:
        return None
    X_df, mu_x = np.column_stack(df_cols), np.column_stack(mu_parts)
    fact_raw = ml_predict(model, df, num_threads=n_cores_eff)
    y_eval = (
        _back_transform_values(fact_raw, smearing_factor=phi)
        if is_log_arith
        else np.asarray(fact_raw, dtype=np.float64)
    )
    if int((fin_y := np.isfinite(y_eval)).sum()) < 3:
        return None
    X_fit, y_fit = X_df[fin_y], y_eval[fin_y]
    x_sd = np.maximum(X_fit.std(axis=0), 1e-12)
    Z = (X_fit - X_fit.mean(axis=0)) / x_sd
    w = np.linalg.solve(
        Z.T @ Z + (1e-4 * float(len(y_fit))) * np.eye(Z.shape[1]),
        Z.T @ (y_fit - float(np.mean(y_fit))),
    )
    return cv_cols, (w / x_sd).astype(np.float64), mu_x.astype(np.float64)


def _format_quantiles_df(q_df: pd.DataFrame, apply_expm1: bool) -> pd.DataFrame:
    if apply_expm1:
        q_df = pd.DataFrame(
            _geom_back(q_df.to_numpy(dtype=float)), index=q_df.index, columns=q_df.columns
        )
    q_df.columns = pd.Index(_quantile_column_names([float(q) for q in q_df.columns]))
    return q_df


def _reduce_date_means(
    obs_raw: np.ndarray,
    norm_raw_mean: np.ndarray,
    dates_arr: np.ndarray,
    *,
    log_transform: bool,
    is_log_geom: bool,
) -> tuple[pd.DataFrame, bool, np.ndarray | None, np.ndarray | None]:
    """One row per date: ``observed`` from ``obs_raw`` (model scale), ``normalised`` from
    the per-row means (log1p scale when geometric, else already back-transformed)."""
    dates_unique = bool(pd.Index(dates_arr).is_unique)
    if dates_unique:
        order = np.argsort(dates_arr, kind="stable")
        mean_z = norm_raw_mean[order] if is_log_geom else None
        obs_o = obs_raw[order]
        df_out = pd.DataFrame(
            {
                "observed": np.expm1(obs_o) if log_transform else obs_o,
                "normalised": _geom_back(mean_z) if mean_z is not None else norm_raw_mean[order],
            },
            index=pd.Index(dates_arr[order], name="date"),
        )
        return df_out, True, order, mean_z
    norm_d = (
        pd.Series(norm_raw_mean, index=pd.Index(dates_arr, name="date")).groupby(level=0).mean()
    )
    mean_z = norm_d.to_numpy(dtype=float).copy() if is_log_geom else None
    df_out = pd.DataFrame(
        {
            "observed": _by_date(
                obs_raw, dates_arr, log_scale=log_transform, geometric=is_log_geom
            ).reindex(norm_d.index),
            "normalised": _geom_back(mean_z) if mean_z is not None else norm_d.to_numpy(),
        },
        index=norm_d.index,
    )
    return df_out, False, None, mean_z


def _aggregate_draws_frame(
    df_result: pd.DataFrame,
    _cfg: NormaliseConfig,
    *,
    phi: float,
    is_log_arith: bool,
    is_log_geom: bool,
) -> pd.DataFrame:
    if _cfg.aggregate:
        (log.info if _cfg.verbose else log.debug)("Aggregating %d predictions.", _cfg.n_samples)
        has_cv = "_cv_adj" in df_result.columns
        if is_log_arith or has_cv:
            norm_vals = (
                _back_transform_values(
                    df_result["normalised"].to_numpy(dtype=float), smearing_factor=phi
                )
                if is_log_arith
                else df_result["normalised"].to_numpy(dtype=float)
            )
            if has_cv:
                norm_vals = norm_vals - df_result["_cv_adj"].to_numpy(dtype=float)
            obs_vals = (
                np.expm1(df_result["observed"].to_numpy(dtype=float))
                if is_log_arith
                else df_result["observed"].to_numpy(dtype=float)
            )
            df_work = pd.DataFrame(
                {
                    "date": df_result["date"].to_numpy(),
                    "observed": obs_vals,
                    "normalised": norm_vals,
                    "seed": df_result["seed"].to_numpy(),
                }
            )
        else:
            df_work = df_result
        df_out = df_work.groupby("date", as_index=True)[["observed", "normalised"]].mean()
        mean_z = df_out["normalised"].to_numpy(dtype=float).copy() if is_log_geom else None
        if mean_z is not None:
            df_out["observed"], df_out["normalised"] = (
                np.expm1(df_out["observed"].to_numpy(dtype=float)),
                _geom_back(mean_z),
            )
        if _cfg.return_mc_se:
            gb_s = (
                df_work.groupby(["date", "seed"], as_index=False)["normalised"]
                .mean()
                .groupby("date", as_index=True)["normalised"]
            )
            se_vals = (
                (gb_s.std(ddof=1) / np.sqrt(gb_s.count()))
                .reindex(df_out.index)
                .to_numpy(dtype=float)
            )
            df_out["mc_se"] = _geom_derivative(mean_z) * se_vals if mean_z is not None else se_vals
        if _cfg.return_quantiles:
            q_arr = sorted({float(q) for q in _cfg.return_quantiles})
            q_src = df_result
            q_log_after = bool(_cfg.log_transform)
            q_df = (
                q_src.groupby("date", as_index=True)["normalised"]
                .quantile(np.asarray(q_arr))
                .unstack(level=-1)
            )
            if has_cv and not _cfg.log_transform:
                # Apply only the per-date sample-mean control-variate level shift so
                # counterfactual weather spread across draws is never collapsed.
                cv_shift = (
                    df_result.groupby("date", as_index=True)["_cv_adj"]
                    .mean()
                    .reindex(q_df.index)
                    .to_numpy(dtype=float)[:, None]
                )
                q_shifted = q_df.to_numpy(dtype=float) - cv_shift
                q_df = pd.DataFrame(q_shifted, index=q_df.index, columns=q_df.columns)
            df_out = df_out.join(
                _format_quantiles_df(q_df, q_log_after),
                how="left",
            )
        return df_out

    # Each seed's column, like ``observed``, averages a date's rows on the scale the
    # aggregate does: back-transformed rows (arithmetic, smearing) or log1p (geometric).
    observed = (
        _by_date(
            df_result["observed"].to_numpy(dtype=float),
            df_result["date"].to_numpy(),
            log_scale=is_log_arith or is_log_geom,
            geometric=is_log_geom,
        )
        .rename("observed")
        .to_frame()
    )
    norm_w = df_result["normalised"].to_numpy(dtype=float)
    if is_log_arith:
        norm_w = _back_transform_values(norm_w, smearing_factor=phi)
    wide = (
        df_result.assign(normalised=norm_w)
        .groupby(["date", "seed"], as_index=False)["normalised"]
        .mean()
        .pivot(index="date", columns="seed", values="normalised")
    )
    if is_log_geom:
        wide = pd.DataFrame(
            _geom_back(wide.to_numpy(dtype=float)), index=wide.index, columns=wide.columns
        )
    if _cfg.return_quantiles:
        log.debug(
            "`return_quantiles` ignored when aggregate=False (wide table already exposes all seeds)."
        )
    return pd.concat([observed, wide], axis=1)


def _attach_paired_columns(
    df_out: pd.DataFrame,
    df: pd.DataFrame,
    model: object,
    _cfg: NormaliseConfig,
    *,
    phi: float,
    paired_mode: str | None,
    is_log_arith: bool,
    is_log_geom: bool,
    n_cores_eff: int,
    fact_raw_precomputed: np.ndarray | None = None,
) -> pd.DataFrame:
    if paired_mode is None or not _cfg.aggregate:
        return df_out
    fact_raw = (
        fact_raw_precomputed
        if fact_raw_precomputed is not None
        else ml_predict(model, df, num_threads=n_cores_eff)
    )
    fact_aligned = (
        _by_date(
            np.asarray(fact_raw, dtype=float),
            df["date"].to_numpy(),
            log_scale=is_log_arith or is_log_geom,
            geometric=is_log_geom,
            smearing_factor=phi if is_log_arith else 1.0,
        )
        .reindex(df_out.index)
        .to_numpy(dtype=float)
    )
    obs_arr, norm_arr = (
        df_out["observed"].to_numpy(dtype=float),
        df_out["normalised"].to_numpy(dtype=float),
    )
    df_out["factual"], df_out["weather_effect"] = fact_aligned, fact_aligned - norm_arr
    df_out["paired"] = _compute_paired_series(
        obs_arr, fact_aligned, norm_arr, mode=paired_mode, floor=float(_cfg.paired_floor)
    )
    return df_out


#: Exact anchor means may cost at most this share of the quadrature's own predictions.
_ANCHOR_BUDGET = 0.25

#: ``DataFrame.attrs`` key under which :func:`normalise` says how it averaged the weather.
INTEGRATION_ATTR = "normalise_integration"


def _tag_integration(df_out: pd.DataFrame, route: str, **detail: int) -> pd.DataFrame:
    """Record how the weather was averaged: ``route`` is ``"exact"`` (every pool row),
    ``"quadrature"`` (``n_strata`` strata, ``n_anchors`` anchors), ``"monte_carlo"``
    (``n_samples`` draws) or ``"single_pass"`` (nothing resampled)."""
    df_out.attrs[INTEGRATION_ATTR] = {"route": route, **{k: int(v) for k, v in detail.items()}}
    return df_out


def _anchor_fast_track(
    norm_raw_mean: np.ndarray,
    se_w: np.ndarray | None,
    row_sketch: np.ndarray,
    df: pd.DataFrame,
    resample_df: pd.DataFrame,
    model: object,
    cov_list: list[str],
    res_set: set[str],
    *,
    n_anchors: int,
    k_eff: int,
    phi: float,
    is_log_arith: bool,
    n_cores_eff: int,
    verbose: bool,
) -> tuple[np.ndarray, np.ndarray | None, int]:
    """Anchor the stratified quadrature at rows whose pool mean is computed exactly.

    The strata come from one reference row's response, and every row is evaluated at
    the same representatives. A row whose own covariates interact with the weather
    differently from the reference's therefore carries a quadrature error, and every
    row shares the same representatives, so the error is systematic. It was -0.07% to
    -0.25% of the mean on a year of hourly LightGBM fits, and more strata did not
    remove it.

    Rows are clustered on the shape of their predictions at the representatives
    (:func:`_anchor_projection`). The medoid *c* of each cluster is averaged exactly
    over the whole pool, ``P_c``, and row *r* becomes ``P_c + (Q_r - Q_c)``. The
    quadrature then only integrates the difference between a row and its anchor,
    which is nearly flat in the weather. With 24 anchors the mean error fell to 0.01%
    or less. The exact means cost ``n_anchors * n_pool`` predictions, capped at
    ``_ANCHOR_BUDGET`` of the quadrature's ``k * n_rows``.
    """
    n_rows, n_pool = len(df), len(resample_df)
    n_req = min(int(n_anchors), int(_ANCHOR_BUDGET * k_eff * n_rows // max(n_pool, 1)))
    if n_req < 1:
        log.debug(
            "Fast-track anchors skipped: the pool (%d rows) is too large for the budget.", n_pool
        )
        return norm_raw_mean, se_w, 0
    # A model that returns NaN for some rows leaves them as the quadrature had them.
    finite_rows = np.flatnonzero(np.isfinite(row_sketch).all(axis=1) & np.isfinite(norm_raw_mean))
    if finite_rows.size == 0:
        return norm_raw_mean, se_w, 0
    labels, anchor_rows = _choose_anchors(row_sketch[finite_rows], n_req)
    anchor_rows = finite_rows[anchor_rows]
    res_cols = [c for c in cov_list if c in res_set]
    fixed_cols = [c for c in cov_list if c not in res_set]
    exact = np.empty(len(anchor_rows), dtype=np.float64)
    per = max(1, 2_000_000 // max(n_pool, 1))
    for s0 in range(0, len(anchor_rows), per):
        a = anchor_rows[s0 : s0 + per]
        frame = pd.concat(
            [
                resample_df[res_cols]
                .iloc[np.tile(np.arange(n_pool), len(a))]
                .reset_index(drop=True),
                df[fixed_cols].iloc[np.repeat(a, n_pool)].reset_index(drop=True),
            ],
            axis=1,
        )[cov_list]
        z = np.asarray(ml_predict(model, frame, num_threads=n_cores_eff), dtype=np.float64)
        y = z.reshape(len(a), n_pool)
        if is_log_arith:
            y = _back_transform_values(y, smearing_factor=phi)
        exact[s0 : s0 + len(a)] = y.mean(axis=1)
    # An anchor whose pool mean is not finite leaves its cluster unanchored.
    ok = np.isfinite(exact)[labels]
    rows, anchor_of_row = finite_rows[ok], anchor_rows[labels[ok]]
    out = norm_raw_mean.copy()
    out[rows] = exact[labels[ok]] + (norm_raw_mean[rows] - norm_raw_mean[anchor_of_row])
    if se_w is not None:
        se_w = se_w.copy()
        se_w[:, rows] -= se_w[:, anchor_of_row]
    (log.info if verbose else log.debug)(
        "Fast-track anchors: %d rows averaged exactly over the pool of %d.",
        len(anchor_rows),
        n_pool,
    )
    return out, se_w, int(np.unique(anchor_of_row).size)


def _normalise_quantized_fast(
    df: pd.DataFrame,
    resample_df: pd.DataFrame,
    model: object,
    _cfg: NormaliseConfig,
    variables_resample: list[str],
    *,
    phi: float,
    paired_mode: str | None,
    is_log_arith: bool,
    is_log_geom: bool,
    n_cores_eff: int,
) -> pd.DataFrame:
    """Fast deterministic normalisation via response-guided tail-refined weather quantization."""
    assert _cfg.covariates is not None
    cov_list, res_set = list(_cfg.covariates), set(variables_resample)
    n_rows, n_pool, k_req = len(df), len(resample_df), int(_cfg.n_strata)

    def full_pool() -> pd.DataFrame:
        # Never split a timestamp across tiles. Bound the quantile buffer and
        # reuse the ordinary exact path, including pairing and date reduction.
        codes, _ = pd.factorize(df["date"], sort=True)
        tile = max(1, 1_000_000 // n_pool)
        exact_cfg = dataclass_replace(_cfg, n_strata=n_pool)
        parts = [
            _normalise_quantized_fast(
                group,
                resample_df,
                model,
                exact_cfg,
                variables_resample,
                phi=phi,
                paired_mode=paired_mode,
                is_log_arith=is_log_arith,
                is_log_geom=is_log_geom,
                n_cores_eff=n_cores_eff,
            )
            for _, group in df.groupby(codes // tile, sort=True)
        ]
        return _tag_integration(pd.concat(parts).sort_index(), "exact")

    if n_pool > k_req and any(q in (0.0, 1.0) for q in (_cfg.return_quantiles or ())):
        return full_pool()
    score_mean_arr: np.ndarray | None = None
    z_score_mean_arr: np.ndarray | None = None
    w_score_z: np.ndarray | None = None
    rep_idx_arr: np.ndarray
    weights_arr: np.ndarray
    if n_pool <= k_req:
        rep_idx_arr, weights_arr = (
            np.arange(n_pool, dtype=np.intp),
            np.full(n_pool, 1.0 / float(n_pool), dtype=np.float64),
        )
    else:
        ref_cols: dict[str, Any] = {}
        for c in cov_list:
            if c in res_set:
                ref_cols[c] = resample_df[c].reset_index(drop=True)
            else:
                s_col = df[c]
                if pd.api.types.is_numeric_dtype(s_col) and not pd.api.types.is_bool_dtype(s_col):
                    fin_c = (arr_c := s_col.to_numpy(dtype=float))[np.isfinite(arr_c)]
                    ref_val: Any = float(np.median(fin_c)) if fin_c.size else 0.0
                    dt: Any = (
                        s_col.dtype
                        if isinstance(s_col.dtype, np.dtype)
                        and np.issubdtype(s_col.dtype, np.floating)
                        else np.float64
                    )
                    ref_cols[c] = np.full(n_pool, ref_val, dtype=dt)
                else:
                    mode_s = s_col.mode(dropna=True)
                    ref_val = mode_s.iloc[0] if not mode_s.empty else s_col.iloc[0]
                    ref_cols[c] = (
                        pd.Categorical(
                            [ref_val] * n_pool,
                            categories=s_col.cat.categories,
                            ordered=s_col.cat.ordered,
                        )
                        if isinstance(s_col.dtype, pd.CategoricalDtype)
                        else pd.Series([ref_val] * n_pool, dtype=s_col.dtype)
                    )
        w_score_z = np.asarray(
            ml_predict(model, pd.DataFrame(ref_cols), num_threads=n_cores_eff), dtype=np.float64
        )
        # The within-stratum correction below is added to batch_y, so it is taken
        # on batch_y's scale: concentrations when an arithmetic back-transform
        # turns log-scale predictions into them. A log-scale correction added to a
        # concentration left a +0.5% bias in the fast track's mean.
        w_score = (
            _back_transform_values(w_score_z, smearing_factor=phi) if is_log_arith else w_score_z
        )
        order_pool = np.argsort(w_score, kind="mergesort")
        edges = _tail_refined_edges(k_req)
        idx_edges = np.round(edges * n_pool).astype(np.intp)
        idx_edges[0], idx_edges[-1] = 0, n_pool
        rep_rows = np.clip(
            np.round(0.5 * (edges[:-1] + edges[1:]) * n_pool).astype(np.intp), 0, n_pool - 1
        )
        rep_indices, weights, stratum_score_mean, stratum_z_mean = [], [], [], []
        for i in range(len(idx_edges) - 1):
            lo, hi = int(idx_edges[i]), int(idx_edges[i + 1])
            if hi <= lo:
                continue
            rep_indices.append(int(order_pool[max(lo, min(int(rep_rows[i]), hi - 1))]))
            weights.append((hi - lo) / float(n_pool))
            stratum_score_mean.append(float(np.mean(w_score[order_pool[lo:hi]])))
            stratum_z_mean.append(float(np.mean(w_score_z[order_pool[lo:hi]])))
        rep_idx_arr = np.asarray(rep_indices, dtype=np.intp)
        weights_arr = np.asarray(weights, dtype=np.float64)
        weights_arr /= float(weights_arr.sum())
        score_mean_arr = np.asarray(stratum_score_mean, dtype=np.float64)
        z_score_mean_arr = np.asarray(stratum_z_mean, dtype=np.float64)

    k_eff = len(rep_idx_arr)
    (log.info if _cfg.verbose else log.debug)(
        "Fast-track normalisation: %d weather strata from pool of %d rows (n_cores=%d).",
        k_eff,
        n_pool,
        n_cores_eff,
    )
    k_batch = max(
        1, min((256 * 1024**2) // max(int(df[cov_list].memory_usage(deep=True).sum()), 1), k_eff)
    )
    fixed_cols_data: dict[str, tuple[Any, ...]] = {}
    pool_rep_data: dict[str, tuple[Any, ...]] = {}
    for c in cov_list:
        s_src = resample_df[c].iloc[rep_idx_arr] if c in res_set else df[c]
        (pool_rep_data if c in res_set else fixed_cols_data)[c] = (
            ("cat", s_src.cat.codes.to_numpy(), s_src.dtype)
            if isinstance(s_src.dtype, pd.CategoricalDtype)
            else ("arr", s_src.to_numpy())
        )

    norm_raw_mean, const_value, const_ok = np.zeros(n_rows, dtype=np.float64), None, True
    n_anchors_used = 0
    # Anchors (see _anchor_fast_track): each row's response across the strata, sketched.
    sketch = (
        _anchor_projection(weights_arr) if (n_pool > k_req and int(_cfg.n_anchors) > 0) else None
    )
    row_sketch = np.zeros((n_rows, sketch.shape[1])) if sketch is not None else None
    z_buf = np.empty((k_eff, n_rows), dtype=np.float64) if _cfg.return_quantiles else None
    band_requested = bool(_cfg.return_discretisation_band)
    se_w = (
        np.empty((k_eff, n_rows), dtype=np.float64) if (band_requested and n_pool > k_req) else None
    )

    n_batches = (k_eff + k_batch - 1) // k_batch
    for b_idx, start in enumerate(range(0, k_eff, k_batch)):
        progress.report(b_idx, n_batches)
        stop = min(start + k_batch, k_eff)
        b_k = stop - start
        batch_dict: dict[str, Any] = {}
        for c in cov_list:
            kind = pool_rep_data[c] if c in res_set else fixed_cols_data[c]
            vals: Any = (
                np.repeat(kind[1][start:stop], n_rows) if c in res_set else np.tile(kind[1], b_k)
            )
            batch_dict[c] = (
                pd.Categorical.from_codes(vals, dtype=kind[2]) if kind[0] == "cat" else vals
            )
        batch_z = np.asarray(
            ml_predict(model, pd.DataFrame(batch_dict), num_threads=n_cores_eff), dtype=np.float64
        ).reshape(b_k, n_rows)
        if z_buf is not None:
            if z_score_mean_arr is not None and w_score_z is not None:
                z_buf[start:stop] = (
                    batch_z
                    + (z_score_mean_arr[start:stop] - w_score_z[rep_idx_arr[start:stop]])[:, None]
                )
            else:
                z_buf[start:stop] = batch_z
        batch_y = _back_transform_values(batch_z, smearing_factor=phi) if is_log_arith else batch_z
        if score_mean_arr is not None:
            batch_y = (
                batch_y + (score_mean_arr[start:stop] - w_score[rep_idx_arr[start:stop]])[:, None]
            )
        norm_raw_mean += weights_arr[start:stop] @ batch_y
        if row_sketch is not None and sketch is not None:
            row_sketch += batch_y.T @ sketch[start:stop]
        if const_ok:
            if not bool((batch_y == batch_y.flat[0]).all()):
                const_ok = False
            elif const_value is None:
                const_value = float(batch_y.flat[0])
            elif float(batch_y.flat[0]) != const_value:
                const_ok = False
        if se_w is not None:
            se_w[start:stop] = weights_arr[start:stop, None] * batch_y
        del batch_dict, batch_z, batch_y
        if n_batches > 1:
            gc.collect()
    progress.report(n_batches, n_batches)
    if const_ok and const_value is not None:
        if n_pool > k_req and res_set != set(cov_list):
            # Identical representatives can miss an interaction off the grid.
            return full_pool()
        norm_raw_mean = np.full(n_rows, const_value, dtype=np.float64)
    elif row_sketch is not None:
        unanchored_mean = norm_raw_mean.copy()
        norm_raw_mean, se_w, n_anchors_used = _anchor_fast_track(
            norm_raw_mean,
            se_w,
            row_sketch,
            df,
            resample_df,
            model,
            cov_list,
            res_set,
            n_anchors=int(_cfg.n_anchors),
            k_eff=k_eff,
            phi=phi,
            is_log_arith=is_log_arith,
            n_cores_eff=n_cores_eff,
            verbose=bool(_cfg.verbose),
        )
        if z_buf is not None and n_anchors_used > 0:
            if is_log_arith:
                anchor_shift_z = np.log1p(np.maximum(norm_raw_mean, 0.0)) - np.log1p(
                    np.maximum(unanchored_mean, 0.0)
                )
            else:
                anchor_shift_z = norm_raw_mean - unanchored_mean
            anchor_shift_z = np.where(np.isfinite(anchor_shift_z), anchor_shift_z, 0.0)
            z_buf = z_buf + anchor_shift_z[None, :]

    obs_raw, dates_arr = df["value"].to_numpy(dtype=float), df["date"].to_numpy()
    df_out, dates_unique, order, mean_z = _reduce_date_means(
        obs_raw,
        norm_raw_mean,
        dates_arr,
        log_transform=bool(_cfg.log_transform),
        is_log_geom=is_log_geom,
    )
    if dates_unique:
        assert order is not None
        if z_buf is not None:
            q_arr = sorted({float(q) for q in (_cfg.return_quantiles or ())})
            q_mat = _weighted_quantiles_interp(z_buf[:, order], weights_arr, q_arr)
            if _cfg.log_transform:
                q_mat = _geom_back(q_mat)
            for qi, q_col in enumerate(_quantile_column_names(q_arr)):
                df_out[q_col] = q_mat[qi]
        if band_requested:
            band = (
                _leave_one_stratum_out_se(se_w[:, order], weights_arr)
                if se_w is not None
                else np.zeros(len(df_out), dtype=np.float64)
            )
            df_out["discretisation_band"] = (
                _geom_derivative(mean_z) * band if mean_z is not None else band
            )
    else:
        date_groups = (
            list(pd.Series(np.arange(n_rows, dtype=np.intp)).groupby(dates_arr, sort=True))
            if (z_buf is not None or (band_requested and se_w is not None))
            else []
        )
        if z_buf is not None:
            q_arr = sorted({float(q) for q in (_cfg.return_quantiles or ())})
            q_out: np.ndarray = np.empty((len(q_arr), len(df_out)), dtype=np.float64)
            for di, (_dt, pos_s) in enumerate(date_groups):
                pos = pos_s.to_numpy()
                q_out[:, di] = _weighted_quantiles_interp(
                    z_buf[:, pos].reshape(-1, 1),
                    np.repeat(weights_arr / float(len(pos)), len(pos)),
                    q_arr,
                )[:, 0]
            if _cfg.log_transform:
                q_out = _geom_back(q_out)
            for qi, q_col in enumerate(_quantile_column_names(q_arr)):
                df_out[q_col] = q_out[qi]
        if band_requested:
            band = np.zeros(len(df_out), dtype=np.float64)
            if se_w is not None:
                for di, (_dt, pos_s) in enumerate(date_groups):
                    band[di] = _leave_one_stratum_out_se(
                        se_w[:, pos_s.to_numpy()], weights_arr
                    ).mean()
            # d expm1(z)/dz = exp(z): the same delta-method factor as the unique-date
            # branch. "normalised" already holds expm1(mean_z), so expm1 of it applied
            # the back-transform twice.
            df_out["discretisation_band"] = (
                _geom_derivative(mean_z) * band if mean_z is not None else band
            )

    df_out = _attach_paired_columns(
        df_out,
        df,
        model,
        _cfg,
        phi=phi,
        paired_mode=paired_mode,
        is_log_arith=is_log_arith,
        is_log_geom=is_log_geom,
        n_cores_eff=n_cores_eff,
    )
    (log.info if _cfg.verbose else log.debug)("Finished fast-track normalisation.")
    if n_pool <= k_req:  # every pool row was a representative, at its own weight
        return _tag_integration(df_out, "exact")
    if band_requested:
        df_out.attrs["discretisation_band_kind"] = "local_difference_heuristic"
    return _tag_integration(df_out, "quadrature", n_strata=k_eff, n_anchors=n_anchors_used)


def _cycle_factor(widths: np.ndarray, count: int, offset: int = 0) -> np.ndarray:
    """Multiply the usual s/sqrt(B) by the design correction for a cycle slice."""
    m = np.asarray(widths, dtype=float)
    first = np.minimum(count, m - offset % m)
    last = (count - first) % m
    v = (first * (m - first) + last * (m - last)) / (float(count) ** 2 * np.maximum(m - 1, 1.0))
    # E[s²] = B/(B-1) (1-v) sigma², even across cycle boundaries.
    return np.sqrt((count - 1) * v / np.maximum(1.0 - v, 1e-15))


def _normalise_uncached(df: pd.DataFrame, model: object, _cfg: NormaliseConfig) -> pd.DataFrame:
    """Uncached resample-and-predict core of :func:`normalise`."""
    assert _cfg.covariates is not None
    df_dated, df, resample_df, variables_resample, strat_cols, df_strata, pool_strata_map, draws = (
        _prepare_resample_context(
            df,
            _cfg.covariates,
            _cfg.variables_resample,
            resample_df=_cfg.resample_df,
            resample_pools=_cfg.resample_pools,
            conditional_on=_cfg.conditional_on,
            stratify_by=_cfg.stratify_by,
            conditional_cols=_cfg.conditional_cols,
            verbose=_cfg.verbose,
        )
    )
    if _cfg.block_hours is not None and int(_cfg.block_hours) > 1:
        for _, _, pool in draws:
            if len(pool) < int(_cfg.block_hours):
                log.warning(
                    "block_hours=%d exceeds resample pool length %d; blocks wrap cyclically.",
                    int(_cfg.block_hours),
                    len(pool),
                )
                break

    draw_arrays = [
        (stream, cols, pool[cols].to_numpy(), pool_strata_map.get(stream))
        for stream, cols, pool in draws
    ]
    knn_map: dict[int, tuple[np.ndarray, np.ndarray | None]] = {}
    if _cfg.conditional_k is not None and variables_resample:
        if _cfg.conditional_cols is not None:
            raw_cc = (
                [_cfg.conditional_cols]
                if isinstance(_cfg.conditional_cols, str)
                else [str(c) for c in _cfg.conditional_cols]
            )
            missing_cc = [c for c in raw_cc if c not in df.columns]
            if missing_cc:
                raise ConfigError(f"`conditional_cols` column(s) {missing_cc} not found in `df`.")
            non_num_cc = [c for c in raw_cc if not pd.api.types.is_numeric_dtype(df[c])]
            if non_num_cc:
                raise ConfigError(
                    f"`conditional_cols` must be numeric for Euclidean k-NN matching, got non-numeric: {non_num_cc}."
                )
            cond_cols = list(dict.fromkeys(raw_cc))
        else:
            cond_cols = [
                c
                for c in _cfg.covariates
                if c not in variables_resample
                and not _is_time_feature(c)
                and c in df.columns
                and pd.api.types.is_numeric_dtype(df[c])
            ]
        if not cond_cols:
            warnings.warn(
                "`conditional_k` was specified, but no unresampled non-time numeric covariates "
                "remain to match on (pass `conditional_cols=[...]` explicitly to match on calendar "
                "or external conditioning columns); falling back to unconditional resampling.",
                UserWarning,
                stacklevel=3,
            )
        else:
            for stream, _, pool in draws:
                if p_cond := [
                    c
                    for c in cond_cols
                    if c in pool.columns and pd.api.types.is_numeric_dtype(pool[c])
                ]:
                    knn_map[stream] = _build_knn_indices(
                        df,
                        pool,
                        p_cond,
                        int(_cfg.conditional_k),
                        df_strata=df_strata,
                        pool_strata=pool_strata_map.get(stream),
                    )

    n_cores_eff = resolve_workers(_cfg.n_cores)
    is_log_arith = bool(_cfg.log_transform and _cfg.back_transform in ("arithmetic", "smearing"))
    is_log_geom = bool(_cfg.log_transform and _cfg.back_transform == "geometric")
    phi = _resolve_smearing_factor(df_dated, df, model, _cfg, n_cores_eff)
    paired_mode = _resolve_paired_mode(_cfg.paired, log_transform=bool(_cfg.log_transform))
    z_pool_map = (
        {s: _standardize_pool_matrix(pv) for s, _, pv, _ in draw_arrays}
        if (
            _cfg.block_mode == "markov"
            and _cfg.block_hours is not None
            and int(_cfg.block_hours) > 1
        )
        else None
    )
    _block_active = _cfg.block_hours is not None and int(_cfg.block_hours) > 1
    _cv_unbiased = not (_block_active and _cfg.block_mode == "markov")
    cv_spec = (
        _prepare_control_variate(
            df,
            draw_arrays,
            model,
            n_cores_eff=n_cores_eff,
            is_log_arith=is_log_arith,
            phi=phi,
            df_strata=df_strata,
            knn_map=knn_map,
            block_hours=_cfg.block_hours,
        )
        if (_cfg.control_variates and _cfg.aggregate and variables_resample and _cv_unbiased)
        else None
    )
    random_seeds = _mc_seeds(_cfg.seed, _cfg.n_samples, _cfg.sample_offset)

    draw_cycle_cache: dict[tuple[Any, ...], Any] = {}
    if strat_cols and df_strata is not None:
        for stream, _, _, p_strata in draw_arrays:
            if p_strata is not None:
                _stratified_draw_plan(stream, df_strata, p_strata, cycle_cache=draw_cycle_cache)

    if not variables_resample:
        preds, obs_raw = (
            ml_predict(model, df, num_threads=n_cores_eff),
            df["value"].to_numpy(dtype=float),
        )
        dates_one = df["date"].to_numpy()
        by_date_kw = {"log_scale": bool(_cfg.log_transform), "geometric": is_log_geom}
        observed = _by_date(obs_raw, dates_one, **by_date_kw).rename("observed").to_frame()
        norm_one = _by_date(preds, dates_one, **by_date_kw, smearing_factor=phi)
        if _cfg.aggregate:
            df_out = observed.assign(normalised=norm_one.to_numpy(dtype=float))
            if _cfg.return_mc_se:
                df_out["mc_se"] = 0.0 if _cfg.n_samples >= 2 else np.nan
            if _cfg.return_quantiles:
                q_arr = sorted({float(q) for q in _cfg.return_quantiles})
                df_one_raw = pd.DataFrame({"date": df["date"].to_numpy(), "normalised": preds})
                q_df = (
                    df_one_raw.iloc[np.repeat(np.arange(len(df_one_raw)), _cfg.n_samples)]
                    .groupby("date", as_index=True)["normalised"]
                    .quantile(np.asarray(q_arr))
                    .unstack(level=-1)
                )
                df_out = df_out.join(
                    _format_quantiles_df(q_df, bool(_cfg.log_transform)), how="left"
                )
            df_out = _attach_paired_columns(
                df_out,
                df,
                model,
                _cfg,
                phi=phi,
                paired_mode=paired_mode,
                is_log_arith=is_log_arith,
                is_log_geom=is_log_geom,
                n_cores_eff=n_cores_eff,
                fact_raw_precomputed=preds,
            )
        else:
            vals = norm_one.to_numpy(dtype=float)
            sorted_seeds = sorted(int(s) for s in random_seeds)
            wide = pd.DataFrame({s: vals for s in sorted_seeds}, index=observed.index)
            wide.columns = pd.Index(sorted_seeds, name="seed")
            df_out = pd.concat([observed, wide], axis=1)
        (log.info if _cfg.verbose else log.debug)(
            "Finished normalisation (no resampled variables; single pass)."
        )
        return _tag_integration(df_out, "single_pass")

    def correct_se(result: pd.DataFrame) -> None:
        if not (_cfg.return_mc_se and _cfg.sampling == "balanced"):
            return

        def replicate_se() -> None:
            # There is no single population correction for an interaction
            # between independently permuted pools or heterogeneous cycles.
            cfg2 = dataclass_replace(
                _cfg,
                seed=int(np.random.SeedSequence([_cfg.seed, 319]).generate_state(1)[0]),
                return_mc_se=False,
                paired=False,
                return_quantiles=None,
                method="mc",
                _auto_batch=False,
            )
            alternative = _normalise_uncached(df_dated, model, cfg2)["normalised"].reindex(
                result.index
            )
            if _cfg._auto_batch:
                result["_replicate"] = alternative
            else:
                result["mc_se"] = (result["normalised"] - alternative).abs() / np.sqrt(2.0)
                result.attrs["mc_se_method"] = "two_independent_runs"

        if len(draws) != 1:
            replicate_se()
            return
        stream, _, pool = draws[0]
        width = np.full(len(df), len(pool), dtype=np.int64)
        if stream in knn_map:
            idx, counts = knn_map[stream]
            width[:] = idx.shape[1] if counts is None else counts
        elif df_strata is not None and stream in pool_strata_map:
            for _, pos, cands in _stratified_draw_plan(
                stream, df_strata, pool_strata_map[stream], cycle_cache=draw_cycle_cache
            ):
                width[pos] = len(cands)
        if _block_active:
            rows = np.arange(len(width))
            width = width[rows - rows % int(_cfg.block_hours or 1)]
        by_date = pd.Series(width, index=df["date"].to_numpy()).groupby(level=0)
        if (by_date.nunique() > 1).any():
            replicate_se()
            return
        widths = by_date.first().reindex(result.index).to_numpy()
        if _cfg._auto_batch:
            result["_cycle_width"] = widths
        else:
            result["mc_se"] *= _cycle_factor(widths, _cfg.n_samples, _cfg.sample_offset)
            result.loc[widths == 1, "mc_se"] = 0.0

    from ..core.rust_accel import (
        extract_tree_ensemble,
        load_rust,
        rust_batch_predict_resampled,
        rust_exact_normalise,
        rust_exact_normalise_stratified,
    )
    from ..model.predict import ml_predict as _orig_ml_predict

    _rust_ok = ml_predict is _orig_ml_predict and load_rust() is not None

    exact_blockers = [
        lbl
        for lbl, active in (
            ("aggregate=False", not _cfg.aggregate),
            ("return_mc_se=True", _cfg.return_mc_se),
            ("return_quantiles", bool(_cfg.return_quantiles)),
            ("return_discretisation_band=True", _cfg.return_discretisation_band),
            ("block_hours", _cfg.block_hours is not None),
            ("conditional_k", _cfg.conditional_k is not None),
            ("resample_pools", _cfg.resample_pools is not None),
            ("log_transform with arithmetic/smearing back_transform", is_log_arith),
        )
        if active
    ]
    mc_soft_flags = (
        _cfg.memory_save
        or not _cfg.replace
        or _cfg.sampling != "iid"
        or _cfg.control_variates
        or _cfg.batch_size is not None
    )

    if _cfg.method == "exact":
        if exact_blockers:
            raise ConfigError(
                f"`method='exact'` cannot be combined with {', '.join(exact_blockers)}; "
                "use method='auto' or method='mc'."
            )
        if not _rust_ok:
            raise ConfigError(
                "`method='exact'` requires the compiled Safe-Rust extension (`normet_rust`) and "
                "standard `ml_predict`."
            )
        ens_exact = extract_tree_ensemble(model)
        if ens_exact is None:
            raise ConfigError(
                "`method='exact'` requires a supported additive decision-tree ensemble "
                "(LightGBM, XGBoost, sklearn RandomForest/GradientBoosting/ExtraTrees) or a "
                "SeparableWorldModel; use method='auto' or method='fast' for other models."
            )

    def _try_rust_exact() -> pd.DataFrame | None:
        if not _rust_ok or exact_blockers:
            return None
        ens = extract_tree_ensemble(model)
        if ens is None:
            return None
        res_set = set(variables_resample)
        w_source = resample_df
        missing_unres = [
            c for c in ens.feature_names if c not in w_source.columns and c not in res_set
        ]
        if missing_unres and len(df) > 0 and all(c in df.columns for c in missing_unres):
            w_source = w_source.copy()
            first_row = df.iloc[0]
            for c in missing_unres:
                val0 = first_row[c]
                if isinstance(df[c].dtype, pd.CategoricalDtype):
                    w_source[c] = pd.Categorical(
                        [val0] * len(w_source),
                        categories=df[c].cat.categories,
                        ordered=df[c].cat.ordered,
                    )
                else:
                    w_source[c] = val0
        x_mat, w_mat = ens.prepare_matrix(df), ens.prepare_matrix(w_source)
        if x_mat is None or w_mat is None:
            return None
        is_res_arr = np.array([1 if c in res_set else 0 for c in ens.feature_names], dtype=np.uint8)
        if strat_cols and df_strata is not None and 0 in pool_strata_map:
            p_str_raw = pool_strata_map[0]
            p_codes, uniques = pd.factorize(p_str_raw, sort=True)
            stratum_to_id = {val: idx for idx, val in enumerate(uniques)}
            r_codes = np.array([stratum_to_id.get(val, -1) for val in df_strata], dtype=np.int32)
            preds_r = rust_exact_normalise_stratified(
                ens,
                x_mat,
                w_mat,
                is_res_arr,
                r_codes,
                np.asarray(p_codes, dtype=np.int32),
                len(uniques),
            )
            tag_kw: dict[str, int] = {"n_strata": int(len(uniques))}
        else:
            preds_r = rust_exact_normalise(ens, x_mat, w_mat, is_res_arr)
            tag_kw = {}
        if preds_r is None:
            return None
        dates_r, by_date_kw = (
            df["date"].to_numpy(),
            {"log_scale": bool(_cfg.log_transform), "geometric": is_log_geom},
        )
        df_out = pd.DataFrame(
            {
                "observed": _by_date(df["value"].to_numpy(dtype=float), dates_r, **by_date_kw),
                "normalised": _by_date(preds_r, dates_r, **by_date_kw),
            }
        )
        return _tag_integration(
            _attach_paired_columns(
                df_out,
                df,
                model,
                _cfg,
                phi=phi,
                paired_mode=paired_mode,
                is_log_arith=is_log_arith,
                is_log_geom=is_log_geom,
                n_cores_eff=n_cores_eff,
            ),
            "exact",
            **tag_kw,
        )

    if _cfg.method == "exact":
        exact_res = _try_rust_exact()
        if exact_res is None:
            raise ConfigError(
                "`method='exact'` could not encode input matrices for the Safe-Rust tree engine "
                "(check for unsupported categorical/non-numeric feature encodings)."
            )
        return exact_res

    if (
        _cfg.method == "auto"
        and not exact_blockers
        and not mc_soft_flags
        and (exact_res := _try_rust_exact()) is not None
    ):
        return exact_res

    mc_only_reasons = [
        lbl
        for lbl, active in (
            ("aggregate=False", not _cfg.aggregate),
            ("return_mc_se=True", _cfg.return_mc_se),
            ("block_hours", _cfg.block_hours is not None),
            ("conditional_k", _cfg.conditional_k is not None),
            ("resample_pools", _cfg.resample_pools is not None),
            ("stratify_by", bool(strat_cols)),
        )
        if active
    ]

    if _cfg.method in ("fast", "quantized") or (
        _cfg.method == "auto" and not mc_only_reasons and not mc_soft_flags
    ):
        if _cfg.method in ("fast", "quantized") and mc_only_reasons:
            raise ConfigError(
                f"`method={_cfg.method!r}` cannot be combined with {', '.join(mc_only_reasons)}; use method='mc' (or method='auto')."
            )
        if (exact_res := _try_rust_exact()) is not None:
            return exact_res
        return _normalise_quantized_fast(
            df,
            resample_df,
            model,
            _cfg,
            variables_resample,
            phi=phi,
            paired_mode=paired_mode,
            is_log_arith=is_log_arith,
            is_log_geom=is_log_geom,
            n_cores_eff=n_cores_eff,
        )

    if (
        _rust_ok
        and _cfg.aggregate
        and not _cfg.return_quantiles
        and not _cfg.control_variates
        and len(draws) == 1
        and not df["date"].duplicated().any()
        and (ens := extract_tree_ensemble(model)) is not None
    ):
        stream0, cols0, pool0 = draws[0]
        x_mat, w_mat = ens.prepare_matrix(df), ens.prepare_matrix(pool0)
        if x_mat is not None and w_mat is not None:
            res_set, n_r, n_s = set(cols0), len(df), int(_cfg.n_samples)
            is_res = np.array([1 if c in res_set else 0 for c in ens.feature_names], dtype=np.uint8)
            idx_mat = np.empty((n_r, n_s), dtype=np.int64)
            p_strata0, knn0, z_pool0 = (
                pool_strata_map.get(stream0),
                knn_map.get(stream0),
                (z_pool_map.get(stream0) if z_pool_map is not None else None),
            )
            for d_i, seed_i in enumerate(random_seeds):
                idx_mat[:, d_i] = _draw_sample_indices(
                    stream0,
                    int(seed_i),
                    base_seed=int(_cfg.seed),
                    sample_pos=int(_cfg.sample_offset) + d_i,
                    n_pool=len(pool0),
                    n_rows=n_r,
                    replace=bool(_cfg.replace),
                    sampling=str(_cfg.sampling),
                    df_strata=df_strata,
                    p_strata=p_strata0,
                    block_hours=_cfg.block_hours,
                    block_mode=str(_cfg.block_mode),
                    z_pool=z_pool0,
                    knn_spec=knn0,
                    cycle_cache=draw_cycle_cache,
                )
            bt_mode = (
                (3 if _cfg.back_transform == "smearing" else 1)
                if is_log_arith
                else (2 if is_log_geom else 0)
            )
            if (
                rust_out := rust_batch_predict_resampled(
                    ens,
                    x_mat,
                    w_mat,
                    is_res,
                    idx_mat,
                    back_transform_mode=bt_mode,
                    smearing_factor=float(phi),
                )
            ) is not None:
                means_r, stds_r = rust_out
                obs_raw, idx_dt = (
                    df["value"].to_numpy(dtype=float),
                    pd.Index(df["date"].to_numpy(), name="date"),
                )
                df_out = pd.DataFrame(
                    {
                        "observed": np.expm1(obs_raw) if _cfg.log_transform else obs_raw,
                        "normalised": means_r,
                    },
                    index=idx_dt,
                ).sort_index()
                if _cfg.return_mc_se:
                    df_out["mc_se"] = pd.Series(
                        stds_r / np.sqrt(n_s) if n_s >= 2 else np.full(n_r, np.nan), index=idx_dt
                    ).sort_index()
                    correct_se(df_out)
                return _tag_integration(
                    _attach_paired_columns(
                        df_out,
                        df,
                        model,
                        _cfg,
                        phi=phi,
                        paired_mode=paired_mode,
                        is_log_arith=is_log_arith,
                        is_log_geom=is_log_geom,
                        n_cores_eff=n_cores_eff,
                    ),
                    "monte_carlo",
                    n_samples=n_s,
                )

    if _cfg.batch_size is None:
        eff_batch_size = (
            0
            if _cfg.memory_save
            else int(
                max(
                    1,
                    min(
                        (400 * 1024**2) // max(int(df.memory_usage(deep=True).sum()), 1),
                        _cfg.n_samples,
                    ),
                )
            )
        )
    else:
        eff_batch_size = int(_cfg.batch_size)
    use_batch_reduce = eff_batch_size > 0 and _cfg.aggregate

    def _cv_adjustment(
        source: Mapping[str, np.ndarray] | pd.DataFrame, n_draws: int, n_rows_blk: int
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

    def process_one(sample_pos: int, seed_i: int) -> pd.DataFrame | None:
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
            out_d: dict[str, Any] = {
                "date": df_res["date"].to_numpy(),
                "observed": df_res["value"].to_numpy(),
                "normalised": ml_predict(model, df_res, num_threads=1),
                "seed": int(seed_i),
            }
            if (adj := _cv_adjustment(df_res, 1, len(df_res))) is not None:
                out_d["_cv_adj"] = adj[0]
            return pd.DataFrame(out_d)
        except Exception:
            log.exception("Error in seed %d", seed_i)
            return None

    if use_batch_reduce:
        n_rows = len(df)
        obs_arr, dates_arr = df["value"].to_numpy(dtype=float), df["date"].to_numpy()
        dates_unique = bool(pd.Index(dates_arr).is_unique)
        sum_norm, n_completed, w_count = np.zeros(n_rows, dtype=np.float64), 0, 0
        inv_date_idx: np.ndarray | None = None
        date_counts: np.ndarray | None = None
        if _cfg.return_mc_se:
            if dates_unique:
                w_mean, w_m2 = (
                    np.zeros(n_rows, dtype=np.float64),
                    np.zeros(n_rows, dtype=np.float64),
                )
            else:
                u_dates, inv_date_idx = np.unique(dates_arr, return_inverse=True)
                date_counts = np.bincount(inv_date_idx).astype(np.float64)
                w_mean, w_m2 = (
                    np.zeros(len(u_dates), dtype=np.float64),
                    np.zeros(len(u_dates), dtype=np.float64),
                )

        q_buf = (
            np.empty((_cfg.n_samples, n_rows), dtype=np.float64) if _cfg.return_quantiles else None
        )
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
        seeds_batched = [
            random_seeds[i : i + eff_batch_size] for i in range(0, _cfg.n_samples, eff_batch_size)
        ]
        sample_offset = 0
        base_pos_offset = int(_cfg.sample_offset)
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
            batch_z_2d = ml_predict(
                model, pd.DataFrame(df_batch_dict), num_threads=n_cores_eff
            ).reshape(b_size, n_rows)
            if q_buf is not None:
                q_buf[sample_offset : sample_offset + b_size] = batch_z_2d
            batch_y_2d = (
                _back_transform_values(batch_z_2d, smearing_factor=phi)
                if is_log_arith
                else batch_z_2d
            )
            if (cv_adj := _cv_adjustment(df_batch_dict, b_size, n_rows)) is not None:
                batch_y_2d = batch_y_2d - cv_adj
                if sum_cv_adj is not None:
                    sum_cv_adj += cv_adj.sum(axis=0)
            sum_norm += batch_y_2d.sum(axis=0)

            if _cfg.return_mc_se:
                if dates_unique:
                    w_data = batch_y_2d
                else:
                    assert inv_date_idx is not None and date_counts is not None
                    w_data = np.zeros((b_size, len(date_counts)), dtype=np.float64)
                    np.add.at(w_data.T, inv_date_idx, batch_y_2d.T)
                    w_data /= date_counts[None, :]
                b_mean, b_m2 = (
                    w_data.mean(axis=0),
                    ((w_data - w_data.mean(axis=0)) ** 2).sum(axis=0),
                )
                if w_count == 0:
                    w_mean, w_m2, w_count = b_mean, b_m2, b_size
                else:
                    new_count, delta = w_count + b_size, b_mean - w_mean
                    w_mean = w_mean + delta * (b_size / new_count)
                    w_m2 = w_m2 + b_m2 + (delta**2) * (w_count * b_size / new_count)
                    w_count = new_count
            n_completed += b_size
            sample_offset += b_size
            del df_batch_dict, batch_z_2d, batch_y_2d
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
                df_out["mc_se"] = (
                    _geom_derivative(mean_z) * se_vals if mean_z is not None else se_vals
                )
            else:
                df_out["mc_se"] = np.full(len(df_out), np.nan, dtype=float)
        if q_buf is not None:
            q_arr = sorted({float(q) for q in (_cfg.return_quantiles or ())})
            mean_cv_adj = (sum_cv_adj / float(n_completed)) if sum_cv_adj is not None else None
            q_log_after = bool(_cfg.log_transform)
            if mean_cv_adj is not None and not dates_unique:
                # Translate a timestamp's mixture once, matching the frame reducer.
                mean_cv_adj = (
                    pd.Series(mean_cv_adj)
                    .groupby(dates_arr)
                    .transform("mean")
                    .to_numpy(dtype=float)
                )
            q_vals = q_buf if q_log_after or mean_cv_adj is None else q_buf - mean_cv_adj[None, :]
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

    elif _cfg.memory_save:
        from joblib import Parallel, delayed

        results_raw = Parallel(n_jobs=n_cores_eff, prefer="threads")(
            delayed(process_one)(int(_cfg.sample_offset) + pos, int(s))
            for pos, s in enumerate(random_seeds)
        )
        results = [r for r in results_raw if r is not None]
        if not results:
            raise ModelError("No successful resamples produced results.")
        if len(results) != len(results_raw) and (_cfg.sampling == "balanced" or _cfg._auto_batch):
            raise ModelError("Missing draws invalidate the requested sampling design.")
        if n_failed := len(results_raw) - len(results):
            log.warning(
                "%d/%d resample seeds failed and were dropped; aggregate is based on %d samples instead of %d.",
                n_failed,
                _cfg.n_samples,
                len(results),
                _cfg.n_samples,
            )
        df_out = _aggregate_draws_frame(
            pd.concat(results, ignore_index=True),
            _cfg,
            phi=phi,
            is_log_arith=is_log_arith,
            is_log_geom=is_log_geom,
        )

    else:
        n_rows = len(df)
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
                    range(int(_cfg.sample_offset), int(_cfg.sample_offset) + _cfg.n_samples)
                ),
                sampling=_cfg.sampling,
                block_hours=_cfg.block_hours,
                block_mode=_cfg.block_mode,
                z_pool_map=z_pool_map,
            )
        )
        df_all["seed"] = np.repeat(random_seeds, n_rows)
        res_dict: dict[str, Any] = {
            "date": df_all["date"].to_numpy(),
            "observed": df_all["value"].to_numpy(),
            "normalised": ml_predict(model, df_all, num_threads=n_cores_eff),
            "seed": df_all["seed"].to_numpy(),
        }
        if (cv_adj_vec := _cv_adjustment(df_all, _cfg.n_samples, n_rows)) is not None:
            res_dict["_cv_adj"] = cv_adj_vec.ravel()
        df_out = _aggregate_draws_frame(
            pd.DataFrame(res_dict),
            _cfg,
            phi=phi,
            is_log_arith=is_log_arith,
            is_log_geom=is_log_geom,
        )

    correct_se(df_out)
    df_out = _attach_paired_columns(
        df_out,
        df,
        model,
        _cfg,
        phi=phi,
        paired_mode=paired_mode,
        is_log_arith=is_log_arith,
        is_log_geom=is_log_geom,
        n_cores_eff=n_cores_eff,
    )
    (log.info if _cfg.verbose else log.debug)("Finished normalisation.")
    return _tag_integration(df_out, "monte_carlo", n_samples=int(_cfg.n_samples))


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
) -> dict:
    """Run Monte Carlo meteorological normalisation in batches until series RSE or global mean converges."""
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
    # Always estimate the same mean, irrespective of requested diagnostics.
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
        batch = normalise(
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
                # Minkowski bound retains cross-row dependence of the permutations.
                se_global = float(se.mean())
            else:
                # Linearise every batch at the *same* cumulative geometric mean.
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
    # Replay the identical prefix only for outputs requiring all draws or a
    # back-transform. This also delegates pairing and duplicate-date semantics.
    if opts.get("return_quantiles") or opts.get("paired") or geom:
        result = normalise(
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


@dataclass
class CrossFitNormaliseResult:
    """Result container returned by :func:`crossfit_normalise`."""

    normalised: pd.DataFrame
    oof_metrics: pd.DataFrame
    fold_models: list[object]
    n_splits: int
    embargo: int
    paired_mode: str
    log_transform: bool
    back_transform: str
    smearing_factors: list[float] = field(default_factory=list)


@dataclass
class DMLNormaliseResult:
    """Result container returned by :func:`dml_normalise`."""

    normalised: pd.DataFrame
    oof_metrics: pd.DataFrame
    fold_models: list[object]
    cutoff_days: float
    n_harmonics: int
    n_splits: int
    embargo: int
    paired_mode: str
    log_transform: bool
    back_transform: str
    smearing_factors: list[float] = field(default_factory=list)
    partialling: str = "robinson"
    effective_cutoff_days: float | None = None


def _robinson_time_coefficients(
    folds_data: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    *,
    ridge_alpha: float,
    pen_diag: np.ndarray,
    seed: int,
    n_jobs: int = -1,
) -> np.ndarray:
    """Time-basis coefficients of ``y = Phi(t) theta + g(W) + e`` by Robinson (1988) partialling.

    ``y`` and every column of ``Phi`` are residualised on the meteorology ``W``.
    The fit is cross-fitted, with one multi-output ExtraTrees per fold. ``theta``
    is the ridge regression of residual on residual. It is identified only by
    variation in time unexplained by weather. Identification requires a
    full-rank residual design. Positive ridge shrinks the fitted slopes.

    ``folds_data`` holds, per fold, ``(W_tr, T_tr, W_te, T_te, te_rows)`` with
    ``T = [y, Phi]``.
    """
    from sklearn.ensemble import ExtraTreesRegressor

    n_rows = sum(len(f[4]) for f in folds_data)
    resid = np.full((n_rows, folds_data[0][1].shape[1]), np.nan)
    for W_tr, T_tr, W_te, T_te, rows in folds_data:
        et = ExtraTreesRegressor(
            n_estimators=100, min_samples_leaf=20, n_jobs=n_jobs, random_state=int(seed)
        )
        resid[rows] = T_te - et.fit(W_tr, T_tr).predict(W_te)
    ok = np.all(np.isfinite(resid), axis=1)
    ry, rp = resid[ok, 0], resid[ok, 1:]
    if ridge_alpha == 0:
        return np.linalg.lstsq(rp, ry, rcond=None)[0]
    return np.linalg.solve(rp.T @ rp + np.diag(ridge_alpha * len(ry) / 100.0 * pen_diag), rp.T @ ry)


def _numeric_matrix(
    frame: pd.DataFrame, cols: Sequence[str], *, training: pd.DataFrame | None = None
) -> np.ndarray:
    """Fit category codes and missing-value replacements on the training rows only."""
    fit = frame if training is None else training
    out = []
    for c in cols:
        ref = pd.to_numeric(fit[c], errors="coerce").to_numpy(dtype=float)
        if np.isfinite(ref).any():
            arr = pd.to_numeric(frame[c], errors="coerce").to_numpy(dtype=float)
        else:
            levels = pd.Index(fit[c].dropna().unique())
            ref = pd.Categorical(fit[c], categories=levels).codes.astype(float)
            arr = pd.Categorical(frame[c], categories=levels).codes.astype(float)
            ref[ref < 0] = np.nan
            arr[arr < 0] = np.nan
        finite = ref[np.isfinite(ref)]
        out.append(np.where(np.isfinite(arr), arr, np.median(finite) if finite.size else 0.0))
    return np.column_stack(out) if out else np.empty((len(frame), 0))


def _nuisance_splits(
    dates: pd.DatetimeIndex, n_splits: int, embargo: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Interleave time blocks, buffering whole timestamp groups even with duplicates."""
    unique = dates.unique().sort_values()
    if len(unique) < 2:
        return []
    groups = unique.get_indexer(dates)
    span = (unique[-1] - unique[0]).total_seconds()
    width = min(14 * 86400.0, max(span / (2 * n_splits), 3600.0))
    blocks = ((unique - unique[0]).total_seconds().to_numpy() // width).astype(int)
    # A short or sparse record may require contiguous folds to respect the buffer.
    for labels in (blocks % n_splits, np.arange(len(unique)) * n_splits // len(unique)):
        splits = []
        grid = np.arange(len(unique))
        for label in np.unique(labels):
            test = labels == label
            prefix = np.r_[0, test.cumsum()]
            train = (
                prefix[np.minimum(grid + embargo + 1, len(grid))]
                == prefix[np.maximum(grid - embargo, 0)]
            )
            if not train.any():
                break
            splits.append((np.flatnonzero(train[groups]), np.flatnonzero(test[groups])))
        else:
            if len(splits) >= 2:
                return splits
    return []


def _prepare_cv_base(
    df: pd.DataFrame,
    target: str,
    cov_list: list[str],
    check_covs: list[str],
    resample_df: pd.DataFrame | None,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    df_base = prepare_data(
        df,
        target=target,
        covariates=cov_list,
        dropna=True,
        split_method="ts",
        train_fraction=1.0,
        seed=seed,
        impute="none",
    ).drop(columns=["set"])
    if missing := [c for c in check_covs if c not in df_base.columns]:
        raise ConfigError(f"Covariate column(s) {missing} not found after date-feature generation.")
    ext_pool: pd.DataFrame | None = None
    if resample_df is not None:
        ext_pool = process_date(resample_df.copy())
        if any(v in check_covs and v not in ext_pool.columns for v in _TIME_VARS_EXACT):
            ext_pool = add_date_variables(ext_pool)
    return df_base, ext_pool


def _prepare_cv_fold(
    df_base: pd.DataFrame,
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    *,
    impute: str,
    max_gap: int | None,
    circular_cols: Sequence[str] | None,
    ext_pool: pd.DataFrame | None,
    log_transform: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df_fold = df_base.copy()
    labels = np.full(len(df_fold), "embargo", dtype=object)
    labels[tr_idx], labels[te_idx] = "training", "testing"
    df_fold["set"] = labels
    df_fold = impute_values(
        df_fold,
        dropna=False,
        strategy="train_median" if impute == "median" else impute,
        max_gap=max_gap,
        circular_cols=circular_cols,
    )
    df_tr, df_te = df_fold.iloc[tr_idx].copy(), df_fold.iloc[te_idx].copy()
    pool_k = df_fold.drop(columns=["set"]) if ext_pool is None else ext_pool
    if log_transform:
        df_tr, df_te = log1p_target(df_tr, "value"), log1p_target(df_te, "value")
        if ext_pool is None and "value" in pool_k.columns:
            pool_k = log1p_target(pool_k, "value")
    return df_tr, df_te, pool_k


def _fold_stat_row(
    y_fact: np.ndarray,
    y_obs: np.ndarray,
    fold: str | int,
    n_train: int,
    n_test: int,
    test_start: Any,
    test_end: Any,
) -> pd.DataFrame:
    row = _stats_from_arrays(y_fact, y_obs, _DEFAULT_STATS)
    row["fold"], row["n_train"], row["n_test"], row["test_start"], row["test_end"] = (
        str(fold),
        int(n_train),
        int(n_test),
        test_start,
        test_end,
    )
    return row


def _finalize_oof_metrics(
    fold_frames: list[pd.DataFrame],
    fold_stats: list[pd.DataFrame],
    oof_obs_all: list[np.ndarray],
    oof_fact_all: list[np.ndarray],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    out_df = pd.concat(fold_frames, axis=0).sort_index()
    out_df.index.name = "date"
    obs_cat, fact_cat = (
        (np.concatenate(oof_obs_all) if oof_obs_all else np.array([])),
        (np.concatenate(oof_fact_all) if oof_fact_all else np.array([])),
    )
    all_row = _fold_stat_row(
        fact_cat,
        obs_cat,
        "all",
        sum(int(r["n_train"].iloc[0]) for r in fold_stats),
        len(obs_cat),
        out_df.index.min(),
        out_df.index.max(),
    )
    oof_metrics = pd.concat([*fold_stats, all_row], ignore_index=True)
    meta = ["fold", "n_train", "n_test", "test_start", "test_end"]
    return out_df, oof_metrics[meta + [c for c in oof_metrics.columns if c not in meta]]


def crossfit_normalise(
    df: pd.DataFrame,
    target: str = "value",
    *,
    covariates: list[str],
    variables_resample: list[str] | None = None,
    backend: str = "lightgbm",
    model_config: dict[str, Any] | None = None,
    n_splits: int = 5,
    embargo: int = _CROSSFIT_DEFAULT_EMBARGO,
    paired: bool | str = "log_ratio",
    paired_floor: float = 1e-6,
    n_samples: int = 300,
    log_transform: bool = False,
    back_transform: str = "geometric",
    stratify_by: str | Sequence[str] | None = None,
    conditional_k: int | None = None,
    conditional_cols: str | Sequence[str] | None = None,
    conditional_on: Mapping[str, Any] | None = None,
    resample_pools: Mapping[str, pd.DataFrame] | None = None,
    resample_df: pd.DataFrame | None = None,
    return_quantiles: Sequence[float] | None = None,
    return_mc_se: bool = False,
    return_discretisation_band: bool = False,
    sampling: str = "iid",
    block_hours: int | None = None,
    control_variates: bool = False,
    block_mode: str = "independent",
    method: str = "auto",
    n_strata: int = 160,
    n_anchors: int = 24,
    seed: int = DEFAULT_SEED,
    n_cores: int | None = None,
    memory_save: bool = False,
    cache: str | Path | None = None,
    impute: str = "train_median",
    max_gap: int | None = 6,
    circular_cols: Sequence[str] | None = None,
    verbose: bool = False,
) -> CrossFitNormaliseResult:
    """Temporally blocked, embargoed out-of-fold meteorological normalisation."""
    from ..model.train import train_model
    from ..utils.cv import blocked_time_cv

    if not covariates:
        raise ValueError("`covariates` must be a non-empty list.")
    cov_list = list(covariates)
    paired_mode_resolved = _resolve_paired_mode(paired, log_transform=log_transform) or "none"
    df_base, ext_pool = _prepare_cv_base(df, target, cov_list, cov_list, resample_df, seed)

    n_cores_eff = resolve_workers(n_cores)
    fold_frames, fold_stats, fold_models, smearing_factors, oof_obs_all, oof_fact_all = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    folds = list(blocked_time_cv(df_base, n_splits=n_splits, embargo=embargo, date_col="date"))
    for k, (tr_idx, te_idx) in enumerate(folds):
        df_tr, df_te, pool_k = _prepare_cv_fold(
            df_base,
            tr_idx,
            te_idx,
            impute=impute,
            max_gap=max_gap,
            circular_cols=circular_cols,
            ext_pool=ext_pool,
            log_transform=log_transform,
        )
        model_k = train_model(
            df=df_tr,
            target="value",
            backend=backend,
            covariates=cov_list,
            model_config=model_config,
            seed=int(seed) + k,
            verbose=bool(verbose and k == 0),
            n_cores=n_cores,
            cache=cache,
        )
        fold_models.append(model_k)
        phi_k = (
            compute_duan_smearing(
                df_tr["value"], ml_predict(model_k, df_tr, num_threads=n_cores_eff)
            )
            if (log_transform and back_transform == "smearing")
            else 1.0
        )
        smearing_factors.append(float(phi_k))

        norm_k = normalise(
            df_te,
            model_k,
            covariates=cov_list,
            variables_resample=variables_resample,
            n_samples=n_samples,
            aggregate=True,
            seed=int(seed),
            n_cores=n_cores,
            resample_df=pool_k,
            resample_pools=resample_pools,
            conditional_on=conditional_on,
            stratify_by=stratify_by,
            conditional_k=conditional_k,
            conditional_cols=conditional_cols,
            return_quantiles=return_quantiles,
            return_mc_se=return_mc_se,
            return_discretisation_band=return_discretisation_band,
            log_transform=log_transform,
            back_transform=back_transform,
            smearing_factor=phi_k if (log_transform and back_transform == "smearing") else None,
            paired=paired,
            paired_floor=paired_floor,
            sampling=sampling,
            block_hours=block_hours,
            control_variates=control_variates,
            block_mode=block_mode,
            method=method,
            n_strata=n_strata,
            n_anchors=n_anchors,
            memory_save=memory_save,
            cache=cache,
            verbose=False,
        )
        norm_k["fold"] = int(k)
        fold_frames.append(norm_k)
        if "factual" in norm_k.columns:
            y_fact, y_obs = (
                norm_k["factual"].to_numpy(dtype=float),
                norm_k["observed"].to_numpy(dtype=float),
            )
        else:
            raw_pred = ml_predict(model_k, df_te, num_threads=n_cores_eff)
            y_fact = (
                _back_transform_values(
                    raw_pred, smearing_factor=phi_k if back_transform == "smearing" else 1.0
                )
                if log_transform
                else raw_pred
            )
            y_obs = (
                np.expm1(df_te["value"].to_numpy(dtype=float))
                if log_transform
                else df_te["value"].to_numpy(dtype=float)
            )
        oof_obs_all.append(y_obs)
        oof_fact_all.append(y_fact)
        fold_stats.append(
            _fold_stat_row(
                y_fact,
                y_obs,
                k,
                len(df_tr),
                len(df_te),
                df_te["date"].iloc[0],
                df_te["date"].iloc[-1],
            )
        )

    out_df, oof_metrics = _finalize_oof_metrics(fold_frames, fold_stats, oof_obs_all, oof_fact_all)
    return CrossFitNormaliseResult(
        normalised=out_df,
        oof_metrics=oof_metrics,
        fold_models=fold_models,
        n_splits=len(folds),
        embargo=int(embargo),
        paired_mode=paired_mode_resolved,
        log_transform=bool(log_transform),
        back_transform=str(back_transform),
        smearing_factors=smearing_factors,
    )


def _build_dml_basis(
    dates: pd.DatetimeIndex,
    *,
    t0: pd.Timestamp,
    span_seconds: float,
    cutoff_days: float,
    n_harmonics: int | None,
) -> tuple[np.ndarray, int]:
    span_s = max(float(span_seconds), 3600.0)
    span_days = span_s / 86400.0
    if n_harmonics is not None:
        k_harm = max(1, int(n_harmonics))
    else:
        k_ideal = max(1, int(round(2.0 * span_days / max(float(cutoff_days), 1.0))))
        k_cap = max(1, min(512, max(1, len(dates) // 8)))
        k_harm = min(k_cap, k_ideal)
        if k_ideal > k_harm:
            eff_cutoff = 2.0 * span_days / float(k_harm)
            warnings.warn(
                f"dml_normalise: harmonic count capped at {k_harm} (requested cutoff_days={cutoff_days:g} "
                f"implies {k_ideal}); effective cutoff is {eff_cutoff:.2f} days. Pass `n_harmonics` "
                "explicitly to override.",
                RuntimeWarning,
                stacklevel=3,
            )
    u_t = (dates - t0).total_seconds().to_numpy(dtype=np.float64) / span_s
    return np.column_stack([np.cos(np.pi * float(k) * u_t) for k in range(1, k_harm + 1)]), k_harm


def dml_normalise(
    df: pd.DataFrame,
    target: str = "value",
    *,
    covariates: list[str],
    variables_resample: list[str] | None = None,
    backend: str = "lightgbm",
    model_config: dict[str, Any] | None = None,
    cutoff_days: float = 30.0,
    n_harmonics: int | None = None,
    ridge_alpha: float = 10.0,
    partialling: str = "robinson",
    n_splits: int = 5,
    embargo: int = _CROSSFIT_DEFAULT_EMBARGO,
    paired: bool | str = "log_ratio",
    paired_floor: float = 1e-6,
    n_samples: int = 300,
    log_transform: bool = False,
    back_transform: str = "geometric",
    stratify_by: str | Sequence[str] | None = None,
    conditional_k: int | None = None,
    conditional_cols: str | Sequence[str] | None = None,
    conditional_on: Mapping[str, Any] | None = None,
    resample_pools: Mapping[str, pd.DataFrame] | None = None,
    resample_df: pd.DataFrame | None = None,
    return_quantiles: Sequence[float] | None = None,
    return_mc_se: bool = False,
    return_discretisation_band: bool = False,
    sampling: str = "iid",
    control_variates: bool = False,
    block_hours: int | None = None,
    block_mode: str = "independent",
    method: str = "auto",
    n_strata: int = 160,
    n_anchors: int = 24,
    seed: int = DEFAULT_SEED,
    n_cores: int | None = None,
    memory_save: bool = False,
    cache: str | Path | None = None,
    impute: str = "train_median",
    max_gap: int | None = 6,
    circular_cols: Sequence[str] | None = None,
    compute_oof_metrics: bool = True,
    verbose: bool = False,
) -> DMLNormaliseResult:
    """Orthogonal partially linear Double-ML meteorological normalisation.

    The model is ``y = m(t) + g(W) + e``. Here ``m`` is a smooth function of
    time: a cosine basis that passes variation slower than ``cutoff_days``.
    ``g`` is the backend's fit of the meteorology. The normalised series is
    ``m(t) + E_W'[g(W')]``.

    ``partialling`` decides how ``m`` is separated from ``g``:

    * ``"robinson"`` (the default) residualises both ``y`` and the time basis on
      the weather, cross-fitted, and regresses residual on residual (Robinson
      1988). The time term is then identified only by what the weather cannot
      predict, subject to overlap, nuisance error and regularisation.
    * ``"time"`` is the former single pass. It fits ``m`` to ``y`` on time
      alone, so ``m`` absorbs the seasonal mean of the weather effect, and the
      final refit of ``m`` on ``y - g`` keeps it there.

    OOF scores use separately nested training-only nuisance and weather fits
    when ``compute_oof_metrics=True`` (the default). Repeated Monte Carlo loops
    that discard ``oof_metrics`` (such as :func:`simex_deweather` or bootstrap
    sensitivity checks) can pass ``compute_oof_metrics=False`` to skip those
    nested diagnostic refits without altering ``normalised`` by a single bit.
    The reported reconstruction uses a full-record trend. Ridge regularisation
    targets a smoothed coefficient and does not provide inferential guarantees.
    """
    from ..model.train import train_model
    from ..utils.cv import blocked_time_cv

    if not covariates:
        raise ConfigError("`covariates` must be a non-empty list.")
    if float(cutoff_days) <= 0.0:
        raise ConfigError(f"`cutoff_days` must be positive, got {cutoff_days!r}.")
    if float(ridge_alpha) < 0.0:
        raise ConfigError(f"`ridge_alpha` must be non-negative, got {ridge_alpha!r}.")
    if partialling not in ("robinson", "time"):
        raise ConfigError(f"`partialling` must be 'robinson' or 'time', got {partialling!r}.")

    cov_list = list(covariates)
    tree_covs = [c for c in cov_list if c not in _DML_SLOW_TIME_COVARIATES]
    if not tree_covs:
        raise ConfigError(
            "dml_normalise requires at least one meteorological or cyclical covariate besides the slow time covariates ('date_unix', 'year', 'day_julian')."
        )
    paired_mode_resolved = _resolve_paired_mode(paired, log_transform=log_transform) or "none"
    df_base, ext_pool = _prepare_cv_base(df, target, cov_list, tree_covs, resample_df, seed)
    all_dates = pd.DatetimeIndex(df_base["date"])
    t0 = all_dates.min()
    span_seconds = float((all_dates.max() - t0).total_seconds())
    span_days = span_seconds / 86400.0
    # On <= 1.5-year records where the slow cosine basis already covers annual seasonality
    # (cutoff_days <= 90), annual calendar covariates (dayofyear, month, doy_sin/cos) are
    # nearly 1-to-1 with t and collinear with Phi(t).
    if span_days <= 540.0 and float(cutoff_days) <= 90.0:
        non_annual_tree = [c for c in tree_covs if c not in _DML_ANNUAL_CALENDAR_COVARIATES]
        if non_annual_tree:
            tree_covs = non_annual_tree
    res_vars = (
        [c for c in variables_resample if c in tree_covs]
        if variables_resample is not None
        else [c for c in tree_covs if not _is_time_feature(c)]
    )
    # Stage-1 Robinson nuisance models E[y | W] and E[Phi(t) | W] must not include annual
    # calendar variables that deterministically encode the seasonal phase of Phi(t).
    robinson_covs = [c for c in tree_covs if c not in _DML_ANNUAL_CALENDAR_COVARIATES]
    if partialling == "robinson" and not robinson_covs:
        raise ConfigError("Robinson partialling needs at least one non-annual covariate.")

    phi_all, k_harm_used = _build_dml_basis(
        all_dates,
        t0=t0,
        span_seconds=span_seconds,
        cutoff_days=float(cutoff_days),
        n_harmonics=n_harmonics,
    )
    pen_diag = np.array(
        [(float(k) / float(k_harm_used)) ** 2 for k in range(1, k_harm_used + 1)], dtype=np.float64
    )
    n_cores_eff = resolve_workers(n_cores)
    fold_models, smearing_factors, fold_payloads = [], [], []
    folds = list(blocked_time_cv(df_base, n_splits=n_splits, embargo=embargo, date_col="date"))

    def fit_robinson(rows: np.ndarray) -> np.ndarray | None:
        # Construct every nuisance fit inside this subset, including imputation.
        base = df_base.iloc[rows].reset_index(drop=True)
        splits = _nuisance_splits(pd.DatetimeIndex(base["date"]), int(n_splits), int(embargo))
        if not splits:
            warnings.warn(
                "Insufficient timestamps for Robinson cross-fitting with the requested embargo; using a time-only trend for this fit.",
                RuntimeWarning,
                stacklevel=2,
            )
            return None
        data = []
        for tr, te in splits:
            train, test, _ = _prepare_cv_fold(
                base,
                tr,
                te,
                impute=impute,
                max_gap=max_gap,
                circular_cols=circular_cols,
                ext_pool=None,
                log_transform=log_transform,
            )
            data.append(
                (
                    _numeric_matrix(train, robinson_covs),
                    np.column_stack([train["value"], phi_all[rows[tr]]]),
                    _numeric_matrix(test, robinson_covs, training=train),
                    np.column_stack([test["value"], phi_all[rows[te]]]),
                    te,
                )
            )
        return _robinson_time_coefficients(
            data, ridge_alpha=ridge_alpha, pen_diag=pen_diag, seed=seed, n_jobs=n_cores_eff
        )

    theta_rob = fit_robinson(np.arange(len(df_base))) if partialling == "robinson" else None
    if theta_rob is None:
        partialling = "time"

    def time_trend(phi_tr: np.ndarray, y_tr: np.ndarray) -> np.ndarray:
        if ridge_alpha == 0:
            return phi_tr @ np.linalg.lstsq(phi_tr, y_tr - y_tr.mean(), rcond=None)[0]
        return phi_tr @ np.linalg.solve(
            phi_tr.T @ phi_tr + np.diag(ridge_alpha * len(y_tr) * pen_diag),
            phi_tr.T @ (y_tr - y_tr.mean()),
        )

    def fit_weather(
        frame: pd.DataFrame, residual: np.ndarray, fold: int
    ) -> tuple[Any, float, np.ndarray]:
        shift = max(4.0, 2.5 - float(np.nanmin(residual))) if log_transform else 0.0
        shifted = frame.assign(value=residual + shift)
        fitted = train_model(
            df=shifted,
            target="value",
            backend=backend,
            covariates=tree_covs,
            model_config=model_config,
            seed=int(seed) + fold,
            verbose=bool(verbose and fold == 0),
            n_cores=n_cores,
            cache=cache,
        )
        return (
            fitted,
            shift,
            np.asarray(ml_predict(fitted, shifted, num_threads=n_cores_eff), dtype=float) - shift,
        )

    for k, (tr_idx, te_idx) in enumerate(folds):
        df_tr, df_te, pool_k = _prepare_cv_fold(
            df_base,
            tr_idx,
            te_idx,
            impute=impute,
            max_gap=max_gap,
            circular_cols=circular_cols,
            ext_pool=ext_pool,
            log_transform=log_transform,
        )
        y_tr, y_te = (
            df_tr["value"].to_numpy(dtype=np.float64),
            df_te["value"].to_numpy(dtype=np.float64),
        )
        phi_tr = phi_all[tr_idx] - phi_all[tr_idx].mean(axis=0, keepdims=True)

        # Full-record coefficients are for retrospective reconstruction only.
        m_tr_zero = (
            phi_all[tr_idx] @ theta_rob if theta_rob is not None else time_trend(phi_tr, y_tr)
        )
        model_k, g_log_shift, g_tr_pred = fit_weather(df_tr, y_tr - m_tr_zero, k)
        fold_models.append(model_k)
        g_fact = np.asarray(ml_predict(model_k, df_te, num_threads=n_cores_eff)) - g_log_shift
        smear = log_transform and back_transform == "smearing"
        phi_smear = compute_duan_smearing(y_tr, m_tr_zero + g_tr_pred) if smear else 1.0
        smearing_factors.append(float(phi_smear))

        # No full-record slope, shift, weather tree or smearing factor in scoring.
        oof_g_tr, oof_g_te, oof_smear = g_tr_pred, g_fact, phi_smear
        inner = None
        if compute_oof_metrics and theta_rob is not None:
            inner = fit_robinson(tr_idx)
            inner_trend = phi_all[tr_idx] @ inner if inner is not None else time_trend(phi_tr, y_tr)
            inner_model, inner_shift, oof_g_tr = fit_weather(df_tr, y_tr - inner_trend, k)
            oof_g_te = (
                np.asarray(ml_predict(inner_model, df_te, num_threads=n_cores_eff)) - inner_shift
            )
            oof_smear = compute_duan_smearing(y_tr, inner_trend + oof_g_tr) if smear else 1.0
        if not compute_oof_metrics:
            oof_work = np.full(len(te_idx), np.nan, dtype=np.float64)
        elif inner is not None:
            intercept = np.mean(y_tr - oof_g_tr - phi_all[tr_idx] @ inner)
            oof_work = intercept + phi_all[te_idx] @ inner + oof_g_te
        else:
            aug = np.column_stack([np.ones(len(tr_idx)), phi_all[tr_idx]])
            coef = (
                np.linalg.lstsq(aug, y_tr - oof_g_tr, rcond=None)[0]
                if ridge_alpha == 0
                else np.linalg.solve(
                    aug.T @ aug + np.diag(np.r_[0.0, ridge_alpha * len(tr_idx) / 100.0 * pen_diag]),
                    aug.T @ (y_tr - oof_g_tr),
                )
            )
            oof_work = coef[0] + phi_all[te_idx] @ coef[1:] + oof_g_te
        df_te_res = df_te.copy()
        df_te_res["value"] = 0.0
        g_norm_df = normalise(
            df_te_res,
            model_k,
            covariates=tree_covs,
            variables_resample=res_vars,
            n_samples=n_samples,
            aggregate=True,
            seed=int(seed),
            n_cores=n_cores,
            resample_df=pool_k,
            resample_pools=resample_pools,
            conditional_on=conditional_on,
            stratify_by=stratify_by,
            conditional_k=conditional_k,
            conditional_cols=conditional_cols,
            return_quantiles=return_quantiles,
            return_mc_se=return_mc_se,
            return_discretisation_band=return_discretisation_band,
            log_transform=bool(log_transform),
            back_transform="arithmetic" if back_transform == "smearing" else str(back_transform),
            paired=False,
            sampling=sampling,
            control_variates=control_variates,
            block_hours=block_hours,
            block_mode=block_mode,
            method=method,
            n_strata=n_strata,
            n_anchors=n_anchors,
            memory_save=memory_save,
            cache=cache,
            verbose=False,
        )
        te_dates = pd.Index(df_te["date"].to_numpy(), name="date")
        fold_payloads.append(
            {
                "fold": int(k),
                "index": g_norm_df.index,
                "g_norm_df": g_norm_df,
                "g_norm": g_norm_df["normalised"].to_numpy(dtype=np.float64),
                "g_fact": pd.Series(g_fact, index=te_dates)
                .groupby(level=0)
                .mean()
                .reindex(g_norm_df.index)
                .to_numpy(dtype=np.float64),
                "obs": pd.Series(y_te, index=te_dates)
                .groupby(level=0)
                .mean()
                .reindex(g_norm_df.index)
                .to_numpy(dtype=np.float64),
                "phi_te": pd.DataFrame(phi_all[te_idx], index=te_dates)
                .groupby(level=0)
                .mean()
                .reindex(g_norm_df.index)
                .to_numpy(dtype=np.float64),
                "phi_smear": float(phi_smear),
                "shift": g_log_shift,
                "oof": (
                    np.full(len(g_norm_df), np.nan, dtype=np.float64)
                    if not compute_oof_metrics
                    else _by_date(
                        oof_work,
                        te_dates.to_numpy(),
                        log_scale=log_transform,
                        geometric=back_transform == "geometric",
                        smearing_factor=oof_smear,
                    )
                    .reindex(g_norm_df.index)
                    .to_numpy()
                ),
                "observed": _by_date(
                    y_te,
                    te_dates.to_numpy(),
                    log_scale=log_transform,
                    geometric=back_transform == "geometric",
                )
                .reindex(g_norm_df.index)
                .to_numpy(),
                "g_fact_raw": g_fact,
                "dates": te_dates,
                "n_train": int(len(df_tr)),
                "n_test": int(len(df_te)),
                "test_start": df_te["date"].iloc[0],
                "test_end": df_te["date"].iloc[-1],
            }
        )

    res_all = np.concatenate([p["obs"] for p in fold_payloads]) - np.concatenate(
        [p["g_fact"] for p in fold_payloads]
    )
    phi_full = np.column_stack(
        [np.ones(len(res_all), dtype=np.float64), np.vstack([p["phi_te"] for p in fold_payloads])]
    )
    if theta_rob is not None:
        # Keep the partialled time coefficients: refitting them on y - g would
        # hand the time term back whatever seasonal weather g missed. Only the
        # level is matched to the out-of-fold residual.
        theta_full = np.r_[float(np.mean(res_all - phi_full[:, 1:] @ theta_rob)), theta_rob]
    else:
        theta_full = (
            np.linalg.lstsq(phi_full, res_all, rcond=None)[0]
            if ridge_alpha == 0
            else np.linalg.solve(
                phi_full.T @ phi_full
                + np.diag([0.0, *(float(ridge_alpha) * (max(len(res_all), 1) / 100.0) * pen_diag)]),
                phi_full.T @ res_all,
            )
        )

    fold_frames, fold_stats, oof_obs_all, oof_fact_all = [], [], [], []
    for p in fold_payloads:
        phi_te_aug = np.column_stack([np.ones(len(p["index"]), dtype=np.float64), p["phi_te"]])
        m_te = phi_te_aug @ theta_full
        m_norm = m_te - p["shift"]
        g_norm, g_norm_df = p["g_norm"], p["g_norm_df"]
        smear_use = p["phi_smear"]
        obs_orig, fact_oof_orig = p["observed"], p["oof"]
        row_m = pd.Series(m_te, index=p["index"]).reindex(p["dates"]).to_numpy()
        fact_orig = (
            _by_date(
                row_m + p["g_fact_raw"],
                p["dates"].to_numpy(),
                log_scale=log_transform,
                geometric=back_transform == "geometric",
                smearing_factor=smear_use,
            )
            .reindex(p["index"])
            .to_numpy()
        )
        norm_orig = (
            _back_transform_values(m_norm + np.log1p(g_norm), smearing_factor=smear_use)
            if log_transform
            else m_te + g_norm
        )
        fold_out = pd.DataFrame({"observed": obs_orig, "normalised": norm_orig}, index=p["index"])
        slope = (
            np.where(
                smear_use * np.exp(m_norm) * (1.0 + g_norm) >= 1.0, smear_use * np.exp(m_norm), 0.0
            )
            if log_transform
            else np.ones_like(g_norm)
        )
        if return_mc_se and "mc_se" in g_norm_df.columns:
            mc_se_raw = g_norm_df["mc_se"].to_numpy(dtype=np.float64)
            fold_out["mc_se"] = slope * mc_se_raw
        if return_discretisation_band and "discretisation_band" in g_norm_df.columns:
            band_raw = g_norm_df["discretisation_band"].to_numpy(dtype=np.float64)
            fold_out["discretisation_band"] = slope * band_raw
        if return_quantiles:
            for q_col in _quantile_column_names(sorted({float(q) for q in return_quantiles})):
                if q_col in g_norm_df.columns:
                    q_res = g_norm_df[q_col].to_numpy(dtype=np.float64)
                    fold_out[q_col] = (
                        _geom_back(m_norm + np.log1p(q_res)) if log_transform else (m_te + q_res)
                    )
        if paired is not False and paired is not None:
            fold_out["factual"], fold_out["weather_effect"] = fact_orig, fact_orig - norm_orig
            fold_out["paired"] = _compute_paired_series(
                obs_orig, fact_orig, norm_orig, mode=paired_mode_resolved, floor=float(paired_floor)
            )
        fold_out["fold"] = int(p["fold"])
        fold_frames.append(fold_out)
        oof_obs_all.append(obs_orig)
        oof_fact_all.append(fact_oof_orig)
        fold_stats.append(
            _fold_stat_row(
                fact_oof_orig,
                obs_orig,
                p["fold"],
                p["n_train"],
                p["n_test"],
                p["test_start"],
                p["test_end"],
            )
        )

    out_df, oof_metrics = _finalize_oof_metrics(fold_frames, fold_stats, oof_obs_all, oof_fact_all)
    return DMLNormaliseResult(
        normalised=out_df,
        oof_metrics=oof_metrics,
        fold_models=fold_models,
        cutoff_days=float(cutoff_days),
        n_harmonics=k_harm_used,
        effective_cutoff_days=2 * max(span_days, 1 / 24) / k_harm_used,
        n_splits=len(folds),
        embargo=int(embargo),
        paired_mode=paired_mode_resolved,
        log_transform=bool(log_transform),
        back_transform=str(back_transform),
        smearing_factors=smearing_factors,
        partialling=partialling,
    )
