"""Empirical weather-pool filtering, k-NN manifold construction, and resampling operators."""

from __future__ import annotations

import warnings
import zlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..core.exceptions import ConfigError, DataError
from ..utils.logging import get_logger
from ..utils.prepare import check_data, process_date
from ._normalise_shared import _back_transform_values, _is_time_feature

log = get_logger(__name__)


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


def _drop_unseen_gaps(
    pool: pd.DataFrame, cols: Sequence[str], df: pd.DataFrame, *, replace: bool, label: str
) -> pd.DataFrame:
    """Drop pool rows that lack a drawn variable which ``df`` always has.

    A model fitted to a complete (or imputed) variable never learnt what a missing one
    means: a tree sends it down a default branch, which is not the effect of any weather.
    Where ``df`` has gaps of its own the model has met them, and the rows stay.
    """
    complete = [c for c in cols if c in pool.columns and c in df.columns and not df[c].isna().any()]
    lacking = pool[complete].isna().any(axis=1).to_numpy(dtype=bool)
    n_lacking = int(lacking.sum())
    if n_lacking == 0:
        return pool
    if n_lacking == len(pool):
        raise DataError(f"no row of {label} has all of the resampled variables {complete}.")
    if not replace and len(pool) - n_lacking < len(df) <= len(pool):
        warnings.warn(
            f"{n_lacking} of {len(pool)} rows of {label} lack weather that `df` always has, and "
            "`replace=False` needs them; use replace=True to leave them out.",
            UserWarning,
            stacklevel=4,
        )
        return pool
    log.warning(
        "%d of %d rows of %s lack a resampled variable and are not drawn.",
        n_lacking,
        len(pool),
        label,
    )
    return pool.loc[~lacking]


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
    replace: bool = True,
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
    names = {zlib.crc32(str(k).encode("utf-8")) or 1: k for k in (resample_pools or {})}
    kept: dict[Any, pd.DataFrame] = {}
    for i, (stream, cols, pool) in enumerate(draws):
        if stream == 0 and resample_df is None:
            continue  # the record itself
        label = f"resample_pools[{names[stream]!r}]" if stream else "`resample_df`"
        pool = _drop_unseen_gaps(pool, cols, df_checked, replace=replace, label=label)
        draws[i] = (stream, cols, pool)
        if stream:
            kept[names[stream]] = pool
        else:
            res_df = base_strata_source = pool
    pool_strata_map: dict[int, np.ndarray] = {}
    if strat_cols:
        pool_strata_map[0] = _extract_strata(base_strata_source, strat_cols, label="resample_df")
        for name, pool in (resample_pools or {}).items():
            if isinstance(pool, pd.DataFrame):
                pool_strata_map[zlib.crc32(str(name).encode("utf-8")) or 1] = _extract_strata(
                    kept.get(name, pool), strat_cols, label=f"resample_pools[{name!r}]"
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


def _spread_knn_ties(z_df: np.ndarray, z_pool: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Make equidistant pool rows equally likely to be a query's neighbours.

    Matching on a discrete column (hour, month, weekday) leaves far more than ``k`` pool rows at
    the same distance. An index-ordered search then returns the first ``k`` of them for every
    query, which in a time-sorted pool is the start of the record. Two extra coordinates place
    each row at a random point of a circle too small to reorder distinct distances, so each query
    takes its tied neighbours from its own arc. A pool without repeated rows is left as it is.
    """
    if len(z_pool) == 0 or len(np.unique(z_pool, axis=0)) == len(z_pool):
        return z_df, z_pool
    rng = np.random.default_rng(0)

    def _with_circle(z: np.ndarray) -> np.ndarray:
        angle = rng.uniform(0.0, 2.0 * np.pi, size=len(z))
        return np.column_stack([z, 1e-6 * np.cos(angle), 1e-6 * np.sin(angle)])

    return _with_circle(z_df), _with_circle(z_pool)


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
    z_df, z_pool = _spread_knn_ties(*_standardize_for_knn(df, pool, cols))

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
    n_rows = nbr_idx.shape[0]
    if valid_counts is None:
        k_eff = nbr_idx.shape[1]
        cycle = int(sample_pos) // k_eff
        return nbr_idx[
            np.arange(n_rows),
            _balanced_cycle_pick(
                k_eff,
                n_rows,
                sample_pos,
                [base_seed, stream, cycle, 1341],
                ("knn", stream, cycle, k_eff, n_rows),
                cycle_cache,
            ),
        ]
    out = np.empty(n_rows, dtype=np.int64)
    for k_val in np.unique(valid_counts):
        k_int, pos = int(k_val), np.flatnonzero(valid_counts == int(k_val))
        cycle = int(sample_pos) // k_int
        out[pos] = nbr_idx[
            pos,
            _balanced_cycle_pick(
                k_int,
                len(pos),
                sample_pos,
                [base_seed, stream, k_int, cycle, 1342],
                ("knn_var", stream, k_int, cycle, len(pos)),
                cycle_cache,
            ),
        ]
    return out


def _draw_sample_indices(
    stream: int,
    seed: int,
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
    if block_hours is not None and int(block_hours) > 1:
        b_len = int(block_hours)
        if sampling == "balanced":
            if block_mode == "markov":
                raise ConfigError("Balanced cycles cannot use changing Markov bridge candidates.")
            n_starts = max(1, n_pool)
            n_blocks = (n_rows + b_len - 1) // b_len
            if knn_spec is not None:
                starts = _draw_rows_knn_balanced(
                    stream,
                    base_seed,
                    sample_pos,
                    knn_spec[0][::b_len],
                    None if knn_spec[1] is None else knn_spec[1][::b_len],
                    cycle_cache=cycle_cache,
                )
            elif df_strata is not None and p_strata is not None:
                starts = _draw_rows_stratified_balanced(
                    stream,
                    base_seed,
                    sample_pos,
                    df_strata[::b_len],
                    p_strata,
                    cycle_cache=cycle_cache,
                )
            else:
                cycle = int(sample_pos) // n_starts
                starts = _balanced_cycle_pick(
                    n_starts,
                    n_blocks,
                    sample_pos,
                    [base_seed, stream, cycle, b_len, 1343],
                    ("block", stream, cycle, n_starts, n_blocks, b_len),
                    cycle_cache,
                )
            return (starts[:, None] + np.arange(b_len, dtype=np.int64)[None, :]).ravel()[
                :n_rows
            ] % max(1, n_pool)
        return _draw_rows_block(
            stream,
            seed,
            n_pool,
            n_rows,
            b_len,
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
            else _draw_rows_knn(stream, seed, knn_spec[0], knn_spec[1])
        )
    if df_strata is not None and p_strata is not None:
        return (
            _draw_rows_stratified_balanced(
                stream, base_seed, sample_pos, df_strata, p_strata, cycle_cache=cycle_cache
            )
            if sampling == "balanced"
            else _draw_rows_stratified(
                stream, seed, df_strata, p_strata, replace, cycle_cache=cycle_cache
            )
        )
    return (
        _draw_rows_balanced(stream, base_seed, sample_pos, n_pool, n_rows, cycle_cache=cycle_cache)
        if sampling == "balanced"
        else _draw_rows(stream, seed, n_pool, n_rows, replace)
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


generate_resampled.__module__ = "normet.analysis.normalise"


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
    predict_fn: Any,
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
    fact_raw = predict_fn(model, df, num_threads=n_cores_eff)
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


def _cycle_factor(widths: np.ndarray, count: int, offset: int = 0) -> np.ndarray:
    """Multiply the usual s/sqrt(B) by the design correction for a cycle slice."""
    m = np.asarray(widths, dtype=float)
    first = np.minimum(count, m - offset % m)
    last = (count - first) % m
    v = (first * (m - first) + last * (m - last)) / (float(count) ** 2 * np.maximum(m - 1, 1.0))
    return np.sqrt((count - 1) * v / np.maximum(1.0 - v, 1e-15))
