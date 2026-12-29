"""Time-series cross-validation splitters and out-of-fold evaluation."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..core import _hooks
from ..core.exceptions import ConfigError
from .logging import get_logger
from .metrics import _DEFAULT_STATS, _stats_from_arrays
from .prepare import compute_duan_smearing, impute_values, log1p_target

log = get_logger(__name__)
__all__ = ["time_series_cv", "blocked_time_cv", "cv_score"]


def _resolve_date_col(df: pd.DataFrame, date_col: str) -> pd.DataFrame:
    work = df
    if date_col not in work.columns:
        if isinstance(work.index, pd.DatetimeIndex):
            work = work.reset_index().rename(columns={work.index.name or "index": date_col})
        else:
            raise ValueError(f"`{date_col}` not found and index is not a DatetimeIndex.")
    if not pd.api.types.is_datetime64_any_dtype(work[date_col]):
        raise ValueError(f"`{date_col}` must be datetime-like.")
    return work


def _ordered_time_groups(dates_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sort positions by timestamp and return ``(sort_pos, group_starts, group_stops)``."""
    sort_pos = np.argsort(dates_arr, kind="stable")
    if sort_pos.size == 0:
        empty = np.empty(0, dtype=np.int64)
        return sort_pos, empty, empty
    sorted_dates = dates_arr[sort_pos]
    change = np.flatnonzero(sorted_dates[1:] != sorted_dates[:-1]) + 1
    starts = np.r_[0, change].astype(np.int64)
    stops = np.r_[change, sort_pos.size].astype(np.int64)
    return sort_pos, starts, stops


def _expand_time_slice(
    sort_pos: np.ndarray, starts: np.ndarray, stops: np.ndarray, u_indices: np.ndarray
) -> np.ndarray:
    if u_indices.size == 0:
        return np.empty(0, dtype=sort_pos.dtype)
    if starts.size == sort_pos.size:
        return sort_pos[u_indices]
    pieces = [sort_pos[int(starts[u]) : int(stops[u])] for u in u_indices]
    return np.concatenate(pieces) if pieces else np.empty(0, dtype=sort_pos.dtype)


def blocked_time_cv(
    df: pd.DataFrame, n_splits: int = 5, *, embargo: int = 0, date_col: str = "date"
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield contiguous blocked K-fold ``(train_idx, test_idx)`` pairs with optional embargo."""
    if int(n_splits) < 2:
        raise ValueError("`n_splits` must be >= 2 for blocked_time_cv.")
    if int(embargo) < 0:
        raise ValueError("`embargo` must be >= 0.")
    work = _resolve_date_col(df, date_col)
    n, k_splits, emb = len(work), int(n_splits), int(embargo)
    sort_pos, starts, stops = _ordered_time_groups(work[date_col].to_numpy())
    n_unique = int(starts.size)
    if n_unique < k_splits:
        raise ValueError(
            f"Need at least n_splits ({k_splits}) unique timestamps (rows={n}); got {n_unique}."
        )
    for blk_u in np.array_split(np.arange(n_unique, dtype=np.int64), k_splits):
        s, e = int(blk_u[0]), int(blk_u[-1]) + 1
        tr_u = np.concatenate(
            [
                np.arange(0, max(0, s - emb), dtype=np.int64),
                np.arange(min(n_unique, e + emb), n_unique, dtype=np.int64),
            ]
        )
        if tr_u.size == 0:
            raise ValueError(
                f"With n_unique={n_unique}, n_splits={k_splits}, embargo={emb}, no room left for training."
            )
        yield (
            _expand_time_slice(sort_pos, starts, stops, tr_u),
            _expand_time_slice(sort_pos, starts, stops, blk_u),
        )


def time_series_cv(
    df: pd.DataFrame,
    n_splits: int = 5,
    *,
    gap: int = 0,
    test_size: int | None = None,
    max_train_size: int | None = None,
    date_col: str = "date",
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield walk-forward ``(train_idx, test_idx)`` positional index pairs in temporal order."""
    if n_splits < 1:
        raise ValueError("`n_splits` must be >= 1.")
    if gap < 0:
        raise ValueError("`gap` must be >= 0.")
    work = _resolve_date_col(df, date_col)
    n = len(work)
    sort_pos, starts, stops = _ordered_time_groups(work[date_col].to_numpy())
    n_unique = int(starts.size)
    if n_unique < n_splits + 1:
        raise ValueError(
            f"Need at least n_splits+1 ({n_splits + 1}) unique timestamps (rows={n}); got {n_unique}."
        )
    if test_size is None:
        test_size = max(1, n_unique // (n_splits + 1))
    if n_unique - n_splits * test_size - gap < 1:
        raise ValueError(
            f"With n_unique={n_unique}, n_splits={n_splits}, test_size={test_size}, gap={gap}, "
            "no room left for training. Reduce n_splits or test_size."
        )
    for test_end in [n_unique - i * test_size for i in range(n_splits)][::-1]:
        test_start = test_end - test_size
        train_end = test_start - gap
        train_start = (
            train_end - max_train_size
            if (max_train_size is not None and train_end > max_train_size)
            else 0
        )
        if train_end - train_start < 1:
            log.warning(
                "Empty train fold (train_end=%d, train_start=%d) — skipping.",
                train_end,
                train_start,
            )
            continue
        yield (
            sort_pos[int(starts[train_start]) : int(stops[train_end - 1])],
            sort_pos[int(starts[test_start]) : int(stops[test_end - 1])],
        )


def cv_score(
    df: pd.DataFrame,
    target: str = "value",
    covariates: list[str] | None = None,
    *,
    backend: str = "flaml",
    strategy: str = "walk_forward",
    n_splits: int = 5,
    gap: int = 0,
    embargo: int = 0,
    test_size: int | None = None,
    max_train_size: int | None = None,
    statistic: list[str] | None = None,
    model_config: dict[str, Any] | None = None,
    impute: str = "none",
    max_gap: int | None = 6,
    circular_cols: Sequence[str] | None = None,
    log_transform: bool = False,
    back_transform: str = "arithmetic",
    include_pooled: bool = False,
    return_oof: bool = False,
    seed: int = 7_654_321,
    n_cores: int | None = None,
    verbose: bool = False,
    date_col: str = "date",
) -> Any:
    """Train and evaluate the configured AutoML backend across temporal CV folds.

    When ``log_transform=True``, ``back_transform="geometric"`` coincides with ``"arithmetic"`` for per-row predictions.
    """
    if not covariates:
        raise ValueError("`covariates` must be a non-empty list.")
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found.")
    strat_norm = str(strategy or "walk_forward").lower()
    if strat_norm not in ("walk_forward", "blocked"):
        raise ValueError(f"`strategy` must be 'walk_forward' or 'blocked', got {strategy!r}.")
    if back_transform not in ("arithmetic", "smearing", "geometric"):
        raise ValueError(
            f"`back_transform` must be 'arithmetic', 'smearing', or 'geometric', got {back_transform!r}."
        )
    stats_keys = statistic or _DEFAULT_STATS

    ml_predict, train_model = _hooks.predict_fn, _hooks.train_fn

    logged_cols = set(df.attrs.get("_normet_log1p_cols", ()))
    work = df.copy()
    if log_transform and target in logged_cols:
        work[target] = np.expm1(pd.to_numeric(work[target], errors="coerce").to_numpy(dtype=float))
        rem = tuple(sorted(logged_cols - {str(target)}))
        if rem:
            work.attrs["_normet_log1p_cols"] = rem
        else:
            work.attrs.pop("_normet_log1p_cols", None)
    if date_col in work.columns and pd.api.types.is_datetime64_any_dtype(work[date_col]):
        work = work.sort_values(date_col).reset_index(drop=True)
    elif isinstance(work.index, pd.DatetimeIndex):
        work = (
            work.reset_index()
            .rename(columns={work.index.name or "index": date_col})
            .sort_values(date_col)
            .reset_index(drop=True)
        )
    else:
        raise ValueError(
            f"`{date_col}` must be present and datetime-like (or use a DatetimeIndex)."
        )

    splitter = (
        blocked_time_cv(
            work, n_splits=n_splits, embargo=embargo if embargo > 0 else gap, date_col=date_col
        )
        if strat_norm == "blocked"
        else time_series_cv(
            work,
            n_splits=n_splits,
            gap=gap,
            test_size=test_size,
            max_train_size=max_train_size,
            date_col=date_col,
        )
    )

    folds: list[pd.DataFrame] = []
    oof_dates, oof_obs, oof_pred, oof_fold = [], [], [], []
    for i, (tr_idx, te_idx) in enumerate(splitter):
        if impute != "none":
            fold_work = work.copy()
            labels = np.full(len(fold_work), "embargo", dtype=object)
            labels[tr_idx], labels[te_idx] = "training", "testing"
            fold_work["set"] = labels
            for col in covariates:
                if col in fold_work and not fold_work[col].iloc[tr_idx].notna().any():
                    raise ConfigError(
                        f"Fold {i} cannot impute {col!r} without training observations."
                    )
            target_before = fold_work[target].copy()
            fold_work = impute_values(
                fold_work,
                dropna=False,
                strategy="train_median" if impute == "median" else impute,
                max_gap=max_gap,
                circular_cols=circular_cols,
            )
            fold_work[target] = target_before
            df_tr, df_te = fold_work.iloc[tr_idx].copy(), fold_work.iloc[te_idx].copy()
        else:
            df_tr, df_te = work.iloc[tr_idx].copy(), work.iloc[te_idx].copy()

        df_tr = df_tr.loc[pd.to_numeric(df_tr[target], errors="coerce").notna()].copy()
        if df_tr.empty:
            raise ValueError(f"Fold {i} has no training rows with an observed target.")
        y_true = pd.to_numeric(df_te[target], errors="coerce").to_numpy(dtype=float)
        if log_transform:
            df_tr = log1p_target(df_tr, target)

        model = train_model(
            df=df_tr,
            target=target,
            backend=backend,
            covariates=list(covariates),
            model_config=model_config,
            seed=seed,
            n_cores=n_cores,
            verbose=verbose,
        )
        raw_pred = np.asarray(ml_predict(model, df_te), dtype=float)
        if log_transform:
            if back_transform == "smearing":
                phi = compute_duan_smearing(
                    df_tr[target], np.asarray(ml_predict(model, df_tr), dtype=float)
                )
                y_pred = np.clip(phi * np.exp(raw_pred) - 1.0, 0.0, None)
            else:
                y_pred = np.clip(np.expm1(raw_pred), 0.0, None)
        else:
            y_pred = raw_pred

        row = _stats_from_arrays(y_pred, y_true, stats_keys)
        row["fold"], row["n_train"], row["n_test"] = i, len(df_tr), len(df_te)
        row["train_start"], row["train_end"] = df_tr[date_col].iloc[0], df_tr[date_col].iloc[-1]
        row["test_start"], row["test_end"] = df_te[date_col].iloc[0], df_te[date_col].iloc[-1]
        folds.append(row)
        oof_dates.append(df_te[date_col].to_numpy())
        oof_obs.append(y_true)
        oof_pred.append(y_pred)
        oof_fold.append(np.full(len(df_te), i, dtype=int))

    empty_oof = pd.DataFrame(columns=[date_col, "observed", "predicted", "fold"])
    if not folds:
        return (pd.DataFrame(), empty_oof) if return_oof else pd.DataFrame()
    if include_pooled and oof_obs:
        all_obs, all_pred = np.concatenate(oof_obs), np.concatenate(oof_pred)
        pooled = _stats_from_arrays(all_pred, all_obs, stats_keys)
        pooled["fold"] = "pooled"
        pooled["train_start"], pooled["train_end"] = (
            pd.concat([r["train_start"] for r in folds]).min(),
            pd.concat([r["train_end"] for r in folds]).max(),
        )
        pooled["test_start"], pooled["test_end"] = (
            pd.concat([r["test_start"] for r in folds]).min(),
            pd.concat([r["test_end"] for r in folds]).max(),
        )
        pooled["n_train"], pooled["n_test"] = (
            int(sum(int(r["n_train"].iloc[0]) for r in folds)),
            int(len(all_obs)),
        )
        folds.append(pooled)

    out = pd.concat(folds, ignore_index=True)
    meta_cols = ["fold", "train_start", "train_end", "test_start", "test_end", "n_train", "n_test"]
    out_df = out[meta_cols + [c for c in out.columns if c not in meta_cols]]
    if return_oof:
        return out_df, pd.DataFrame(
            {
                date_col: np.concatenate(oof_dates),
                "observed": np.concatenate(oof_obs),
                "predicted": np.concatenate(oof_pred),
                "fold": np.concatenate(oof_fold),
            }
        )
    return out_df
