# src/normet/analysis/decomposition.py
"""Split a normalised series into emission- and meteorology-driven components."""

from __future__ import annotations

import contextlib
import itertools
import numbers
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import factorial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..core.exceptions import ConfigError, DataError, ModelError
from ..foundation.estimator import CHRONOS_BACKEND, is_chronos_backend, resolve_n_samples
from ..io.trajectory import is_trajectory_qc_column
from ..model.predict import ml_predict
from ..model.train import build_model, train_model
from ..utils import progress
from ..utils._config import DEFAULT_SEED, resolve_config, resolve_workers
from ..utils.features import extract_features, model_feature_names
from ..utils.logging import get_logger
from ..utils.prepare import add_date_variables, log1p_target, process_date
from .normalise import (
    _apply_conditional_filter,
    _cycle_factor,
    _draw_sample_indices,
    _is_time_feature,
    _mc_seeds,
    _parse_stratify_by,
    _prepare_resample_context,
    normalise,
)

_DEFAULT_NORMALISE = normalise
log = get_logger(__name__)


@dataclass
class DecomposeConfig:
    """Consolidated configuration for :func:`decompose` / :func:`decom_emi` / :func:`decom_met`."""

    target: str = "value"
    covariates: list[str] | None = None
    backend: str | None = None
    split_method: str = "random"
    train_fraction: float = 0.75
    model_config: dict[str, Any] | None = None
    n_samples: int | None = None
    seed: int = DEFAULT_SEED
    n_cores: int | None = None
    memory_save: bool = False
    verbose: bool = False
    importance_ascending: bool = False
    method: str = "emission"
    variable_order: list[str] | None = None
    cache: str | Path | None = None
    groups: Mapping[str, Sequence[str]] | None = None
    attribution: str | None = None
    n_permutations: int | None = None
    resample_df: pd.DataFrame | None = None
    resample_pools: Mapping[str, pd.DataFrame] | None = None
    conditional_on: Mapping[str, Any] | None = None
    stratify_by: str | Sequence[str] | None = None
    conditional_k: int | None = None
    exact_base: bool = False
    include_diagnostics: bool = False
    return_uncertainty: bool = False
    scale: str = "additive"
    log_transform: bool = False
    n_sensitivity_anchors: int = 1
    normalise_method: str = "auto"
    normalise_n_strata: int = 160
    normalise_n_anchors: int = 24
    sampling: str = "balanced"


@dataclass
class ShapleyInteractionResult:
    """Output of second-order Shapley interaction analysis (:func:`shapley_interactions`)."""

    decomposition: pd.DataFrame
    main_effects: pd.DataFrame
    pairwise: pd.DataFrame
    mean_matrix: pd.DataFrame
    std_matrix: pd.DataFrame
    summary: pd.DataFrame


_TIME_VARS = ("date_unix", "day_julian", "weekday", "hour")
_TIME_SCALE_RANK: dict[str, int] = {
    "date_unix": 0,
    "trend": 1,
    "time_trend": 2,
    "year": 3,
    "season": 10,
    "quarter": 11,
    "month": 12,
    "month_sin": 13,
    "month_cos": 14,
    "week": 15,
    "week_sin": 16,
    "week_cos": 17,
    "day_julian": 20,
    "day_julian_sin": 21,
    "day_julian_cos": 22,
    "dayofyear": 23,
    "day_of_year": 24,
    "doy": 25,
    "doy_sin": 26,
    "doy_cos": 27,
    "weekday": 30,
    "dayofweek": 31,
    "day_of_week": 32,
    "dow": 33,
    "weekday_sin": 34,
    "weekday_cos": 35,
    "dow_sin": 36,
    "dow_cos": 37,
    "hour": 40,
    "hour_sin": 41,
    "hour_cos": 42,
}


def _ordered_time_features(
    features: Sequence[str], available_cols: Iterable[str] | None = None
) -> list[str]:
    """Extract recognised time features ordered from slowest to fastest timescale."""
    avail = None if available_cols is None else {str(c) for c in available_cols}
    indexed = [
        (idx, str(f))
        for idx, f in enumerate(features)
        if _is_time_feature(str(f)) and (avail is None or str(f) in avail)
    ]
    indexed.sort(key=lambda item: (_TIME_SCALE_RANK.get(item[1].strip().lower(), 29), item[0]))
    return [name for _, name in indexed]


_MET_RESULT_COLUMNS = frozenset(
    {
        "date",
        "observed",
        "predicted",
        "emi_total",
        "met_total",
        "met_explained",
        "met_base",
        "met_noise",
        "residual",
    }
)
_SHAPLEY_EXACT_MAX = 10
_INTERACTION_SUMMARY_COLUMNS = ("term", "kind", "mean", "std", "mean_abs", "max_abs")
MET_PHYSICAL_GROUPS: dict[str, tuple[str, ...]] = {
    "dynamics": ("ws", "wd", "u10", "v10", "blh", "pblh", "mixdepth", "wind_speed", "wind_dir"),
    "thermodynamics": (
        "t2m",
        "temp",
        "air_temp",
        "d2m",
        "rh",
        "rh2m",
        "ssrd",
        "ssr",
        "srad",
        "solar",
        "tcc",
        "cloud",
    ),
    "synoptic_removal": (
        "sp",
        "msl",
        "pres",
        "pressure",
        "tp",
        "rain",
        "rainfall",
        "precip",
        "precipitation",
    ),
}
_Player = tuple[str, list[str]]


def _resolve_config(config: DecomposeConfig | None = None, **kwargs: Any) -> DecomposeConfig:
    return resolve_config(DecomposeConfig, config, **kwargs)


def _effective_cores(n_cores: int | None) -> int:
    return resolve_workers(n_cores)


def _date_result_frame(dates: np.ndarray, observed: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"date": dates, "observed": observed}).set_index("date").sort_index()


def _log_decomposition_progress(
    verbose: bool, start: float, i: int, total: int, var_to_fix: str
) -> None:
    progress.report(i - 1, total)
    eta = ((time.time() - start) / max(i - 1, 1)) * (total - (i - 1)) if i > 1 else None
    eta_str = (
        ""
        if eta is None
        else (
            f" | ETA: {eta:.1f}s"
            if eta < 60
            else f" | ETA: {eta / 60:.1f}m"
            if eta < 3600
            else f" | ETA: {eta / 3600:.1f}h"
        )
    )
    (log.info if verbose else log.debug)(
        "%s: Decomposing %s%s",
        pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        var_to_fix,
        eta_str,
    )


def _players_from_groups(groups: Mapping[str, Sequence[str]], features: list[str]) -> list[_Player]:
    """Validate ``groups`` against the model's meteorological features."""
    if not isinstance(groups, Mapping) or not groups:
        raise ConfigError("`groups` must be a non-empty mapping of group name -> features.")
    owner: dict[str, str]
    feature_set, owner, players = set(features), {}, []
    for name, members in groups.items():
        if not isinstance(name, str) or not name:
            raise ConfigError(f"group names must be non-empty strings, got {name!r}.")
        if name in _MET_RESULT_COLUMNS:
            raise ConfigError(
                f"group name {name!r} clashes with a result column; rename the group."
            )
        if isinstance(members, str):
            feats = [members]
        elif isinstance(members, Iterable):
            feats = [str(f) for f in members]
        else:
            raise ConfigError(
                f"group {name!r} must be a feature name or a list of feature names, got {type(members).__name__}."
            )
        if not feats:
            raise ConfigError(f"group {name!r} is empty.")
        for f in feats:
            if _is_time_feature(f):
                raise ConfigError(
                    f"group {name!r} lists the time variable {f!r}; decom_met holds time variables fixed."
                )
            if f not in feature_set:
                raise ConfigError(
                    f"group {name!r} lists {f!r}, which is not a meteorological (non-time) feature of the model. Features: {features}."
                )
            if f in owner:
                where = (
                    f"twice in group {name!r}"
                    if owner[f] == name
                    else f"in two groups ({owner[f]!r} and {name!r})"
                )
                raise ConfigError(f"feature {f!r} is listed {where}.")
            owner[f] = name
        players.append((name, feats))
    if unassigned := [f for f in features if f not in owner]:
        raise ConfigError(
            f"every meteorological (non-time) model feature must be in exactly one group; not in any: {unassigned}."
        )
    return players


def suggest_met_groups(
    features: Sequence[str], *, custom_groups: Mapping[str, Sequence[str]] | None = None
) -> dict[str, list[str]]:
    """Group non-time meteorological and transport predictors into physical regimes."""
    seen, candidates = set(), []
    for raw in features:
        col = str(raw)
        if col not in seen and not _is_time_feature(col) and not is_trajectory_qc_column(col):
            seen.add(col)
            candidates.append(col)
    out: dict[str, list[str]] = {}
    claimed, cand_set = set(), set(candidates)
    for g_name, members in (custom_groups or {}).items():
        m_list = [members] if isinstance(members, str) else [str(m) for m in members]
        if kept := [m for m in m_list if m in cand_set and m not in claimed]:
            out[str(g_name)] = kept
            claimed.update(kept)
    group_sets = {g: set(names) for g, names in MET_PHYSICAL_GROUPS.items()}
    for col in candidates:
        if col not in claimed:
            low = col.lower()
            grp = next(
                (g for g, s in group_sets.items() if low in s),
                "transport" if low.startswith("traj_") else "other",
            )
            out.setdefault(grp, []).append(col)
            claimed.add(col)
    return out


def _validate_shared_options(cfg: DecomposeConfig) -> None:
    if cfg.scale not in ("additive", "multiplicative"):
        raise ConfigError(f"`scale` must be 'additive' or 'multiplicative', got {cfg.scale!r}.")
    if cfg.sampling not in ("balanced", "iid"):
        raise ConfigError(f"`sampling` must be 'balanced' or 'iid', got {cfg.sampling!r}.")
    if cfg.conditional_k is not None:
        ck: object = cfg.conditional_k
        if isinstance(ck, bool) or not isinstance(ck, numbers.Integral) or int(ck) < 1:
            raise ConfigError(f"`conditional_k` must be a positive integer or None, got {ck!r}.")
    n_anc: object = cfg.n_sensitivity_anchors
    if isinstance(n_anc, bool) or not isinstance(n_anc, numbers.Integral) or int(n_anc) < 1:
        raise ConfigError(f"`n_sensitivity_anchors` must be a positive integer, got {n_anc!r}.")


def _attribution_method(cfg: DecomposeConfig) -> str:
    _validate_shared_options(cfg)
    method = (
        cfg.attribution
        if cfg.attribution is not None
        else ("shapley" if cfg.groups is not None else "sequential")
    )
    if method not in ("sequential", "shapley"):
        raise ConfigError(
            f"`attribution` must be 'sequential' or 'shapley', got {cfg.attribution!r}."
        )
    if cfg.n_permutations is not None:
        n: object = cfg.n_permutations
        if method != "shapley":
            raise ConfigError("`n_permutations` only applies to attribution='shapley'.")
        if isinstance(n, bool) or not isinstance(n, numbers.Integral):
            raise ConfigError(f"`n_permutations` must be a whole number, got {n!r}.")
        if n < 1:
            raise ConfigError(f"`n_permutations` must be at least 1, got {n}.")
    if cfg.groups is not None and cfg.variable_order is not None:
        raise ConfigError(
            "`variable_order` orders single features; with `groups` the groups are the units."
        )
    if cfg.groups is None and cfg.variable_order is not None and method == "shapley":
        raise ConfigError(
            "`variable_order` has no effect with attribution='shapley', which averages over every order."
        )
    return method


def _attribution_plan(
    features: list[str], cfg: DecomposeConfig, default_order: Callable[[list[str]], list[str]]
) -> tuple[list[_Player], str]:
    method = _attribution_method(cfg)
    if cfg.groups is not None:
        players = _players_from_groups(cfg.groups, features)
    elif cfg.variable_order is not None:
        requested = [str(f) for f in cfg.variable_order]
        if set(requested) != set(features):
            raise ConfigError(
                f"`variable_order` must be exactly the model's meteorological (non-time) features. "
                f"Missing: {sorted(set(features) - set(requested))}. Not in model: {sorted(set(requested) - set(features))}."
            )
        if twice := sorted({f for f in requested if requested.count(f) > 1}):
            raise ConfigError(f"`variable_order` lists {twice} more than once.")
        players = [(f, [f]) for f in requested]
    else:
        players = [
            (f, [f])
            for f in (default_order(features) if method == "sequential" else list(features))
        ]
    if (
        method == "shapley"
        and cfg.n_permutations is None
        and (k := len(players)) > _SHAPLEY_EXACT_MAX
    ):
        raise ConfigError(
            f"exact Shapley values over {k} features need 2**{k} = {2**k:,} normalisations. Pass `groups` or `n_permutations`."
        )
    return players, method


def _mean_series(arr: np.ndarray) -> np.ndarray:
    return arr.mean(axis=1) if arr.ndim == 2 else arr


def _mc_se(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2 and arr.shape[1] == 1:
        return np.full(len(arr), np.nan)
    if arr.ndim < 2 or arr.shape[1] == 0:
        return np.zeros(arr.shape[0] if arr.ndim >= 1 else 0, dtype=float)
    same = np.all(arr == arr[:, :1], axis=1)
    out = np.std(arr, axis=1, ddof=1) / np.sqrt(float(arr.shape[1]))
    return np.where(same, 0.0, out)


def _lmdi_weight(conc_end: np.ndarray, conc_start: np.ndarray) -> np.ndarray:
    c1 = np.maximum(np.asarray(conc_end, dtype=float), 0.0)
    c0 = np.maximum(np.asarray(conc_start, dtype=float), 0.0)
    dz = np.log1p(c1) - np.log1p(c0)
    limit = 1.0 + 0.5 * (c1 + c0)
    return np.where(np.abs(dz) > 1e-8, (c1 - c0) / np.where(np.abs(dz) > 1e-8, dz, 1.0), limit)


def _step_stratify_by(
    stratify_by: str | Sequence[str] | None, resample_vars: Sequence[str]
) -> list[str] | None:
    if not (cols := _parse_stratify_by(stratify_by)):
        return None
    res_set = set(resample_vars)
    return [
        c
        for c in cols
        if not (
            (c in ("month", "season") and "day_julian" in res_set)
            or (c in ("weekday", "hour") and c in res_set)
        )
    ] or None


def _compute_interaction_indices(
    player_names: Sequence[str],
    values: Mapping[frozenset[int], np.ndarray],
    shapley_phi: Mapping[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Compute exact 2nd-order Grabisch-Roubens Shapley interactions & main effects."""
    k, n_rows = len(player_names), len(next(iter(values.values())))
    main_effects = {
        name: np.asarray(shapley_phi[name], dtype=float).copy() for name in player_names
    }
    pairwise: dict[str, np.ndarray] = {}
    if k < 2:
        return main_effects, pairwise
    weights = [factorial(s) * factorial(k - s - 2) / factorial(k - 1) for s in range(k - 1)]
    for i in range(k):
        for j in range(i + 1, k):
            others = [m for m in range(k) if m not in (i, j)]
            acc = np.zeros(n_rows, dtype=float)
            for mask in range(1 << len(others)):
                s_set = frozenset(others[b] for b in range(len(others)) if mask >> b & 1)
                acc += weights[len(s_set)] * (
                    values[s_set | {i, j}]
                    - values[s_set | {i}]
                    - values[s_set | {j}]
                    + values[s_set]
                )
            pairwise[f"{player_names[i]}:{player_names[j]}"] = acc
            main_effects[player_names[i]] = main_effects[player_names[i]] - 0.5 * acc
            main_effects[player_names[j]] = main_effects[player_names[j]] - 0.5 * acc
    return main_effects, pairwise


def _exact_shapley_planned(k: int, n_permutations: int | None) -> bool:
    """Whether Shapley attribution over ``k`` players visits all ``2**k`` coalitions."""
    if n_permutations is None:
        return True
    return (n_permutations + n_permutations % 2) * max(k - 1, 1) + 2 >= 2**k


def _planned_coalitions(k: int, method: str, n_permutations: int | None) -> list[frozenset[int]]:
    """Coalitions (fixed players) :func:`_attribute_core` will evaluate, when known upfront.

    Sequential attribution visits the nested prefixes, exact Shapley every subset;
    sampled Shapley draws its orders at run time, so it returns ``[]``.
    """
    if method == "sequential":
        return [frozenset(range(i)) for i in range(k + 1)]
    if method == "shapley" and _exact_shapley_planned(k, n_permutations):
        # Outer loop over the two leading (most important, most widely split) players,
        # so batches that fix them still share most per-tree work in the kernel.
        lead, rest = list(range(min(2, k))), list(range(min(2, k), k))
        return [
            frozenset(a for a, on in zip(lead, hi_bits, strict=True) if on)
            | frozenset(r for j, r in enumerate(rest) if lo >> j & 1)
            for hi_bits in itertools.product((False, True), repeat=len(lead))
            for lo in range(2 ** len(rest))
        ]
    return []


def _prefetch_coalitions(
    ens: Any,
    x_mat: np.ndarray,
    w_mat: np.ndarray,
    players: list[_Player],
    method: str,
    n_permutations: int | None,
) -> dict[frozenset[str], np.ndarray]:
    """Evaluate every coalition :func:`_attribute_core` will ask for in batched kernel calls.

    Keys are the resampled feature sets. The multi-mask kernel shares each tree's
    marginalisation across masks and returns the same bits as one call per mask.
    Batches keep memory near 64 MB, and plans of 64+ coalitions run in four so
    progress moves over the first 95% of the span (the attribution loop then
    fills the last 5%). Returns ``{}`` when the
    coalitions are not known in advance or the kernel is unavailable.
    """
    from ..core.rust_accel import rust_exact_normalise_multi

    coalitions = _planned_coalitions(len(players), method, n_permutations)
    if len(coalitions) < 2:
        return {}
    fnames = list(ens.feature_names)
    resamples = [
        frozenset(f for i, (_, feats) in enumerate(players) if i not in fixed for f in feats)
        for fixed in coalitions
    ]
    masks = np.array([[1 if c in r else 0 for c in fnames] for r in resamples], dtype=np.uint8)
    n_rows = max(len(x_mat), 1)
    # A few batches give the progress bar steps on large plans; small plans run in one
    # call so every mask shares the per-tree work.
    n_batches = max(-(-len(coalitions) * n_rows // 8_000_000), 4 if len(coalitions) >= 64 else 1)
    bounds = np.linspace(0, len(coalitions), n_batches + 1).astype(int)
    out: dict[frozenset[str], np.ndarray] = {}
    for b, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
        if hi <= lo:
            continue
        raw = rust_exact_normalise_multi(ens, x_mat, w_mat, masks[lo:hi])
        if raw is None:
            return {}
        for r, row in zip(resamples[lo:hi], raw.reshape(hi - lo, -1), strict=True):
            out[r] = row
        progress.report(95 * (b + 1), 100 * n_batches)  # first 95% of the span
    return out


def _attribute_core(
    players: list[_Player],
    value_of: Callable[[list[str]], np.ndarray],
    *,
    method: str,
    n_permutations: int | None,
    seed: int,
    verbose: bool,
) -> tuple[
    np.ndarray, dict[str, np.ndarray], dict[frozenset[int], np.ndarray], dict[str, np.ndarray]
]:
    values: dict[frozenset[int], np.ndarray]
    k, values = len(players), {}
    if (
        method == "shapley"
        and n_permutations is not None
        and _exact_shapley_planned(k, n_permutations)
    ):
        n_orders = n_permutations + n_permutations % 2
        (log.info if verbose else log.debug)(
            "%d sampled orders >= 2**%d; computing exact Shapley.", n_orders, k
        )
        n_permutations = None
    planned = (
        k + 1
        if method == "sequential"
        else (
            2**k if n_permutations is None else (n_permutations + n_permutations % 2) * (k - 1) + 2
        )
    )
    start = time.time()

    def v(fixed: frozenset[int]) -> np.ndarray:
        if fixed not in values:
            label = (
                "emi_total"
                if not fixed
                else (
                    players[max(fixed)][0]
                    if method == "sequential"
                    else "with fixed " + ", ".join(players[i][0] for i in sorted(fixed))
                )
            )
            _log_decomposition_progress(verbose, start, len(values) + 1, planned, label)
            resample = [f for i, (_, feats) in enumerate(players) if i not in fixed for f in feats]
            with progress.part(len(values), planned):
                values[fixed] = np.asarray(value_of(resample), dtype=float)
        return values[fixed]

    none_fixed: frozenset[int] = frozenset()
    emi_total = v(none_fixed)
    totals = [np.zeros_like(emi_total, dtype=float) for _ in players]
    perm_se = {name: np.zeros(emi_total.shape[0], dtype=float) for name, _ in players}

    if method == "sequential":
        prev = none_fixed
        for i in range(k):
            cur = prev | {i}
            totals[i], prev = v(cur) - v(prev), cur
    elif n_permutations is None:
        weight = [factorial(s) * factorial(k - s - 1) / factorial(k) for s in range(k)]
        coalitions = sorted(
            (frozenset(i for i in range(k) if mask >> i & 1) for mask in range(2**k)),
            key=lambda s: (len(s), sorted(s)),
        )
        for s in coalitions:
            v(s)
        for s in coalitions:
            for i in range(k):
                if i not in s:
                    totals[i] += weight[len(s)] * (values[s | {i}] - values[s])
    else:
        rng, n_pairs = np.random.default_rng(seed), (n_permutations + 1) // 2
        pair_means: list[list[np.ndarray]] = [[] for _ in players]
        for _ in range(n_pairs):
            perm = [int(i) for i in rng.permutation(k)]
            pair_accum = [np.zeros_like(emi_total, dtype=float) for _ in players]
            for order in (perm, perm[::-1]):
                prev = none_fixed
                for i in order:
                    cur = prev | {i}
                    delta = v(cur) - v(prev)
                    totals[i] += delta
                    pair_accum[i] += delta
                    prev = cur
            for i in range(k):
                pair_means[i].append(_mean_series(pair_accum[i] / 2.0))
        totals = [t / (2 * n_pairs) for t in totals]
        if n_pairs == 1:
            for err in perm_se.values():
                err.fill(np.nan)
        else:
            for idx_p, (name, _) in enumerate(players):
                perm_se[name] = np.std(
                    np.stack(pair_means[idx_p], axis=0), axis=0, ddof=1
                ) / np.sqrt(float(n_pairs))
    return emi_total, {name: totals[i] for i, (name, _) in enumerate(players)}, values, perm_se


def _attribute(
    players: list[_Player],
    value_of: Callable[[list[str]], np.ndarray],
    *,
    method: str,
    n_permutations: int | None,
    seed: int,
    verbose: bool,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    emi_total, contribs, _, _ = _attribute_core(
        players, value_of, method=method, n_permutations=n_permutations, seed=seed, verbose=verbose
    )
    return emi_total, contribs


def _met_result(
    result: pd.DataFrame,
    emi_total: np.ndarray,
    contributions: dict[str, np.ndarray],
    *,
    include_diagnostics: bool = False,
    uncertainty: Mapping[str, np.ndarray] | None = None,
    factors: Mapping[str, np.ndarray] | None = None,
) -> pd.DataFrame:
    result["emi_total"] = emi_total
    for name, contribution in contributions.items():
        result[name] = contribution
    contrib_sum = result[list(contributions)].sum(axis=1) if contributions else 0.0
    if include_diagnostics:
        pred_arr = (result["emi_total"] + contrib_sum).to_numpy(dtype=float)
        if factors is not None:
            pred_arr = np.maximum(pred_arr, 0.0)
        result["predicted"] = pred_arr
        result["met_explained"] = contrib_sum
        result["residual"] = result["observed"] - result["predicted"]
    result["met_total"] = result["observed"] - result["emi_total"]
    result["met_base"] = float(result["met_total"].mean())
    result["met_noise"] = result["met_total"] - (result["met_base"] + contrib_sum)
    for extra in (uncertainty, factors):
        for col, arr in (extra or {}).items():
            result[col] = arr
    return result


def decompose(
    df: pd.DataFrame,
    model: object | None = None,
    *,
    config: DecomposeConfig | None = None,
    method: str | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """High-level wrapper for emission or meteorological time series decomposition."""
    if config is None:
        _cfg = _resolve_config(**kwargs)
        if method is not None:
            _cfg.method = method
    else:
        _cfg = _resolve_config(config=config, method=method, **kwargs)
    _cfg.n_samples = resolve_n_samples(_cfg.n_samples, _cfg.backend)

    if df is None:
        raise DataError("`df` must be provided.")
    if _cfg.target is None:
        raise DataError("`target` must be provided.")
    if model is None and _cfg.covariates is None:
        raise ConfigError("Either `model` or `covariates` must be provided.")
    if model is None and _cfg.backend is None:
        raise ConfigError("When training a model, `backend` must be specified.")

    from ..world_model.latent_wm import SeparableWorldModel

    if isinstance(model, SeparableWorldModel) or (
        model is None and str(_cfg.backend).strip().lower() == "world_model"
    ):
        return _decompose_world_model(df=df, model=model, cfg=_cfg)
    if is_chronos_backend(_cfg.backend):
        if _cfg.method == "emission":
            raise ConfigError(
                "method='emission' is not available on the chronos backend; use method='meteorology' or an AutoML backend."
            )
        if _cfg.method == "meteorology":
            return _decom_met_zero_shot(df=df, model=model, cfg=_cfg)
    if _cfg.method == "emission":
        return decom_emi(df=df, model=model, config=_cfg)
    if _cfg.method == "meteorology":
        return decom_met(df=df, model=model, config=_cfg)
    raise ConfigError(
        f"Unsupported decomposition method: '{_cfg.method}'. Must be one of 'emission' or 'meteorology'."
    )


def long_term_series(frame: pd.DataFrame) -> pd.Series:
    """Return an emission decomposition's separated long-term level (``date_unix + emi_base``)."""
    for col in ("date_unix", "emi_base"):
        if col not in frame.columns:
            raise DataError(f"the table has no {col!r} column")
    s = (frame["date_unix"] + frame["emi_base"]).copy()
    if isinstance(frame.index, pd.DatetimeIndex):
        s.index = frame.index
    elif "date" in frame.columns:
        s.index = pd.to_datetime(frame["date"], errors="coerce")
    s.name = "long-term trend (separated)"
    return s


def _decompose_world_model(
    df: pd.DataFrame, model: object | None, cfg: DecomposeConfig
) -> pd.DataFrame:
    from ..world_model._common import _ensure_datetime_frame
    from ..world_model.latent_wm import SeparableWorldModel, WorldModelConfig, fit_world_model
    from .normalise import _is_time_feature

    if cfg.method not in ("emission", "meteorology"):
        raise ConfigError(
            f"Unsupported decomposition method: '{cfg.method}'. Must be one of 'emission' or 'meteorology'."
        )
    attr_opts = (cfg.groups, cfg.attribution, cfg.n_permutations)
    if cfg.method == "meteorology":
        _attribution_method(cfg)
    elif any(o is not None for o in attr_opts):
        raise ConfigError(
            "`groups`, `n_permutations` and `attribution` apply to the meteorological decomposition (decom_met)."
        )

    df_s = _ensure_datetime_frame(df)
    if isinstance(model, SeparableWorldModel):
        wm = model
    else:
        target_col = cfg.target if cfg.target in df_s.columns else "value"
        met_cols = [
            c for c in (cfg.covariates or []) if not _is_time_feature(c) and c in df_s.columns
        ]
        wm = fit_world_model(
            df_s,
            target_cols=[target_col],
            met_cols=met_cols,
            config=WorldModelConfig(**(cfg.model_config or {}), seed=int(cfg.seed)),
        )
    if len(wm._species) != 1:
        raise ConfigError(
            f"`decompose` needs a world model of one species; this one has {wm._species}."
        )

    paired = wm.normalise(df_s, paired=True, method="exact")
    result = pd.DataFrame({"observed": paired.df["observed"].to_numpy(float)}, index=df_s.index)
    emi_total = paired.df["normalised"].to_numpy(dtype=float)
    X_met, X_met_raw = wm._build_met_features(df_s, fit_state=False)
    base, met = wm._predict_latent_components(
        wm._calendar_basis(pd.DatetimeIndex(df_s.index)), X_met, X_met_raw
    )
    # Under a seasonal met response the record's weather is integrated at each
    # row's own phase, so the pools below become functions of the phase.
    season = bool(getattr(wm, "_season_on", False))
    phase = wm._frame_phase(df_s) if season else None
    if season:
        met_parts = wm._met_effect_parts(
            wm._build_met_features(df_s, fit_state=False, base_only=True)[0]
        )

    def _pool(
        fixed: np.ndarray, parts: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    ) -> Any:
        """The pool ``met + fixed``, or its phase-dependent form under a seasonal response."""
        if not season:
            return met + fixed if parts is None else fixed
        use = met_parts if parts is None else parts
        return lambda tau, f=fixed, u=use: wm._at_phase(u, tau) + f

    if cfg.method == "emission":
        calendar_only = (
            wm.normalise(df_s, paired=False, method="exact").df["normalised"].to_numpy(dtype=float)
        )
        terms = wm._calendar_terms(df_s)
        span_days = float((wm._cal_basis or {}).get("span_days", np.inf))
        if "day_julian" in terms and span_days < 360.0:
            log.warning(
                "The model was fitted on %.0f days: below a year its trend (date_unix) and annual cycle (day_julian) cannot be told apart, so read their sum.",
                span_days,
            )
        names = list(terms)
        free = sum((terms[n] for n in names), np.zeros_like(met))
        emi_base = float(np.nanmean(wm._quadrature_mean(base - free, _pool(free), phase=phase)))
        previous: float | np.ndarray = emi_base
        for i, name in enumerate(names):
            free = sum((terms[n] for n in names[i + 1 :]), np.zeros_like(met))
            current = (
                calendar_only
                if i == len(names) - 1
                else wm._quadrature_mean(base - free, _pool(free), phase=phase)
            )
            result[name], previous = current - previous, current
        result["emi_total"], result["emi_noise"], result["emi_base"] = (
            emi_total,
            emi_total - calendar_only,
            emi_base,
        )
    else:
        met_terms = wm._met_terms(df_s)
        term_parts = wm._met_term_parts(df_s) if season else None
        if met_terms is None:
            if any(o is not None for o in (*attr_opts, cfg.variable_order)):
                raise ConfigError(
                    "This world model's meteorological term is not a sum over single variables, so it cannot be attributed to them."
                )
            log.warning(
                "This world model's meteorological term is not a sum over single variables; only the weather's total is reported."
            )
            met_terms = {}
        contributions: dict[str, np.ndarray] = {}
        if met_terms:
            ranked = sorted(met_terms, key=lambda c: -float(np.std(met_terms[c])))
            players, how = _attribution_plan(ranked, cfg, default_order=list)
            observed = paired.df[["observed"]].to_numpy(dtype=float)
            latent = np.full_like(base, np.nan)
            finite = np.isfinite(observed[:, 0])
            latent[finite] = wm.encode(observed[finite])
            anchor = base + (latent - (base + met))
            carried = np.where(finite, np.nan_to_num(wm.shortfall(observed)[:, 0], nan=0.0), np.nan)
            clamp_nonneg = wm._has_bg() or bool(getattr(wm, "_nonneg_targets", True))

            def _with_shortfall(q_mean: np.ndarray) -> np.ndarray:
                vals = q_mean + carried
                if clamp_nonneg:
                    vals = np.where(np.isnan(vals), np.nan, np.maximum(0.0, vals))
                return vals

            def value_of(resample: list[str]) -> np.ndarray:
                if len(resample) == len(met_terms):
                    return emi_total
                pool = sum((met_terms[c] for c in resample), np.zeros_like(met))
                if not season or term_parts is None:
                    return _with_shortfall(wm._quadrature_mean(anchor + (met - pool), pool))
                pa, pb, pc = (
                    np.sum([term_parts[c][k] for c in resample], axis=0) for k in range(3)
                )
                return _with_shortfall(
                    wm._quadrature_mean(
                        anchor + (met - pool), _pool(np.zeros_like(met), (pa, pb, pc)), phase=phase
                    )
                )

            emi_total, contributions = _attribute(
                players,
                value_of,
                method=how,
                n_permutations=cfg.n_permutations,
                seed=cfg.seed,
                verbose=cfg.verbose,
            )
        result = _met_result(result, emi_total, contributions)

    result.attrs["method"] = "world_model_exact"
    result.attrs["separability_gain"] = paired.separability_gain
    return result


def _decom_met_zero_shot(
    df: pd.DataFrame, model: object | None, cfg: DecomposeConfig
) -> pd.DataFrame:
    from ..foundation import (
        ChronosEstimator,
        ICNDesign,
        MetPool,
        add_calendar_covariates,
        to_indexed_frame,
    )

    if cfg.target is None:
        raise DataError("`target` must be provided.")
    mc = dict(cfg.model_config or {})
    method_mode = str(mc.pop("method", "deweather")).lower()
    estimate = str(mc.pop("estimate", "level")).lower()
    model_path, icn_design = mc.pop("model_path", None), mc.pop("icn_design", None)
    if method_mode not in ("deweather", "icn"):
        raise ConfigError(
            f"model_config['method'] must be 'deweather' or 'icn', got {method_mode!r}"
        )
    if estimate not in ("level", "paired"):
        raise ConfigError(f"model_config['estimate'] must be 'level' or 'paired', got {estimate!r}")

    refuse_names = (
        ("resample_pools", "conditional_on", "stratify_by", "conditional_k")
        if method_mode == "icn"
        else ("resample_df", "resample_pools", "conditional_on", "stratify_by", "conditional_k")
    )
    refused = [n for n in refuse_names if getattr(cfg, n) is not None]
    if cfg.return_uncertainty:
        refused.append("return_uncertainty")
    if cfg.scale != "additive":
        refused.append(f"scale={cfg.scale!r}")
    if refused:
        raise ConfigError(f"{', '.join(refused)} not available on the chronos backend.")
    _attribution_method(cfg)

    work = process_date(df.copy()) if "date" not in df.columns else df.copy()
    work = work[work["date"].notna()].sort_values("date").reset_index(drop=True)
    if cfg.target not in work.columns:
        raise DataError(f"`df` does not contain the target column '{cfg.target}'.")
    observed = work[cfg.target].to_numpy()
    if cfg.target != "value":
        work = work.rename(columns={cfg.target: "value"})
    met = [c for c in (cfg.covariates or []) if not _is_time_feature(c) and c in work.columns]
    if not met:
        raise ConfigError(
            "the chronos backend needs meteorological covariates to decompose: pass covariates, excluding time variables"
        )

    indexed = to_indexed_frame(work)
    est = model if isinstance(model, ChronosEstimator) else None
    if est is None:
        if model_path is not None:
            est = ChronosEstimator.load(model_path, device=mc.get("device"))
            if est.met_covariates is None:
                est.met_covariates = list(met)
        else:
            est = ChronosEstimator(met_covariates=met, **mc)
            est._load_pipeline()
    est._check_index(indexed.index)

    players, method = _attribution_plan(
        met, cfg, default_order=lambda feats: _rank_by_sensitivity(est, indexed, feats, cfg)
    )
    n_samples = resolve_n_samples(cfg.n_samples, CHRONOS_BACKEND)
    result = pd.DataFrame({"observed": observed}, index=pd.DatetimeIndex(work["date"], name="date"))
    ext_pool: MetPool | None = None
    indexed_icn: pd.DataFrame | None = None
    if method_mode == "icn":
        indexed_icn = add_calendar_covariates(indexed)
        if cfg.resample_df is not None:
            rw = cfg.resample_df.copy()
            if not isinstance(rw.index, pd.DatetimeIndex) and "date" not in rw.columns:
                rw = process_date(rw)
            ext_pool = MetPool.from_frame(to_indexed_frame(rw), met)

    def value_of(resample: list[str]) -> np.ndarray:
        if method_mode == "icn":
            assert indexed_icn is not None
            if isinstance(icn_design, ICNDesign):
                design = icn_design
            else:
                overrides: dict[str, Any] = {
                    "context_length": est.context_length,
                    "n_resamples": n_samples,
                    "seed": cfg.seed,
                }
                if "prediction_length" in mc:
                    bh = int(mc["prediction_length"])
                    overrides.update({"block_h": bh, "stride": max(1, bh // 2)})
                if isinstance(icn_design, Mapping):
                    overrides.update(icn_design)
                design = ICNDesign.v1(**overrides)
            return (
                est.normalise_in_context(
                    indexed_icn, "value", design=design, met_features=resample, pool=ext_pool
                )
                .to_normet_frame(estimate=estimate)["normalised"]
                .reindex(result.index)
                .to_numpy()
            )
        return (
            est.deweather(
                indexed,
                "value",
                met_features=resample,
                n_samples=n_samples,
                quantiles=(0.5,),
                random_state=cfg.seed,
                schema="normet",
            )["normalised"]
            .reindex(result.index)
            .to_numpy()
        )

    emi_total, contributions = _attribute(
        players,
        value_of,
        method=method,
        n_permutations=cfg.n_permutations,
        seed=cfg.seed,
        verbose=cfg.verbose,
    )
    return _met_result(
        result, emi_total, contributions, include_diagnostics=cfg.include_diagnostics
    )


def _rank_by_sensitivity(
    est: Any, indexed: pd.DataFrame, met: list[str], cfg: DecomposeConfig
) -> list[str]:
    horizon, n_ctx = est.prediction_length, est.context_length
    if len(indexed) <= n_ctx + horizon:
        log.warning(
            "only %d rows: need more than %d to rank features by covariate sensitivity; given covariate order is kept.",
            len(indexed),
            n_ctx + horizon,
        )
        return met
    target = indexed["value"].to_numpy(dtype=float)
    valid_anchors = [
        indexed.index[i]
        for i in range(n_ctx, len(indexed) - horizon + 1)
        if est._context_coverage(target[i - n_ctx : i]) >= est.min_context_coverage
    ]
    if not valid_anchors:
        log.warning(
            "no %d-h context has %.0f%% observed to rank features by sensitivity; given covariate order is kept.",
            n_ctx,
            100 * est.min_context_coverage,
        )
        return met
    k_anc = max(1, int(cfg.n_sensitivity_anchors))
    anchors = (
        [valid_anchors[-1]]
        if k_anc == 1 or len(valid_anchors) == 1
        else [
            valid_anchors[int(i)]
            for i in np.linspace(
                0, len(valid_anchors) - 1, min(k_anc, len(valid_anchors)), dtype=int
            )
        ]
    )
    scores = {
        feat: float(
            np.mean(
                [
                    float(
                        est.covariate_sensitivity(
                            indexed,
                            "value",
                            anchor=a,
                            horizon=horizon,
                            met_features=[feat],
                            random_state=cfg.seed,
                        )["mean_abs_shift"]
                    )
                    for a in anchors
                ]
            )
        )
        for feat in met
    }
    return sorted(met, key=lambda f: scores[f], reverse=not cfg.importance_ascending)


def _derive_extra_time_vars(work: pd.DataFrame, missing_time: Sequence[str]) -> pd.DataFrame:
    if not missing_time or "date" not in work.columns:
        return work
    dt = pd.to_datetime(work["date"])
    out = work.copy()
    for col in missing_time:
        low = col.strip().lower()
        if low == "year":
            out[col] = dt.dt.year.to_numpy(dtype=float)
        elif low == "month":
            out[col] = dt.dt.month.to_numpy(dtype=float)
        elif low == "quarter":
            out[col] = dt.dt.quarter.to_numpy(dtype=float)
        elif low in ("dayofyear", "day_of_year", "doy"):
            out[col] = dt.dt.dayofyear.to_numpy(dtype=float)
        elif low in ("dayofweek", "day_of_week", "dow"):
            out[col] = dt.dt.dayofweek.to_numpy(dtype=float)
        elif low == "week":
            out[col] = dt.dt.isocalendar().week.to_numpy(dtype=float)
        elif low in ("doy_sin", "day_julian_sin"):
            out[col] = np.sin(2.0 * np.pi * dt.dt.dayofyear.to_numpy(dtype=float) / 365.25)
        elif low in ("doy_cos", "day_julian_cos"):
            out[col] = np.cos(2.0 * np.pi * dt.dt.dayofyear.to_numpy(dtype=float) / 365.25)
        elif low == "hour_sin":
            out[col] = np.sin(2.0 * np.pi * dt.dt.hour.to_numpy(dtype=float) / 24.0)
        elif low == "hour_cos":
            out[col] = np.cos(2.0 * np.pi * dt.dt.hour.to_numpy(dtype=float) / 24.0)
        elif low in ("weekday_sin", "dow_sin"):
            out[col] = np.sin(2.0 * np.pi * dt.dt.dayofweek.to_numpy(dtype=float) / 7.0)
        elif low in ("weekday_cos", "dow_cos"):
            out[col] = np.cos(2.0 * np.pi * dt.dt.dayofweek.to_numpy(dtype=float) / 7.0)
        elif low == "month_sin":
            out[col] = np.sin(2.0 * np.pi * dt.dt.month.to_numpy(dtype=float) / 12.0)
        elif low == "month_cos":
            out[col] = np.cos(2.0 * np.pi * dt.dt.month.to_numpy(dtype=float) / 12.0)
    return out


def _ensure_time_vars(work: pd.DataFrame, candidates: Sequence[str], verbose: bool) -> pd.DataFrame:
    if missing_time := [
        v for v in candidates if _is_time_feature(str(v)) and v not in work.columns
    ]:
        try:
            if any(v in _TIME_VARS for v in missing_time):
                work = add_date_variables(work)
            still_missing = [v for v in missing_time if v not in work.columns]
            if still_missing:
                work = _derive_extra_time_vars(work, still_missing)
            generated = [v for v in missing_time if v in work.columns]
            if generated:
                (log.info if verbose else log.debug)("Generated time variables: %s", generated)
        except Exception:
            log.warning("Could not generate some time features: %s", missing_time, exc_info=False)
    return work


def _prepare_decomposition_frame(
    df: pd.DataFrame | None,
    cfg: DecomposeConfig,
    *,
    model: object | None,
    drop_na_target: bool,
    sort_by_importance: bool,
) -> tuple[pd.DataFrame, object, list[str], np.ndarray, bool]:
    if df is None:
        raise DataError("`df` must be provided.")
    if cfg.target is None:
        raise DataError("`target` (target column name) must be provided.")
    if model is None and cfg.covariates is None:
        raise ConfigError("Either `model` or `covariates` must be provided.")
    if model is None and cfg.backend is None:
        raise ConfigError("When training a model, `backend` must be specified.")

    work = process_date(df.copy()) if "date" not in df.columns else df.copy()
    if "date" not in work.columns:
        raise DataError("Could not find or create a 'date' column.")
    if cfg.target not in work.columns:
        raise DataError(f"`df` does not contain the target column '{cfg.target}'.")
    if cfg.target != "value":
        work = work.rename(columns={cfg.target: "value"})
    work = (
        work.loc[
            work["date"].notna() & work["value"].notna() if drop_na_target else work["date"].notna()
        ]
        .sort_values("date")
        .reset_index(drop=True)
    )

    is_log_space = bool(cfg.log_transform)
    observed_raw = work["value"].to_numpy(dtype=float)
    observed_conc = (
        np.maximum(np.expm1(observed_raw), 0.0) if cfg.log_transform else observed_raw.copy()
    )
    if cfg.covariates:
        work = _ensure_time_vars(work, cfg.covariates, cfg.verbose)

    if model is None:
        if cfg.covariates is None:
            raise ValueError("covariates must be provided")
        if cfg.scale == "multiplicative" and not is_log_space:
            if (work["value"].to_numpy(dtype=float) < 0.0).any():
                raise DataError("Cannot apply scale='multiplicative' with negative target values.")
            work, is_log_space = log1p_target(work, "value"), True
        work, model = build_model(
            df=work,
            target="value",
            backend=cfg.backend or "flaml",
            covariates=cfg.covariates,
            split_method=cfg.split_method,
            train_fraction=cfg.train_fraction,
            model_config=cfg.model_config,
            seed=cfg.seed,
            n_cores=cfg.n_cores,
            verbose=cfg.verbose,
            cache=cfg.cache,
        )
        obs_after = work["value"].to_numpy(dtype=float)
        observed_conc = np.maximum(np.expm1(obs_after), 0.0) if is_log_space else obs_after.copy()

    try:
        feats = [
            str(c)
            for c in (
                extract_features(model, importance_ascending=cfg.importance_ascending)
                if sort_by_importance
                else extract_features(model)
            )
        ]
    except Exception as exc:
        if not cfg.covariates:
            raise ModelError("Cannot infer model features; please provide `covariates`.") from exc
        feats = [str(c) for c in cfg.covariates]
    work = _ensure_time_vars(work, feats, cfg.verbose)
    if not (feats := [f for f in feats if f in work.columns]):
        raise DataError("No valid model features found in `df`.")
    return work, model, feats, observed_conc, is_log_space


def _can_use_analytic_base(
    model: object, cfg: DecomposeConfig, model_feats: Sequence[str], resample_vars: Sequence[str]
) -> bool:
    if (
        not callable(getattr(model, "predict", None))
        or _step_stratify_by(cfg.stratify_by, resample_vars) is not None
    ):
        return False
    if cfg.resample_pools:
        feat_set = set(model_feats)
        if any(
            isinstance(p, pd.DataFrame) and (set(p.columns) & feat_set)
            for p in cfg.resample_pools.values()
        ):
            return False
    return True


def _analytic_base_value(
    df_work: pd.DataFrame,
    model: object,
    cfg: DecomposeConfig,
    *,
    is_log_space: bool,
    n_cores_eff: int,
    n_rows: int,
) -> np.ndarray:
    base_pool = df_work if cfg.resample_df is None else cfg.resample_df.copy()
    if cfg.conditional_on:
        base_pool = _apply_conditional_filter(base_pool, cfg.conditional_on)
        if base_pool.empty:
            raise DataError("`conditional_on` filter left no rows in the resample pool.")
    mean_pred = float(np.nanmean(ml_predict(model, base_pool, num_threads=n_cores_eff)))
    scalar = (
        (max(mean_pred, 0.0) if is_log_space else float(np.log1p(max(mean_pred, 0.0))))
        if cfg.scale == "multiplicative"
        else (max(float(np.expm1(mean_pred)), 0.0) if cfg.log_transform else mean_pred)
    )
    return np.full(n_rows, scalar, dtype=float)


def _normet_draws_array(
    df_norm: pd.DataFrame, target_index: pd.Index, *, want_draws: bool
) -> np.ndarray:
    aligned = df_norm.reindex(target_index)
    if not want_draws:
        if "normalised" not in aligned.columns:
            raise ModelError(
                "`normalise` must return a DataFrame with column 'normalised' when aggregate=True."
            )
        return aligned["normalised"].to_numpy(dtype=float)
    if not (seed_cols := [c for c in aligned.columns if c != "observed"]):
        raise ModelError("`normalise` with aggregate=False returned no sample columns.")
    return aligned[seed_cols].to_numpy(dtype=float).reshape(len(target_index), -1)


def _align_date_values(
    raw_v: np.ndarray,
    dates_idx: pd.Index,
    target_index: pd.Index,
    *,
    dates_unique: bool,
    order_dates: np.ndarray | None,
    sorted_idx: pd.Index | None,
    norm_log_flag: bool,
    is_mult: bool,
    is_log_space: bool,
) -> np.ndarray:
    if dates_unique:
        assert order_dates is not None and sorted_idx is not None
        v_ord = (
            np.maximum(np.expm1(raw_v[order_dates]), 0.0) if norm_log_flag else raw_v[order_dates]
        )
        vals = pd.Series(v_ord, index=sorted_idx).reindex(target_index).to_numpy(dtype=float)
    else:
        s_out = pd.Series(raw_v, index=dates_idx).groupby(level=0).mean()
        if norm_log_flag:
            s_out = pd.Series(
                np.maximum(np.expm1(s_out.to_numpy(dtype=float)), 0.0), index=s_out.index
            )
        vals = s_out.reindex(target_index).to_numpy(dtype=float)
    return (
        (np.maximum(vals, 0.0) if is_log_space else np.log1p(np.maximum(vals, 0.0)))
        if is_mult
        else vals
    )


def _prepare_date_aligner(
    dates_arr: np.ndarray,
) -> tuple[pd.Index, bool, np.ndarray | None, pd.Index | None]:
    dates_idx = pd.Index(dates_arr, name="date")
    dates_unique = bool(dates_idx.is_unique)
    order_dates = np.argsort(dates_arr, kind="mergesort") if dates_unique else None
    sorted_idx = pd.Index(dates_arr[order_dates], name="date") if order_dates is not None else None
    return dates_idx, dates_unique, order_dates, sorted_idx


def _try_rust_prep(
    model: object, df_work: pd.DataFrame, cfg: DecomposeConfig
) -> tuple[Any, np.ndarray, np.ndarray] | None:
    if not (
        normalise is _DEFAULT_NORMALISE
        and cfg.normalise_method in ("auto", "fast")
        and cfg.resample_pools is None
        and cfg.conditional_on is None
        and cfg.stratify_by is None
        and cfg.conditional_k is None
        and cfg.cache is None
    ):
        return None
    from ..core.rust_accel import extract_tree_ensemble, load_rust

    # Compiling the ensemble is pure Python, so check for the kernel itself, as
    # rolling and pdp do: without the extension, take the Python paths instead
    # of building a context whose calls can only fail.
    if load_rust() is None or (ens := extract_tree_ensemble(model)) is None:
        return None
    x_mat = ens.prepare_matrix(df_work)
    pool_frame = df_work if cfg.resample_df is None else cfg.resample_df
    w_mat = x_mat if pool_frame is df_work else ens.prepare_matrix(pool_frame)
    return None if (x_mat is None or w_mat is None) else (ens, x_mat, w_mat)


def _decom_normalise(
    df_work: pd.DataFrame,
    model: object,
    covariates: list[str],
    variables_resample: list[str],
    cfg: DecomposeConfig,
    *,
    n_cores_eff: int,
    aggregate: bool = True,
    stratify_by: str | Sequence[str] | None = None,
    log_transform: bool = False,
) -> pd.DataFrame:
    return normalise(
        df=df_work,
        model=model,
        covariates=covariates,
        variables_resample=variables_resample,
        n_samples=cfg.n_samples,
        replace=True,
        aggregate=aggregate,
        seed=cfg.seed,
        n_cores=n_cores_eff,
        resample_df=cfg.resample_df,
        resample_pools=cfg.resample_pools,
        conditional_on=cfg.conditional_on,
        stratify_by=stratify_by,
        conditional_k=cfg.conditional_k,
        log_transform=log_transform,
        memory_save=cfg.memory_save,
        cache=cfg.cache,
        method=cfg.normalise_method,
        n_strata=cfg.normalise_n_strata,
        n_anchors=cfg.normalise_n_anchors,
        sampling=cfg.sampling,
    )


def _finalise_emission_scale(
    result: pd.DataFrame,
    component_cols: Sequence[str],
    z_or_c_series: Mapping[str, np.ndarray],
    *,
    base_key: str,
    total_key: str,
    scale: str,
    is_log_space: bool,
    main_effects: Mapping[str, np.ndarray] | None = None,
    pairwise: Mapping[str, np.ndarray] | None = None,
) -> pd.DataFrame:
    raw_base, raw_total = (
        np.asarray(z_or_c_series[base_key], dtype=float),
        np.asarray(z_or_c_series[total_key], dtype=float),
    )
    if scale == "additive":
        base_mean = float(np.mean(raw_base))
        for col in component_cols:
            result[col] = np.asarray(z_or_c_series[col], dtype=float)
        for k, arr in (main_effects or {}).items():
            result[f"{k}_main"] = np.asarray(arr, dtype=float)
        for k, arr in (pairwise or {}).items():
            result[k] = np.asarray(arr, dtype=float)
        result["emi_total"], result["emi_noise"], result["emi_base"] = (
            raw_total,
            raw_base - base_mean,
            base_mean,
        )
        return result

    z_base = np.maximum(raw_base, 0.0) if is_log_space else np.log1p(np.maximum(raw_base, 0.0))
    z_total = np.maximum(raw_total, 0.0) if is_log_space else np.log1p(np.maximum(raw_total, 0.0))
    z_base_mean = float(np.mean(z_base))
    emi_total_c, emi_base_c = (
        np.maximum(np.expm1(z_total), 0.0),
        max(float(np.expm1(z_base_mean)), 0.0),
    )
    w = _lmdi_weight(emi_total_c, np.full_like(emi_total_c, emi_base_c))
    result["emi_total"], result["emi_base"], result["emi_noise"] = (
        emi_total_c,
        emi_base_c,
        w * (z_base - z_base_mean),
    )
    for col in component_cols:
        dz = (
            np.asarray(z_or_c_series[col], dtype=float)
            if col in z_or_c_series
            else np.zeros_like(z_total)
        )
        result[col], result[f"{col}_factor"] = w * dz, np.exp(dz)
    for k, arr in (main_effects or {}).items():
        result[f"{k}_main"] = w * np.asarray(arr, dtype=float)
    for k, arr in (pairwise or {}).items():
        result[k] = w * np.asarray(arr, dtype=float)
    return result


def _prepare_emi_run(
    df: pd.DataFrame,
    model: object | None,
    config: DecomposeConfig | None,
    kwargs: dict[str, Any],
    fn_name: str,
) -> tuple[DecomposeConfig, pd.DataFrame, object, list[str], pd.DataFrame, bool]:
    _cfg = _resolve_config(config=config, **kwargs)
    _cfg.n_samples = resolve_n_samples(_cfg.n_samples, _cfg.backend)
    _validate_shared_options(_cfg)
    if _cfg.groups is not None or _cfg.n_permutations is not None or _cfg.attribution is not None:
        raise ConfigError(
            f"`groups`, `n_permutations` and `attribution` apply to the meteorological decomposition (decom_met), not `{fn_name}`."
        )
    df_work, model_out, model_feats, observed_conc, is_log_space = _prepare_decomposition_frame(
        df, _cfg, model=model, drop_na_target=True, sort_by_importance=False
    )
    return (
        _cfg,
        df_work,
        model_out,
        model_feats,
        _date_result_frame(df_work["date"].to_numpy(), observed_conc),
        is_log_space,
    )


def decom_emi(
    df: pd.DataFrame,
    model: object | None = None,
    *,
    config: DecomposeConfig | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Emission-based decomposition sequentially fixing ``base -> date_unix -> day_julian -> weekday -> hour``."""
    _cfg, df_work, model, model_feats, result, is_log_space = _prepare_emi_run(
        df, model, config, kwargs, "decom_emi"
    )
    present_time_vars = ["base"] + _ordered_time_features(model_feats, df_work.columns)
    n_cores_eff, start = _effective_cores(_cfg.n_cores), time.time()
    resample_vars = [v for v in model_feats if v != "value"]
    is_mult = _cfg.scale == "multiplicative"
    norm_log_flag = bool(is_log_space and not is_mult)

    fits: dict[str, np.ndarray] = {}
    if (rust_ctx := _try_rust_prep(model, df_work, _cfg)) is not None:
        from ..core.rust_accel import rust_exact_normalise_multi

        ens, x_mat, w_mat = rust_ctx
        step_masks = np.zeros((len(present_time_vars), len(ens.feature_names)), dtype=np.uint8)
        cur_res = list(resample_vars)
        for idx_s, vfix in enumerate(present_time_vars):
            if vfix != "base":
                cur_res = [v for v in cur_res if v != vfix]
            rset = set(cur_res)
            for j_f, fname in enumerate(ens.feature_names):
                if fname in rset:
                    step_masks[idx_s, j_f] = 1
        if (raw_multi := rust_exact_normalise_multi(ens, x_mat, w_mat, step_masks)) is not None:
            dates_idx, dates_unique, order_dates, sorted_idx = _prepare_date_aligner(
                df_work["date"].to_numpy()
            )
            for idx_s, vfix in enumerate(present_time_vars):
                fits[vfix] = _align_date_values(
                    raw_multi[idx_s],
                    dates_idx,
                    result.index,
                    dates_unique=dates_unique,
                    order_dates=order_dates,
                    sorted_idx=sorted_idx,
                    norm_log_flag=norm_log_flag,
                    is_mult=is_mult,
                    is_log_space=is_log_space,
                )

    if not fits:
        for i, var_to_fix in enumerate(present_time_vars, start=1):
            if var_to_fix != "base":
                resample_vars = [v for v in resample_vars if v != var_to_fix]
            _log_decomposition_progress(_cfg.verbose, start, i, len(present_time_vars), var_to_fix)
            if (
                var_to_fix == "base"
                and _cfg.exact_base
                and _can_use_analytic_base(model, _cfg, model_feats, resample_vars)
            ):
                fits["base"] = _analytic_base_value(
                    df_work,
                    model,
                    _cfg,
                    is_log_space=is_log_space,
                    n_cores_eff=n_cores_eff,
                    n_rows=len(result),
                )
                continue
            with progress.part(i - 1, len(present_time_vars)):
                df_norm = _decom_normalise(
                    df_work,
                    model,
                    model_feats,
                    resample_vars,
                    _cfg,
                    n_cores_eff=n_cores_eff,
                    stratify_by=_step_stratify_by(_cfg.stratify_by, resample_vars),
                    log_transform=norm_log_flag,
                )
            vals = _normet_draws_array(df_norm, result.index, want_draws=False)
            fits[var_to_fix] = (
                (np.maximum(vals, 0.0) if is_log_space else np.log1p(np.maximum(vals, 0.0)))
                if is_mult
                else vals
            )

    series_map: dict[str, np.ndarray] = {
        "__base__": fits["base"],
        "__total__": fits[present_time_vars[-1]],
    }
    lower_fit = fits["base"]
    for var_to_fix in present_time_vars[1:]:
        series_map[var_to_fix], lower_fit = fits[var_to_fix] - lower_fit, fits[var_to_fix]
    return _finalise_emission_scale(
        result,
        present_time_vars[1:],
        series_map,
        base_key="__base__",
        total_key="__total__",
        scale=_cfg.scale,
        is_log_space=True if is_mult else is_log_space,
    )


def decom_emi_shapley(
    df: pd.DataFrame,
    model: object | None = None,
    *,
    config: DecomposeConfig | None = None,
    include_interactions: bool = True,
    exact_base: bool | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Order-independent exact Shapley decomposition over present time-scale components."""
    _cfg, df_work, model, model_feats, result, is_log_space = _prepare_emi_run(
        df, model, config, kwargs, "decom_emi_shapley"
    )
    use_exact_base = bool(_cfg.exact_base) if exact_base is None else bool(exact_base)
    time_players = _ordered_time_features(model_feats, df_work.columns)
    n_cores_eff, is_mult = _effective_cores(_cfg.n_cores), _cfg.scale == "multiplicative"
    norm_log_flag = bool(is_log_space and not is_mult)
    players: list[_Player] = [(t, [t]) for t in time_players]
    met_vars = [v for v in model_feats if v != "value" and v not in time_players]
    met_set = set(met_vars)

    prefetched_emi: dict[frozenset[str], np.ndarray] = {}
    if time_players and (rust_ctx := _try_rust_prep(model, df_work, _cfg)) is not None:
        from ..core.rust_accel import rust_exact_normalise_multi

        ens, x_mat, w_mat = rust_ctx
        k_t = len(time_players)
        if k_t <= _SHAPLEY_EXACT_MAX:
            coal_keys: list[frozenset[str]] = []
            masks = np.zeros((1 << k_t, len(ens.feature_names)), dtype=np.uint8)
            for m_idx in range(1 << k_t):
                rtime = frozenset(time_players[b] for b in range(k_t) if (m_idx >> b) & 1)
                coal_keys.append(rtime)
                rset = met_set | rtime
                for jf, fn in enumerate(ens.feature_names):
                    if fn in rset:
                        masks[m_idx, jf] = 1
            if (raw_multi := rust_exact_normalise_multi(ens, x_mat, w_mat, masks)) is not None:
                dates_idx, dates_unique, order_dates, sorted_idx = _prepare_date_aligner(
                    df_work["date"].to_numpy()
                )
                for m_idx, rtime in enumerate(coal_keys):
                    prefetched_emi[rtime] = _align_date_values(
                        raw_multi[m_idx],
                        dates_idx,
                        result.index,
                        dates_unique=dates_unique,
                        order_dates=order_dates,
                        sorted_idx=sorted_idx,
                        norm_log_flag=norm_log_flag,
                        is_mult=is_mult,
                        is_log_space=is_log_space,
                    )

    fused_emi_eval: Callable[[list[str]], np.ndarray] | None = None
    if (
        not prefetched_emi
        and not _cfg.memory_save
        and _cfg.cache is None
        and _cfg.conditional_k is None
        and _cfg.stratify_by is None
        and int(_cfg.n_samples or 0) > 0
        and normalise is _DEFAULT_NORMALISE
        and callable(getattr(model, "predict", None))
    ):
        fused_emi_eval = _build_fused_coalition_evaluator(
            df_work,
            model,
            model_feats,
            [v for v in model_feats if v != "value"],
            _cfg,
            result.index,
            norm_log_flag=norm_log_flag,
            is_mult=is_mult,
            is_log_space=is_log_space,
            n_cores_eff=n_cores_eff,
        )

    def value_of(resample_time: list[str]) -> np.ndarray:
        rkey = frozenset(resample_time)
        if rkey in prefetched_emi:
            return prefetched_emi[rkey]
        full_res = [v for v in model_feats if v != "value" and (v in met_set or v in rkey)]
        if (
            rkey == frozenset(time_players)
            and use_exact_base
            and _can_use_analytic_base(model, _cfg, model_feats, full_res)
        ):
            return _analytic_base_value(
                df_work,
                model,
                _cfg,
                is_log_space=is_log_space,
                n_cores_eff=n_cores_eff,
                n_rows=len(result),
            )
        if fused_emi_eval is not None:
            return fused_emi_eval(full_res)
        df_norm = _decom_normalise(
            df_work,
            model,
            model_feats,
            full_res,
            _cfg,
            n_cores_eff=n_cores_eff,
            stratify_by=_step_stratify_by(_cfg.stratify_by, full_res),
            log_transform=norm_log_flag,
        )
        vals = _normet_draws_array(df_norm, result.index, want_draws=False)
        return (
            (np.maximum(vals, 0.0) if is_log_space else np.log1p(np.maximum(vals, 0.0)))
            if is_mult
            else vals
        )

    raw_base, phi, coal_vals, _ = _attribute_core(
        players,
        value_of,
        method="shapley",
        n_permutations=None,
        seed=_cfg.seed,
        verbose=_cfg.verbose,
    )
    main_eff, pair_eff = (
        _compute_interaction_indices(time_players, coal_vals, phi)
        if include_interactions and len(time_players) >= 2
        else (None, None)
    )
    series_map: dict[str, np.ndarray] = {
        "__base__": raw_base,
        "__total__": coal_vals[frozenset(range(len(players)))],
        **{n: phi[n] for n in time_players},
    }
    return _finalise_emission_scale(
        result,
        time_players,
        series_map,
        base_key="__base__",
        total_key="__total__",
        scale=_cfg.scale,
        is_log_space=True if is_mult else is_log_space,
        main_effects=main_eff,
        pairwise=pair_eff,
    )


def _build_fused_coalition_evaluator(
    df_work: pd.DataFrame,
    model: object,
    feat_sorted: list[str],
    all_resample_vars: list[str],
    cfg: DecomposeConfig,
    target_index: pd.Index,
    *,
    norm_log_flag: bool,
    is_mult: bool,
    is_log_space: bool,
    n_cores_eff: int,
) -> Callable[[list[str]], np.ndarray]:
    """Precompute Common-Random-Number pool draw plans once across all coalitions."""
    _, df_checked, _, _, _, df_strata, pool_strata_map, draws_all = _prepare_resample_context(
        df_work,
        feat_sorted,
        all_resample_vars,
        resample_df=cfg.resample_df,
        resample_pools=cfg.resample_pools,
        conditional_on=cfg.conditional_on,
        stratify_by=cfg.stratify_by,
    )
    n_samples, n_rows = int(cfg.n_samples or 300), len(df_checked)
    random_seeds = _mc_seeds(cfg.seed, n_samples)
    eff_batch_size = int(
        max(
            1,
            min(
                (400 * 1024**2) // max(int(df_checked.memory_usage(deep=True).sum()), 1), n_samples
            ),
        )
    )
    seeds_batched = [
        random_seeds[i : i + eff_batch_size] for i in range(0, n_samples, eff_batch_size)
    ]
    dates_idx, dates_unique, order_dates, sorted_idx = _prepare_date_aligner(
        df_checked["date"].to_numpy()
    )

    stream_specs = [(list(cols), pool[cols].to_numpy(), stream) for stream, cols, pool in draws_all]
    batch_draw_idx: list[list[np.ndarray]] = []
    sample_offset = 0
    cycle_cache: dict[tuple[Any, ...], Any] = {}
    for batch_seeds in seeds_batched:
        b_size = len(batch_seeds)
        positions = list(range(sample_offset, sample_offset + b_size))
        sample_offset += b_size
        plans = []
        for _cols, values, stream in stream_specs:
            p_strata, idx = pool_strata_map.get(stream), np.empty((b_size, n_rows), dtype=np.int64)
            for i, (s, pos) in enumerate(zip(batch_seeds, positions, strict=True)):
                idx[i] = _draw_sample_indices(
                    stream,
                    int(s),
                    base_seed=cfg.seed,
                    sample_pos=int(pos),
                    n_pool=len(values),
                    n_rows=n_rows,
                    replace=True,
                    df_strata=df_strata,
                    p_strata=p_strata,
                    cycle_cache=cycle_cache,
                    sampling=cfg.sampling,
                )
            plans.append(idx)
        batch_draw_idx.append(plans)

    zero_pass_cache: np.ndarray | None = None

    def _eval_coalition(resample: list[str]) -> np.ndarray:
        nonlocal zero_pass_cache
        if not resample:
            if zero_pass_cache is None:
                vals_zero = (
                    pd.Series(
                        ml_predict(model, df_checked, num_threads=n_cores_eff), index=dates_idx
                    )
                    .groupby(level=0)
                    .mean()
                    .reindex(target_index)
                    .to_numpy(dtype=float)
                )
                if norm_log_flag:
                    vals_zero = np.maximum(np.expm1(vals_zero), 0.0)
                zero_pass_cache = (
                    (
                        np.maximum(vals_zero, 0.0)
                        if is_log_space
                        else np.log1p(np.maximum(vals_zero, 0.0))
                    )
                    if is_mult
                    else vals_zero
                )
            return zero_pass_cache
        res_set, sum_norm, n_completed = set(resample), np.zeros(n_rows, dtype=np.float64), 0
        for b_idx, batch_seeds in enumerate(seeds_batched):
            b_size = len(batch_seeds)
            parts: dict[str, np.ndarray] = {
                c: np.tile(df_checked[c].to_numpy(), b_size)
                for c in df_checked.columns
                if c not in res_set
            }
            for s_idx, (cols, values, _stream) in enumerate(stream_specs):
                if needed := [j for j, c in enumerate(cols) if c in res_set]:
                    picked = values[batch_draw_idx[b_idx][s_idx].ravel()]
                    for j in needed:
                        parts[cols[j]] = picked[:, j]
            for c in df_checked.columns:
                if c not in parts:
                    parts[c] = np.tile(df_checked[c].to_numpy(), b_size)
            sum_norm += (
                ml_predict(
                    model,
                    pd.DataFrame({c: parts[c] for c in df_checked.columns}),
                    num_threads=n_cores_eff,
                )
                .reshape(b_size, n_rows)
                .sum(axis=0)
            )
            n_completed += b_size
        return _align_date_values(
            sum_norm / float(n_completed),
            dates_idx,
            target_index,
            dates_unique=dates_unique,
            order_dates=order_dates,
            sorted_idx=sorted_idx,
            norm_log_flag=norm_log_flag,
            is_mult=is_mult,
            is_log_space=is_log_space,
        )

    return _eval_coalition


def _run_met_attribution(
    df_work: pd.DataFrame,
    model: object,
    feat_sorted: list[str],
    players: list[_Player],
    method: str,
    cfg: DecomposeConfig,
    observed_conc: np.ndarray,
    is_log_space: bool,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[frozenset[int], np.ndarray]]:
    result = _date_result_frame(df_work["date"].to_numpy(), observed_conc)
    n_cores_eff, want_draws, is_mult = (
        _effective_cores(cfg.n_cores),
        bool(cfg.return_uncertainty),
        cfg.scale == "multiplicative",
    )
    norm_log_flag = bool(is_log_space and not is_mult)

    def _output_scale(values: np.ndarray) -> np.ndarray:
        return (
            np.maximum(np.expm1(values), 0.0)
            if norm_log_flag
            else (
                (np.maximum(values, 0.0) if is_log_space else np.log1p(np.maximum(values, 0.0)))
                if is_mult
                else values
            )
        )

    core_fast_ok = (
        cfg.cache is None
        and cfg.conditional_k is None
        and int(cfg.n_samples or 0) > 0
        and normalise is _DEFAULT_NORMALISE
        and callable(getattr(model, "predict", None))
    )
    base_fast_ok = core_fast_ok and not want_draws
    rust_ctx = _try_rust_prep(model, df_work, cfg) if core_fast_ok else None
    n_pool_fpc = len(df_work if cfg.resample_df is None else cfg.resample_df)
    apply_balanced_fpc = (
        cfg.sampling == "balanced"
        and cfg.stratify_by is None
        and cfg.resample_pools is None
        and cfg.conditional_on is None
        and cfg.conditional_k is None
        and n_pool_fpc > 0
    )

    def _fpc_factor(n_draws: int) -> float:
        if not apply_balanced_fpc or n_draws <= 0:
            return 1.0
        return float(_cycle_factor(np.array([n_pool_fpc]), n_draws)[0])

    value_of: Callable[[list[str]], np.ndarray]
    attribution_span: contextlib.AbstractContextManager[Any] = contextlib.nullcontext()
    if rust_ctx is not None:
        from ..core.rust_accel import rust_exact_normalise

        ens, x_mat, w_mat = rust_ctx
        dates_idx, dates_unique, order_dates, sorted_idx = _prepare_date_aligner(
            df_work["date"].to_numpy()
        )
        fnames = ens.feature_names
        prefetched = _prefetch_coalitions(ens, x_mat, w_mat, players, method, cfg.n_permutations)
        if prefetched and not want_draws:
            attribution_span = progress.part(19, 20)

        def value_of(resample: list[str]) -> np.ndarray:
            rset = set(resample)
            raw_v = prefetched.pop(frozenset(rset), None)
            if (
                raw_v is None
                and (
                    raw_v := rust_exact_normalise(
                        ens,
                        x_mat,
                        w_mat,
                        np.array([1 if c in rset else 0 for c in fnames], dtype=np.uint8),
                    )
                )
                is None
            ):
                raise RuntimeError("normet_rust unavailable")
            point = _align_date_values(
                raw_v,
                dates_idx,
                result.index,
                dates_unique=dates_unique,
                order_dates=order_dates,
                sorted_idx=sorted_idx,
                norm_log_flag=norm_log_flag,
                is_mult=is_mult,
                is_log_space=is_log_space,
            )
            if not want_draws:
                return point
            if not rset:
                return np.repeat(point[:, None], max(1, int(cfg.n_samples or 1)), axis=1)
            df_norm = _decom_normalise(
                df_work,
                model,
                feat_sorted,
                resample,
                cfg,
                n_cores_eff=n_cores_eff,
                aggregate=False,
                stratify_by=cfg.stratify_by,
                log_transform=False,
            )
            raw_draws = np.asarray(
                _normet_draws_array(df_norm, result.index, want_draws=True), dtype=float
            )
            draws = _output_scale(raw_draws)
            fpc = _fpc_factor(draws.shape[1])
            if fpc == 0.0:
                return np.repeat(point[:, None], draws.shape[1], axis=1)
            return point[:, None] + (draws - draws.mean(axis=1, keepdims=True)) * fpc
    elif base_fast_ok and not cfg.memory_save:
        value_of = _build_fused_coalition_evaluator(
            df_work,
            model,
            feat_sorted,
            [f for _, feats in players for f in feats],
            cfg,
            result.index,
            norm_log_flag=norm_log_flag,
            is_mult=is_mult,
            is_log_space=is_log_space,
            n_cores_eff=n_cores_eff,
        )
    else:

        def value_of(resample: list[str]) -> np.ndarray:
            df_norm = _decom_normalise(
                df_work,
                model,
                feat_sorted,
                resample,
                cfg,
                n_cores_eff=n_cores_eff,
                aggregate=not want_draws,
                stratify_by=cfg.stratify_by,
                log_transform=False if want_draws else norm_log_flag,
            )
            arr = _normet_draws_array(df_norm, result.index, want_draws=want_draws)
            if not want_draws:
                return (
                    (np.maximum(arr, 0.0) if is_log_space else np.log1p(np.maximum(arr, 0.0)))
                    if is_mult
                    else arr
                )
            raw = np.asarray(arr, dtype=float)
            point, draws = _output_scale(raw.mean(axis=1)), _output_scale(raw)
            fpc = _fpc_factor(draws.shape[1]) if resample else 0.0
            if fpc == 0.0:
                return np.repeat(point[:, None], draws.shape[1], axis=1)
            return point[:, None] + (draws - draws.mean(axis=1, keepdims=True)) * fpc

    with attribution_span:
        raw_emi, raw_contribs, raw_values, perm_se = _attribute_core(
            players,
            value_of,
            method=method,
            n_permutations=cfg.n_permutations,
            seed=cfg.seed,
            verbose=cfg.verbose,
        )
    mean_values = {s: _mean_series(v) for s, v in raw_values.items()}
    mean_contribs = {name: _mean_series(arr) for name, arr in raw_contribs.items()}
    uncertainty_cols: dict[str, np.ndarray] | None = None
    factor_cols: dict[str, np.ndarray] | None = None

    if not is_mult:
        emi_out, contribs_out, out_values = mean_values[frozenset()], mean_contribs, mean_values
        if want_draws:
            uncertainty_cols = {
                "emi_total_se": _mc_se(raw_emi),
                **{
                    f"{name}_se": np.hypot(_mc_se(arr), perm_se[name])
                    for name, arr in raw_contribs.items()
                },
            }
    else:
        emi_out, pred_c = (
            np.maximum(np.expm1(mean_values[frozenset()]), 0.0),
            np.maximum(np.expm1(mean_values[frozenset(range(len(players)))]), 0.0),
        )
        w = _lmdi_weight(pred_c, emi_out)
        contribs_out = {name: w * dz for name, dz in mean_contribs.items()}
        factor_cols = {f"{name}_factor": np.exp(dz) for name, dz in mean_contribs.items()}
        out_values = {s: w * z_s for s, z_s in mean_values.items()}
        if want_draws:
            uncertainty_cols = {
                "emi_total_se": (1.0 + np.maximum(emi_out, 0.0)) * _mc_se(raw_emi),
                **{
                    f"{name}_se": np.abs(w) * np.hypot(_mc_se(arr), perm_se[name])
                    for name, arr in raw_contribs.items()
                },
            }

    return (
        _met_result(
            result,
            emi_out,
            contribs_out,
            include_diagnostics=cfg.include_diagnostics,
            uncertainty=uncertainty_cols,
            factors=factor_cols,
        ),
        contribs_out,
        out_values,
    )


def _prepare_met_run(
    df: pd.DataFrame, model: object | None, _cfg: DecomposeConfig
) -> tuple[pd.DataFrame, object, list[str], np.ndarray, bool, list[_Player], str]:
    _attribution_method(_cfg)
    df_work, model_out, feat_sorted, observed_conc, is_log_space = _prepare_decomposition_frame(
        df, _cfg, model=model, drop_na_target=False, sort_by_importance=True
    )
    players, method = _attribution_plan(
        [f for f in feat_sorted if not _is_time_feature(f)], _cfg, default_order=list
    )
    return df_work, model_out, feat_sorted, observed_conc, is_log_space, players, method


def decom_met(
    df: pd.DataFrame,
    model: object | None = None,
    *,
    config: DecomposeConfig | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Meteorological decomposition by nested normalisation (sequential or Shapley)."""
    _cfg = _resolve_config(config=config, **kwargs)
    _cfg.n_samples = resolve_n_samples(_cfg.n_samples, _cfg.backend)
    df_work, model, feat_sorted, observed_conc, is_log_space, players, method = _prepare_met_run(
        df, model, _cfg
    )
    return _run_met_attribution(
        df_work, model, feat_sorted, players, method, _cfg, observed_conc, is_log_space
    )[0]


def shapley_interactions(
    df: pd.DataFrame,
    model: object | None = None,
    *,
    config: DecomposeConfig | None = None,
    **kwargs: Any,
) -> ShapleyInteractionResult:
    """Decompose meteorological attribution into pure main effects and pairwise Grabisch-Roubens interactions."""
    _cfg = _resolve_config(config=config, **kwargs)
    _cfg.n_samples = resolve_n_samples(_cfg.n_samples, _cfg.backend)
    if _cfg.attribution not in (None, "shapley"):
        raise ConfigError("`shapley_interactions` requires attribution='shapley'.")
    if _cfg.n_permutations is not None:
        raise ConfigError(
            "`shapley_interactions` requires exact Shapley over all 2**k coalitions (`n_permutations=None`)."
        )
    _cfg.attribution, _cfg.include_diagnostics = "shapley", True
    df_work, model, feat_sorted, observed_conc, is_log_space, players, method = _prepare_met_run(
        df, model, _cfg
    )
    player_names = [p[0] for p in players]

    frame, contribs, coal_values = _run_met_attribution(
        df_work, model, feat_sorted, players, method, _cfg, observed_conc, is_log_space
    )
    main_dict, pair_dict = _compute_interaction_indices(player_names, coal_values, contribs)
    main_df, pair_df = (
        pd.DataFrame(main_dict, index=frame.index),
        pd.DataFrame(pair_dict, index=frame.index),
    )

    k = len(player_names)
    mean_mat = pd.DataFrame(np.zeros((k, k), dtype=float), index=player_names, columns=player_names)
    std_mat = pd.DataFrame(np.zeros((k, k), dtype=float), index=player_names, columns=player_names)
    summary_rows: list[dict[str, Any]] = []

    def _record(term: str, kind: str, arr: np.ndarray, i: int, j: int) -> None:
        m_val, s_val = float(np.mean(arr)), float(np.std(arr))
        mean_mat.iloc[i, j] = mean_mat.iloc[j, i] = m_val
        std_mat.iloc[i, j] = std_mat.iloc[j, i] = s_val
        summary_rows.append(
            {
                "term": term,
                "kind": kind,
                "mean": m_val,
                "std": s_val,
                "mean_abs": float(np.mean(np.abs(arr))),
                "max_abs": float(np.max(np.abs(arr))) if arr.size else 0.0,
            }
        )

    for i, name in enumerate(player_names):
        _record(name, "main", main_df[name].to_numpy(dtype=float), i, i)
    for i in range(k):
        for j in range(i + 1, k):
            pname = f"{player_names[i]}:{player_names[j]}"
            _record(pname, "interaction", pair_df[pname].to_numpy(dtype=float), i, j)

    summary_df = pd.DataFrame(summary_rows, columns=_INTERACTION_SUMMARY_COLUMNS)
    if not summary_df.empty:
        summary_df = summary_df.sort_values(
            ["std", "mean_abs"], ascending=[False, False]
        ).reset_index(drop=True)
    return ShapleyInteractionResult(
        decomposition=frame,
        main_effects=main_df,
        pairwise=pair_df,
        mean_matrix=mean_mat,
        std_matrix=std_mat,
        summary=summary_df,
    )


def _impute_from_train(train: pd.DataFrame, frames: Sequence[pd.DataFrame]) -> list[pd.DataFrame]:
    medians = {
        str(c): float(train[c].median())
        for c in train.select_dtypes(include=[np.number]).columns
        if train[c].isna().any()
    }
    modes = {
        str(c): m.iloc[0]
        for c in train.select_dtypes(include=["object", "category"]).columns
        if train[c].isna().any() and not (m := train[c].mode(dropna=True)).empty
    }
    filled: list[pd.DataFrame] = []
    for frame in frames:
        out = frame.copy()
        for col, med in medians.items():
            if col in out.columns:
                try:
                    out[col] = out[col].fillna(med)
                except (TypeError, ValueError):
                    out[col] = out[col].astype(float).fillna(med)
        for col, mode in modes.items():
            if col in out.columns:
                out[col] = out[col].fillna(mode)
        filled.append(out)
    return filled


def cross_fit_decompose(
    df: pd.DataFrame,
    *,
    target: str = "value",
    covariates: Sequence[str],
    backend: str = "lightgbm",
    method: str = "meteorology",
    n_folds: int = 5,
    block_freq: str | None = None,
    embargo_hours: float = 0.0,
    resample_pool: str = "full",
    config: DecomposeConfig | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Out-of-fold temporally blocked decomposition to prevent emission absorption.

    Equal timestamps stay together. Reconstruct emission totals by adding
    emi_base, emi_fold_offset, emi_noise and the time contributions. For
    multiplicative reconstruction multiply 1 + emi_base by the time factors,
    emi_fold_offset_factor and emi_noise_factor, then subtract one.
    """
    _cfg = _resolve_config(
        config=config, target=target, covariates=list(covariates), backend=backend, **kwargs
    )
    _cfg.n_samples = resolve_n_samples(_cfg.n_samples, _cfg.backend)
    _validate_shared_options(_cfg)
    if is_chronos_backend(_cfg.backend):
        raise ConfigError("`cross_fit_decompose` applies to trained AutoML backends, not chronos.")
    if method not in ("emission", "meteorology", "emission_shapley"):
        raise ConfigError(
            f"Unsupported `method` {method!r}: expected 'meteorology', 'emission', or 'emission_shapley'."
        )
    if resample_pool not in ("full", "train"):
        raise ConfigError(f"`resample_pool` must be 'full' or 'train', got {resample_pool!r}.")
    if float(embargo_hours) < 0.0:
        raise ConfigError(f"`embargo_hours` must be non-negative, got {embargo_hours!r}.")
    if not _cfg.covariates:
        raise ConfigError("`covariates` must be non-empty.")
    if df is None:
        raise DataError("`df` must be provided.")
    if method == "meteorology":
        _attribution_method(_cfg)

    work = process_date(df.copy()) if "date" not in df.columns else df.copy()
    if "date" not in work.columns or _cfg.target not in work.columns:
        raise DataError(f"`df` must contain 'date' and target column {_cfg.target!r}.")
    if _cfg.target != "value":
        work = work.rename(columns={_cfg.target: "value"})
    work = (
        work.loc[work["date"].notna() & work["value"].notna()]
        .sort_values("date")
        .reset_index(drop=True)
    )
    if work.empty:
        raise DataError("No valid dated observations available for `cross_fit_decompose`.")
    use_covs = [str(c) for c in _cfg.covariates]
    work = _ensure_time_vars(work, use_covs, _cfg.verbose)
    if not (use_covs := [c for c in use_covs if c in work.columns]):
        raise DataError("No requested covariates found in `df`.")

    is_log_work, work_fit = bool(_cfg.log_transform), work.copy()
    if _cfg.scale == "multiplicative" and not is_log_work:
        if (work_fit["value"].to_numpy(dtype=float) < 0.0).any():
            raise DataError("Cannot apply scale='multiplicative' with negative target values.")
        work_fit, is_log_work = log1p_target(work_fit, "value"), True

    if block_freq is not None:
        folds: list[np.ndarray] = [
            grp.index.to_numpy(dtype=int)
            for _, grp in work_fit.groupby(pd.Grouper(key="date", freq=block_freq), sort=True)
            if not grp.empty
        ]
    else:
        starts = np.flatnonzero(~work_fit["date"].duplicated().to_numpy())
        if int(n_folds) < 2 or int(n_folds) > len(starts):
            raise ConfigError(
                f"`n_folds` must be between 2 and the number of timestamps ({len(starts)}), got {n_folds}."
            )
        cuts = [chunk[0] for chunk in np.array_split(starts, int(n_folds))[1:]]
        folds = list(np.split(np.arange(len(work_fit)), cuts))
    if len(folds) < 2:
        raise DataError("Temporal partitioning produced fewer than 2 non-empty folds.")

    dates, delta = pd.DatetimeIndex(work_fit["date"]), pd.Timedelta(hours=float(embargo_hours))
    dispatch = {
        "meteorology": decom_met,
        "emission": decom_emi,
        "emission_shapley": decom_emi_shapley,
    }[method]
    parts: list[pd.DataFrame] = []
    for f_idx, test_idx in enumerate(folds):
        if float(embargo_hours) > 0.0:
            train_mask = np.asarray(
                (dates < (dates[test_idx].min() - delta))
                | (dates > (dates[test_idx].max() + delta)),
                dtype=bool,
            )
        else:
            train_mask = np.ones(len(work_fit), dtype=bool)
            train_mask[test_idx] = False
        if not train_mask.any():
            raise DataError(
                f"Fold {f_idx} has zero training rows after embargo ({embargo_hours} h)."
            )
        df_tr_raw, df_te_raw = (
            work_fit.iloc[train_mask].reset_index(drop=True),
            work_fit.iloc[test_idx].reset_index(drop=True),
        )
        if _cfg.resample_df is not None:
            df_train, df_test = _impute_from_train(df_tr_raw, [df_tr_raw, df_te_raw])
            fold_pool = _cfg.resample_df
        else:
            df_train, df_test, fold_pool = _impute_from_train(
                df_tr_raw,
                [df_tr_raw, df_te_raw, work_fit if resample_pool == "full" else df_tr_raw],
            )
        fold_model = train_model(
            df=df_train,
            target="value",
            backend=_cfg.backend or "lightgbm",
            covariates=use_covs,
            model_config=_cfg.model_config,
            seed=_cfg.seed + f_idx,
            verbose=_cfg.verbose,
            n_cores=_cfg.n_cores,
            cache=_cfg.cache,
        )
        fold_cfg = _resolve_config(
            config=_cfg,
            target="value",
            covariates=use_covs,
            resample_df=fold_pool,
            log_transform=is_log_work,
        )
        parts.append(dispatch(df_test, model=fold_model, config=fold_cfg))

    stitched = pd.concat(parts, axis=0).sort_index()
    if method == "meteorology":
        stitched["met_total"] = stitched["observed"] - stitched["emi_total"]
        stitched["met_base"] = float(stitched["met_total"].mean())
        c_cols = [
            c
            for c in stitched.columns
            if c not in _MET_RESULT_COLUMNS
            and not _is_time_feature(str(c))
            and not str(c).endswith(("_se", "_factor"))
        ]
        c_sum = stitched[c_cols].sum(axis=1) if c_cols else 0.0
        stitched["met_noise"] = stitched["met_total"] - (stitched["met_base"] + c_sum)
        if _cfg.include_diagnostics:
            stitched["predicted"], stitched["met_explained"], stitched["residual"] = (
                stitched["emi_total"] + c_sum,
                c_sum,
                stitched["observed"] - (stitched["emi_total"] + c_sum),
            )
    elif "emi_base" in stitched.columns and "emi_noise" in stitched.columns:
        comp_cols = [
            c for c in _ordered_time_features(use_covs, stitched.columns) if c in stitched.columns
        ]
        # A fold intercept is not a player. Keep its contrast separate, even
        # when an exact pool makes the within-fold baseline noise zero.
        local = stitched["emi_base"].to_numpy(dtype=float)
        if _cfg.scale == "multiplicative":
            total = stitched["emi_total"].to_numpy(dtype=float)
            z_local = np.log1p(local)
            z_global = float(z_local.mean())
            global_base = float(np.expm1(z_global))
            w = _lmdi_weight(total, np.full_like(total, global_base))
            ratio = w / _lmdi_weight(total, local)
            terms = set(comp_cols) | {f"{c}_main" for c in comp_cols} | {"emi_noise"}
            for name in stitched.columns:
                if name in terms or (":" in name and name.split(":", 1)[0] in comp_cols):
                    stitched[name] = stitched[name].to_numpy(dtype=float) * ratio
            stitched["emi_fold_offset"] = w * (z_local - z_global)
            stitched["emi_fold_offset_factor"] = np.exp(z_local - z_global)
            stitched["emi_noise_factor"] = np.exp(stitched["emi_noise"] / w)
        else:
            global_base = float(local.mean())
            stitched["emi_fold_offset"] = local - global_base
        stitched["emi_base"] = global_base
    return stitched


def _predict_tree_contrib(
    model: object, X: pd.DataFrame, feat_names: list[str], n_cores: int | None
) -> np.ndarray:
    pred_fn = getattr(model, "predict_contrib", None)
    if callable(pred_fn):
        try:
            arr = np.asarray(pred_fn(X, num_threads=n_cores), dtype=float)
        except TypeError:
            arr = np.asarray(pred_fn(X), dtype=float)
    else:
        inner = (
            getattr(getattr(model, "model", None), "estimator", None)
            or getattr(model, "model", None)
            or model
        )
        booster = getattr(inner, "booster_", None)
        if inner.__class__.__name__.startswith("LGBM") and callable(
            inner_pred := getattr(inner, "predict", None)
        ):
            arr = np.asarray(inner_pred(X, pred_contrib=True), dtype=float)
        elif hasattr(inner, "get_booster"):
            import xgboost as xgb

            try:
                dmat = xgb.DMatrix(X, feature_names=feat_names, enable_categorical=True)
            except (TypeError, ValueError):
                dmat = xgb.DMatrix(X.to_numpy(dtype=float), feature_names=feat_names)
            arr = np.asarray(inner.get_booster().predict(dmat, pred_contribs=True), dtype=float)
        elif booster is not None and callable(getattr(booster, "predict", None)):
            try:
                arr = np.asarray(booster.predict(X, pred_contrib=True), dtype=float)
            except (TypeError, ValueError):
                arr = np.asarray(
                    booster.predict(X.to_numpy(dtype=float), pred_contrib=True), dtype=float
                )
        else:
            raise ModelError(
                f"Model type {type(model).__name__!r} does not expose TreeSHAP pred_contrib."
            )
    expected_shape = (len(X), len(feat_names) + 1)
    if arr.ndim != 2 or arr.shape != expected_shape:
        raise ModelError(
            f"TreeSHAP contribution shape mismatch: expected {expected_shape}, got {arr.shape}."
        )
    return arr


def decom_met_treeshap(
    df: pd.DataFrame,
    model: object,
    *,
    target: str = "value",
    groups: Mapping[str, Sequence[str]] | None = None,
    include_diagnostics: bool = True,
    log_transform: bool = False,
    scale: str = "additive",
    n_cores: int | None = None,
) -> pd.DataFrame:
    """Observational path-dependent TreeSHAP meteorological attribution for tree models."""
    if df is None:
        raise DataError("`df` must be provided.")
    if scale not in ("additive", "multiplicative"):
        raise ConfigError(f"`scale` must be 'additive' or 'multiplicative', got {scale!r}.")
    work = process_date(df.copy()) if "date" not in df.columns else df.copy()
    if "date" not in work.columns or target not in work.columns:
        raise DataError(f"`df` must contain 'date' and target column {target!r}.")
    work = work.loc[work["date"].notna()].sort_values("date").reset_index(drop=True)
    try:
        feat_names = [str(c) for c in model_feature_names(model)]
    except Exception:
        try:
            feat_names = [str(c) for c in extract_features(model)]
        except Exception as exc:
            raise ModelError("Could not extract feature names from `model` for TreeSHAP.") from exc
    work = _ensure_time_vars(work, feat_names, False)
    if missing := [f for f in feat_names if f not in work.columns]:
        raise DataError(f"`df` is missing model features required for TreeSHAP: {missing}")

    obs_raw = pd.to_numeric(work[target], errors="coerce").to_numpy(dtype=float)
    obs_conc = np.maximum(np.expm1(obs_raw), 0.0) if log_transform else obs_raw
    arr = _predict_tree_contrib(model, work[feat_names], feat_names, _effective_cores(n_cores))
    shap_by_feat = {f: arr[:, i] for i, f in enumerate(feat_names)}
    emi_raw = arr[:, -1].copy() + sum(
        (shap_by_feat[t] for t in feat_names if _is_time_feature(t)), np.zeros(len(work))
    )
    met_feats = [f for f in feat_names if not _is_time_feature(f)]
    raw_contribs = (
        {
            name: np.sum([shap_by_feat[f] for f in g_feats], axis=0)
            for name, g_feats in _players_from_groups(groups, met_feats)
        }
        if groups is not None
        else {f: shap_by_feat[f] for f in met_feats}
    )

    factor_cols: dict[str, np.ndarray] | None = None
    if log_transform or scale == "multiplicative":
        pred_raw = emi_raw + sum(raw_contribs.values(), np.zeros(len(work)))
        if log_transform:
            z_emi = np.maximum(emi_raw, 0.0)
            z_pred = np.maximum(pred_raw, 0.0)
            raw_dz_total = pred_raw - emi_raw
            eff_dz_total = z_pred - z_emi
            clamp_ratio = np.divide(
                eff_dz_total, raw_dz_total, out=(emi_raw > 0).astype(float), where=raw_dz_total != 0
            )
            dz_contribs = {k: v * clamp_ratio for k, v in raw_contribs.items()}
            emi_total = np.maximum(np.expm1(z_emi), 0.0)
            pred_c = np.maximum(np.expm1(z_pred), 0.0)
        else:
            emi_total = np.maximum(emi_raw, 0.0)
            pred_c = np.maximum(pred_raw, 0.0)
            z_emi, z_pred = np.log1p(emi_total), np.log1p(pred_c)
            raw_dc_total = pred_raw - emi_raw
            # log1p secant via its reciprocal logarithmic mean, including ties.
            conv_ratio = np.divide(
                pred_c - emi_total,
                raw_dc_total,
                out=(emi_raw > 0).astype(float),
                where=raw_dc_total != 0,
            ) / _lmdi_weight(pred_c, emi_total)
            dz_contribs = {k: v * conv_ratio for k, v in raw_contribs.items()}
        w = _lmdi_weight(pred_c, emi_total)
        contributions = {k: w * dz for k, dz in dz_contribs.items()}
        if scale == "multiplicative":
            factor_cols = {f"{k}_factor": np.exp(dz) for k, dz in dz_contribs.items()}
    else:
        emi_total = emi_raw
        contributions = raw_contribs

    return _met_result(
        _date_result_frame(work["date"].to_numpy(), obs_conc),
        emi_total,
        contributions,
        include_diagnostics=include_diagnostics,
        factors=factor_cols,
    )


def compare_attributions(
    interventional: pd.DataFrame, conditional: pd.DataFrame, *, cols: Sequence[str] | None = None
) -> pd.DataFrame:
    """Compare interventional vs. conditional/TreeSHAP attribution tables on shared timestamps."""
    a = interventional.set_index("date") if "date" in interventional.columns else interventional
    b = conditional.set_index("date") if "date" in conditional.columns else conditional
    if (shared_idx := a.index.intersection(b.index)).empty:
        raise DataError("`interventional` and `conditional` share no overlapping timestamps.")
    skip = set(_MET_RESULT_COLUMNS) | {"emi_base", "emi_noise"}
    comp_cols = (
        [str(c) for c in cols]
        if cols is not None
        else [
            c
            for c in a.columns
            if c in b.columns
            and c not in skip
            and not _is_time_feature(str(c))
            and not str(c).endswith(("_se", "_factor", "_ci_low", "_ci_high"))
            and pd.api.types.is_numeric_dtype(a[c])
            and pd.api.types.is_numeric_dtype(b[c])
        ]
    )
    if not comp_cols:
        raise DataError("No shared numeric contribution columns to compare.")
    rows: list[dict[str, Any]] = []
    for col in comp_cols:
        va = pd.to_numeric(a.loc[shared_idx, col], errors="coerce").to_numpy(dtype=float)
        vb = pd.to_numeric(b.loc[shared_idx, col], errors="coerce").to_numpy(dtype=float)
        fin = np.isfinite(va) & np.isfinite(vb)
        va_f, vb_f = va[fin], vb[fin]
        diff = va_f - vb_f
        std_a, std_b = (
            (float(np.std(va_f)) if va_f.size else float("nan")),
            (float(np.std(vb_f)) if vb_f.size else float("nan")),
        )
        rmse = float(np.sqrt(np.mean(diff**2))) if diff.size else float("nan")
        corr = (
            float(np.corrcoef(va_f, vb_f)[0, 1])
            if va_f.size >= 2 and std_a > 1e-12 and std_b > 1e-12
            else float("nan")
        )
        valid_a = np.isfinite(std_a) and std_a > 1e-12
        rows.append(
            {
                "component": col,
                "pearson_r": corr,
                "rmse": rmse,
                "mae": float(np.mean(np.abs(diff))) if diff.size else float("nan"),
                "mean_diff": float(np.mean(diff)) if diff.size else float("nan"),
                "std_interventional": std_a,
                "std_conditional": std_b,
                "std_ratio": std_b / std_a if valid_a else float("nan"),
                "ood_discrepancy": rmse / std_a if valid_a else float("nan"),
            }
        )
    return pd.DataFrame(rows).set_index("component")


def summarize_attribution(
    decom_df: pd.DataFrame,
    *,
    cols: Sequence[str] | None = None,
    freq: str | None = None,
    min_coverage: float = 0.0,
    weight_by_count: bool = True,
) -> pd.DataFrame:
    """Summarize signed and absolute attribution shares with timescale & coverage controls.

    Addresses temporal-cancellation sensitivity in grouped Shapley / sequential
    decompositions (where daily or weekly averaging cancels local diurnal reversals more
    than synoptic/trajectory terms) and prevents partial boundary periods from receiving
    equal weight:

    * ``freq=None`` summarises at the native row resolution of ``decom_df``.
    * ``freq='D'`` / ``'W'`` / ``'MS'`` first averages signed contributions within each
      period, filters periods whose valid count is below ``min_coverage`` of the median
      period count, and weights period absolute values by valid row count when
      ``weight_by_count=True``.
    * Attaches ``df.attrs['interpretation_note']`` clarifying that ``share_abs_pct``
      measures model attribution dependency rather than physical mass/source apportionment.
    """
    if not (0.0 <= float(min_coverage) <= 1.0):
        raise ConfigError(f"`min_coverage` must lie in [0, 1], got {min_coverage!r}.")
    work = decom_df.copy()
    if "date" in work.columns and not isinstance(work.index, pd.DatetimeIndex):
        work["date"] = pd.to_datetime(work["date"], errors="coerce")
        work = work.loc[work["date"].notna()].set_index("date")
    work = work.sort_index()

    skip = set(_MET_RESULT_COLUMNS) | {"emi_base", "emi_noise", "emi_total"}
    if cols is not None:
        use_cols = [str(c) for c in cols]
        missing = [c for c in use_cols if c not in work.columns]
        if missing:
            raise DataError(f"Attribution column(s) not found in `decom_df`: {missing}")
    else:
        use_cols = [
            str(c)
            for c in work.columns
            if str(c) not in skip
            and not str(c).endswith(("_se", "_factor", "_ci_low", "_ci_high"))
            and pd.api.types.is_numeric_dtype(work[c])
        ]
    if not use_cols:
        raise DataError("No numeric attribution component columns found to summarize.")

    mat_df = work[use_cols].apply(pd.to_numeric, errors="coerce")
    valid_rows = mat_df.notna().all(axis=1)
    mat_df = mat_df.loc[valid_rows]
    if mat_df.empty:
        raise DataError("No finite rows available across the selected attribution columns.")

    n_native = len(mat_df)
    n_periods_kept = n_native
    n_periods_dropped = 0
    weights: np.ndarray
    if freq is not None:
        if not isinstance(mat_df.index, pd.DatetimeIndex):
            raise ConfigError("`freq` resampling requires a DatetimeIndex or 'date' column.")
        grp = mat_df.resample(freq)
        counts = grp.size()
        non_empty = counts[counts > 0]
        if non_empty.empty:
            raise DataError(f"Resampling at freq={freq!r} produced no non-empty periods.")
        ref_count = float(np.median(non_empty.to_numpy(dtype=float)))
        min_req = float(min_coverage) * ref_count
        keep_mask = (counts > 0) & (
            counts.astype(float) >= max(1.0, min_req) if min_coverage > 0 else counts > 0
        )
        n_periods_dropped = int((counts > 0).sum() - keep_mask.sum())
        agg_df = grp.mean().loc[keep_mask]
        kept_counts = counts.loc[keep_mask].to_numpy(dtype=float)
        if agg_df.empty:
            raise DataError(
                f"All periods were filtered out by min_coverage={min_coverage!r} at freq={freq!r}."
            )
        n_periods_kept = len(agg_df)
        vals = agg_df.to_numpy(dtype=float)
        weights = (
            kept_counts / float(np.sum(kept_counts))
            if weight_by_count
            else np.full(n_periods_kept, 1.0 / n_periods_kept)
        )
    else:
        vals = mat_df.to_numpy(dtype=float)
        weights = np.full(n_native, 1.0 / float(n_native), dtype=float)

    mean_signed = weights @ vals
    mean_abs = weights @ np.abs(vals)
    total_abs = float(np.sum(mean_abs))
    shares = 100.0 * mean_abs / total_abs if total_abs > 1e-15 else np.zeros_like(mean_abs)

    rows = []
    for j, col in enumerate(use_cols):
        vj = vals[:, j]
        mu_j = float(mean_signed[j])
        var_j = float(np.sum(weights * ((vj - mu_j) ** 2)))
        rows.append(
            {
                "component": col,
                "mean_signed": mu_j,
                "std": float(np.sqrt(max(var_j, 0.0))),
                "mean_abs": float(mean_abs[j]),
                "share_abs_pct": float(shares[j]),
                "n_valid_rows": int(n_native),
                "n_periods": int(n_periods_kept),
            }
        )
    out = pd.DataFrame(rows).set_index("component")
    out.attrs["freq"] = freq or "native"
    out.attrs["weight_by_count"] = bool(weight_by_count)
    out.attrs["min_coverage"] = float(min_coverage)
    out.attrs["n_periods_dropped"] = int(n_periods_dropped)
    out.attrs["total_mean_abs"] = total_abs
    out.attrs["interpretation_note"] = (
        "share_abs_pct measures each component's share of total mean absolute model attribution "
        "at the chosen aggregation timescale; it is not a physical mass fraction or causal source share."
    )
    return out
