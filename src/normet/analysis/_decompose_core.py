"""Core configuration, Shapley/Owen coalition algebra, and date-alignment primitives."""

from __future__ import annotations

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

from ..core.exceptions import ConfigError
from ..io.trajectory import is_trajectory_qc_column
from ..utils import progress
from ..utils._config import DEFAULT_SEED, resolve_config, resolve_workers
from ..utils.logging import get_logger
from ..utils.prepare import add_date_variables
from .normalise import _is_time_feature, _parse_stratify_by

log = get_logger("normet.analysis.decomposition")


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


DecomposeConfig.__module__ = "normet.analysis.decomposition"
ShapleyInteractionResult.__module__ = "normet.analysis.decomposition"
suggest_met_groups.__module__ = "normet.analysis.decomposition"
