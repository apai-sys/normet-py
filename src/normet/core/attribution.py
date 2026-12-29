"""Shared meteorological groups, Shapley interactions and result columns."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import factorial

import numpy as np
import pandas as pd

from .exceptions import ConfigError
from .met_coords import _is_time_feature

_Player = tuple[str, list[str]]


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


@dataclass
class ShapleyInteractionResult:
    """Output of second-order Shapley interaction analysis (:func:`shapley_interactions`)."""

    decomposition: pd.DataFrame
    main_effects: pd.DataFrame
    pairwise: pd.DataFrame
    mean_matrix: pd.DataFrame
    std_matrix: pd.DataFrame
    summary: pd.DataFrame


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


ShapleyInteractionResult.__module__ = "normet.analysis.decomposition"
