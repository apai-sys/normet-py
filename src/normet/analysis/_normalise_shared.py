"""Shared configuration, back-transform, date-reduction, and pairing primitives for normalise."""

from __future__ import annotations

import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..core._choices import INTEGRATION_METHODS
from ..core.exceptions import ConfigError
from ..utils._config import resolve_config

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

#: ``DataFrame.attrs`` key under which :func:`normalise` records its integration route.
INTEGRATION_ATTR = "normalise_integration"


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
    """log1p-scale predictions back to concentrations, floored at zero."""
    arr = np.asarray(z, dtype=float)
    out = np.expm1(arr) if smearing_factor == 1.0 else float(smearing_factor) * np.exp(arr) - 1.0
    return np.maximum(out, 0.0)


def _geom_back(z: np.ndarray) -> np.ndarray:
    """``expm1`` of a log1p-scale mean or quantile, floored at zero."""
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
    """Average rows sharing a date on the scale ``normalised`` is averaged on."""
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


NormaliseConfig.__module__ = "normet.analysis.normalise"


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


def _format_quantiles_df(q_df: pd.DataFrame, log_transform: bool) -> pd.DataFrame:
    if log_transform:
        q_df = pd.DataFrame(
            _geom_back(q_df.to_numpy(dtype=float)), index=q_df.index, columns=q_df.columns
        )
    q_df.columns = _quantile_column_names([float(q) for q in q_df.columns])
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
    predict_fn: Any,
    fact_raw_precomputed: np.ndarray | None = None,
) -> pd.DataFrame:
    if paired_mode is None or not _cfg.aggregate:
        return df_out
    fact_raw = (
        fact_raw_precomputed
        if fact_raw_precomputed is not None
        else predict_fn(model, df, num_threads=n_cores_eff)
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


def _tag_integration(df_out: pd.DataFrame, route: str, **detail: int) -> pd.DataFrame:
    """Record how the weather was averaged on ``df_out.attrs[INTEGRATION_ATTR]``."""
    df_out.attrs[INTEGRATION_ATTR] = {"route": route, **{k: int(v) for k, v in detail.items()}}
    return df_out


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
    if method_norm not in INTEGRATION_METHODS:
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
