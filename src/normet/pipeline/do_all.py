# src/normet/pipeline/do_all.py
"""Single-call pipelines (:func:`do_all`, :func:`do_all_unc`) and config dataclasses."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd

from ..analysis.normalise import (
    _CROSSFIT_DEFAULT_EMBARGO,
    CrossFitNormaliseResult,
    DMLNormaliseResult,
    NormaliseConfig,
    _back_transform_values,
    _fold_stat_row,
    _validate_world_options,
    _world_frame,
    _world_model_met_cols,
    normalise,
)
from ..core._choices import CLI_INTEGRATION_METHODS, DO_ALL_ENGINES
from ..core.engine import check_options, engine_operation, resolve_engine
from ..core.exceptions import ConfigError, DataError
from ..core.specs import CausalMetSchema, EngineSpec, ReferenceClimateSpec
from ..core.time_align import _ensure_datetime_frame
from ..foundation.estimator import (
    CHRONOS_BACKEND,
    is_chronos_backend,
)
from ..model.engines import engine_for, non_default_options, resolve_n_samples, run_folds
from ..model.engines import fit_regression as build_model
from ..model.train import train_model
from ..utils._config import resolve_config
from ..utils.logging import _progress_str, get_logger
from ..utils.metrics import modStats
from ..utils.prepare import (
    compute_duan_smearing,
    expm1_columns,
    impute_values,
    log1p_target,
    prepare_data,
    split_into_sets,
)
from . import _spec_bridge

if TYPE_CHECKING:
    from ..foundation import ChronosRunner, ChronosRunSpec
    from ..world_model.latent_wm import SeparableWorldModel

log = get_logger(__name__)

__all__ = [
    "CHRONOS_BACKEND",
    "SingleConfig",
    "UncConfig",
    "do_all",
    "do_all_unc",
    "is_chronos_backend",
]


@dataclass
class SingleConfig:
    """Configuration for :func:`do_all`."""

    target: str | list[str] = "value"
    backend: str = "flaml"
    covariates: list[str] | None = None
    variables_resample: list[str] | None = None
    split_method: str = "random"
    train_fraction: float = 0.75
    model_config: dict[str, Any] | None = None
    n_samples: int | None = None
    aggregate: bool = True
    seed: int = 7_654_321
    n_cores: int | None = None
    resample_df: pd.DataFrame | None = None
    memory_save: bool = False
    verbose: bool = False
    log_transform: bool = False
    back_transform: str = "geometric"
    smearing_factor: float | None = None
    # None keeps the engine default. Explicit False disables pairing in every engine.
    paired: bool | str | None = None
    paired_floor: float = 1e-6
    return_quantiles: Sequence[float] | None = None
    return_mc_se: bool = False
    stratify_by: str | Sequence[str] | None = None
    conditional_k: int | None = None
    conditional_on: Mapping[str, Any] | None = None
    resample_pools: Mapping[str, pd.DataFrame] | None = None
    sampling: str = "iid"
    block_hours: int | None = None
    cache: str | Path | None = None
    impute: str = "median"
    max_gap: int | None = 6
    embargo: int | None = None
    cross_fit: bool = False
    cv_folds: int = 5
    chronos_mode: str | None = None
    normalise_method: str = "standard"
    control_variates: bool = False
    block_mode: str = "independent"
    dml_cutoff_days: float = 30.0
    dml_n_harmonics: int | None = None
    method: str = "auto"
    n_strata: int = 160
    n_anchors: int = 24

    def to_specs(self) -> tuple[CausalMetSchema, ReferenceClimateSpec, EngineSpec]:
        """Return inferred column roles, reference climate and engine options.

        Keep this config when running the specifications to retain the target,
        runtime data, split, preprocessing and execution settings. Conversion
        never mutates the config or fits a model.
        """
        resolved = _resolve_do_all_config(self)
        if engine_for(resolved.backend).name == "world_model":
            _validate_world_options(_world_options(resolved))
        return _spec_bridge.to_specs(self)

    @property
    def target_cols(self) -> list[str]:
        return [self.target] if isinstance(self.target, str) else [str(t) for t in self.target]


@dataclass
class UncConfig(SingleConfig):
    """Configuration for :func:`do_all_unc`; adds ensemble settings."""

    n_models: int = 10
    confidence_level: float = 0.95
    unc_method: str = "auto"
    ci_method: str = "student_t"
    block_length: int | None = None


def _prepare_embargo(embargo: int | None) -> int:
    return 0 if embargo is None else int(embargo)


def _resolve_single_config(config: SingleConfig | None = None, **kwargs: Any) -> SingleConfig:
    return resolve_config(SingleConfig, config, **kwargs)


def _resolve_unc_config(config: UncConfig | None = None, **kwargs: Any) -> UncConfig:
    return resolve_config(UncConfig, config, **kwargs)


def _validate_engine_options(cfg: SingleConfig, explicit: Mapping[str, Any] | None = None) -> None:
    if cfg.normalise_method not in ("standard", "dml"):
        raise ConfigError(
            f"`normalise_method` must be 'standard' or 'dml', got {cfg.normalise_method!r}."
        )
    engine = engine_for(cfg.backend)
    blocked: list[str] = []
    if engine.name == "icn":
        blocked.extend(
            (
                "cross_fit",
                "aggregate",
                "conditional_k",
                "stratify_by",
                "conditional_on",
                "resample_pools",
                "return_mc_se",
                "sampling",
                "block_hours",
                "block_mode",
                "control_variates",
                "method",
                "n_strata",
                "n_anchors",
                "back_transform",
                "smearing_factor",
                "paired_floor",
            )
        )
    else:
        blocked.append("chronos_mode")
    if cfg.normalise_method != "dml":
        blocked.extend(("dml_cutoff_days", "dml_n_harmonics"))
    if engine.name == "tree" and (cfg.cross_fit or cfg.normalise_method == "dml"):
        blocked.extend(("smearing_factor", "aggregate"))
    refused = non_default_options(cfg, blocked)
    if explicit is not None:
        refused.extend(k for k in blocked if explicit.get(k) is not None and k not in refused)
    if refused:
        raise ConfigError(
            f"{engine.name} does not support {', '.join(refused)} for this configuration."
        )
    if cfg.block_mode not in ("independent", "markov"):
        raise ConfigError(
            f"`block_mode` must be 'independent' or 'markov', got {cfg.block_mode!r}."
        )
    if cfg.block_mode == "markov" and (cfg.block_hours is None or int(cfg.block_hours) <= 1):
        raise ConfigError(
            "`block_mode='markov'` needs `block_hours` > 1; with None or 1 the draws are the same as independent resampling."
        )


def _common_norm_kwargs(cfg: SingleConfig, *, include_outputs: bool = True) -> dict[str, Any]:
    kw: dict[str, Any] = {
        "variables_resample": cfg.variables_resample,
        "n_samples": int(cast(int, cfg.n_samples)),
        "log_transform": bool(cfg.log_transform),
        "back_transform": cfg.back_transform,
        "paired_floor": float(cfg.paired_floor),
        "stratify_by": cfg.stratify_by,
        "conditional_k": cfg.conditional_k,
        "conditional_on": cfg.conditional_on,
        "resample_pools": cfg.resample_pools,
        "resample_df": cfg.resample_df,
        "sampling": cfg.sampling,
        "block_hours": cfg.block_hours,
        "control_variates": bool(cfg.control_variates),
        "block_mode": cfg.block_mode,
        "method": cfg.method,
        "n_strata": int(cfg.n_strata),
        "n_anchors": int(cfg.n_anchors),
        "n_cores": cfg.n_cores,
        "memory_save": bool(cfg.memory_save),
        "cache": cfg.cache,
    }
    if include_outputs:
        kw["return_quantiles"] = cfg.return_quantiles
        kw["return_mc_se"] = bool(cfg.return_mc_se)
    return kw


def _paired_option(cfg: SingleConfig) -> bool | str:
    """``cfg.paired``, or the residual scale that fits the model when it is not set."""
    if cfg.paired is not None:
        return cfg.paired
    return "log_ratio" if cfg.log_transform else "additive"


def _cf_dml_kwargs(
    cfg: SingleConfig, *, seed: int, verbose: bool, include_outputs: bool = True
) -> dict[str, Any]:
    return {
        **_common_norm_kwargs(cfg, include_outputs=include_outputs),
        "target": cfg.target_cols[0],
        "covariates": list(cfg.covariates or []),
        "backend": cfg.backend,
        "model_config": cfg.model_config,
        "n_splits": int(cfg.cv_folds),
        "embargo": _CROSSFIT_DEFAULT_EMBARGO if cfg.embargo is None else int(cfg.embargo),
        "paired": _paired_option(cfg),
        "seed": seed,
        "impute": cfg.impute,
        "max_gap": cfg.max_gap,
        "verbose": verbose,
    }


def _icn_result_to_do_all_frame(
    icn_res: Any,
    *,
    indexed: pd.DataFrame,
    paired: bool = True,
) -> pd.DataFrame:
    """Build the unified do_all output frame: level, paired, factual, spreads and quantiles."""
    idx = pd.Index(icn_res.level.index, name="date")
    obs = (
        icn_res.observed.reindex(icn_res.level.index).to_numpy(dtype=float)
        if icn_res.observed is not None
        else indexed["value"].reindex(icn_res.level.index).to_numpy(dtype=float)
    )
    level_v = icn_res.level.to_numpy(dtype=float)
    pair_v = icn_res.paired.to_numpy(dtype=float)
    fact_v = (
        icn_res.factual.reindex(icn_res.level.index).to_numpy(dtype=float)
        if icn_res.factual is not None
        else np.full(len(idx), np.nan, dtype=float)
    )
    anchor_sp = icn_res.spread_by_source["anchor"].to_numpy(dtype=float)
    mc_sp = icn_res.spread_by_source["mc"].to_numpy(dtype=float)

    out = pd.DataFrame(
        {
            "observed": obs,
            "normalised": level_v,
            "factual": fact_v,
            "paired": pair_v,
            "weather_effect": obs - level_v,
            "anchor_spread": anchor_sp,
            "mc_spread": mc_sp,
            "hour_contrib": icn_res.hour_contrib.to_numpy(dtype=int),
        },
        index=idx,
    )
    for prefix, q_src in (("", icn_res.quantiles), ("paired_", icn_res.paired_quantiles)):
        if q_src is not None:
            for col in q_src.columns:
                out[f"{prefix}{col}"] = (
                    q_src[col].reindex(icn_res.level.index).to_numpy(dtype=float)
                )
    if not paired:
        out = out.drop(
            columns=[c for c in out if str(c) == "paired" or str(c).startswith("paired_")]
        )
    return out


def _resolve_chronos(cfg: SingleConfig) -> tuple[ChronosRunSpec, dict[str, Any]]:
    """What the Chronos options of *cfg* ask for."""
    resolve_chronos_run_spec = engine_operation(engine_for(cfg.backend), "resolve_spec")

    spec, runtime = resolve_chronos_run_spec(
        chronos_mode=cfg.chronos_mode,
        default_method="deweather",
        model_config=cfg.model_config,
        covariates=cfg.covariates,
        variables_resample=cfg.variables_resample,
        n_samples=cfg.n_samples,
        seed=cfg.seed,
        log_transform=bool(cfg.log_transform),
        quantiles=cfg.return_quantiles,
        default_quantiles=(0.1, 0.5, 0.9),
        resample_df=cfg.resample_df,
    )
    if cfg.paired is not None and (
        not isinstance(cfg.paired, bool) or (cfg.paired and spec.method != "icn")
    ):
        raise ConfigError(
            "Chronos paired=True requires ICN. Set paired_mode through the ICN design."
        )
    return spec, runtime


def _prepare_chronos(
    df: pd.DataFrame, cfg: SingleConfig, spec: ChronosRunSpec
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One site's prepared frame, and the hourly frame the model reads."""
    to_indexed_frame = engine_operation(engine_for(cfg.backend), "indexed_frame")

    df_prep = prepare_data(
        df,
        target=cfg.target_cols[0],
        covariates=list(spec.covariates),
        split_method=cfg.split_method,
        train_fraction=cfg.train_fraction,
        seed=cfg.seed,
        impute=cfg.impute,
        max_gap=cfg.max_gap,
        embargo=_prepare_embargo(cfg.embargo),
    )
    if cfg.log_transform and spec.method == "deweather":  # ICN has it in its design
        df_prep = log1p_target(df_prep)
    return df_prep, to_indexed_frame(df_prep)


def _deweather_chronos(
    indexed: pd.DataFrame, cfg: SingleConfig, runner: ChronosRunner
) -> pd.DataFrame:
    out = runner.deweather(indexed, "value")
    return expm1_columns(out) if cfg.log_transform else out


def _do_all_zero_shot(
    df: pd.DataFrame, cfg: SingleConfig, *, strict: bool = False
) -> tuple[pd.DataFrame, object, pd.DataFrame]:
    """Chronos branch of :func:`do_all`."""
    engine = engine_for(cfg.backend)

    try:
        spec, runtime = _resolve_chronos(cfg)
    except (TypeError, ValueError) as exc:
        if not strict:
            raise
        raise ConfigError(f"Invalid Chronos configuration: {exc}") from exc
    if strict:
        from ..foundation.estimator import ChronosEstimator

        check_options("Chronos model_config", spec.estimator_kwargs, ChronosEstimator)
        if "met_covariates" in spec.estimator_kwargs:
            raise ConfigError("Choose ICN meteorology through schema or variables_resample.")
        pipeline = runtime["pipeline"]
        if (
            pipeline is not None
            and spec.quantiles
            and not hasattr(pipeline, "forecast_quantiles_batch")
        ):
            raise ConfigError("ICN quantiles require a pipeline with forecast_quantiles_batch.")
    df_prep, indexed = _prepare_chronos(df, cfg, spec)  # before the model: bad data fails fast
    runner = engine_operation(engine, "open_runner")(spec, runtime)
    runner.estimator._check_index(indexed.index)
    log.info(
        "Chronos ready on %s | context=%d | horizon=%d",
        runner.estimator.device,
        runner.estimator.context_length,
        runner.estimator.prediction_length,
    )
    if runner.spec.method == "icn":
        frame = runner.icn_frame(indexed)
        res = runner.icn(frame, "value")
        out = _icn_result_to_do_all_frame(res, indexed=frame, paired=cfg.paired is not False)
        out.attrs["icn_diagnostics"] = res.diagnostics
        out.attrs["chronos_run_spec"] = runner.manifest(
            cfg.target_cols[0], diagnostics=res.diagnostics
        )
        log.info(
            "do_all (ICN) finished: %d timestamps, %d anchors, %d uncovered hours",
            len(out),
            int(res.diagnostics["n_anchors"]),
            int(res.diagnostics["uncovered_hours"]),
        )
        return out, runner.estimator, df_prep

    out = _deweather_chronos(indexed, cfg, runner)
    out.attrs["chronos_run_spec"] = runner.manifest(cfg.target_cols[0], out=out)
    log.info(
        "do_all finished: %d timestamps, first %d seeded with observed values",
        len(out),
        int(out.attrs.get("seeded_rows", 0)),
    )
    return out, runner.estimator, df_prep


def dml_normalise(df: pd.DataFrame, target: str = "value", **options: Any) -> DMLNormaliseResult:
    """Run the registered DML adapter and retain its native fold diagnostics."""
    return run_folds("dml", df, target=target, **options)


def crossfit_normalise(
    df: pd.DataFrame, target: str = "value", **options: Any
) -> CrossFitNormaliseResult:
    """Run cross-fitting without the Robinson partialling step."""
    return run_folds("crossfit", df, target=target, **options)


def _do_all_dml(df: pd.DataFrame, cfg: SingleConfig) -> tuple[pd.DataFrame, object, pd.DataFrame]:
    res = dml_normalise(
        df,
        cutoff_days=float(cfg.dml_cutoff_days),
        n_harmonics=cfg.dml_n_harmonics,
        **_cf_dml_kwargs(cfg, seed=int(cfg.seed), verbose=bool(cfg.verbose)),
    )
    df_prep = prepare_data(
        df,
        target=cfg.target_cols[0],
        covariates=list(cfg.covariates or []),
        split_method=cfg.split_method,
        train_fraction=cfg.train_fraction,
        seed=cfg.seed,
        embargo=_prepare_embargo(cfg.embargo),
        impute=cfg.impute,
        max_gap=cfg.max_gap,
    )
    if cfg.log_transform:
        df_prep = log1p_target(df_prep)
    log.info("do_all finished (dml): %d timestamps", len(res.normalised))
    return res.normalised, res, df_prep


def _fit_world_model(
    df: pd.DataFrame, targets: list[str], met_cols: list[str], cfg: SingleConfig
) -> SeparableWorldModel:
    return (
        resolve_engine("world_model")
        .fit(df, targets, covariates=met_cols, model_config=cfg.model_config, seed=int(cfg.seed))
        .model
    )


def _world_options(cfg: SingleConfig) -> NormaliseConfig:
    return NormaliseConfig(
        **_common_norm_kwargs(cfg),
        aggregate=cfg.aggregate,
        paired=True if cfg.paired is None else cfg.paired,
        seed=cfg.seed,
        smearing_factor=cfg.smearing_factor,
    )


def _normalise_world_model(
    df: pd.DataFrame, model: SeparableWorldModel, cfg: SingleConfig
) -> pd.DataFrame:
    return _world_frame(df, model, _world_options(cfg))


def _world_crossfit(
    frame: pd.DataFrame, met: list[str], cfg: SingleConfig
) -> tuple[pd.DataFrame, CrossFitNormaliseResult, pd.DataFrame]:
    """Fit on the complement of each held block and its embargo, including pool selection."""
    from ..utils.cv import blocked_time_cv

    gap = _CROSSFIT_DEFAULT_EMBARGO if cfg.embargo is None else cfg.embargo
    folds = blocked_time_cv(frame, n_splits=cfg.cv_folds, embargo=gap)
    models: list[object] = []
    sizes: list[int] = []
    pieces, metrics = [], []
    labels = np.full(len(frame), -1, dtype=int)
    for fold, (tr, te) in enumerate(folds):
        train, test = frame.iloc[tr], frame.iloc[te]
        model = _fit_world_model(train, cfg.target_cols, met, cfg)
        pool = train if cfg.resample_df is None else cfg.resample_df
        result = _normalise_world_model(test, model, replace(cfg, resample_df=pool))
        labels[te] = fold
        models.append(model)
        sizes.append(int(model.fit_metadata_["n_train"]))
        pieces.append(result)
    out = pd.concat(pieces)
    for target in cfg.target_cols:
        prefix = "" if len(cfg.target_cols) == 1 else f"{target}_"
        for i, part in enumerate([*pieces, out]):
            overall = i == len(pieces)
            n_train = sum(sizes) if overall else sizes[i]
            row = _fold_stat_row(
                part[prefix + "factual"].to_numpy(),
                part[prefix + "observed"].to_numpy(),
                "all" if overall else i,
                n_train,
                len(part),
                part.index.min(),
                part.index.max(),
            )
            metrics.append(row.assign(target=target))
    fit = CrossFitNormaliseResult(
        normalised=out,
        oof_metrics=pd.concat(metrics, ignore_index=True),
        fold_models=models,
        n_splits=len(models),
        embargo=gap,
        paired_mode="none" if cfg.paired is False else "latent",
        log_transform=False,
        back_transform="native",
    )
    return out, fit, frame.assign(fold=labels)


def _world_pipeline(
    df: pd.DataFrame, cfg: SingleConfig, *, split_requested: bool
) -> tuple[pd.DataFrame, object, pd.DataFrame]:
    _validate_world_options(_world_options(cfg))
    met = _world_model_met_cols(df, cfg.covariates, cfg.variables_resample)
    if set(met).intersection(cfg.target_cols):
        raise ConfigError("A target cannot be a meteorological predictor.")
    if cfg.cross_fit or split_requested:
        frame = _ensure_datetime_frame(df)
        frame["date"] = frame.index
        frame = frame.reset_index(drop=True)
        if cfg.cross_fit:
            if split_requested:
                raise ConfigError(
                    "cross_fit uses blocked folds, not split_method or train_fraction."
                )
            return _world_crossfit(frame, met, cfg)
        if not 0 < cfg.train_fraction <= 1:
            raise ConfigError("train_fraction must be in (0, 1].")
        if frame.date.duplicated().any():
            raise DataError("A single world-model train/test split needs unique timestamps.")
        frame = split_into_sets(
            frame,
            cfg.split_method,
            cfg.train_fraction,
            cfg.seed,
            embargo=_prepare_embargo(cfg.embargo),
        )
        train = frame.loc[frame["set"] == "training"]
        # Preserve the training-only reference on two-step/archived runs.
        frame.attrs["world_model_reference"] = "training"
    else:
        frame = train = df
    model = _fit_world_model(train, cfg.target_cols, met, cfg)
    return _normalise_world_model(frame, model, cfg), model, frame


def _train_world_model(
    df: pd.DataFrame, cfg: SingleConfig
) -> tuple[pd.DataFrame, SeparableWorldModel, pd.DataFrame | None]:
    target = cfg.target_cols[0]
    work = _ensure_datetime_frame(df)
    if target not in work.columns:
        raise DataError(f"`df` does not contain the target column {target!r}.")
    met_cols = _world_model_met_cols(work, cfg.covariates, cfg.variables_resample)
    if taken := [c for c in met_cols if c in ("date", "set", "value", target)]:
        raise ConfigError(f"{taken} cannot be a meteorological predictor.")
    frame = work[[target, *met_cols]].rename(columns={target: "value"})
    frame.insert(0, "date", work.index)
    frame = split_into_sets(
        frame.reset_index(drop=True),
        cfg.split_method,
        cfg.train_fraction,
        cfg.seed,
        embargo=_prepare_embargo(cfg.embargo),
        _copy=False,
    )
    model = _fit_world_model(frame, ["value"], met_cols, cfg)
    stats: pd.DataFrame | None = None
    try:
        held_out = _fit_world_model(frame[frame["set"] == "training"], ["value"], met_cols, cfg)
    except ValueError as exc:
        log.warning("No held-out statistics: %s", exc)
    else:
        stats = modStats(
            frame, held_out, statistic=None, predictor=lambda _, rows: held_out._factual(rows)[:, 0]
        )
    log.info(
        "World model fitted on %d rows with %d meteorological predictors", len(frame), len(met_cols)
    )
    return frame, model, stats


def _stats_for_member(
    df_eval: pd.DataFrame, model: object, *, log_transform: bool, back_transform: str, seed_val: int
) -> pd.DataFrame | None:
    if not log_transform:
        stats_i = modStats(df=df_eval, model=model, subset=None, statistic=None)
    else:
        from ..model.predict import ml_predict

        df_orig = df_eval.copy()
        df_orig["value"] = np.expm1(
            pd.to_numeric(df_orig["value"], errors="coerce").to_numpy(dtype=float)
        )
        phi_i = 1.0
        if back_transform == "smearing":
            sub = df_eval[df_eval["set"] == "training"] if "set" in df_eval.columns else df_eval
            sub = df_eval if sub.empty else sub
            phi_i = compute_duan_smearing(sub["value"], ml_predict(model, sub, num_threads=1))
        stats_i = modStats(
            df=df_orig,
            model=model,
            subset=None,
            statistic=None,
            predictor=lambda m, x: _back_transform_values(
                ml_predict(m, x, num_threads=1), smearing_factor=phi_i
            ),
        )
    if isinstance(stats_i, pd.DataFrame) and not stats_i.empty:
        stats_i = stats_i.copy()
        stats_i["seed"] = int(seed_val)
        return stats_i
    return None


def _fit_single(df: pd.DataFrame, cfg: SingleConfig) -> tuple[pd.DataFrame, object]:
    df_prep, model = build_model(
        df=df,
        target=cfg.target_cols[0],
        backend=cfg.backend,
        covariates=cfg.covariates,
        split_method=cfg.split_method,
        train_fraction=cfg.train_fraction,
        model_config=cfg.model_config,
        seed=cfg.seed,
        n_cores=cfg.n_cores,
        verbose=cfg.verbose,
        cache=cfg.cache,
        impute=cfg.impute,
        max_gap=cfg.max_gap,
        embargo=_prepare_embargo(cfg.embargo),
        log_transform=bool(cfg.log_transform),
    )
    log.info(
        "Data prepared: %d rows (%d training, %d testing)",
        len(df_prep),
        int((df_prep["set"] == "training").sum()) if "set" in df_prep.columns else len(df_prep),
        int((df_prep["set"] == "testing").sum()) if "set" in df_prep.columns else 0,
    )
    log.info("Model trained with backend=%s", cfg.backend)
    return df_prep, model


def _normalise_single(df_prep: pd.DataFrame, model: object, cfg: SingleConfig) -> pd.DataFrame:
    return normalise(
        df=df_prep,
        model=model,
        covariates=cfg.covariates or [c for c in df_prep.columns if c not in {"value"}],
        aggregate=cfg.aggregate,
        seed=cfg.seed,
        verbose=cfg.verbose,
        smearing_factor=cfg.smearing_factor,
        paired=_paired_option(cfg),
        **_common_norm_kwargs(cfg, include_outputs=True),
    )


def _resolve_do_all_config(config: SingleConfig | None = None, **kwargs: Any) -> SingleConfig:
    """The options of one :func:`do_all` run, checked against each other."""
    check_options("do_all", kwargs, SingleConfig)
    return _check_do_all_config(_resolve_single_config(config, **kwargs))


def _check_do_all_config(
    _cfg: SingleConfig, explicit: Mapping[str, Any] | None = None
) -> SingleConfig:
    """Validate a fresh copy, retaining explicit arguments even at their default values."""
    if _cfg.target is None:
        raise ValueError("`target` must be provided either directly or via config.")
    if len(_cfg.target_cols) > 1 and engine_for(_cfg.backend).name != "world_model":
        raise ConfigError(
            f"Several targets ({_cfg.target_cols}) need backend='world_model', which fits "
            f"one joint model over them; backend={_cfg.backend!r} trains on one column."
        )
    _cfg.n_samples = resolve_n_samples(_cfg.n_samples, _cfg.backend)
    _validate_engine_options(_cfg, explicit)
    if _cfg.normalise_method == "dml" and _cfg.cross_fit:
        raise ConfigError(
            "`normalise_method='dml'` runs its own blocked out-of-fold pass; set cross_fit=False."
        )
    if engine_for(_cfg.backend).name == "icn" and _cfg.normalise_method != "standard":
        raise ConfigError(
            "`normalise_method` selects an AutoML de-weathering engine; the Chronos backend has its own (chronos_mode/ICN)."
        )
    return _cfg


def _do_all_shock_ssm(
    df: pd.DataFrame,
    target: str | list[str] | None,
    *,
    covariates: list[str] | None,
    variables_resample: list[str] | None,
    model_config: dict[str, Any] | None,
    embargo: int | None,
    seed: int | None,
    paired: bool | str | None,
    overrides: Mapping[str, Any],
    schema: CausalMetSchema | None,
    climate_spec: ReferenceClimateSpec | None,
    engine_spec: EngineSpec | None,
) -> tuple[pd.DataFrame, object, pd.DataFrame]:
    from ..world_model.shock_ssm import ShockSSMConfig, ShockSSMWorldModel

    if climate_spec is not None or engine_spec is not None:
        raise ConfigError("engine='shock_ssm' does not support climate_spec or engine_spec.")
    blocked = (
        "split_method",
        "train_fraction",
        "n_samples",
        "n_cores",
        "resample_df",
        "memory_save",
        "aggregate",
        "log_transform",
        "back_transform",
        "smearing_factor",
        "paired_floor",
        "return_quantiles",
        "return_mc_se",
        "stratify_by",
        "conditional_k",
        "conditional_on",
        "resample_pools",
        "sampling",
        "block_hours",
        "cache",
        "impute",
        "max_gap",
        "cross_fit",
        "cv_folds",
        "chronos_mode",
        "normalise_method",
        "control_variates",
        "block_mode",
        "dml_cutoff_days",
        "dml_n_harmonics",
        "method",
        "n_strata",
        "n_anchors",
    )
    if bad := [k for k in blocked if overrides.get(k) is not None]:
        raise ConfigError(f"engine='shock_ssm' does not support {', '.join(bad)}.")
    if isinstance(target, list):
        if len(target) != 1:
            raise ConfigError("engine='shock_ssm' requires a single target column.")
        target_name = str(target[0])
    elif isinstance(target, str) and target.strip():
        target_name = target
    else:
        raise ConfigError("engine='shock_ssm' requires a target column name.")
    if paired is not None and not isinstance(paired, bool):
        raise ConfigError("engine='shock_ssm' expects paired to be a boolean.")
    met_cols: list[str] = list(
        covariates or variables_resample or (schema.weather if schema is not None else ())
    )
    if not met_cols:
        raise ConfigError("engine='shock_ssm' requires meteorological covariates.")
    mcfg = dict(model_config or {})
    allowed = {f.name for f in fields(ShockSSMConfig)}
    if unknown := sorted(set(mcfg) - allowed):
        raise ConfigError(f"Unsupported shock_ssm model_config keys: {', '.join(unknown)}.")
    if embargo is not None:
        if "embargo" in mcfg and int(mcfg["embargo"]) != int(embargo):
            raise ConfigError("embargo conflicts with model_config['embargo'].")
        mcfg["embargo"] = int(embargo)
    if seed is not None:
        if "seed" in mcfg and int(mcfg["seed"]) != int(seed):
            raise ConfigError("seed conflicts with model_config['seed'].")
        mcfg["seed"] = int(seed)
    ssm_cfg = ShockSSMConfig(**mcfg)
    res = (
        ShockSSMWorldModel(ssm_cfg)
        .fit(df, target_name, met_cols)
        .normalise(paired=True if paired is None else bool(paired))
    )
    log.info("do_all finished (shock_ssm): %d timestamps, %d events", len(res.df), len(res.events))
    return res.df, res, df


def _do_all_iv(
    df: pd.DataFrame,
    target: str | list[str] | None,
    *,
    model_config: dict[str, Any] | None,
    cv_folds: int | None,
    embargo: int | None,
    overrides: Mapping[str, Any],
    schema: CausalMetSchema | None,
    climate_spec: ReferenceClimateSpec | None,
    engine_spec: EngineSpec | None,
) -> tuple[pd.DataFrame, object, pd.DataFrame]:
    from ..analysis.feedback import normalise_exogenous_iv

    if climate_spec is not None or engine_spec is not None:
        raise ConfigError("engine='iv' does not support climate_spec or engine_spec.")
    blocked = (
        "covariates",
        "variables_resample",
        "split_method",
        "train_fraction",
        "n_samples",
        "n_cores",
        "resample_df",
        "memory_save",
        "aggregate",
        "log_transform",
        "back_transform",
        "smearing_factor",
        "paired",
        "paired_floor",
        "return_quantiles",
        "return_mc_se",
        "stratify_by",
        "conditional_k",
        "conditional_on",
        "resample_pools",
        "sampling",
        "block_hours",
        "cache",
        "impute",
        "max_gap",
        "cross_fit",
        "chronos_mode",
        "normalise_method",
        "control_variates",
        "block_mode",
        "dml_cutoff_days",
        "dml_n_harmonics",
        "method",
        "n_strata",
        "n_anchors",
    )
    if bad := [k for k in blocked if overrides.get(k) is not None]:
        raise ConfigError(f"engine='iv' does not support {', '.join(bad)}.")
    if isinstance(target, list):
        if len(target) != 1:
            raise ConfigError("engine='iv' requires a single target column.")
        target_name = str(target[0])
    elif isinstance(target, str) and target.strip():
        target_name = target
    else:
        raise ConfigError("engine='iv' requires a target column name.")
    mcfg = dict(model_config or {})
    allowed = {"mode", "synoptic", "feedback_vars"}
    if unknown := sorted(set(mcfg) - allowed):
        raise ConfigError(f"Unsupported iv model_config keys: {', '.join(unknown)}.")
    syn = mcfg.get("synoptic")
    fb = mcfg.get("feedback_vars")
    if bool(syn) != bool(fb):
        raise ConfigError("Supply both 'synoptic' and 'feedback_vars' in model_config for iv.")
    if syn and fb:
        if schema is not None:
            raise ConfigError(
                "Pass either schema or model_config['synoptic'/'feedback_vars'], not both."
            )
        schema = CausalMetSchema(
            exogenous_synoptic=tuple(str(c) for c in syn),
            feedback_prone=tuple(str(c) for c in fb),
        )
    mode = str(mcfg.get("mode") or "2sls")
    res = normalise_exogenous_iv(
        df,
        target=target_name,
        schema=schema,
        mode=cast(Any, mode),
        n_splits=5 if cv_folds is None else int(cv_folds),
        embargo=0 if embargo is None else int(embargo),
    )
    log.info(
        "do_all finished (iv): %d timestamps, identified=%s", len(res.df), res.point_identified
    )
    return res.df, res, df


def do_all(
    df: pd.DataFrame,
    target: str | list[str] | None = None,
    *,
    config: SingleConfig | None = None,
    engine: str | None = None,
    tree_backend: str | None = None,
    integration: str | None = None,
    backend: str | None = None,
    covariates: list[str] | None = None,
    variables_resample: list[str] | None = None,
    split_method: str | None = None,
    train_fraction: float | None = None,
    model_config: dict[str, Any] | None = None,
    n_samples: int | None = None,
    seed: int | None = None,
    n_cores: int | None = None,
    resample_df: pd.DataFrame | None = None,
    memory_save: bool | None = None,
    verbose: bool | None = None,
    aggregate: bool | None = None,
    log_transform: bool | None = None,
    back_transform: str | None = None,
    smearing_factor: float | None = None,
    paired: bool | str | None = None,
    paired_floor: float | None = None,
    return_quantiles: Sequence[float] | None = None,
    return_mc_se: bool | None = None,
    stratify_by: str | Sequence[str] | None = None,
    conditional_k: int | None = None,
    conditional_on: Mapping[str, Any] | None = None,
    resample_pools: Mapping[str, pd.DataFrame] | None = None,
    sampling: str | None = None,
    block_hours: int | None = None,
    cache: str | Path | None = None,
    impute: str | None = None,
    max_gap: int | None = None,
    embargo: int | None = None,
    cross_fit: bool | None = None,
    cv_folds: int | None = None,
    chronos_mode: str | None = None,
    normalise_method: str | None = None,
    control_variates: bool | None = None,
    block_mode: str | None = None,
    dml_cutoff_days: float | None = None,
    dml_n_harmonics: int | None = None,
    method: str | None = None,
    n_strata: int | None = None,
    n_anchors: int | None = None,
    schema: CausalMetSchema | None = None,
    climate_spec: ReferenceClimateSpec | None = None,
    engine_spec: EngineSpec | None = None,
    **kwargs: Any,
) -> tuple[pd.DataFrame, object, pd.DataFrame]:
    """Run the unified single-call pipeline: prepare -> fit/intervene -> normalise.

    Use the three orthogonal v1.0 controls:

    * ``engine``: ``"tree"``, ``"crossfit"``, ``"dml"``, ``"world_model"``, ``"chronos"``,
      ``"shock_ssm"``, or ``"iv"`` (with ``tree_backend="lightgbm"`` or ``"flaml"`` for
      tree-based engines).
    * ``integration``: ``"auto"``, ``"exact"``, ``"fast"``, or ``"mc"``.
    * ``climate_spec``: ``ReferenceClimateSpec`` (record, static, shifting, or dual climate
      penalty).

    The first frame returned holds ``normalised``, the model's level with the weather
    averaged out, and ``paired``, that level with each hour's own residual put back. Read a
    trend or a cycle from ``normalised``. Read an event from ``paired``: a model follows a
    sudden change only as far as its time features let it, and under ``cross_fit`` it never
    saw the held-out block at all, so ``normalised`` understates the change.
    ``paired=False`` leaves the column out.
    """
    if target is None and config is None:
        raise ValueError("`target` must be provided either directly or via config.")
    if integration is not None:
        integ = str(integration).strip().lower()
        if integ not in CLI_INTEGRATION_METHODS:
            raise ConfigError(
                f"`integration` must be one of {', '.join(CLI_INTEGRATION_METHODS)}, got {integration!r}."
            )
        if method is not None and str(method).strip().lower() != integ:
            raise ConfigError("`integration` conflicts with `method`.")
        method = integ
    if tree_backend is not None:
        if engine is not None and str(engine).strip().lower() not in ("tree", "crossfit", "dml"):
            raise ConfigError(
                f"`tree_backend` is only valid for tree, crossfit, or dml engines, not {engine!r}."
            )
        if backend is not None and backend != tree_backend:
            raise ConfigError("`tree_backend` conflicts with `backend`.")
        backend = tree_backend
    if engine is not None:
        eng = str(engine).strip().lower()
        if eng not in DO_ALL_ENGINES:
            raise ConfigError(
                f"Unknown `engine` {engine!r}. Choose from {', '.join(DO_ALL_ENGINES)}."
            )
        loc_pre = locals()
        overrides_pre = {f.name: loc_pre[f.name] for f in fields(SingleConfig) if f.name in loc_pre}
        if eng == "shock_ssm":
            if config is not None or kwargs:
                raise ConfigError(
                    "engine='shock_ssm' does not accept SingleConfig or extra kwargs."
                )
            if backend is not None and backend != "shock_ssm":
                raise ConfigError("`backend` conflicts with engine='shock_ssm'.")
            return _do_all_shock_ssm(
                df,
                target,
                covariates=covariates,
                variables_resample=variables_resample,
                model_config=model_config,
                embargo=embargo,
                seed=seed,
                paired=paired,
                overrides=overrides_pre,
                schema=schema,
                climate_spec=climate_spec,
                engine_spec=engine_spec,
            )
        if eng == "iv":
            if config is not None or kwargs:
                raise ConfigError("engine='iv' does not accept SingleConfig or extra kwargs.")
            if backend is not None and backend not in ("iv", "exogenous_iv"):
                raise ConfigError("`backend` conflicts with engine='iv'.")
            return _do_all_iv(
                df,
                target,
                model_config=model_config,
                cv_folds=cv_folds,
                embargo=embargo,
                overrides=overrides_pre,
                schema=schema,
                climate_spec=climate_spec,
                engine_spec=engine_spec,
            )
        if eng == "tree":
            if (
                normalise_method == "dml"
                or cross_fit is True
                or (config is not None and (config.normalise_method == "dml" or config.cross_fit))
            ):
                raise ConfigError(
                    "engine='tree' conflicts with cross_fit=True or normalise_method='dml'."
                )
            eff_be = (
                backend if backend is not None else (config.backend if config is not None else None)
            )
            if eff_be is not None and engine_for(eff_be).name != "tree":
                raise ConfigError(f"backend={eff_be!r} conflicts with engine='tree'.")
            if backend is None and config is None and engine_spec is None:
                backend = "lightgbm"
            normalise_method = "standard"
            cross_fit = False
        elif eng == "crossfit":
            if (
                normalise_method == "dml"
                or cross_fit is False
                or (config is not None and config.normalise_method == "dml")
            ):
                raise ConfigError(
                    "engine='crossfit' conflicts with cross_fit=False or normalise_method='dml'."
                )
            eff_be = (
                backend if backend is not None else (config.backend if config is not None else None)
            )
            if eff_be is not None and engine_for(eff_be).name != "tree":
                raise ConfigError(f"backend={eff_be!r} conflicts with engine='crossfit'.")
            if backend is None and config is None and engine_spec is None:
                backend = "lightgbm"
            normalise_method = "standard"
            cross_fit = True
        elif eng == "dml":
            if (
                normalise_method == "standard"
                or cross_fit is True
                or (config is not None and config.cross_fit)
            ):
                raise ConfigError(
                    "engine='dml' conflicts with cross_fit=True or normalise_method='standard'."
                )
            eff_be = (
                backend if backend is not None else (config.backend if config is not None else None)
            )
            if eff_be is not None and engine_for(eff_be).name != "tree":
                raise ConfigError(f"backend={eff_be!r} conflicts with engine='dml'.")
            if backend is None and config is None and engine_spec is None:
                backend = "lightgbm"
            normalise_method = "dml"
            cross_fit = False
        elif eng == "world_model":
            if normalise_method == "dml" or (
                config is not None and config.normalise_method == "dml"
            ):
                raise ConfigError("engine='world_model' conflicts with normalise_method='dml'.")
            eff_be = (
                backend if backend is not None else (config.backend if config is not None else None)
            )
            if eff_be is not None and eff_be != "world_model":
                raise ConfigError(f"backend={eff_be!r} conflicts with engine='world_model'.")
            backend = "world_model"
        elif eng == "chronos":
            if (
                normalise_method == "dml"
                or cross_fit is True
                or (config is not None and (config.normalise_method == "dml" or config.cross_fit))
            ):
                raise ConfigError(
                    "engine='chronos' conflicts with cross_fit=True or normalise_method='dml'."
                )
            eff_be = (
                backend if backend is not None else (config.backend if config is not None else None)
            )
            if eff_be is not None and eff_be != "chronos":
                raise ConfigError(f"backend={eff_be!r} conflicts with engine='chronos'.")
            backend = "chronos"
            if (
                chronos_mode is None
                and (config is None or config.chronos_mode is None)
                and not (model_config and "method" in model_config)
                and engine_spec is None
            ):
                chronos_mode = "icn"
    loc = locals()
    overrides = {f.name: loc[f.name] for f in fields(SingleConfig) if f.name in loc}
    using_specs = schema is not None or climate_spec is not None or engine_spec is not None
    if not using_specs:
        _cfg = _resolve_do_all_config(config=config or SingleConfig(), **overrides, **kwargs)
    else:
        check_options("do_all", kwargs, SingleConfig)
        base = _resolve_single_config(config or SingleConfig(), **overrides, **kwargs)
        merged = _spec_bridge.apply_specs(
            df, base, config, overrides, schema, climate_spec, engine_spec
        )
        _cfg = _check_do_all_config(merged, overrides)

    log.info(
        "Starting do_all | backend=%s | target=%s | n_samples=%d",
        _cfg.backend,
        _cfg.target,
        _cfg.n_samples,
    )
    resolved_engine = engine_for(_cfg.backend)
    if resolved_engine.name == "icn":
        if using_specs:
            return _do_all_zero_shot(df, _cfg, strict=True)
        return _do_all_zero_shot(df, _cfg)
    if _cfg.covariates is None:
        raise ValueError("covariates must be provided")
    if resolved_engine.name == "world_model":
        if _cfg.normalise_method == "dml":
            raise ConfigError(
                "`normalise_method='dml'` trains its own regression backend; backend='world_model' normalises with the world model itself."
            )
        split_requested = (
            split_method is not None
            or train_fraction is not None
            or _cfg.split_method != "random"
            or _cfg.train_fraction != 0.75
            or (not _cfg.cross_fit and _cfg.embargo not in (None, 0))
        )
        return _world_pipeline(df, _cfg, split_requested=split_requested)
    if resolved_engine.name != "tree":
        raise ConfigError(f"Unsupported regression backend {_cfg.backend!r} for do_all.")
    if _cfg.normalise_method == "dml":
        return _do_all_dml(df, _cfg)
    if _cfg.cross_fit:
        cf_res = crossfit_normalise(
            df, **_cf_dml_kwargs(_cfg, seed=int(_cfg.seed), verbose=bool(_cfg.verbose))
        )
        df_prep_cf = prepare_data(
            df,
            target=_cfg.target_cols[0],
            covariates=_cfg.covariates,
            split_method="ts",
            train_fraction=1.0,
            seed=_cfg.seed,
            impute=_cfg.impute,
            max_gap=_cfg.max_gap,
        )
        if _cfg.log_transform:
            df_prep_cf = log1p_target(df_prep_cf)
        return cf_res.normalised, cf_res, df_prep_cf

    df_prep, model = _fit_single(df, _cfg)
    if climate_spec is not None and climate_spec.shifting_window_years is not None:
        out = _spec_bridge.moving_frame(
            resolved_engine, df_prep, model, _cfg, climate_spec, paired=_paired_option(_cfg)
        )
        return out, model, df_prep
    out = _normalise_single(df_prep, model, _cfg)
    log.info("do_all finished: %d timestamps", len(out))
    return out, model, df_prep


def do_all_unc(
    df: pd.DataFrame,
    target: str | None = None,
    *,
    config: UncConfig | None = None,
    backend: str | None = None,
    covariates: list[str] | None = None,
    variables_resample: list[str] | None = None,
    split_method: str | None = None,
    train_fraction: float | None = None,
    model_config: dict[str, Any] | None = None,
    n_samples: int | None = None,
    n_models: int | None = None,
    confidence_level: float | None = None,
    seed: int | None = None,
    n_cores: int | None = None,
    resample_df: pd.DataFrame | None = None,
    memory_save: bool | None = None,
    verbose: bool | None = None,
    weighted_method: str | None = None,
    log_transform: bool | None = None,
    back_transform: str | None = None,
    smearing_factor: float | None = None,
    paired: bool | str | None = None,
    paired_floor: float | None = None,
    stratify_by: str | Sequence[str] | None = None,
    conditional_k: int | None = None,
    conditional_on: Mapping[str, Any] | None = None,
    resample_pools: Mapping[str, pd.DataFrame] | None = None,
    sampling: str | None = None,
    block_hours: int | None = None,
    cache: str | Path | None = None,
    impute: str | None = None,
    max_gap: int | None = None,
    embargo: int | None = None,
    cross_fit: bool | None = None,
    cv_folds: int | None = None,
    normalise_method: str | None = None,
    control_variates: bool | None = None,
    block_mode: str | None = None,
    dml_cutoff_days: float | None = None,
    dml_n_harmonics: int | None = None,
    method: str | None = None,
    n_strata: int | None = None,
    n_anchors: int | None = None,
    unc_method: str | None = None,
    ci_method: str | None = None,
    block_length: int | None = None,
    **kwargs: Any,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the ensemble uncertainty pipeline across ``n_models`` replicates.

    ``unc_method`` sets what differs between the members:

    * ``"block_bootstrap"``: each trains on time blocks drawn from the whole record, so the
      band carries the sampling error of an autocorrelated record. Members are scored on
      the hours they did not draw; ``split_method``, ``train_fraction`` and ``embargo`` do
      not apply.
    * ``"legacy"``: each repeats :func:`do_all` with another seed. The members share most of
      their rows, so the band shows little more than tuning and split noise.
    * ``"auto"`` (default): ``"block_bootstrap"``, or ``"legacy"`` where that is unavailable
      (Chronos and world-model backends, ``normalise_method="dml"``, ``cross_fit=True``,
      several targets, or no ``covariates``).

    ``ci_method="student_t"`` (default) is ``mean +/- t * std`` with ``n_models - 1`` degrees of
    freedom. ``"quantile"`` interpolates between the members, which is too narrow for a few of
    them: even an ideal ensemble of ten covers at most 82% at a nominal 95%.

    In simulations with a known level (LightGBM, ten members, nominal 95%) the default covered
    80-93% of hourly values; ``"legacy"`` with ``"quantile"``, the former default, 23-49%.
    Long-lived unmodelled disturbances lower the coverage of every method.
    """
    if target is None and config is None:
        raise ValueError("`target` must be provided either directly or via config.")
    loc = locals()
    overrides = {f.name: loc[f.name] for f in fields(UncConfig) if f.name in loc}
    check_options("do_all_unc", kwargs, UncConfig)
    _cfg = _resolve_unc_config(config=config or UncConfig(), **overrides, **kwargs)

    weighted_method = (weighted_method or "r2").lower()
    if weighted_method not in {"r2", "rmse", "inv_mse", "uniform"}:
        raise ValueError("`weighted_method` must be 'r2', 'rmse', 'inv_mse', or 'uniform'.")
    unc_mode = str(_cfg.unc_method or "auto").lower()
    if unc_mode not in {"auto", "legacy", "block_bootstrap"}:
        raise ValueError("`unc_method` must be 'auto', 'block_bootstrap', or 'legacy'.")
    if unc_mode == "auto":
        can_bootstrap = (
            bool(_cfg.covariates)
            and len(_cfg.target_cols) == 1
            and not _cfg.cross_fit
            and _cfg.normalise_method == "standard"
            and engine_for(_cfg.backend).name == "tree"
        )
        unc_mode = "block_bootstrap" if can_bootstrap else "legacy"
    ci_mode = str(_cfg.ci_method or "student_t").lower()
    if ci_mode not in {"quantile", "student_t"}:
        raise ValueError("`ci_method` must be 'quantile' or 'student_t'.")
    _validate_engine_options(_cfg)
    if _cfg.normalise_method == "dml" and unc_mode != "legacy":
        raise ConfigError(
            "`normalise_method='dml'` is available through the 'legacy' ensemble (which repeats do_all) only."
        )
    if not (0.0 < float(_cfg.confidence_level) < 1.0):
        raise ValueError("`confidence_level` must be strictly between 0 and 1.")

    _cfg.n_samples = resolve_n_samples(_cfg.n_samples, _cfg.backend)
    seeds = (
        np.random.default_rng(_cfg.seed)
        .choice(1_000_001, size=_cfg.n_models, replace=False)
        .tolist()
    )
    series_list: list[pd.DataFrame] = []
    stats_list: list[pd.DataFrame] = []
    observed_ref: pd.Series | None = None
    series_col = "paired" if _cfg.paired else "normalised"
    t0 = time.time()

    def _record(out_i: pd.DataFrame, s_val: int) -> None:
        nonlocal observed_ref
        if observed_ref is None:
            observed_ref = out_i["observed"].copy()
        if series_col not in out_i.columns:
            raise ConfigError(f"The selected engine did not produce {series_col}.")
        pick = series_col
        series_list.append(out_i[[pick]].rename(columns={pick: f"normalised_{s_val}"}))

    def _append_cf_stats(cf_obj: CrossFitNormaliseResult, s_val: int) -> None:
        if not cf_obj.oof_metrics.empty:
            st = cf_obj.oof_metrics.copy()
            st["set"] = np.where(st["fold"].astype(str) == "all", "testing", st["fold"].astype(str))
            st["seed"] = int(s_val)
            stats_list.append(st)

    if unc_mode == "block_bootstrap":
        if engine_for(_cfg.backend).name != "tree" or _cfg.cross_fit or len(_cfg.target_cols) > 1:
            raise ConfigError(
                "block_bootstrap requires a single fitted regression target without cross_fit."
            )
        if not _cfg.covariates:
            raise ValueError("covariates must be provided for `unc_method='block_bootstrap'`.")
        df_base = prepare_data(
            df,
            target=_cfg.target_cols[0],
            covariates=_cfg.covariates,
            dropna=True,
            split_method="ts",
            train_fraction=1.0,
            seed=_cfg.seed,
            impute="none",
        ).drop(columns=["set"])
        n = len(df_base)
        b_len = max(
            1,
            min(
                int(_cfg.block_length)
                if _cfg.block_length is not None
                else max(24, min(168, max(1, n // 10))),
                n,
            ),
        )
        cov_list = list(_cfg.covariates)
        norm_kw = _common_norm_kwargs(_cfg, include_outputs=False)
        for i, s in enumerate(seeds, start=1):
            (log.info if _cfg.verbose else log.debug)(
                "do_all_unc [block_bootstrap]: member %d/%d (seed=%d) %s",
                i,
                _cfg.n_models,
                s,
                _progress_str(i, _cfg.n_models, t0),
            )
            starts = np.random.default_rng(int(s)).integers(0, n, size=int(np.ceil(n / b_len)))
            boot_idx = np.concatenate([(st + np.arange(b_len)) % n for st in starts])[:n]
            oob_mask = np.ones(n, dtype=bool)
            oob_mask[np.unique(boot_idx)] = False
            combined = pd.concat(
                [df_base.iloc[boot_idx].assign(set="training"), df_base.assign(set="testing")],
                ignore_index=True,
            )
            imputed = impute_values(
                combined,
                dropna=False,
                strategy="train_median" if _cfg.impute == "median" else _cfg.impute,
                max_gap=_cfg.max_gap,
            )
            df_boot_tr = imputed.iloc[:n].copy().reset_index(drop=True)
            df_eval_i = imputed.iloc[n:].copy().reset_index(drop=True)
            df_eval_i["set"] = np.where(oob_mask, "testing", "in_bag")
            if _cfg.log_transform:
                df_boot_tr, df_eval_i = log1p_target(df_boot_tr), log1p_target(df_eval_i)
            model_i = train_model(
                df=df_boot_tr,
                target="value",
                backend=_cfg.backend,
                covariates=cov_list,
                model_config=_cfg.model_config,
                seed=int(s),
                verbose=_cfg.verbose and i == 1,
                n_cores=_cfg.n_cores,
                cache=_cfg.cache,
            )
            out_i = normalise(
                df=df_eval_i,
                model=model_i,
                covariates=cov_list,
                aggregate=True,
                seed=int(_cfg.seed),
                verbose=False,
                smearing_factor=_cfg.smearing_factor,
                paired=False if _cfg.paired is None else _cfg.paired,
                **norm_kw,
            )
            _record(out_i, int(s))
            try:
                st = _stats_for_member(
                    df_eval_i if bool(oob_mask.any()) else df_eval_i.assign(set="testing"),
                    model_i,
                    log_transform=bool(_cfg.log_transform),
                    back_transform=_cfg.back_transform,
                    seed_val=int(s),
                )
                if st is not None:
                    stats_list.append(st)
            except Exception as e:
                log.warning("Failed to compute OOB metrics for seed %d: %s", s, e)

    else:
        is_chronos = engine_for(_cfg.backend).name == "icn"
        shared_chronos: object | None = None
        skip_single = {
            "return_quantiles",
            "return_mc_se",
            "verbose",
            "seed",
            "model_config",
            "aggregate",
        }
        if engine_for(_cfg.backend).name == "world_model":
            if split_method is None and _cfg.split_method == "random":
                skip_single.add("split_method")
            if train_fraction is None and _cfg.train_fraction == 0.75:
                skip_single.add("train_fraction")
        base_single_kw = {
            f.name: getattr(_cfg, f.name) for f in fields(SingleConfig) if f.name not in skip_single
        }
        for i, s in enumerate(seeds, start=1):
            (log.info if _cfg.verbose else log.debug)(
                "do_all_unc: running model %d/%d (seed=%d) %s",
                i,
                _cfg.n_models,
                s,
                _progress_str(i, _cfg.n_models, t0),
            )
            mc_i = (
                {**(_cfg.model_config or {}), "estimator": shared_chronos}
                if (is_chronos and shared_chronos is not None)
                else _cfg.model_config
            )
            out_i, model_i, df_prep_i = do_all(
                df=df, **base_single_kw, model_config=mc_i, seed=int(s), aggregate=True
            )
            if is_chronos and shared_chronos is None:
                shared_chronos = model_i
            _record(out_i, int(s))
            if is_chronos:
                stats_list.append(
                    pd.DataFrame(
                        [{"seed": int(s), "backend": CHRONOS_BACKEND, "n_samples": _cfg.n_samples}]
                    )
                )
                continue
            try:
                if isinstance(model_i, CrossFitNormaliseResult):
                    _append_cf_stats(model_i, int(s))
                elif (
                    st := _stats_for_member(
                        df_prep_i,
                        model_i,
                        log_transform=bool(_cfg.log_transform),
                        back_transform=_cfg.back_transform,
                        seed_val=int(s),
                    )
                ) is not None:
                    stats_list.append(st)
            except Exception as e:
                log.warning("Failed to compute metrics for seed %d: %s", s, e)

    if observed_ref is None:
        raise RuntimeError("do_all_unc produced no outputs — verify inputs and seeds.")
    out = observed_ref.to_frame(name="observed")
    for s_df in series_list:
        out = out.join(s_df, how="outer")

    pred_cols = [c for c in out.columns if c.startswith("normalised_")]
    P = out[pred_cols]
    out["mean"], out["std"], out["median"] = P.mean(axis=1), P.std(axis=1), P.median(axis=1)

    alpha = (1.0 - float(_cfg.confidence_level)) / 2.0
    if ci_mode == "student_t":
        from scipy.stats import t as student_t

        half = float(student_t.ppf(1.0 - alpha, df=max(len(pred_cols) - 1, 1))) * out[
            "std"
        ].to_numpy(dtype=float)
        mean_arr = out["mean"].to_numpy(dtype=float)
        out["lower_bound"] = (
            np.maximum(mean_arr - half, 0.0) if _cfg.log_transform else mean_arr - half
        )
        out["upper_bound"] = mean_arr + half
    else:
        out["lower_bound"], out["upper_bound"] = (
            P.quantile(alpha, axis=1),
            P.quantile(1.0 - alpha, axis=1),
        )

    def _pick_metric(df_in: pd.DataFrame, names: list[str]) -> float | None:
        frame = df_in
        if "set" in frame.columns:
            for wanted in ("testing", "all"):
                if not (sel := frame[frame["set"] == wanted]).empty:
                    frame = sel
                    break
        for n_col in names:
            if n_col in frame.columns:
                try:
                    return float(frame[n_col].iloc[0])
                except Exception:
                    continue
        return None

    perf_rows = [
        {
            "seed": int(si["seed"].iloc[0]),
            "r2": _pick_metric(si, ["r2", "R2", "r_squared", "R2_score"]),
            "rmse": _pick_metric(si, ["rmse", "RMSE", "root_mean_squared_error"]),
        }
        for si in stats_list
    ]
    perf_df = (
        pd.DataFrame(perf_rows).set_index("seed")
        if perf_rows
        else pd.DataFrame(columns=["r2", "rmse"])
    )

    def _parse_seed(col: str) -> int | None:
        try:
            return int(col.split("_", 1)[1])
        except Exception:
            return None

    seeds_in_P = [_parse_seed(c) for c in pred_cols]
    scores: np.ndarray = np.zeros(len(seeds_in_P), dtype=float)
    if weighted_method == "uniform":
        scores[:] = 1.0
    elif not perf_df.empty:
        for i, s_val in enumerate(seeds_in_P):
            if s_val is None or s_val not in perf_df.index:
                continue
            if weighted_method == "r2" and pd.notna(r2_v := perf_df.loc[s_val, "r2"]):
                scores[i] = max(float(cast(Any, r2_v)), 0.0)
            elif weighted_method != "r2" and pd.notna(rm_v := perf_df.loc[s_val, "rmse"]):
                rm = float(cast(Any, rm_v))
                scores[i] = (
                    1.0 / (rm * rm + 1e-9) if weighted_method == "inv_mse" else 1.0 / (rm + 1e-9)
                )

    scores = np.where(np.isfinite(scores) & (scores > 0), scores, 0.0)
    w = (
        scores / scores.sum()
        if scores.sum() > 0
        else (np.full(len(pred_cols), 1.0 / len(pred_cols)) if pred_cols else np.array([]))
    )
    out["weighted"] = (P.values * w[np.newaxis, :]).sum(axis=1) if pred_cols else np.nan
    mod_stats = pd.concat(stats_list, ignore_index=True) if stats_list else pd.DataFrame()
    if not mod_stats.empty and "seed" in mod_stats.columns:
        mod_stats["weight"] = (
            mod_stats["seed"]
            .map({s: float(w[i]) for i, s in enumerate(seeds_in_P) if i < len(w)})
            .astype(float)
        )
    return out, mod_stats
