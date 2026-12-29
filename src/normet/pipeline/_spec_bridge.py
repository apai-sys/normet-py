"""Translate portable specifications at the pipeline boundary, before fitting."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, fields, replace
from typing import TYPE_CHECKING, Any

import pandas as pd

from ..analysis._resampling import (
    _apply_conditional_filter,
    _extract_strata,
    _parse_stratify_by,
    _split_across_pools,
)
from ..analysis.climate_extremes import _climate_frame, _penalty_summary
from ..core.engine import CounterfactualEngine, EngineFit
from ..core.exceptions import ConfigError, DataError
from ..core.met_coords import _is_time_feature
from ..core.specs import (
    CausalMetSchema,
    DMLEngineSpec,
    EngineSpec,
    ICNEngineSpec,
    ReferenceClimateSpec,
    TreeEngineSpec,
    WorldModelEngineSpec,
)
from ..core.time_align import _align_timestamp
from ..model.engines import engine_for, non_default_options
from ..utils.prepare import add_date_variables, process_date

if TYPE_CHECKING:
    from .do_all import SingleConfig


def to_specs(cfg: SingleConfig) -> tuple[CausalMetSchema, ReferenceClimateSpec, EngineSpec]:
    """Keep model order and the legacy intervention, even for unfamiliar column names."""
    family = engine_for(cfg.backend).name
    variant: type[EngineSpec]
    if family == "tree":
        variant = DMLEngineSpec if cfg.normalise_method == "dml" else TreeEngineSpec
    elif family == "icn":
        variant = ICNEngineSpec
    elif family == "world_model" and cfg.normalise_method == "standard":
        variant = WorldModelEngineSpec
    else:
        raise ConfigError(f"No engine spec for {cfg.backend!r} with {cfg.normalise_method!r}.")
    predictors = cfg.covariates or []
    if family == "icn":
        predictors = predictors + [c for c in cfg.variables_resample or [] if c not in predictors]
    selection = cfg.variables_resample
    if selection is None:
        selection = [c for c in predictors if family == "icn" or not _is_time_feature(c)]
    schema = replace(
        CausalMetSchema.infer_from_columns(predictors), variables_resample=tuple(selection)
    )
    strata = cfg.stratify_by
    climate = ReferenceClimateSpec(
        mode="record" if cfg.resample_df is None else "static_climatology",
        static_pool=None if cfg.resample_df is None else "resample_df",
        stratify_by=strata if isinstance(strata, str) or strata is None else tuple(strata),
        conditional_k=cfg.conditional_k,
        pool_names=tuple(cfg.resample_pools or ()),
    )
    options = {f.name: getattr(cfg, f.name) for f in fields(variant)}
    options["backend"] = _canonical_backend(cfg.backend)
    # A default-valued quadrature setting is not a request for quadrature.
    for key in ("n_strata", "n_anchors"):
        if key in options and not non_default_options(cfg, (key,)):
            options.pop(key)
    if family == "icn":
        if cfg.model_config:
            # The pipeline rebinds these live objects from the original config.
            settings = _icn_settings(cfg.model_config)
            options["model_config"] = {
                k: v for k, v in settings.items() if k not in ("pipeline", "estimator")
            } or None
            if settings.get("icn_design") is not None:
                for k in ("seed", "log_transform"):
                    if not non_default_options(cfg, (k,)):
                        options.pop(k)
        options["chronos_mode"] = cfg.chronos_mode or (cfg.model_config or {}).get(
            "method", "deweather"
        )
    if not cfg.cross_fit and cfg.normalise_method != "dml":
        if non_default_options(cfg, ("cv_folds",)):
            raise ConfigError("cv_folds requires cross_fit=True or DML.")
        options.pop("cv_folds", None)
    if cfg.return_quantiles is not None:
        options["return_quantiles"] = tuple(cfg.return_quantiles)
    return schema, climate, variant(**options)


def _icn_settings(settings: Mapping[str, Any]) -> dict[str, Any]:
    """Preserve the effective design when handed a live ICNDesign instance."""
    from ..foundation.in_context import ICNDesign

    result = dict(settings)
    if isinstance(design := result.get("icn_design"), ICNDesign):
        result["icn_design"] = asdict(design)
    return result


def _canonical_backend(name: str) -> str:
    key = name.strip().lower()
    return "flaml" if key in ("tree", "standard") else key


def _same(key: str, old: Any, new: Any) -> bool:
    """Compare serialized lists with tuples without equating True and 1."""
    if old is new:
        return True
    if key == "backend" and isinstance(old, str):
        aliases = {"chronos-2": "chronos", "chronos-3": "chronos", "icn": "chronos"}
        old = _canonical_backend(old)
        return aliases.get(old, old) == aliases.get(new, new)
    if key == "stratify_by" and isinstance(old, str):
        old = (old,)
    if isinstance(old, Mapping) and isinstance(new, Mapping):
        if key == "model_config":
            if "icn_design" in old:
                old = _icn_settings(old)
            if set(old) <= {"pipeline", "estimator"}:
                return all(old[k] is new.get(k) for k in old)
        return old.keys() == new.keys() and all(_same("", old[k], new[k]) for k in old)
    if isinstance(new, (tuple, list)):
        if isinstance(old, (str, bytes, Mapping)):
            return False
        try:
            return len(old) == len(new) and all(
                _same("", a, b) for a, b in zip(old, new, strict=True)
            )
        except (TypeError, ValueError):
            return False
    if isinstance(old, bool) != isinstance(new, bool):
        return False
    try:
        return bool(old == new)
    except (ValueError, TypeError):
        return False


def _reference_pool(
    df: pd.DataFrame, cfg: SingleConfig, spec: ReferenceClimateSpec
) -> pd.DataFrame | None:
    if spec.mode == "scenario_shift":
        raise ConfigError(f"do_all does not support climate mode {spec.mode!r}.")
    if spec.static_pool == "resample_df":
        if cfg.resample_df is None:
            raise ConfigError("static_pool='resample_df' requires resample_df.")
        return cfg.resample_df
    if cfg.resample_df is not None:
        raise ConfigError("resample_df conflicts with the reference climate.")
    if spec.static_pool is not None:
        if cfg.resample_pools is None or set(cfg.resample_pools) != {spec.static_pool}:
            raise ConfigError(f"Supply only static_pool {spec.static_pool!r} via resample_pools.")
        pool = cfg.resample_pools[spec.static_pool]
        if not isinstance(pool, pd.DataFrame):
            raise ConfigError("static_pool must name a DataFrame.")
        return pool
    if spec.static_window is None or spec.shifting_window_years is not None:
        # Dual windows are resolved once on the prepared, chronologically split frame.
        return None
    if cfg.cross_fit or cfg.normalise_method == "dml":
        raise ConfigError("static_window cannot be applied outside the training folds.")
    try:
        frame = process_date(df)
        bounds = [pd.Timestamp(s) for s in spec.static_window]
        if frame.date.dt.tz is None and bounds[0].tz is not None:
            bounds = [stamp.tz_convert("UTC") for stamp in bounds]
        start, end = (_align_timestamp(stamp, frame.date) for stamp in bounds)
        return frame.loc[frame.date.between(start, end)].copy()
    except (ValueError, TypeError, OverflowError) as exc:
        raise ConfigError("Cannot align static_window to the record timestamps.") from exc


def apply_specs(
    df: pd.DataFrame,
    cfg: SingleConfig,
    config: SingleConfig | None,
    overrides: Mapping[str, Any],
    schema: CausalMetSchema | None,
    climate_spec: ReferenceClimateSpec | None,
    engine_spec: EngineSpec | None,
) -> SingleConfig:
    """Accept matching legacy spellings but never choose between conflicting requests."""
    changes: dict[str, Any] = {}
    if schema is not None:
        if not isinstance(schema, CausalMetSchema):
            raise ConfigError("schema must be a CausalMetSchema.")
        selection = (
            schema.weather if schema.variables_resample is None else schema.variables_resample
        )
        if not selection and schema.variables_resample is None:
            raise ConfigError(
                "The schema has no weather roles. Select variables_resample explicitly."
            )
        changes.update(covariates=list(schema.covariates or ()), variables_resample=list(selection))
    if engine_spec is not None:
        if not isinstance(engine_spec, EngineSpec):
            raise ConfigError("engine_spec must be an EngineSpec.")
        changes.update(
            {k: v for k, v in engine_spec.to_dict().items() if k != "kind" and v is not None}
        )
        if isinstance(engine_spec, ICNEngineSpec) and "model_config" in changes:
            runtime = {
                k: v for k, v in (cfg.model_config or {}).items() if k in ("pipeline", "estimator")
            }
            changes["model_config"].update(runtime)
        changes["normalise_method"] = (
            "dml" if isinstance(engine_spec, DMLEngineSpec) else "standard"
        )
        if isinstance(engine_spec, (DMLEngineSpec, ICNEngineSpec)):
            changes["cross_fit"] = False
    if climate_spec is not None:
        if not isinstance(climate_spec, ReferenceClimateSpec):
            raise ConfigError("climate_spec must be a ReferenceClimateSpec.")
        for key in ("stratify_by", "conditional_k"):
            if (value := getattr(climate_spec, key)) is not None:
                changes[key] = value
    for key, value in changes.items():
        for old in (overrides.get(key), getattr(config, key, None)):
            if old is not None and not _same(key, old, value):
                raise ConfigError(f"Specification conflicts with {key}.")
    cfg = replace(cfg, **changes)
    if climate_spec is not None:
        named = climate_spec.static_pool not in (None, "resample_df")
        if not named and set(cfg.resample_pools or ()) != set(climate_spec.pool_names):
            raise ConfigError("resample_pools must match the climate's pool_names.")
        if climate_spec.shifting_window_years is not None:
            cfg = _moving_config(df, cfg, climate_spec, {**overrides, **changes}, config)
        pool = _reference_pool(df, cfg, climate_spec)
        cfg = replace(cfg, resample_df=pool, resample_pools=None if named else cfg.resample_pools)
    _check_request(df, cfg, {**overrides, **changes}, climate_spec)
    return cfg


def _check_request(
    df: pd.DataFrame,
    cfg: SingleConfig,
    overrides: Mapping[str, Any],
    climate: ReferenceClimateSpec | None,
) -> None:
    """Guard legacy paths that would otherwise drop columns or weaken an intervention."""
    family = engine_for(cfg.backend).name
    if cfg.n_samples is not None and (
        isinstance(cfg.n_samples, bool) or not isinstance(cfg.n_samples, int) or cfg.n_samples < 1
    ):
        raise ConfigError("n_samples must be a positive integer.")
    if cfg.model_config is not None and not isinstance(cfg.model_config, Mapping):
        raise ConfigError("model_config must be a mapping.")
    cov = cfg.covariates or []
    if not cov and family == "icn":
        cov = cfg.variables_resample or []
    if not cov or len(cov) != len(set(cov)):
        raise ConfigError("Specifications require non-empty, distinct covariates.")
    if bad := set(cov).intersection({"date", "value", "set", *cfg.target_cols}):
        raise ConfigError(f"Reserved or target columns cannot be covariates: {sorted(bad)}.")
    generated = {"date_unix", "day_julian", "weekday", "hour"}
    if missing := [
        c
        for c in cov
        if c not in df
        and c not in generated
        and not (family == "world_model" and _is_time_feature(c))
    ]:
        raise ConfigError(f"Missing covariates: {missing}.")
    selected = cfg.variables_resample
    if selected is None:
        selected = [c for c in cov if family == "icn" or not _is_time_feature(c)]
    if not selected and family == "tree" and cfg.variables_resample == []:
        if (
            cfg.resample_df is not None
            or cfg.resample_pools
            or cfg.conditional_on
            or cfg.conditional_k
            or cfg.stratify_by
        ):
            raise ConfigError("A reference climate requires variables_resample.")
    elif not selected or len(set(selected)) != len(selected) or not set(selected) <= set(cov):
        raise ConfigError("variables_resample must select distinct weather covariates.")
    if any(_is_time_feature(c) for c in selected):
        raise ConfigError("variables_resample cannot include calendar columns.")
    if selected:
        _check_pools(df, cfg, selected, family)
    blocked: list[str] = []
    if not cfg.cross_fit and cfg.normalise_method != "dml":
        blocked.append("cv_folds")
    if family in ("world_model", "icn"):
        blocked.extend(("cache", "memory_save", "n_cores"))
    if family == "world_model":
        blocked.extend(("impute", "max_gap", "n_strata", "n_anchors"))
    if family == "tree":
        if cfg.cross_fit:
            blocked.extend(("split_method", "train_fraction"))
        if cfg.method in ("mc", "exact"):
            blocked.extend(("n_strata", "n_anchors"))
        if not cfg.aggregate:
            blocked.extend(("return_quantiles", "return_mc_se", "control_variates"))
            if cfg.paired:
                blocked.append("paired")
        if cfg.method in ("exact", "fast", "quantized"):
            blocked.extend(("sampling", "control_variates", "memory_save"))
    if cfg.method in ("exact", "fast", "quantized"):
        blocked.append("n_samples")
    if refused := [
        k for k in blocked if overrides.get(k) is not None or non_default_options(cfg, (k,))
    ]:
        raise ConfigError(f"{family} does not support {', '.join(refused)} in this configuration.")
    settings = cfg.model_config or {}
    if family == "tree":
        _check_regression(_canonical_backend(cfg.backend), settings)
    if family == "world_model" and cfg.method == "mc" and cfg.n_samples == 1:
        raise ConfigError("World-model Monte Carlo needs at least two draws.")
    if family == "icn":
        _check_icn(cfg, climate, overrides)


def _check_pools(df: pd.DataFrame, cfg: SingleConfig, selected: list[str], family: str) -> None:
    """Check each draw stream before the legacy sampler can fall back to the full pool."""
    base = df if cfg.resample_df is None else cfg.resample_df
    if not isinstance(base, pd.DataFrame) or base.empty:
        raise ConfigError("The reference pool must be a non-empty DataFrame.")
    try:
        draws = _split_across_pools(selected, base, cfg.resample_pools)
    except DataError as exc:
        raise ConfigError(str(exc)) from exc
    if len(cfg.resample_pools or {}) != sum(stream != 0 for stream, _, _ in draws):
        raise ConfigError("Each resample_pools entry must supply a selected weather column.")
    if not any(stream == 0 for stream, _, _ in draws) and (
        cfg.resample_df is not None or cfg.conditional_on
    ):
        raise ConfigError("resample_pools would leave the base reference pool unused.")
    strata = _parse_stratify_by(cfg.stratify_by) if family == "tree" else ()
    numeric = [
        c
        for c in cfg.covariates or []
        if c not in selected
        and not _is_time_feature(c)
        and c in df
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    for stream, columns, pool in draws:
        if not set(columns) <= set(pool):
            raise ConfigError("The reference pool is missing selected weather columns.")
        if (
            family == "tree"
            and cfg.conditional_k is not None
            and (
                not numeric
                or not all(c in pool and pd.api.types.is_numeric_dtype(pool[c]) for c in numeric)
            )
        ):
            raise ConfigError(
                "conditional_k needs fixed numeric covariates in both record and pool."
            )
        if strata and (pool is not df or cfg.conditional_on):
            # Check the filtered support too. User callables must run only once,
            # inside the sampler, where they see the actual prepared frame.
            target = add_date_variables(process_date(df))
            reference = target if pool is df else pool
            if (
                stream == 0
                and cfg.conditional_on
                and not any(map(callable, cfg.conditional_on.values()))
            ):
                try:
                    reference = _apply_conditional_filter(reference, cfg.conditional_on)
                except ValueError as exc:
                    raise ConfigError(str(exc)) from exc
            wanted = _extract_strata(target, strata, label="df")
            available = _extract_strata(reference, strata, label="reference pool")
            if set(wanted) - set(available):
                raise ConfigError("stratify_by has strata missing from the reference pool.")


def _check_regression(backend: str, settings: Mapping[str, Any]) -> None:
    """The legacy backends log and discard unknown keys. Specs must reject them."""
    if not settings:
        return
    strategies: tuple[str, ...]
    if backend == "lightgbm":
        from ..backends.lgb_backend import _KNOWN_CONFIG_KEYS

        allowed = _KNOWN_CONFIG_KEYS
        strategies = ("auto", "blocked")
        if (
            "n_estimators" in settings
            and settings.get("nrounds", settings["n_estimators"]) != settings["n_estimators"]
        ):
            raise ConfigError("LightGBM n_estimators conflicts with nrounds.")
    elif backend in ("flaml", "tree", "standard"):
        from ..backends.flaml_backend import _BACKEND_ONLY_KEYS, _PASSTHROUGH

        allowed = frozenset(_PASSTHROUGH | _BACKEND_ONLY_KEYS)
        strategies = ("auto", "blocked", "time")
        if (
            "split_type" in settings
            or "groups" in settings
            or settings.get("eval_method") == "holdout"
        ):
            raise ConfigError("Custom FLAML splits conflict with time-blocked tuning.")
    else:
        return  # A registered external backend owns its own settings.
    if extra := set(settings) - allowed:
        raise ConfigError(f"Unsupported {backend} model_config keys {sorted(extra)}.")
    if settings.get("cv_strategy", "auto") not in strategies:
        raise ConfigError(f"Use a time-blocked cv_strategy supported by {backend}.")


def _check_icn(
    cfg: SingleConfig, climate: ReferenceClimateSpec | None, explicit: Mapping[str, Any]
) -> None:
    settings = cfg.model_config or {}
    mode = cfg.chronos_mode or settings.get("method", "deweather")
    if climate is not None and settings.get("pool") is not None:
        raise ConfigError("model_config.pool conflicts with climate_spec.")
    if mode == "deweather" and any(k in settings for k in ("pipeline", "pool", "freeze_at")):
        raise ConfigError("pipeline, pool and freeze_at require chronos_mode='icn'.")
    if mode == "icn" and any(k in settings for k in ("burn_in", "head")):
        raise ConfigError("burn_in and head require chronos_mode='deweather'.")
    if "cross_learning" in settings:
        raise ConfigError("cross_learning requires a multisite run.")
    if "log_transform" in settings and not _same("", settings["log_transform"], cfg.log_transform):
        raise ConfigError("model_config.log_transform conflicts with log_transform.")
    design = settings.get("icn_design")
    if design is not None:
        for key, field in (
            ("n_samples", "n_resamples"),
            ("seed", "seed"),
            ("log_transform", "log_transform"),
        ):
            requested = getattr(cfg, key)
            actual = (
                design.get(field) if isinstance(design, Mapping) else getattr(design, field, None)
            )
            if actual is None or _same(key, requested, actual):
                continue
            if explicit.get(key) is not None or non_default_options(cfg, (key,)):
                raise ConfigError(f"{key} conflicts with icn_design.{field}.")
            # The legacy resolver always lets an explicit design supply omitted settings.
            setattr(cfg, key, actual)


def _moving_config(
    df: pd.DataFrame,
    cfg: SingleConfig,
    spec: ReferenceClimateSpec,
    explicit: Mapping[str, Any],
    config: SingleConfig | None,
) -> SingleConfig:
    """Require a single frozen fit and prevent calibration on its testing suffix."""
    if (
        _canonical_backend(cfg.backend) not in ("flaml", "lightgbm")
        or cfg.cross_fit
        or cfg.normalise_method != "standard"
    ):
        raise ConfigError(
            f"{spec.mode} requires a single fitted regression without cross_fit or DML."
        )
    if explicit.get("split_method") is None and config is None:
        cfg = replace(cfg, split_method="ts")
    if cfg.split_method != "ts" or not 0 < cfg.train_fraction < 1:
        raise ConfigError(f"{spec.mode} requires split_method='ts' and 0 < train_fraction < 1.")
    if cfg.method not in ("auto", "mc") or not cfg.aggregate:
        raise ConfigError(f"{spec.mode} requires aggregate=True and method='mc' or 'auto'.")
    blocked = (
        "n_strata",
        "n_anchors",
        "block_hours",
        "conditional_on",
        "memory_save",
        "control_variates",
    )
    if bad := [k for k in blocked if non_default_options(cfg, (k,)) or explicit.get(k) is not None]:
        raise ConfigError(f"{spec.mode} does not support {', '.join(bad)}.")
    if not cfg.log_transform and cfg.back_transform != "geometric":
        raise ConfigError("Non-default back_transform requires log_transform.")
    if cfg.back_transform == "smearing" and cfg.smearing_factor is None:
        raise ConfigError("Provide a training-only smearing_factor for moving references.")
    if cfg.smearing_factor is not None and (
        not cfg.log_transform or cfg.back_transform != "smearing"
    ):
        raise ConfigError("smearing_factor requires log_transform and smearing back_transform.")
    if cfg.variables_resample == []:
        raise ConfigError(f"{spec.mode} requires weather variables.")
    dates = process_date(df)["date"]
    if dates.duplicated().any() or dates.isna().any():
        raise ConfigError(f"{spec.mode} requires unique, valid dates.")
    assert spec.shifting_window_years is not None
    if dates.empty or dates.min() + pd.DateOffset(years=spec.shifting_window_years) > dates.max():
        raise ConfigError(f"Insufficient history for {spec.mode}.")
    if cfg.impute == "time_interp":
        raise ConfigError("time_interp could use later weather in earlier climate pools.")
    if (
        cfg.impute == "median"
        and df[[c for c in cfg.covariates or [] if c in df]].isna().any().any()
    ):
        raise ConfigError("Use impute='train_median' for incomplete climate predictors.")
    if cfg.model_config is not None and not isinstance(cfg.model_config, Mapping):
        raise ConfigError("model_config must be a mapping.")
    settings = dict(cfg.model_config or {})
    if settings.get("cv_strategy", "auto") == "auto":
        settings["cv_strategy"] = "blocked"
    return replace(cfg, model_config=settings, method="mc")


def moving_frame(
    engine: CounterfactualEngine,
    prepared: pd.DataFrame,
    model: object,
    cfg: SingleConfig,
    spec: ReferenceClimateSpec,
    *,
    paired: bool | str,
) -> pd.DataFrame:
    """Keep the legacy tuple and attach serialisable dual-reference diagnostics."""
    assert cfg.n_samples is not None
    fit = EngineFit(
        prepared,
        model,
        tuple(cfg.target_cols),
        {"covariates": cfg.covariates, "log_transform": cfg.log_transform},
    )
    pools = (
        {spec.static_pool: cfg.resample_df}
        if spec.static_pool and cfg.resample_df is not None
        else None
    )
    options = {
        k: getattr(cfg, k)
        for k in (
            "sampling",
            "n_cores",
            "verbose",
            "back_transform",
            "smearing_factor",
            "paired_floor",
            "return_quantiles",
            "return_mc_se",
            "cache",
        )
    }
    strata = cfg.stratify_by
    reference = replace(
        spec,
        stratify_by=strata if isinstance(strata, str) or strata is None else tuple(strata),
        conditional_k=cfg.conditional_k,
    )
    out = _climate_frame(
        engine,
        fit,
        reference,
        variables_resample=cfg.variables_resample,
        resample_pools=pools,
        n_samples=cfg.n_samples,
        seed=cfg.seed,
        options=dict(options, paired=paired),
    )
    if spec.mode == "dual_climate_penalty":
        summary = _penalty_summary(
            out, n_boot=499, block_length=None, confidence_level=0.95, seed=cfg.seed
        )
        out.attrs["climate_penalty"] = {
            **summary.metadata,
            "climate_offset_ratio": summary.climate_offset_ratio,
            "climate_penalty_dominant": summary.climate_penalty_dominant,
            "trends": summary.trends.to_dict("index"),
            "bands": summary.bands.rename(index=str).to_dict("index"),
        }
    return out
