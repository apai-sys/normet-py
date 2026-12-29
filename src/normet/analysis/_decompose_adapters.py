"""Second-tier WorldModel / Chronos zero-shot decomposition adapters and MC coalition fallback."""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
import pandas as pd

from ..core.engine import EngineFit, engine_operation, resolve_engine
from ..core.exceptions import ConfigError, DataError
from ..model.engines import non_default_options
from ..utils.prepare import process_date
from ._decompose_core import (
    DecomposeConfig,
    _align_date_values,
    _attribute,
    _attribution_method,
    _attribution_plan,
    _met_result,
    _prepare_date_aligner,
)
from .normalise import (
    _draw_sample_indices,
    _is_time_feature,
    _mc_seeds,
    _prepare_resample_context,
)


def _decompose_world_model(
    df: pd.DataFrame, model: object | None, cfg: DecomposeConfig
) -> pd.DataFrame:
    from ..core.time_align import _ensure_datetime_frame

    engine = resolve_engine("world_model")

    log = sys.modules["normet.analysis.decomposition"].log

    if cfg.method not in ("emission", "meteorology"):
        raise ConfigError(
            f"Unsupported decomposition method: '{cfg.method}'. Must be one of 'emission' or 'meteorology'."
        )
    unsupported = non_default_options(
        cfg,
        (
            "stratify_by",
            "conditional_k",
            "conditional_on",
            "resample_df",
            "resample_pools",
            "return_uncertainty",
            "scale",
            "log_transform",
            "normalise_n_strata",
            "normalise_n_anchors",
            "sampling",
        ),
    )
    if cfg.normalise_method not in ("auto", "exact"):
        unsupported.append("normalise_method")
    if unsupported:
        raise ConfigError(f"World-model decomposition does not support {unsupported}.")
    attr_opts = (cfg.groups, cfg.attribution, cfg.n_permutations)
    if cfg.method == "meteorology":
        _attribution_method(cfg)
    elif any(o is not None for o in attr_opts):
        raise ConfigError(
            "`groups`, `n_permutations` and `attribution` apply to the meteorological decomposition (decom_met)."
        )

    df_s = _ensure_datetime_frame(df)
    wm = model
    if wm is None:
        wm = engine.fit(
            df_s,
            cfg.target,
            covariates=cfg.covariates or [],
            model_config=cfg.model_config,
            seed=int(cfg.seed),
        ).model

    def attribute(
        ranked: list[str], value_of: Callable[[list[str]], np.ndarray]
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        players, how = _attribution_plan(ranked, cfg, default_order=list)
        return _attribute(
            players,
            value_of,
            method=how,
            n_permutations=cfg.n_permutations,
            seed=cfg.seed,
            verbose=cfg.verbose,
        )

    return engine_operation(engine, "decompose")(
        EngineFit(df_s, wm),
        method=cfg.method,
        require_terms=any(o is not None for o in (*attr_opts, cfg.variable_order)),
        attribute=attribute,
        log=log,
        include_diagnostics=cfg.include_diagnostics,
    )


def _open_decomposition(
    columns: Iterable[str], model: object | None, cfg: DecomposeConfig
) -> tuple[Any, str]:
    """Check the options of a Chronos decomposition and load its model.

    Returns the runner and the ICN estimate to attribute, ``"level"`` or ``"paired"``.
    """
    engine = resolve_engine("icn")

    present = set(columns)
    met = [c for c in (cfg.covariates or []) if not _is_time_feature(c)]
    if missing := [c for c in met if c not in present]:
        raise ConfigError(f"Missing Chronos meteorological predictors: {missing}.")
    if not met:
        raise ConfigError(
            "the chronos backend needs meteorological covariates to decompose: pass covariates, excluding time variables"
        )
    options = dict(cfg.model_config or {})
    estimate = str(options.pop("estimate", None) or "level").strip().lower()
    if estimate not in ("level", "paired"):
        raise ConfigError(f"`estimate` must be 'level' or 'paired', got {estimate!r}.")
    spec, runtime = engine_operation(engine, "resolve_spec")(
        default_method="deweather",
        model_config=options,
        covariates=met,
        variables_resample=met,
        n_samples=cfg.n_samples,
        seed=cfg.seed,
        resample_df=cfg.resample_df,
        estimator=model,
    )
    if estimate == "paired" and spec.method != "icn":
        raise ConfigError("estimate='paired' requires method='icn', not method='deweather'.")
    names = ["resample_pools", "conditional_on", "stratify_by", "conditional_k"]
    if spec.method != "icn":
        names.insert(0, "resample_df")
    names.extend(
        (
            "log_transform",
            "normalise_method",
            "normalise_n_strata",
            "normalise_n_anchors",
            "sampling",
        )
    )
    refused = non_default_options(cfg, names)
    if cfg.return_uncertainty:
        refused.append("return_uncertainty")
    if cfg.scale != "additive":
        refused.append(f"scale={cfg.scale!r}")
    if spec.debias:  # its correction averages over all the weather, not over a subset of it
        refused.append("debias")
    if refused:
        raise ConfigError(f"{', '.join(refused)} not available on the chronos backend.")
    _attribution_method(cfg)
    return engine_operation(engine, "open_runner")(spec, runtime), estimate


def _decom_met_zero_shot(
    df: pd.DataFrame, model: object | None, cfg: DecomposeConfig
) -> pd.DataFrame:
    to_indexed_frame = engine_operation(resolve_engine("icn"), "indexed_frame")

    if cfg.target is None:
        raise DataError("`target` must be provided.")
    work = process_date(df.copy()) if "date" not in df.columns else df.copy()
    work = work[work["date"].notna()].sort_values("date").reset_index(drop=True)
    if cfg.target not in work.columns:
        raise DataError(f"`df` does not contain the target column '{cfg.target}'.")
    observed = work[cfg.target].to_numpy()
    if cfg.target != "value":
        work = work.rename(columns={cfg.target: "value"})

    runner, estimate = _open_decomposition(work.columns, model, cfg)
    est, spec = runner.estimator, runner.spec
    indexed = to_indexed_frame(work)
    engine_operation(resolve_engine("icn"), "validate_index")(est, indexed.index)

    players, method = _attribution_plan(
        list(spec.met_features),
        cfg,
        default_order=lambda feats: _rank_by_sensitivity(est, indexed, feats, cfg),
    )
    result = pd.DataFrame({"observed": observed}, index=pd.DatetimeIndex(work["date"], name="date"))
    frame = runner.icn_frame(indexed)

    def value_of(resample: list[str]) -> np.ndarray:
        if spec.method == "icn":
            res = runner.icn(frame, "value", met_features=resample)
            series = res.level if estimate == "level" else res.paired
        else:
            out = runner.deweather(indexed, "value", met_features=resample, quantiles=(0.5,))
            series = out["normalised"]
        return series.reindex(result.index).to_numpy()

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
    return engine_operation(resolve_engine("icn"), "rank_by_sensitivity")(
        est,
        indexed,
        met,
        n_anchors=cfg.n_sensitivity_anchors,
        seed=cfg.seed,
        ascending=cfg.importance_ascending,
        log=sys.modules["normet.analysis.decomposition"].log,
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
    ml_predict = sys.modules["normet.analysis.decomposition"].ml_predict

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
