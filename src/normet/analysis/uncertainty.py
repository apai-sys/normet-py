# src/normet/analysis/uncertainty.py
"""Two-way orthogonal uncertainty decomposition across weather draws and model seeds."""

from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..backends import backend_registry
from ..core.engine import EngineFit, engine_operation
from ..core.exceptions import ConfigError
from ..core.uncertainty_types import (  # noqa: F401 - compatibility exports
    UncDecomposition,
    _signed_ems,
)
from ..model.engines import engine_for
from ..model.io import save_model
from ..model.predict import ml_predict
from ..model.train import train_model
from ..utils._config import DEFAULT_SEED
from ..utils.logging import get_logger
from ..utils.prepare import compute_duan_smearing, log1p_target, prepare_data
from .normalise import (
    _by_date,
    _compute_paired_series,
    _conditional_mask,
    _geom_back,
    _resolve_paired_mode,
    normalise,
)

log = get_logger(__name__)
__all__ = ["UncDecomposition", "decompose_uncertainty"]


def _met_matrix(
    df: pd.DataFrame,
    model: object,
    covariates: list[str],
    variables_resample: list[str] | None,
    resample_df: pd.DataFrame | None,
    n_samples: int,
    seed: int,
    *,
    n_cores: int | None = None,
    log_transform: bool = False,
    back_transform: str = "geometric",
    stratify_by: str | Sequence[str] | None = None,
    conditional_k: int | None = None,
    conditional_on: Mapping[str, Any] | None = None,
    resample_pools: Mapping[str, pd.DataFrame] | None = None,
    sampling: str = "iid",
    block_hours: int | None = None,
    smearing_factor: float | None = None,
) -> np.ndarray:
    """Common-random-number ``(n_samples, n_dates)`` matrix of per-draw predictions."""
    engine = engine_for(model=model)
    if engine.name == "world_model":
        if log_transform or back_transform != "geometric" or smearing_factor is not None:
            raise ConfigError("World-model draws use the native concentration scale.")
        if (
            stratify_by is not None
            or conditional_k is not None
            or resample_pools
            or sampling != "iid"
            or (block_hours or 1) > 1
        ):
            raise ConfigError(
                "SeparableWorldModel uncertainty supports only joint IID draws from a single pool."
            )
        if conditional_on:
            pool = df if resample_df is None else resample_df
            resample_df = pool.loc[_conditional_mask(pool, conditional_on)]
            if resample_df.empty:
                raise ConfigError("conditional_on left no world-model weather rows")
        return engine_operation(engine, "sample_draws")(
            EngineFit(df, model),
            variables_resample=variables_resample,
            n_samples=int(n_samples),
            pool_df=resample_df,
            seed=int(seed),
        )

    res = normalise(
        df,
        model,
        covariates=covariates,
        variables_resample=variables_resample,
        resample_df=resample_df,
        n_samples=n_samples,
        aggregate=False,
        seed=seed,
        n_cores=n_cores,
        verbose=False,
        log_transform=log_transform,
        back_transform=back_transform,
        smearing_factor=smearing_factor,
        stratify_by=stratify_by,
        conditional_k=conditional_k,
        conditional_on=conditional_on,
        resample_pools=resample_pools,
        sampling=sampling,
        block_hours=block_hours,
    )
    return res[[c for c in res.columns if c != "observed"]].to_numpy(dtype=float).T


def _backend_supports_sample_weight(backend: str) -> bool:
    """True when the registered backend explicitly accepts a ``sample_weight`` parameter."""
    try:
        be = backend_registry.get((backend or "flaml").lower())
        return "sample_weight" in inspect.signature(be.train).parameters
    except Exception:
        return False


def _decompose(z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Two-way orthogonal variance split of ``(n_models, n_samples, n_dates)`` matrix."""
    grand, per_model, per_draw = z.mean(axis=(0, 1)), z.mean(axis=1), z.mean(axis=0)
    var_model = np.mean((per_model - grand[None, :]) ** 2, axis=0)
    var_weather = np.mean((per_draw - grand[None, :]) ** 2, axis=0)
    inter = z - (per_model[:, None, :] + per_draw[None, :, :] - grand[None, None, :])
    return (
        var_weather,
        var_model,
        np.mean(inter**2, axis=(0, 1)),
        np.mean((z - grand[None, None, :]) ** 2, axis=(0, 1)),
    )


def decompose_uncertainty(
    df: pd.DataFrame,
    target: str,
    *,
    backend: str = "lightgbm",
    covariates: list[str] | None = None,
    variables_resample: list[str] | None = None,
    split_method: str = "ts",
    train_fraction: float = 0.75,
    model_config: dict[str, Any] | None = None,
    n_samples: int = 300,
    n_models: int = 10,
    seed: int = DEFAULT_SEED,
    n_cores: int | None = None,
    resample_df: pd.DataFrame | None = None,
    verbose: bool = False,
    log_transform: bool = False,
    back_transform: str = "geometric",
    stratify_by: str | Sequence[str] | None = None,
    conditional_k: int | None = None,
    conditional_on: Mapping[str, Any] | None = None,
    resample_pools: Mapping[str, pd.DataFrame] | None = None,
    sampling: str = "iid",
    block_hours: int | None = None,
    impute: str = "train_median",
    embargo: int = 0,
    estimate: str = "level",
    paired_mode: bool | str = "auto",
    bootstrap_train: bool = False,
    models_dir: str | Path | None = None,
) -> UncDecomposition:
    """Attribute de-weathered total variance orthogonally to weather draws, model form, and interaction."""
    if n_samples < 2:
        raise ConfigError(
            "`n_samples` must be at least 2: the weather factor needs a draw to vary."
        )
    if n_models < 2:
        raise ConfigError(
            "`n_models` must be at least 2: with one model there is no model-form variance to attribute."
        )
    if not covariates:
        raise ConfigError("`covariates` must be provided and non-empty.")
    if estimate not in ("level", "paired"):
        raise ConfigError(f"`estimate` must be 'level' or 'paired', got {estimate!r}.")

    pmode_eff: str | None = None
    if estimate == "paired":
        pmode_eff = _resolve_paired_mode(
            True if paired_mode == "auto" else paired_mode, log_transform=log_transform
        )
        if pmode_eff is None:
            raise ConfigError(
                "`estimate='paired'` requires an active `paired_mode` ('auto', True, 'additive', or 'multiplicative'); got False."
            )
    covariates = list(covariates)
    if model_config is None:
        model_config = {"n_trials": 6} if backend == "lightgbm" else {"time_budget": 20}

    logged_cols = set(df.attrs.get("_normet_log1p_cols", ()))
    df_in = df
    if log_transform and (target in logged_cols or "value" in logged_cols):
        df_in = df.copy()
        col_to_restore = target if target in df_in.columns else "value"
        df_in[col_to_restore] = np.expm1(
            pd.to_numeric(df_in[col_to_restore], errors="coerce").to_numpy(dtype=float)
        )
        rem = tuple(sorted(logged_cols - {str(target), "value"}))
        if rem:
            df_in.attrs["_normet_log1p_cols"] = rem
        else:
            df_in.attrs.pop("_normet_log1p_cols", None)

    df_prep = prepare_data(
        df=df_in,
        target=target,
        covariates=covariates,
        split_method=split_method,
        train_fraction=train_fraction,
        seed=seed,
        impute=impute,
        embargo=embargo,
    )
    dates_prep = df_prep["date"].to_numpy()
    date_index = pd.DatetimeIndex(np.sort(pd.unique(dates_prep)), name="date")
    is_log_geom = bool(log_transform and back_transform == "geometric")
    if log_transform:
        df_prep = log1p_target(df_prep)
    obs_by_date = (
        _by_date(
            df_prep["value"].to_numpy(dtype=float),
            dates_prep,
            log_scale=bool(log_transform),
            geometric=is_log_geom,
        )
        .reindex(date_index)
        .to_numpy(dtype=float)
    )
    member_seeds = [
        int(s)
        for s in np.random.default_rng([seed, 1]).choice(1_000_000, size=n_models, replace=False)
    ]
    log.info(
        "decompose_uncertainty: %d members x %d met draws on %d timestamps (seed=%d, estimate=%s)",
        n_models,
        n_samples,
        len(date_index),
        seed,
        estimate,
    )

    tr_mask = (
        (df_prep["set"] == "training").to_numpy(dtype=bool)
        if "set" in df_prep.columns and bool((df_prep["set"] == "training").any())
        else np.ones(len(df_prep), dtype=bool)
    )
    tr_positions = np.flatnonzero(tr_mask)
    non_tr_positions = np.flatnonzero(~tr_mask)
    boot_b_len = max(1, int(block_hours) if block_hours is not None else 24)
    # Nonlinear transforms and dependent permutations need whole-estimator
    # replicates. Each replicate seed is shared across all model members.
    replicate = sampling == "balanced" or is_log_geom or pmode_eff == "log_ratio"
    complete = np.empty((n_models, 2, len(date_index))) if replicate else None
    second_seed = int(np.random.SeedSequence([seed, 7719]).generate_state(1)[0])
    Z: np.ndarray | None = None
    use_weighted_boot = bool(bootstrap_train) and _backend_supports_sample_weight(backend)
    for i, ms in enumerate(member_seeds):
        sample_weight_i: np.ndarray | None = None
        if bootstrap_train and len(tr_positions) >= 2:
            rng_b = np.random.default_rng([seed, ms, 7919])
            n_tr = len(tr_positions)
            b_eff = min(boot_b_len, max(1, n_tr // 2))
            n_blocks = (n_tr + b_eff - 1) // b_eff
            starts = rng_b.integers(0, n_tr, size=n_blocks)
            offsets = np.arange(b_eff, dtype=np.int64)[None, :]
            boot_local = ((starts[:, None] + offsets) % n_tr).ravel()[:n_tr]
            counts = np.bincount(boot_local, minlength=n_tr)
            drawn = np.flatnonzero(counts > 0)
            if use_weighted_boot and len(drawn) >= 2:
                # Represent block-bootstrap multiplicities via exact integer sample weights
                # on unique rows so internal holdout / CV splits never leak identical copies
                # across train and validation partitions.
                boot_tr_pos = tr_positions[drawn]
                boot_idx = np.concatenate([boot_tr_pos, non_tr_positions])
                df_train_i = df_prep.iloc[boot_idx].reset_index(drop=True)
                sample_weight_i = np.concatenate(
                    [
                        counts[drawn].astype(float),
                        np.zeros(len(non_tr_positions), dtype=float),
                    ]
                )
                n_unique_tr_i = int(len(boot_tr_pos))
            else:
                boot_idx = np.concatenate([tr_positions[boot_local], non_tr_positions])
                df_train_i = df_prep.iloc[boot_idx].reset_index(drop=True)
                n_unique_tr_i = int(len(drawn))
        else:
            df_train_i = df_prep
            n_unique_tr_i = int(len(tr_positions))
        train_kw: dict[str, Any] = dict(
            df=df_train_i,
            target="value",
            backend=backend,
            covariates=covariates,
            model_config=model_config,
            seed=ms,
            n_cores=n_cores,
            verbose=verbose and i == 0,
        )
        if sample_weight_i is not None:
            train_kw["sample_weight"] = sample_weight_i
        model_i = train_model(**train_kw)
        if models_dir is not None:
            out_dir = Path(models_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            save_model(
                model_i,
                path=str(out_dir),
                filename=f"uncertainty_member_{i:02d}.joblib",
                metadata={
                    "member": i,
                    "member_seed": ms,
                    "n_models": n_models,
                    "n_training_rows": int(len(tr_positions)),
                    "n_unique_training_rows": n_unique_tr_i,
                    "bootstrap_train": bool(bootstrap_train),
                    "bootstrap_weighted": bool(sample_weight_i is not None),
                    "ensemble_seed": seed,
                },
            )
        smear: float | None = None
        fact_orig_i = None
        if estimate == "paired":
            raw = np.asarray(ml_predict(model_i, df_prep, num_threads=n_cores), dtype=float)
            if log_transform and back_transform == "smearing":
                test = (df_prep["set"] == "testing").to_numpy() if "set" in df_prep else ~tr_mask
                subset = test if test.sum() >= 10 else tr_mask
                smear = compute_duan_smearing(
                    df_prep["value"].to_numpy(dtype=float)[subset], raw[subset]
                )
            fact_orig_i = (
                _by_date(
                    raw,
                    dates_prep,
                    log_scale=log_transform,
                    geometric=is_log_geom,
                    smearing_factor=smear if smear is not None else 1.0,
                )
                .reindex(date_index)
                .to_numpy()
            )
        for j, draw_seed in enumerate((seed, second_seed) if replicate else (seed,)):
            work = _met_matrix(
                df_prep,
                model_i,
                covariates,
                variables_resample,
                resample_df,
                n_samples,
                draw_seed,
                n_cores=n_cores,
                log_transform=log_transform and not is_log_geom,
                back_transform=back_transform,
                stratify_by=stratify_by,
                conditional_k=conditional_k,
                conditional_on=conditional_on,
                resample_pools=resample_pools,
                sampling=sampling,
                block_hours=block_hours,
                smearing_factor=smear,
            )
            if work.shape != (n_samples, len(date_index)):
                raise ConfigError(
                    "Weather predictions must align with the unique evaluation timestamps."
                )
            outputs = _geom_back(work) if is_log_geom else work
            level = _geom_back(work.mean(axis=0)) if is_log_geom else work.mean(axis=0)
            if fact_orig_i is not None:
                assert pmode_eff is not None
                outputs = _compute_paired_series(
                    obs_by_date, fact_orig_i, outputs, mode=pmode_eff, floor=1e-6
                )
                level = _compute_paired_series(
                    obs_by_date, fact_orig_i, level, mode=pmode_eff, floor=1e-6
                )
            if complete is not None:
                complete[i, j] = level
            if j == 0:
                if Z is None:
                    Z = np.empty((n_models, n_samples, len(date_index)))
                Z[i] = outputs
        (log.info if verbose else log.debug)("member %d/%d done", i + 1, n_models)

    assert Z is not None
    var_weather, var_model, var_interaction, var_total = _decompose(Z)
    notes = [
        "Each source's variance is a two-way main effect; 'interaction' is what the models do not share about a met draw (a residual, not an independent draw).",
        "Shares are medians across the record; a single extreme day cannot re-weight them.",
        "All members share the same n_samples met resamples (common random numbers), so the total per-date variance equals the three summands exactly, to floating point.",
        "Estimator-scale EMS uses signed components. estimator_clipped is a biased nonnegative display.",
    ]
    if estimate == "paired":
        notes.append(
            f"Paired action-contrast decomposition (paired_mode={pmode_eff!r}): decomposes per-timestamp weather adjustments anchored at each observation, cancelling shared offset bias across weather draws."
        )
    components = None
    if complete is not None:
        rw, rm, ri, _ = _decompose(complete)
        components = _signed_ems(rw, rm, ri, n_models, 2, average=False)
        notes.append(
            "Estimator effects use two independent full sampling runs with common draws across models. Individual components can be noisy."
        )
    return UncDecomposition(
        _replicate_components=components,
        var_weather=var_weather,
        var_model=var_model,
        var_interaction=var_interaction,
        var_total=var_total,
        index=date_index,
        target=target,
        n_models=n_models,
        n_weather_draws=n_samples,
        seed=seed,
        notes=notes,
        estimate=estimate,
    )
