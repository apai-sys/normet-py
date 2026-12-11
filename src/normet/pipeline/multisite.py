# src/normet/pipeline/multisite.py
"""Multi-site (multi-station) parallel drivers."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import pandas as pd

from ..foundation.estimator import CHRONOS_BACKEND, is_chronos_backend, resolve_n_samples
from ..utils._config import dispatch_batch_size, resolve_workers
from ..utils.logging import get_logger

log = get_logger(__name__)
__all__ = ["multisite_apply", "do_all_multisite", "decompose_multisite", "embed_multisite"]


def _resolve_workers(n_cores: int | None) -> int:
    return resolve_workers(n_cores)


def _inner_site_cores(n_sites: int) -> int | None:
    """Single-threaded inner workers when the outer pool spans multiple sites."""
    return 1 if n_sites > 1 else None


def _attach_site(
    df_in: pd.DataFrame, site_col: str, site_value: Any, *, keep_index: bool = True
) -> pd.DataFrame:
    out = df_in.copy()
    if keep_index and isinstance(out.index, pd.DatetimeIndex):
        out = out.reset_index().rename(columns={out.index.name or "index": "date"})
    out[site_col] = site_value
    return out


def _validate_site_args(df: pd.DataFrame, site_col: str, on_error: str = "warn") -> None:
    if site_col not in df.columns:
        raise ValueError(f"`site_col` '{site_col}' not in df.")
    if on_error not in ("warn", "raise"):
        raise ValueError(f"`on_error` must be 'warn' or 'raise', got {on_error!r}.")


def multisite_apply(
    df: pd.DataFrame,
    site_col: str,
    func: Callable[..., pd.DataFrame],
    *,
    n_cores: int | None = None,
    inner_n_cores: int | None = None,
    site_kwarg: str | None = None,
    keep_index: bool = True,
    on_error: str = "warn",
    **kwargs: Any,
) -> pd.DataFrame:
    """Run ``func(df=site_df, **kwargs)`` for each unique site and concatenate in long format."""
    _validate_site_args(df, site_col, on_error)
    site_slices = [
        (s, sub.copy())
        for s, sub in df.groupby(site_col, sort=False, dropna=False)
        if not sub.empty
    ]
    if not site_slices:
        return pd.DataFrame()
    n_workers = _resolve_workers(n_cores)
    log.info("multisite_apply: %d sites × workers=%d", len(site_slices), n_workers)

    def _run(
        site_value: Any, sub: pd.DataFrame
    ) -> tuple[Any, pd.DataFrame | None, Exception | None]:
        try:
            call_kwargs = dict(kwargs)
            if inner_n_cores is not None:
                call_kwargs.setdefault("n_cores", inner_n_cores)
            if site_kwarg:
                call_kwargs[site_kwarg] = site_value
            res = func(df=sub, **call_kwargs)
            if isinstance(res, tuple):  # type: ignore[unreachable]
                res = res[0]  # type: ignore[unreachable]
            if res is None or len(res) == 0:
                return site_value, None, None
            return site_value, _attach_site(res, site_col, site_value, keep_index=keep_index), None
        except Exception as e:
            log.warning("Site %s failed: %s", site_value, e)
            return site_value, None, e

    from joblib import Parallel, delayed

    raw = Parallel(n_jobs=n_workers, batch_size=dispatch_batch_size(len(site_slices), n_workers))(
        delayed(_run)(s, sub) for s, sub in site_slices
    )
    pieces, failed, first_exc = [], {}, None
    for s_val, out_piece, exc in raw:
        if exc is not None:
            failed[s_val] = str(exc)
            first_exc = first_exc or exc
        elif out_piece is not None:
            pieces.append(out_piece)
    if on_error == "raise" and first_exc is not None:
        raise first_exc
    if not pieces:
        raise RuntimeError("All per-site runs failed.")
    result = pd.concat(pieces, ignore_index=True)
    result.attrs["failed_sites"] = failed
    return result


def _do_all_multisite_chronos(
    df: pd.DataFrame,
    site_col: str,
    target: str,
    *,
    covariates: list[str] | None,
    return_models: bool,
    do_all_kwargs: dict[str, Any],
    on_error: str = "warn",
) -> Any:
    """Single-checkpoint in-process fast path for ``do_all_multisite(..., backend="chronos")``."""
    from ..foundation import (
        ChronosEstimator,
        ICNDesign,
        MetPool,
        add_calendar_covariates,
        to_indexed_frame,
    )
    from ..utils.prepare import expm1_columns, log1p_target, prepare_data

    _validate_site_args(df, site_col, on_error)
    sites = list(pd.unique(df[site_col]))
    if not sites:
        raise RuntimeError("All per-site do_all runs failed.")

    mc = dict(do_all_kwargs.get("model_config") or {})
    model_path = mc.pop("model_path", None)
    method = str(mc.pop("method", "deweather")).lower()
    estimate = str(mc.pop("estimate", "level")).lower()
    icn_design = mc.pop("icn_design", None)
    ext_pool = mc.pop("pool", None)
    cross_learning = bool(mc.pop("cross_learning", True))
    estimator_arg = mc.pop("estimator", None)
    if method not in ("deweather", "icn"):
        raise ValueError(f"model_config['method'] must be 'deweather' or 'icn', got {method!r}")
    if estimate not in ("level", "paired"):
        raise ValueError(f"model_config['estimate'] must be 'level' or 'paired', got {estimate!r}")

    cov_list = list(covariates or [])
    met = list(do_all_kwargs.get("variables_resample") or cov_list)
    if not met:
        raise ValueError(
            "the chronos backend needs meteorological covariates to condition on: pass variables_resample (or covariates)"
        )
    kept = cov_list + [c for c in met if c not in cov_list]
    n_samples = resolve_n_samples(do_all_kwargs.get("n_samples"), CHRONOS_BACKEND)
    seed = int(do_all_kwargs.get("seed", 7_654_321))
    log_transform = bool(do_all_kwargs.get("log_transform", False))

    if estimator_arg is not None:
        estimator = estimator_arg
    elif model_path is not None:
        estimator = ChronosEstimator.load(model_path, device=mc.get("device"))
    else:
        estimator = ChronosEstimator(met_covariates=met, **mc)
    if estimator.met_covariates is None:
        estimator.met_covariates = list(met)
    estimator._load_pipeline()
    log.info(
        "do_all_multisite (chronos, %s): %d sites sharing one checkpoint on %s",
        method,
        len(sites),
        estimator.device,
    )

    prepared: list[tuple[Any, pd.DataFrame]] = []
    for site_value in sites:
        sub = df[df[site_col] == site_value]
        if sub.empty:
            continue
        try:
            df_prep = prepare_data(
                sub.drop(columns=[site_col]),
                target=target,
                covariates=kept,
                split_method=str(do_all_kwargs.get("split_method", "random")),
                train_fraction=float(do_all_kwargs.get("train_fraction", 0.75)),
                seed=seed,
            )
            if log_transform and method == "deweather":
                df_prep = log1p_target(df_prep)
            indexed = to_indexed_frame(df_prep)
            estimator._check_index(indexed.index)
            prepared.append((site_value, indexed))
        except Exception as exc:
            if on_error == "raise":
                raise
            log.warning("Site %s failed in do_all preparation: %s", site_value, exc)

    if not prepared:
        raise RuntimeError("All per-site do_all runs failed.")

    pieces: list[pd.DataFrame] = []
    models: dict[Any, Any] = {}
    if method == "icn":
        if isinstance(icn_design, ICNDesign):
            design = icn_design
        else:
            overrides: dict[str, Any] = {
                "context_length": estimator.context_length,
                "n_resamples": n_samples,
                "seed": seed,
                "log_transform": log_transform,
            }
            if "prediction_length" in mc:
                bh = int(mc["prediction_length"])
                overrides.update({"block_h": bh, "stride": max(1, bh // 2)})
            if isinstance(icn_design, Mapping):
                overrides.update(icn_design)
            design = ICNDesign.v1(**overrides)
        resample_df = do_all_kwargs.get("resample_df")
        pool_arg = (
            ext_pool
            if (ext_pool is not None or resample_df is None)
            else MetPool.from_frame(to_indexed_frame(resample_df), met)
        )
        site_frames = {str(sv): add_calendar_covariates(idx) for sv, idx in prepared}
        orig_keys = {str(sv): sv for sv, _ in prepared}
        res_map = estimator.normalise_in_context_multisite(
            site_frames,
            "value",
            design=design,
            met_features=met,
            pool=pool_arg,
            quantiles=(0.1, 0.5, 0.9),
            cross_learning=cross_learning,
        )
        for key, res in res_map.items():
            sv = orig_keys[key]
            pieces.append(_attach_site(res.to_normet_frame(estimate=estimate), site_col, sv))
            models[sv] = estimator
    else:
        for sv, indexed in prepared:
            try:
                out = estimator.deweather(
                    indexed,
                    "value",
                    met_features=met,
                    n_samples=n_samples,
                    random_state=seed,
                    schema="normet",
                )
                out.index.name = "date"
                if log_transform:
                    out = expm1_columns(out)
                pieces.append(_attach_site(out, site_col, sv))
                models[sv] = estimator
            except Exception as exc:
                log.warning("Site %s failed in do_all: %s", sv, exc)

    if not pieces:
        raise RuntimeError("All per-site do_all runs failed.")
    df_norm = pd.concat(pieces, ignore_index=True)
    return (df_norm, models) if return_models else df_norm


def do_all_multisite(
    df: pd.DataFrame,
    site_col: str,
    target: str,
    *,
    covariates: list[str] | None = None,
    backend: str = "flaml",
    n_cores: int | None = None,
    return_models: bool = False,
    reference_pool: pd.DataFrame | str | None = None,
    on_error: str = "warn",
    **do_all_kwargs: Any,
) -> Any:
    """Run :func:`normet.do_all` independently per site and concatenate results."""
    from ..utils.prepare import add_date_variables, process_date
    from .do_all import do_all

    _validate_site_args(df, site_col, on_error)
    if (
        reference_pool is not None
        and not isinstance(reference_pool, pd.DataFrame)
        and reference_pool != "pooled"
    ):
        raise ValueError("`reference_pool` must be a DataFrame, 'pooled', or None.")

    call_kw = dict(do_all_kwargs)
    if (
        isinstance(reference_pool, str)
        and reference_pool == "pooled"
        and "resample_df" not in call_kw
    ):
        call_kw["resample_df"] = add_date_variables(
            process_date(df.drop(columns=[site_col]).copy())
        )
    elif isinstance(reference_pool, pd.DataFrame) and "resample_df" not in call_kw:
        call_kw["resample_df"] = reference_pool

    if is_chronos_backend(backend):
        return _do_all_multisite_chronos(
            df,
            site_col,
            target,
            covariates=covariates,
            return_models=return_models,
            do_all_kwargs=call_kw,
            on_error=on_error,
        )

    site_slices = [
        (s, sub.drop(columns=[site_col]))
        for s, sub in df.groupby(site_col, sort=False, dropna=False)
        if not sub.empty
    ]
    n_workers, inner_cores = _resolve_workers(n_cores), _inner_site_cores(len(site_slices))
    log.info(
        "do_all_multisite: %d sites × workers=%d | backend=%s", len(site_slices), n_workers, backend
    )

    def _run(site_value: Any, sub_df: pd.DataFrame) -> tuple[Any, Any, Any, Exception | None]:
        try:
            out, model, _ = do_all(
                df=sub_df,
                target=target,
                backend=backend,
                covariates=covariates,
                n_cores=inner_cores,
                **call_kw,
            )
            return site_value, out, model, None
        except Exception as e:
            log.warning("Site %s failed in do_all: %s", site_value, e)
            return site_value, None, None, e

    if str(backend).lower() == "world_model":
        raw = [_run(s, sub) for s, sub in site_slices]
    else:
        from joblib import Parallel, delayed

        raw = Parallel(
            n_jobs=n_workers, batch_size=dispatch_batch_size(len(site_slices), n_workers)
        )(delayed(_run)(s, sub) for s, sub in site_slices)

    pieces, models, failed, first_exc = [], {}, {}, None
    for site_value, out, model, exc in raw:
        if exc is not None:
            failed[site_value] = str(exc)
            first_exc = first_exc or exc
        elif out is not None:
            df_out = out.reset_index().rename(columns={out.index.name or "index": "date"})
            df_out[site_col] = site_value
            pieces.append(df_out)
            models[site_value] = model

    if on_error == "raise" and first_exc is not None:
        raise first_exc
    if not pieces:
        raise RuntimeError("All per-site do_all runs failed.")
    df_norm = pd.concat(pieces, ignore_index=True)
    df_norm.attrs["failed_sites"] = failed
    return (df_norm, models) if return_models else df_norm


def _decompose_multisite_chronos(
    df: pd.DataFrame,
    site_col: str,
    target: str,
    *,
    method: str,
    covariates: list[str] | None,
    decompose_kwargs: dict[str, Any],
) -> pd.DataFrame:
    from ..analysis.decomposition import decompose
    from ..foundation import ChronosEstimator

    _validate_site_args(df, site_col)
    sites = list(pd.unique(df[site_col]))
    if not sites:
        return pd.DataFrame()

    kw = {**decompose_kwargs, "n_cores": decompose_kwargs.get("n_cores", 1)}
    model_arg = kw.pop("model", None)
    if model_arg is None:
        mc = dict(kw.get("model_config") or {})
        model_path = mc.pop("model_path", None)
        for non_ctor in ("method", "estimate", "icn_design", "pool", "cross_learning", "estimator"):
            mc.pop(non_ctor, None)
        estimator = (
            ChronosEstimator.load(model_path, device=mc.get("device"))
            if model_path is not None
            else ChronosEstimator(**mc)
        )
    else:
        estimator = model_arg
    if getattr(estimator, "_pipeline", None) is None:
        estimator._load_pipeline()

    pieces: list[pd.DataFrame] = []
    for sv in sites:
        sub = df[df[site_col] == sv]
        if sub.empty:
            continue
        try:
            res = decompose(
                method=method,
                df=sub.drop(columns=[site_col]),
                target=target,
                covariates=covariates,
                backend=CHRONOS_BACKEND,
                model=estimator,
                **kw,
            )
            if len(res):
                pieces.append(_attach_site(res, site_col, sv))
        except Exception as exc:
            log.warning("Site %s failed: %s", sv, exc)
    if not pieces:
        raise RuntimeError("All per-site runs failed.")
    return pd.concat(pieces, ignore_index=True)


def decompose_multisite(
    df: pd.DataFrame,
    site_col: str,
    target: str,
    *,
    method: str = "emission",
    covariates: list[str] | None = None,
    backend: str = "flaml",
    n_cores: int | None = None,
    **decompose_kwargs: Any,
) -> pd.DataFrame:
    """Run :func:`normet.decompose` independently per site and concatenate results."""
    if is_chronos_backend(backend):
        return _decompose_multisite_chronos(
            df,
            site_col,
            target,
            method=method,
            covariates=covariates,
            decompose_kwargs=decompose_kwargs,
        )

    from ..analysis.decomposition import decompose

    if str(backend).lower() == "world_model":
        wm_kw = {**decompose_kwargs, "n_cores": decompose_kwargs.get("n_cores", 1)}
        wm_pieces = []
        for sv, sub in df.groupby(site_col, sort=False, dropna=False):
            if sub.empty:
                continue
            res = decompose(
                method=method,
                df=sub.drop(columns=[site_col]),
                target=target,
                covariates=covariates,
                backend=backend,
                **wm_kw,
            )
            if len(res):
                wm_pieces.append(_attach_site(res, site_col, sv))
        if not wm_pieces:
            raise RuntimeError("All per-site runs failed.")
        return pd.concat(wm_pieces, ignore_index=True)

    if site_col in df.columns and df[site_col].nunique() > 1:
        decompose_kwargs.setdefault("n_cores", 1)
    return multisite_apply(
        df,
        site_col=site_col,
        func=lambda df: decompose(
            method=method,
            df=df.drop(columns=[site_col]) if site_col in df.columns else df,
            target=target,
            covariates=covariates,
            backend=backend,
            **decompose_kwargs,
        ),
        n_cores=n_cores,
    )


def _wide_by_site(df: pd.DataFrame, site_col: str, target: str, date_col: str) -> pd.DataFrame:
    """Pivot a long multi-site frame to one column per site on a shared time axis."""
    for col in (site_col, target):
        if col not in df.columns:
            raise ValueError(f"column {col!r} not in df")
    work = df.copy()
    if date_col in work.columns:
        work = work.set_index(date_col)
    if not isinstance(work.index, pd.DatetimeIndex):
        work.index = pd.to_datetime(work.index)
    work.index.name = work.index.name or date_col
    return work.pivot_table(
        index=work.index.name, columns=site_col, values=target, aggfunc="mean"
    ).sort_index()


def embed_multisite(
    df: pd.DataFrame,
    site_col: str,
    target: str,
    *,
    date_col: str = "date",
    context_length: int = 2048,
    batch_size: int = 32,
    device: str | None = None,
    min_coverage: float = 0.1,
    **embedder_kwargs: Any,
) -> dict[Any, Any]:
    """Embed every site's target series with Chronos from a long-format multi-site frame."""
    from ..foundation import ChronosEmbedder

    wide = _wide_by_site(df, site_col, target, date_col)
    log.info("embed_multisite: %d sites x %d timestamps", wide.shape[1], wide.shape[0])
    embedder = ChronosEmbedder(device=device, min_coverage=min_coverage, **embedder_kwargs)
    by_name = embedder.embed_stations(wide, context_length=context_length, batch_size=batch_size)
    originals = {str(site): site for site in wide.columns}
    return {originals.get(name, name): vec for name, vec in by_name.items()}
