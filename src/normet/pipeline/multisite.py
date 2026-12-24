# src/normet/pipeline/multisite.py
"""Multi-site (multi-station) parallel drivers."""

from __future__ import annotations

import hashlib
import json
import sys
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from ..foundation.estimator import CHRONOS_BACKEND, is_chronos_backend
from ..utils._atomic import atomic_output
from ..utils._config import dispatch_batch_size, resolve_workers
from ..utils.cache import load_cloudpickle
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


def _site_result(
    pieces: list[pd.DataFrame],
    sites: list[Any],
    failed: dict[Any, str],
    empty: list[Any],
    on_error: str,
) -> pd.DataFrame:
    """Account for every requested site, including empty outputs."""
    if empty and on_error == "raise":
        raise RuntimeError(f"No output for site(s): {empty}")
    if empty:
        log.warning("No output for site(s): %s", empty)
    if not pieces:
        raise RuntimeError(f"All per-site runs failed. Errors: {failed}, empty: {empty}")
    result = pd.concat(pieces, ignore_index=True)
    result.attrs.update(
        expected_sites=sites,
        failed_sites=failed,
        empty_sites=empty,
        successful_sites=[s for s in sites if s not in failed and s not in empty],
    )
    return result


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
    empty = []
    for s_val, out_piece, exc in raw:
        if exc is not None:
            failed[s_val] = str(exc)
            first_exc = first_exc or exc
        elif out_piece is not None:
            pieces.append(out_piece)
        else:
            empty.append(s_val)
    if on_error == "raise" and first_exc is not None:
        raise first_exc
    return _site_result(pieces, [s for s, _ in site_slices], failed, empty, on_error)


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
        MetPool,
        add_calendar_covariates,
        resolve_chronos_run_spec,
        to_indexed_frame,
    )
    from ..utils.prepare import expm1_columns, log1p_target, prepare_data
    from .do_all import _icn_result_to_do_all_frame

    _validate_site_args(df, site_col, on_error)
    sites = list(pd.unique(df[site_col]))
    if not sites:
        raise RuntimeError("All per-site do_all runs failed.")

    seed = int(do_all_kwargs.get("seed", 7_654_321))
    log_transform = bool(do_all_kwargs.get("log_transform", False))
    spec, runtime = resolve_chronos_run_spec(
        chronos_mode=do_all_kwargs.get("chronos_mode"),
        default_method="deweather",
        model_config=do_all_kwargs.get("model_config"),
        covariates=covariates,
        variables_resample=do_all_kwargs.get("variables_resample"),
        n_samples=do_all_kwargs.get("n_samples"),
        seed=seed,
        log_transform=log_transform,
        quantiles=do_all_kwargs.get("return_quantiles"),
        default_quantiles=(0.1, 0.5, 0.9),
        resample_df=do_all_kwargs.get("resample_df"),
    )
    estimator_arg = runtime["estimator"]
    custom_pipeline = runtime["pipeline"]
    pool_obj = runtime["pool_obj"]
    model_path = runtime["model_path"]
    met = list(spec.met_features)
    kept = list(spec.covariates)

    if estimator_arg is not None:
        estimator = estimator_arg
    elif model_path is not None:
        estimator = ChronosEstimator.load(model_path, device=spec.device)
    else:
        estimator = ChronosEstimator(met_covariates=met, **spec.estimator_kwargs)
    if estimator.met_covariates is None:
        estimator.met_covariates = list(met)
    if custom_pipeline is None and getattr(estimator, "_pipeline", None) is None:
        estimator._load_pipeline()
    log.info(
        "do_all_multisite (chronos, %s): %d sites sharing one checkpoint on %s",
        spec.method,
        len(sites),
        estimator.device,
    )

    legacy_log_expm1 = bool(log_transform) and (
        spec.method == "deweather" or spec.legacy_spec == "stack_v0"
    )
    failed: dict[Any, str] = {}
    empty: list[Any] = []
    prepared: list[tuple[Any, pd.DataFrame]] = []
    for site_value in sites:
        sub = df[df[site_col].isna() if pd.isna(site_value) else df[site_col] == site_value]
        try:
            df_prep = prepare_data(
                sub.drop(columns=[site_col]),
                target=target,
                covariates=kept,
                split_method=str(do_all_kwargs.get("split_method", "random")),
                train_fraction=float(do_all_kwargs.get("train_fraction", 0.75)),
                seed=seed,
            )
            if legacy_log_expm1:
                df_prep = log1p_target(df_prep)
            indexed = to_indexed_frame(df_prep)
            estimator._check_index(indexed.index)
            prepared.append((site_value, indexed))
        except Exception as exc:
            if on_error == "raise":
                raise
            failed[site_value] = str(exc)
            log.warning("Site %s failed in do_all preparation: %s", site_value, exc)

    if not prepared:
        raise RuntimeError("All per-site do_all runs failed.")

    pieces: list[pd.DataFrame] = []
    models: dict[Any, Any] = {}

    def collect(site: Any, output: pd.DataFrame) -> None:
        if output is None or output.empty:
            empty.append(site)
            return
        pieces.append(_attach_site(output, site_col, site))
        models[site] = estimator

    pool_frame: pd.DataFrame | None = None
    calendar_added = False
    site_diags: dict[str, Any] = {}
    if spec.method == "icn":
        calendar_added = bool(spec.use_calendar and spec.legacy_spec != "stack_v0")
        pool_arg: MetPool | None = None
        if pool_obj is not None:
            if isinstance(pool_obj, MetPool):
                pool_arg = pool_obj
                pool_frame = pool_obj.df
            else:
                pool_arg = MetPool.from_frame(to_indexed_frame(pool_obj), met)
                pool_frame = pool_arg.df
        site_frames = {
            str(sv): (add_calendar_covariates(idx) if calendar_added else idx)
            for sv, idx in prepared
        }
        orig_keys = {str(sv): sv for sv, _ in prepared}
        if len(orig_keys) != len(prepared):
            raise ValueError("Chronos ICN requires distinct string representations of site IDs.")
        res_map = estimator.normalise_in_context_multisite(
            site_frames,
            "value",
            design=spec.design,
            pipeline=custom_pipeline,
            met_features=met,
            schema="normet",
            pool=pool_arg,
            quantiles=spec.quantiles,
            cross_learning=spec.cross_learning,
            past_only_covariates=spec.past_only_covariates or None,
        )
        if extra := set(res_map) - set(orig_keys):
            raise RuntimeError(f"Unexpected ICN site(s): {extra}")
        for key, sv in orig_keys.items():
            try:
                if key not in res_map:
                    raise RuntimeError(f"Missing ICN prediction for site {sv}")
                icn_r = res_map[key]
                if spec.debias:
                    from ..foundation import debias_icn_residuals

                    icn_r = debias_icn_residuals(
                        icn_r, site_frames[key], met_cols=met, pool=pool_arg, seed=spec.seed
                    )
                if hasattr(icn_r, "diagnostics"):
                    site_diags[key] = icn_r.diagnostics
                frame_out = (
                    _icn_result_to_do_all_frame(
                        icn_r,
                        estimate=spec.estimate,
                        indexed=site_frames[key],
                        legacy_log_expm1=bool(log_transform and spec.legacy_spec == "stack_v0"),
                    )
                    if hasattr(icn_r, "level") and hasattr(icn_r, "spread_by_source")
                    else icn_r.to_normet_frame(estimate=spec.estimate)
                )
                collect(sv, frame_out)
            except Exception as exc:
                if on_error == "raise":
                    raise
                failed[sv] = str(exc)
                log.warning("Site %s failed in ICN: %s", sv, exc)
    else:
        for sv, indexed in prepared:
            try:
                out = estimator.deweather(
                    indexed,
                    "value",
                    met_features=met,
                    n_samples=spec.n_samples,
                    quantiles=spec.quantiles or (0.1, 0.5, 0.9),
                    random_state=spec.seed,
                    schema="normet",
                    intervene=spec.intervene,
                    head=spec.head,
                    point_estimate=spec.point_estimate,
                    burn_in=spec.burn_in,
                    min_context=spec.min_context,
                )
                out.index.name = "date"
                if log_transform:
                    out = expm1_columns(out)
                collect(sv, out)
            except Exception as exc:
                if on_error == "raise":
                    raise
                failed[sv] = str(exc)
                log.warning("Site %s failed in do_all: %s", sv, exc)

    df_norm = _site_result(pieces, sites, failed, empty, on_error)
    df_norm.attrs["chronos_run_spec"] = spec.to_manifest_dict(
        estimator=estimator,
        target=target,
        pool_frame=pool_frame,
        calendar_added=calendar_added,
    )
    if site_diags:
        df_norm.attrs["icn_diagnostics_by_site"] = site_diags
    return (df_norm, models) if return_models else df_norm


def _checkpoint_key(*parts: Any) -> str:
    # Include full index, values, dtypes and model settings, never truncated reprs.
    return hashlib.sha256(load_cloudpickle().dumps(parts)).hexdigest()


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
    checkpoint_dir: str | Path | None = None,
    **do_all_kwargs: Any,
) -> Any:
    """Run :func:`normet.do_all` independently per site and concatenate results.

    Set ``checkpoint_dir`` to a trusted local directory to reuse verified,
    non-empty results on retries. Joint Chronos fits cannot resume per site.
    """
    from ..utils.cache import dependency_versions, package_version
    from ..utils.prepare import add_date_variables, process_date
    from ..utils.provenance import load_run, make_run, save_run, source_fingerprint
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
        if checkpoint_dir is not None:
            raise ValueError("checkpoint_dir cannot resume a joint Chronos fit per site.")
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

    context = ""
    if checkpoint_dir is not None:
        Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
        context = _checkpoint_key(
            sys.version,
            package_version(),
            source_fingerprint(),
            dependency_versions(),
            site_col,
            target,
            backend,
            covariates,
            inner_cores,
            return_models,
            call_kw,
        )

    def _run(site_value: Any, sub_df: pd.DataFrame) -> tuple[Any, Any, Any, Exception | None, bool]:
        try:
            path = None
            if checkpoint_dir is not None:
                key = _checkpoint_key(context, site_value, sub_df)
                path = Path(checkpoint_dir) / f"{key}.joblib"
                if path.exists():
                    try:
                        saved = load_run(path, require_verified=True)
                        if (
                            saved.metadata.get("kind") == "site_checkpoint"
                            and saved.metadata.get("extra", {}).get("key") == key
                            and isinstance(saved.result, pd.DataFrame)
                            and not saved.result.empty
                        ):
                            return site_value, saved.result, saved.model, None, True
                    except Exception as exc:
                        log.warning(
                            "Ignoring unreadable checkpoint for site %s: %s", site_value, exc
                        )
            out, model, _ = do_all(
                df=sub_df,
                target=target,
                backend=backend,
                covariates=covariates,
                n_cores=inner_cores,
                **call_kw,
            )
            if path is not None and out is not None and not out.empty:
                saved = make_run(
                    out,
                    kind="site_checkpoint",
                    df=sub_df,
                    model=model if return_models else None,
                    extra={"key": key, "site": site_value},
                )
                save_run(saved, path)
            return site_value, out, model, None, False
        except Exception as e:
            log.warning("Site %s failed in do_all: %s", site_value, e)
            return site_value, None, None, e, False

    if str(backend).lower() == "world_model":
        raw = [_run(s, sub) for s, sub in site_slices]
    else:
        from joblib import Parallel, delayed

        raw = Parallel(
            n_jobs=n_workers, batch_size=dispatch_batch_size(len(site_slices), n_workers)
        )(delayed(_run)(s, sub) for s, sub in site_slices)

    pieces, models, failed, first_exc = [], {}, {}, None
    empty = []
    reused = []
    for site_value, out, model, exc, from_checkpoint in raw:
        if from_checkpoint:
            reused.append(site_value)
        if exc is not None:
            failed[site_value] = str(exc)
            first_exc = first_exc or exc
        elif out is not None and not out.empty:
            df_out = out.reset_index().rename(columns={out.index.name or "index": "date"})
            df_out[site_col] = site_value
            pieces.append(df_out)
            models[site_value] = model
        else:
            empty.append(site_value)

    if checkpoint_dir is not None:
        # Record every completed attempt, including strict batches that raise
        # before there is a result frame. Never cache failures as successes.
        audit = Path(checkpoint_dir) / f"attempt-{uuid.uuid4().hex}.json"
        records = [
            {
                "site": str(site),
                "status": (
                    "failed"
                    if exc is not None
                    else "empty"
                    if frame is None or frame.empty
                    else "reused"
                    if hit
                    else "computed"
                ),
                "error": str(exc) if exc is not None else None,
                "rows": 0 if frame is None else len(frame),
            }
            for site, frame, _, exc, hit in raw
        ]
        with atomic_output(audit) as tmp:
            tmp.write_text(
                json.dumps({"context": context, "sites": records}, indent=2), encoding="utf-8"
            )

    if on_error == "raise" and first_exc is not None:
        raise first_exc
    df_norm = _site_result(pieces, [s for s, _ in site_slices], failed, empty, on_error)
    if checkpoint_dir is not None:
        df_norm.attrs["reused_sites"] = reused
        df_norm.attrs["attempt_log"] = str(audit)
    return (df_norm, models) if return_models else df_norm


def _decompose_multisite_chronos(
    df: pd.DataFrame,
    site_col: str,
    target: str,
    *,
    method: str,
    covariates: list[str] | None,
    decompose_kwargs: dict[str, Any],
    on_error: str,
) -> pd.DataFrame:
    from ..analysis.decomposition import decompose
    from ..foundation import ChronosEstimator

    _validate_site_args(df, site_col, on_error)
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
    failed: dict[Any, str] = {}
    empty: list[Any] = []
    for sv in sites:
        sub = df[df[site_col].isna() if pd.isna(sv) else df[site_col] == sv]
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
            else:
                empty.append(sv)
        except Exception as exc:
            if on_error == "raise":
                raise
            failed[sv] = str(exc)
            log.warning("Site %s failed: %s", sv, exc)
    return _site_result(pieces, sites, failed, empty, on_error)


def decompose_multisite(
    df: pd.DataFrame,
    site_col: str,
    target: str,
    *,
    method: str = "emission",
    covariates: list[str] | None = None,
    backend: str = "flaml",
    n_cores: int | None = None,
    on_error: str | None = None,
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
            on_error="warn" if on_error is None else on_error,
        )

    from ..analysis.decomposition import decompose

    if str(backend).lower() == "world_model":
        # Keep the serial execution and fail-fast default of this backend.
        n_cores = 1
        decompose_kwargs.setdefault("n_cores", 1)
        if on_error is None:
            on_error = "raise"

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
        on_error="warn" if on_error is None else on_error,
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
