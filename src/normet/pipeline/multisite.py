# src/normet/pipeline/multisite.py
"""Multi-site (multi-station) parallel drivers."""

from __future__ import annotations

import hashlib
import json
import sys
import uuid
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import pandas as pd

from ..core.engine import engine_operation
from ..foundation.estimator import CHRONOS_BACKEND
from ..model.engines import engine_for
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
    """Chronos branch of :func:`do_all_multisite`: every site runs on one loaded model."""
    from .do_all import (
        _deweather_chronos,
        _icn_result_to_do_all_frame,
        _prepare_chronos,
        _resolve_chronos,
        _resolve_do_all_config,
    )

    _validate_site_args(df, site_col, on_error)
    sites = list(pd.unique(df[site_col]))
    if not sites:
        raise RuntimeError("All per-site do_all runs failed.")

    cfg = _resolve_do_all_config(
        target=target, covariates=covariates, backend=CHRONOS_BACKEND, **do_all_kwargs
    )
    runner = engine_operation(engine_for(cfg.backend), "open_runner")(*_resolve_chronos(cfg))
    spec = runner.spec
    log.info(
        "do_all_multisite (chronos, %s): %d sites sharing one checkpoint on %s",
        spec.method,
        len(sites),
        runner.estimator.device,
    )

    failed: dict[Any, str] = {}
    empty: list[Any] = []
    pieces: list[pd.DataFrame] = []
    models: dict[Any, Any] = {}
    site_diags: dict[str, Any] = {}

    def attempt(site: Any, stage: str, step: Callable[[], Any]) -> Any:
        try:
            return step()
        except Exception as exc:
            if on_error == "raise":
                raise
            failed[site] = str(exc)
            log.warning("Site %s failed in %s: %s", site, stage, exc)
            return None

    def prepare(site: Any) -> pd.DataFrame:
        sub = df[df[site_col].isna() if pd.isna(site) else df[site_col] == site]
        _, indexed = _prepare_chronos(sub.drop(columns=[site_col]), cfg, spec)
        runner.estimator._check_index(indexed.index)
        return indexed

    frames = {site: attempt(site, "preparation", partial(prepare, site)) for site in sites}
    frames = {site: frame for site, frame in frames.items() if frame is not None}
    if not frames:
        raise RuntimeError(f"All per-site do_all runs failed. Errors: {failed}")

    if spec.method == "icn":
        keys = {str(site): site for site in frames}
        if len(keys) != len(frames):
            raise ValueError("Chronos ICN requires distinct string representations of site IDs.")
        icn_frames = {key: runner.icn_frame(frames[site]) for key, site in keys.items()}
        results = runner.icn_sites(icn_frames, "value")
        if extra := set(results) - set(keys):
            raise RuntimeError(f"Unexpected ICN site(s): {extra}")

    def run(site: Any) -> pd.DataFrame:
        if spec.method != "icn":
            return _deweather_chronos(frames[site], cfg, runner)
        key = str(site)
        if key not in results:
            raise RuntimeError(f"Missing ICN prediction for site {site}")
        result = runner.debias(results[key], icn_frames[key])
        site_diags[key] = result.diagnostics
        return _icn_result_to_do_all_frame(
            result, indexed=icn_frames[key], paired=cfg.paired is not False
        )

    for site in frames:
        out = attempt(site, "do_all", partial(run, site))
        if out is not None and not out.empty:
            pieces.append(_attach_site(out, site_col, site))
            models[site] = runner.estimator
        elif out is not None:
            empty.append(site)

    df_norm = _site_result(pieces, sites, failed, empty, on_error)
    df_norm.attrs["chronos_run_spec"] = runner.manifest(target)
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

    if engine_for(backend).name == "icn":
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

    if engine_for(backend).name == "world_model":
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
    from ..analysis._decompose_adapters import _open_decomposition
    from ..analysis._decompose_core import _resolve_config
    from ..analysis.decomposition import decompose

    _validate_site_args(df, site_col, on_error)
    sites = list(pd.unique(df[site_col]))
    if not sites:
        return pd.DataFrame()

    kw = {**decompose_kwargs, "n_cores": decompose_kwargs.get("n_cores", 1)}
    runner, _ = _open_decomposition(
        df.columns,
        kw.pop("model", None),
        _resolve_config(target=target, covariates=covariates, backend=CHRONOS_BACKEND, **kw),
    )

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
                model=runner.estimator,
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
    if engine_for(backend).name == "icn":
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

    if engine_for(backend).name == "world_model":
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
