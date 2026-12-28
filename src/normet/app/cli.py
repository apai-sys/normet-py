"""Command-line interface for ``normet``."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from ..core._choices import INTEGRATION_METHODS, SPLIT_METHODS
from ..utils._atomic import atomic_output
from ..utils._lazy import require
from ..utils.logging import enable_default_logging, get_logger

log = get_logger(__name__)
_CALENDAR = ("date_unix", "day_julian", "weekday", "hour")
_SEED = 7_654_321
_UNSET = object()


def _load_table(path: Path) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    s = p.suffix.lower()
    if s in {".csv", ".txt"}:
        return pd.read_csv(p, parse_dates=True)
    if s in {".parquet", ".pq"}:
        return pd.read_parquet(p)
    if s in {".feather", ".ft"}:
        return pd.read_feather(p)
    raise ValueError(f"Unsupported input format: {s}")


def _save_table(
    df: pd.DataFrame,
    path: Path,
    *,
    metadata: dict[str, Any] | None = None,
    manifest_path: Path | None = None,
) -> None:
    from ..utils.provenance import manifest_output

    s = Path(path).suffix.lower()
    if metadata is None:
        output = atomic_output(Path(path))
    else:
        # A portable sidecar must not copy private host, account or file names.
        public = {
            k: v
            for k, v in metadata.items()
            if k
            in (
                "kind",
                "timestamp",
                "dependencies",
                "source_sha256",
                "normet_version",
                "python_version",
                "seed",
                "data_hash",
                "data_shape",
                "prepared_hash",
                "result_shape",
                "normalise_integration",
                "chronos_run_spec",
            )
        }
        public["columns"] = list(df.columns)
        public["settings"] = {
            k: v
            for k, v in metadata.get("config", {}).items()
            if k
            in (
                "backend",
                "method",
                "n_strata",
                "n_anchors",
                "n_samples",
                "paired",
                "cross_fit",
                "embargo",
                "cv_folds",
                "normalise_method",
                "train_fraction",
                "split_method",
                "chronos_mode",
            )
            and v is not None
        }
        public.update(
            {
                k: v
                for k, v in metadata.get("extra", {}).items()
                if k
                in (
                    "resample_rows",
                    "resample_rows_dropped",
                    "resample_hash",
                    "chronos_run_spec",
                    "chronos_backtest",
                )
            }
        )
        sidecar = (
            manifest_path if manifest_path is not None else Path(str(path) + ".provenance.json")
        )
        output = manifest_output(path, sidecar, public)
    with output as p:
        if s in {".csv", ".txt"}:
            df.to_csv(p, index=isinstance(df.index, pd.DatetimeIndex))
        elif s in {".parquet", ".pq"}:
            df.to_parquet(p)
        elif s in {".feather", ".ft"}:
            df.reset_index().to_feather(p)
        else:
            raise ValueError(f"Unsupported output format: {s}")


def _write_text(path: Path, text: str) -> None:
    with atomic_output(path) as tmp:
        tmp.write_text(text, encoding="utf-8")


def _write_json(path: Path, data: Any, *, newline: bool = False) -> None:
    with atomic_output(Path(path)) as p:
        p.write_text(
            json.dumps(data, indent=2, default=str) + ("\n" if newline else ""), encoding="utf-8"
        )


def _read_json_dict(path: Path | None) -> dict[str, Any]:
    if not path or not Path(path).exists():
        return {}
    loaded = json.loads(Path(path).read_text(encoding="utf-8"))
    return loaded if isinstance(loaded, dict) else {}


def _interaction_matrix_paths(summary_path: Path) -> tuple[Path, Path]:
    p = Path(summary_path)
    stem = p.with_suffix("") if p.suffix else p
    return stem.with_name(f"{stem.name}_std_matrix.csv"), stem.with_name(
        f"{stem.name}_mean_matrix.csv"
    )


def _date_indexed_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if isinstance(frame.index, pd.DatetimeIndex):
        drop = [c for c in frame.columns if str(c) in {"date", ""} or str(c).startswith("Unnamed")]
        return frame.drop(columns=drop) if drop else frame
    leftovers = [c for c in frame.columns if str(c).startswith("Unnamed") or str(c) == ""]
    if "date" in frame.columns:
        vals = pd.to_datetime(frame["date"], errors="coerce")
        if vals.notna().all():
            return frame.drop(columns=[*leftovers, "date"]).set_index(pd.DatetimeIndex(vals))
    for col in leftovers:
        vals = pd.to_datetime(frame[col], errors="coerce")
        if vals.notna().all():
            return frame.drop(columns=[col]).set_index(pd.DatetimeIndex(vals))
    return frame


def _write_interaction_matrices(res: Any, summary_path: Path) -> tuple[Path, Path]:
    std_p, mean_p = _interaction_matrix_paths(summary_path)
    for frame, p in ((res.std_matrix, std_p), (res.mean_matrix, mean_p)):
        with atomic_output(p) as tmp:
            frame.rename_axis("feature").to_csv(tmp)
    return std_p, mean_p


def _split_csv(s: Any) -> list[str] | None:
    if not s:
        return None
    items = s.split(",") if isinstance(s, str) else s
    return [str(x).strip() for x in items if str(x).strip()]


def _load_yaml(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    yaml, click = (
        require("yaml", hint="pip install pyyaml"),
        require("click", hint="pip install click"),
    )
    with open(path) as f:
        try:
            data = yaml.safe_load(f)
        except yaml.YAMLError as exc:
            raise click.BadParameter(
                f"invalid YAML in {path}: {exc}", param_hint="--config"
            ) from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise click.UsageError(f"--config file {path} must hold a YAML mapping")
    return data


def _parse_model_config(value: Any) -> dict[str, Any] | None:
    if value is None or isinstance(value, dict):
        return value
    click = require("click", hint="pip install click")
    try:
        parsed = json.loads(str(value))
    except json.JSONDecodeError as exc:
        raise click.UsageError(f"--model-config is not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise click.UsageError("--model-config must be a JSON object, e.g. '{\"n_trials\": 6}'")
    return parsed


def _parse_groups(spec: Any) -> dict[str, list[str]] | None:
    if not spec:
        return None
    groups: dict[str, list[str]] = {}
    for part in (p.strip() for p in str(spec).split(";") if p.strip()):
        if "=" not in part:
            raise ValueError(f"group must be name=col1,col2, got {part!r}")
        name, cols = part.split("=", 1)
        members = [c.strip() for c in cols.split(",") if c.strip()]
        if not name.strip() or not members:
            raise ValueError(f"group must name a group and at least one column, got {part!r}")
        groups[name.strip()] = members
    return groups or None


def _single_config(cfg: dict[str, Any]) -> Any:
    from dataclasses import fields

    from ..pipeline.do_all import SingleConfig

    known = {f.name for f in fields(SingleConfig)} - {
        "target",
        "covariates",
        "variables_resample",
        "resample_df",
    }
    given = {k: v for k, v in cfg.items() if k in known and v is not None}
    given.update(
        target=cfg.get("target") or "value",
        covariates=_split_csv(cfg.get("covariates")),
        variables_resample=_split_csv(cfg.get("resample_vars"))
        or _split_csv(cfg.get("variables_resample")),
        verbose=True,
    )
    given.setdefault("backend", "flaml")
    for name, kind in (("seed", int), ("n_samples", int), ("train_fraction", float)):
        if name in given:
            given[name] = kind(given[name])
    if "n_cores" in given:
        nc = int(given["n_cores"])
        given["n_cores"] = nc if nc > 0 else None
    return SingleConfig(**given)


def _load_pool(
    path: Path, variables: list[str], command: str, *, need_date: bool = False
) -> tuple[pd.DataFrame, int]:
    from ..io.tables import read_table
    from ..utils.prepare import add_date_variables

    click = require("click", hint="pip install click")
    pool = read_table(path)
    rows = len(pool)
    if need_date and "date" not in pool.columns:
        raise click.UsageError(
            f"{path.name} needs a 'date' column: the DML and cross-fitted engines read it"
        )
    derive = [v for v in variables if v in _CALENDAR and v not in pool.columns]
    if derive:
        if "date" not in pool.columns:
            raise click.UsageError(
                f"{path.name} needs a 'date' column to derive {', '.join(derive)} from"
            )
        dated = pool.assign(date=pd.to_datetime(pool["date"], errors="coerce")).dropna(
            subset=["date"]
        )
        cal = add_date_variables(dated)
        pool = dated.assign(**{v: cal[v] for v in derive})
    elif "date" in pool.columns:
        pool = pool.assign(date=pd.to_datetime(pool["date"], errors="coerce"))
    if missing := [v for v in variables if v not in pool.columns]:
        raise click.UsageError(
            f"{path.name} has no column for the resampled variable(s): {', '.join(missing)}"
        )
    complete = pool.dropna(subset=variables).reset_index(drop=True)
    if complete.empty:
        raise click.UsageError(f"{path.name} has no row with every resampled variable present")
    dropped = rows - len(complete)
    click.echo(
        f"[{command}] weather drawn from {path.name}: {len(complete)} rows{f', {dropped} incomplete row(s) left out' if dropped else ''}"
    )
    return complete, dropped


def _pool_record(path: Path, pool: pd.DataFrame, dropped: int) -> dict[str, Any]:
    from ..utils.cache import dataframe_hash

    return {
        "resample_data": str(path),
        "resample_rows": len(pool),
        "resample_rows_dropped": dropped,
        "resample_hash": dataframe_hash(pool),
    }


def _cfg_float(cfg: dict[str, Any], key: str, default: float) -> float:
    return default if (v := cfg.get(key)) is None else float(v)


def _cfg_int(cfg: dict[str, Any], key: str, default: int) -> int:
    return default if (v := cfg.get(key)) is None else int(v)


def _source_alpha(value: Any) -> float | str | list[float]:
    if value is None or str(value).strip().lower() in {"", "auto"}:
        return "auto"
    t = str(value)
    return [float(p) for p in t.split(",") if p.strip()] if "," in t else float(t)


def _finite_or_none(value: float) -> float | None:
    n = float(value)
    return n if math.isfinite(n) else None


def _merge_cli_over_yaml(yaml_cfg: Any, cli_args: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(yaml_cfg, dict):
        raise require("click", hint="pip install click").UsageError(
            "--config must hold a YAML mapping"
        )
    return {**yaml_cfg, **{k: v for k, v in cli_args.items() if v is not None}}


def _require_option(cfg: dict[str, Any], key: str, flag: str) -> Any:
    v = cfg.get(key)
    if v is None or (isinstance(v, str) and not v.strip()):
        raise require("click", hint="pip install click").UsageError(f"{flag} is required")
    return v


def _cfg_from_opts(opts: dict[str, Any]) -> dict[str, Any]:
    return _merge_cli_over_yaml(_load_yaml(opts.pop("config_path", None)), opts)


def _load_dated_series(df: pd.DataFrame, value_col: str, date_col: str, click: Any) -> pd.Series:
    work = df.copy()
    if date_col in work.columns:
        work = work.set_index(pd.to_datetime(work[date_col])).drop(columns=[date_col])
    elif not isinstance(work.index, pd.DatetimeIndex):
        raise click.UsageError(
            f"no {date_col!r} column and the index is not datetime; pass --date-col"
        )
    if value_col == "long-term" and value_col not in work.columns:
        from .. import long_term_series

        if miss := [c for c in ("date_unix", "emi_base") if c not in work.columns]:
            raise click.UsageError(
                f"--value-col long-term needs the emission decomposition's {' and '.join(miss)} column(s)"
            )
        return long_term_series(work).sort_index()
    if value_col not in work.columns:
        raise click.UsageError(f"missing required column: {value_col!r}")
    return pd.to_numeric(work[value_col], errors="coerce").sort_index()


def _write_audit_output(res: Any, cfg: dict[str, Any], tag: str, click: Any) -> None:
    out_p = Path(cfg["out_path"])
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if out_p.suffix.lower() == ".json":
        _write_json(out_p, res.to_dict(), newline=True)
    else:
        _write_text(out_p, res.summary() + "\n")
    if cfg.get("json_out"):
        _write_json(Path(cfg["json_out"]), res.to_dict(), newline=True)
    click.echo(f"[{tag}] → {out_p}\n{res.summary()}")


def _save_interaction_outputs(
    res: Any, out_path: Path, interactions_out: Any, tag: str, click: Any
) -> None:
    _save_table(res.decomposition.reset_index(), out_path)
    sp = (
        Path(interactions_out)
        if interactions_out
        else out_path.with_name(f"{out_path.stem}_interactions.csv")
    )
    _save_table(res.summary, sp)
    _write_interaction_matrices(res, sp)
    click.echo(f"[{tag}] wrote {out_path} and interactions {sp}")


def _render_figure(df: pd.DataFrame, cfg: dict[str, Any], click: Any) -> Any:
    import numpy as np

    from ..viz import plotting

    kind, title, inp = cfg["kind"], cfg.get("title"), Path(cfg["input"])

    def _need_cutoff() -> str:
        if not cfg.get("cutoff"):
            raise click.UsageError(f"--kind {kind} needs --cutoff")
        return str(cfg["cutoff"])

    def _need_cols(cols: list[str], hint: str) -> None:
        if absent := [c for c in cols if c not in df.columns]:
            raise click.UsageError(f"the record has no {', '.join(absent)} column(s); pass {hint}")

    if kind == "normalise":
        return plotting.normalise_plot(df, title=title).figure
    if kind == "decomposition":
        return plotting.decomposition_stack(df, title=title).figure
    if kind == "imputation":
        return getattr(d := plotting.plot_imputation(df, title=title), "figure", d)
    if kind in ("pdp", "chronos-pdp"):
        return plotting.pdp_grid(df, title=title)
    if kind == "embedding":
        from .. import plot_embedding_diagnostics

        dims = [str(c) for c in df.columns if str(c).startswith("dim_")]
        if "site" not in df.columns or not dims:
            raise click.UsageError(
                "--kind embedding wants the vectors CSV embed-sites writes (site and dim_* columns)"
            )
        meta = _read_json_dict(inp.with_name("embedding_summary.json"))
        sites = [str(s) for s in df["site"]]
        vectors = {
            s: np.asarray(r, dtype=float)
            for s, r in zip(sites, df[dims].to_numpy(dtype=float), strict=True)
        }
        gl = ["" if pd.isna(g) else str(g) for g in df["group"]] if "group" in df.columns else []
        lo, hi = (int(x) for x in (meta.get("k_range") or [2, 11]))
        return plot_embedding_diagnostics(
            vectors,
            method=str(meta.get("projection") or "pca"),
            k_range=range(lo, hi + 1),
            metric=str(meta.get("metric") or "euclidean"),
            seed=int(meta.get("seed") or 0),
            groups=gl if any(gl) else None,
            title=title,
        )
    if kind == "attention":
        tp = cfg.get("time_path") or (
            inp.with_name("attention_time.csv")
            if inp.with_name("attention_time.csv").exists()
            else None
        )
        sp = cfg.get("summary_path") or (
            inp.with_name("attention_summary.json")
            if inp.with_name("attention_summary.json").exists()
            else None
        )
        meta = _read_json_dict(Path(sp) if sp else None)
        attr: dict[str, Any] = {
            "group_weights": df,
            "time_weights": _load_table(Path(tp))
            if tp
            else pd.DataFrame(columns=["patch_idx", "date", "attention", "share"]),
            **{k: float(meta[k]) for k in ("target_self_share", "covariate_share") if k in meta},
        }
        return plotting.plot_attention_attribution(attr, title=title)
    if kind == "scm":
        cutoff = _need_cutoff()
        if {"synthetic_low", "synthetic_high"} <= set(df.columns):
            return plotting.plot_bayesian_scm(
                df,
                cutoff_date=cutoff,
                ci_level=float(cfg.get("ci_level") or 0.95),
                title=title or "Bayesian SCM",
            )
        return plotting.scm_dashboard(df, cutoff_date=cutoff, title=title or "SCM dashboard")
    if kind == "honest-did":
        from types import SimpleNamespace

        d = plotting.plot_honest_did(
            SimpleNamespace(
                table=df,
                method=str(cfg.get("did_method") or "relative_magnitude"),
                ci_level=float(cfg.get("ci_level") or 0.95),
                breakdown_m=float(cfg.get("breakdown_m") or float("nan")),
            ),
            title=title,
        )
        return getattr(d, "figure", d)
    if kind == "receptor-grid":
        from ..analysis.transport import ReceptorGridResult
        from ..io.trajectory import load_source_regions

        if miss := (
            {"lat", "lon", "value", "weighted", "weight", "exposure", "count"} - set(df.columns)
        ):
            raise click.UsageError(
                f"--kind receptor-grid wants the long table receptor_grid_*.csv writes; missing {', '.join(sorted(miss))}"
            )
        meta = _read_json_dict(inp.with_suffix(".json"))
        method = str(cfg.get("grid_method") or meta.get("method") or "wcwt")
        lat_c, lon_c = (
            v[np.isfinite(v)]
            for v in (np.unique(np.round(df[c].to_numpy(dtype=float), 10)) for c in ("lat", "lon"))
        )

        def _sp(v: Any) -> float:
            d = np.diff(v)
            return float(d[d > 0].min()) if (d > 0).any() else 1.0

        res = float(cfg.get("grid_res") or meta.get("grid_res") or min(_sp(lat_c), _sp(lon_c)))
        lat_e, lon_e = (
            np.concatenate([lat_c - res / 2, [lat_c[-1] + res / 2]]),
            np.concatenate([lon_c - res / 2, [lon_c[-1] + res / 2]]),
        )
        mats = [np.zeros((len(lat_c), len(lon_c))) for _ in range(5)]
        lat_at, lon_at = (
            {round(float(v), 10): i for i, v in enumerate(lat_c)},
            {round(float(v), 10): j for j, v in enumerate(lon_c)},
        )
        for row in df[["lat", "lon", "value", "weighted", "weight", "exposure", "count"]].to_numpy(
            dtype=float
        ):
            if (i := lat_at.get(round(row[0], 10))) is not None and (
                j := lon_at.get(round(row[1], 10))
            ) is not None:
                for m, val in zip(mats, row[2:], strict=True):
                    m[i, j] = val
        rlat = (
            cfg.get("receptor_lat")
            if cfg.get("receptor_lat") is not None
            else meta.get("receptor_lat")
        )
        rlon = (
            cfg.get("receptor_lon")
            if cfg.get("receptor_lon") is not None
            else meta.get("receptor_lon")
        )
        if rlat is None or rlon is None:
            raise click.UsageError(
                "--kind receptor-grid needs --receptor-lat/--receptor-lon, or the summary JSON beside the table"
            )
        nm = cfg.get("n_matched") if cfg.get("n_matched") is not None else meta.get("n_matched")
        grid = ReceptorGridResult(
            method=method,
            lon_edges=lon_e,
            lat_edges=lat_e,
            lon_centers=lon_c,
            lat_centers=lat_c,
            field=mats[0],
            weighted=mats[1],
            weight_matrix=mats[2],
            exposure=mats[3],
            count=mats[4],
            receptor_lat=float(rlat),
            receptor_lon=float(rlon),
            threshold=None,
            n_matched_trajectories=int(nm or 0),
        )
        regions = {
            k: v
            for rp in (cfg.get("region_files") or ())
            for k, v in load_source_regions(Path(rp)).items()
        }
        return plotting.plot_receptor_grid(
            grid,
            regions=regions or None,
            title=title
            or (
                f"{method.upper()} transport source map"
                + (f" ({int(nm)} trajectories)" if nm is not None else "")
            ),
        )
    if kind == "footprints":
        from ..analysis.transport import FootprintInversionResult

        folder = inp.parent
        inv_sum = _read_json_dict(
            Path(cfg.get("summary_path") or (folder / "source_inversion_summary.json"))
        )
        cp = Path(cfg.get("contributions_path") or (folder / "source_inversion_contributions.csv"))
        if not cp.exists():
            raise click.UsageError(
                "--kind footprints needs the contributions table beside the region table, or --contributions"
            )
        contrib = _date_indexed_frame(_load_table(cp))
        rp = Path(cfg.get("rolling_path") or (folder / "source_inversion_rolling_beta.csv"))
        roll = _date_indexed_frame(_load_table(rp)) if rp.exists() else None
        r2 = cfg.get("r2") if cfg.get("r2") is not None else inv_sum.get("r2")
        rmse = cfg.get("rmse") if cfg.get("rmse") is not None else inv_sum.get("rmse")
        n_obs = inv_sum.get("n_obs")
        if (r2 is None or rmse is None) and {"observed", "predicted"} <= set(contrib.columns):
            obs, prd = (
                pd.to_numeric(contrib[c], errors="coerce").to_numpy(dtype=float)
                for c in ("observed", "predicted")
            )
            if (fin := np.isfinite(obs) & np.isfinite(prd)).any():
                resid = obs[fin] - prd[fin]
                rmse = float(np.sqrt(np.mean(resid * resid))) if rmse is None else rmse
                tot = float(np.sum((obs[fin] - obs[fin].mean()) ** 2))
                r2 = (
                    (float(1.0 - np.sum(resid * resid) / tot) if tot > 0 else float("nan"))
                    if r2 is None
                    else r2
                )
                n_obs = int(fin.sum()) if n_obs is None else n_obs
        return plotting.plot_footprint_inversion(
            FootprintInversionResult(
                intercept=float(inv_sum.get("intercept") or 0.0),
                regions=df,
                contributions=contrib,
                alpha=float(inv_sum.get("alpha") or 0.0),
                r2=float("nan") if r2 is None else float(r2),
                rmse=float("nan") if rmse is None else float(rmse),
                n_obs=int(n_obs or 0),
                rolling_beta=roll,
            ),
            title=title,
        )
    if kind == "world-rollout":
        from ..world_model.latent_wm import TrajectoryRolloutResult
        from ..world_model.plotting import plot_rollout as plot_world_rollout

        if not isinstance(df.index, pd.DatetimeIndex):
            raise click.UsageError(
                "--kind world-rollout wants the wide table world-rollout writes (a date column and <species>_actual columns)"
            )
        sp = cfg.get("summary_path") or (
            inp.with_name("world_rollout_summary.json")
            if inp.with_name("world_rollout_summary.json").exists()
            else None
        )
        meta = _read_json_dict(Path(sp) if sp else None)
        species = [str(s) for s in (meta.get("species") or [])] or [
            str(c)[:-7] for c in df.columns if str(c).endswith("_actual")
        ]
        if not species:
            raise click.UsageError("--kind world-rollout wants <species>_actual columns")
        if absent := [
            f"{s}_{suf}"
            for s in species
            for suf in ("counterfactual", "difference")
            if f"{s}_{suf}" not in df.columns
        ]:
            raise click.UsageError(f"--kind world-rollout is missing {', '.join(absent)}")

        def _sf(suf: str) -> pd.DataFrame:
            return pd.DataFrame(
                {s: df[f"{s}_{suf}"].to_numpy(dtype=float) for s in species}, index=df.index
            )

        has_band = all(f"{s}_p10" in df.columns and f"{s}_p90" in df.columns for s in species)
        return plot_world_rollout(
            TrajectoryRolloutResult(
                start=pd.Timestamp(meta.get("start") or df.index[0]),
                end=pd.Timestamp(meta.get("end") or df.index[-1]),
                species=species,
                actual=_sf("actual"),
                counterfactual=_sf("counterfactual"),
                difference=_sf("difference"),
                latent_disturbance=pd.DataFrame(index=df.index),
                separability_certificate=meta.get("separability_certificate") or {},
                summary_metrics=meta.get("summary_metrics") or {},
                counterfactual_p10=_sf("p10") if has_band else None,
                counterfactual_p90=_sf("p90") if has_band else None,
            ),
            species=cfg.get("species"),
        )[0]
    if kind == "separability-landscape":
        from ..world_model.latent_wm import SeparableWorldModel
        from ..world_model.plotting import plot_separability_landscape as plot_world_landscape

        if not cfg.get("model_path"):
            raise click.UsageError(
                "--kind separability-landscape needs --model (the world-model --model-out archive)"
            )
        gammas = (
            [float(p) for p in str(cfg["gammas"]).split(",") if p.strip()]
            if cfg.get("gammas")
            else None
        )
        return plot_world_landscape(
            SeparableWorldModel.load(Path(cfg["model_path"])),
            df,
            species=cfg.get("species"),
            gammas=gammas,
        )[0]
    if kind == "shapley":
        from types import SimpleNamespace

        d_std, d_mean = _interaction_matrix_paths(inp)
        std_p, mean_p = (
            Path(cfg.get("std_matrix_path") or d_std),
            Path(cfg.get("mean_matrix_path") or d_mean),
        )
        if not std_p.exists() or not mean_p.exists():
            raise click.UsageError(
                f"--kind shapley needs the matrices shapley-interactions writes beside the summary ({std_p.name}, {mean_p.name}), or --std-matrix/--mean-matrix"
            )

        def _mat(p: Path) -> pd.DataFrame:
            f = _load_table(p)
            f = f.set_index("feature") if "feature" in f.columns else f
            f.index, f.columns = [str(v) for v in f.index], [str(c) for c in f.columns]
            return f.apply(pd.to_numeric, errors="coerce")

        return plotting.plot_shapley_interactions(
            SimpleNamespace(std_matrix=_mat(std_p), mean_matrix=_mat(mean_p)),
            stat=str(cfg.get("stat") or "std"),
            title=title,
        )
    if kind == "scm-event-study":
        from ..causal import plot_event_study

        kw: dict[str, Any] = {
            "band": _date_indexed_frame(_load_table(Path(cfg["band_path"])))
            if cfg.get("band_path")
            else None,
            **({"title": title} if title is not None else {}),
        }
        return getattr(d := plot_event_study(df, cutoff_date=_need_cutoff(), **kw), "figure", d)
    if kind == "scm-placebo":
        from ..causal import plot_effect_with_bands

        cutoff, bdf = _need_cutoff(), _date_indexed_frame(df)
        if "effect" not in bdf.columns:
            raise click.UsageError(
                "--kind scm-placebo wants the table the placebo run wrote (scm_placebo_space.csv or scm_placebo_time.csv)"
            )
        cols = {str(c) for c in bdf.columns}
        if not ({"lower", "upper"} <= cols or {"low", "high"} <= cols):
            for lo_c, hi_c in (("p2_5", "p97_5"), ("p10", "p90")):
                if {lo_c, hi_c} <= cols:
                    bdf = bdf.rename(columns={lo_c: "lower", hi_c: "upper"})
                    break
        return getattr(
            d := plot_effect_with_bands(
                bdf,
                cutoff_date=cutoff,
                title=title
                or (
                    "Placebo-in-time effect bands"
                    if "time" in inp.stem
                    else "Placebo-in-space effect bands"
                ),
            ),
            "figure",
            d,
        )
    if kind == "scm-uncertainty":
        from ..causal import plot_uncertainty_bands

        cutoff, frame = _need_cutoff(), _date_indexed_frame(df)
        if miss := ({"effect", "low", "high"} - {str(c) for c in frame.columns}):
            raise click.UsageError(
                f"--kind scm-uncertainty wants (date, effect, low, high); missing {', '.join(sorted(miss))}"
            )
        bands: dict[str, Any] = {
            "treated": frame[["effect"]],
            "low": pd.to_numeric(frame["low"], errors="coerce"),
            "high": pd.to_numeric(frame["high"], errors="coerce"),
            **({"jackknife_effects": pd.DataFrame()} if "jackknife" in inp.stem else {}),
        }
        band_kind = inp.stem.rsplit("_", 1)[-1]
        return getattr(
            d := plot_uncertainty_bands(
                bands,
                cutoff_date=cutoff,
                title=title
                or (
                    f"SCM effect with {band_kind} bands"
                    if band_kind in {"jackknife", "bootstrap"}
                    else "SCM effect with uncertainty bands"
                ),
            ),
            "figure",
            d,
        )
    if kind == "anomalies":
        from ..viz.plotting import plot_anomaly_scores

        sp, ep = cfg.get("score_path"), cfg.get("events_path")
        if not sp or not ep:
            raise click.UsageError(
                "--kind anomalies needs --score (the run's <stem>_scores.csv) and --events (its episodes table)"
            )
        sf = _load_table(Path(sp))
        dc = "date" if "date" in sf.columns else sf.columns[0]
        scores = pd.Series(
            pd.to_numeric(sf["score"], errors="coerce").to_numpy(dtype=float),
            index=pd.DatetimeIndex(pd.to_datetime(sf[dc])),
        )
        thresh = cfg.get("threshold")
        if thresh is None:
            known = (
                pd.to_numeric(sf["threshold"], errors="coerce").dropna()
                if "threshold" in sf.columns
                else pd.Series(dtype=float)
            )
            thresh = float(known.iloc[0]) if len(known) else 3.0
        ef = _load_table(Path(ep)).copy()
        for c in ("start", "end"):
            if c in ef.columns:
                ef[c] = pd.to_datetime(ef[c])
        vc = str(
            cfg.get("value_col") or _read_json_dict(Path(f"{sp}.json")).get("column") or "value"
        )
        _need_cols([vc], "--value-col")
        return plot_anomaly_scores(df, scores, value_col=vc, events=ef, threshold=float(thresh))[0]
    if kind in ("polar", "roses"):
        vc, ws, wd = (
            str(cfg.get("value_col") or "value"),
            str(cfg.get("ws_col") or "ws"),
            str(cfg.get("wd_col") or "wd"),
        )
        _need_cols([vc, ws, wd], "--value-col/--ws-col/--wd-col")
        if kind == "polar":
            return getattr(
                d := plotting.polar_plot(
                    df,
                    target=vc,
                    ws_col=ws,
                    wd_col=wd,
                    statistic=str(cfg.get("statistic") or "mean"),
                    title=title,
                ),
                "figure",
                d,
            )
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(
            1, 2, figsize=(9.2, 3.8), layout="constrained", subplot_kw={"projection": "polar"}
        )
        plotting.wind_rose(df, ws_col=ws, wd_col=wd, ax=axes[0])
        plotting.pollution_rose(df, target=vc, wd_col=wd, ax=axes[1])
        if title:
            fig.suptitle(title)
        return fig
    if kind == "cycles":
        pcols = _split_csv(cfg.get("columns")) or _split_csv(cfg.get("value_col"))
        if not pcols:
            raise click.UsageError("--kind cycles needs --value-col or --columns")
        _need_cols(pcols, "--value-col/--columns")
        cycles = _split_csv(cfg.get("cycles"))
        if cycles and (unk := [c for c in cycles if c not in {"hour", "weekday", "month"}]):
            raise click.UsageError(
                f"unknown cycle(s): {', '.join(unk)}; choose hour, weekday or month"
            )
        fig = plotting.cycle_profiles(df, pcols, cycles=cycles)
        if title:
            fig.suptitle(title)
        return fig
    if kind == "series":
        vc = str(cfg.get("value_col") or "value")
        _need_cols([vc], "--value-col")
        ci_lo, ci_hi = cfg.get("ci_low"), cfg.get("ci_high")
        for iv in (ci_lo, ci_hi):
            if iv and iv not in df.columns:
                raise click.UsageError(f"the record has no {iv!r} column")
        return getattr(
            d := plotting.time_series_plot(
                df,
                vc,
                ci_low=ci_lo or None,
                ci_high=ci_hi or None,
                resample=cfg.get("resample") or None,
                title=title,
            ),
            "figure",
            d,
        )
    if not cfg.get("summary_path"):
        raise click.UsageError("--kind clusters needs --summary")
    from ..analysis.transport import TrajectoryClusterResult

    summary = _load_table(Path(cfg["summary_path"]))
    labels = pd.Series(dtype=int)
    if cfg.get("labels_path"):
        f = _load_table(Path(cfg["labels_path"]))
        labels = f.set_index(pd.to_datetime(f["date"]))[
            "traj_cluster" if "traj_cluster" in f.columns else f.columns[-1]
        ].astype(int)
    tsv = _load_table(Path(cfg["tsv_path"])) if cfg.get("tsv_path") else pd.DataFrame()
    return plotting.plot_trajectory_clusters(
        TrajectoryClusterResult(
            labels=labels,
            centroids=df,
            summary=summary,
            tsv=tsv,
            n_clusters=int(summary["cluster"].nunique()),
        ),
        show_tsv=bool(cfg.get("show_tsv")),
        title=title,
    )


def _build_cli() -> Any:
    click = require("click", hint="pip install click")

    from ..backends import backend_registry
    from ..pipeline import CHRONOS_BACKEND, CHRONOS_BACKEND_ALIASES, is_chronos_backend

    P_EX, P_OUT, P_DIR, CH, opt = (
        click.Path(exists=True, path_type=Path),
        click.Path(path_type=Path),
        click.Path(path_type=Path, file_okay=False),
        click.Choice,
        click.option,
    )
    backend_ch = CH(backend_registry.available)
    train_backend_ch = CH([*backend_registry.available, "world_model"])
    zs_backend_ch = CH(
        [*backend_registry.available, "world_model", CHRONOS_BACKEND, *CHRONOS_BACKEND_ALIASES]
    )
    TYPES = {"int": int, "float": float, "ex": P_EX, "out": P_OUT, "dir": P_DIR}

    def _parse_opt(tok: str) -> Any:
        default: Any = _UNSET
        if ":ch=" in tok:
            head, rest = tok.split(":ch=", 1)
            ch_s, default = rest.split("=", 1) if "=" in rest else (rest, None)
            tok = f"{head}:ch:{ch_s}"
        elif "=" in tok:
            tok, default = tok.rsplit("=", 1)
        kind = None
        if ":" in tok:
            tok, kind = tok.split(":", 1)
        req, unset = tok.endswith("!"), tok.endswith("~")
        if req or unset:
            tok = tok[:-1]
        name = None
        if "@" in tok:
            tok, name = tok.split("@", 1)
        flags = tok.split(",")
        args = (*flags, name) if name else tuple(flags)
        kw: dict[str, Any] = {"required": True} if req else {}
        if kind == "flag":
            kw["is_flag"] = True
            if not unset:
                kw["default"] = False if default == "0" else (True if default == "1" else None)
        elif kind == "multi":
            kw["multiple"] = True
        elif kind == "multi_ex":
            kw.update(multiple=True, type=P_EX)
        elif kind and kind.startswith("ch:"):
            kw["type"] = CH(kind[3:].split("|"))
            if not unset and not req:
                kw["default"] = default
        elif kind in TYPES:
            kw["type"] = TYPES[kind]
            if not unset and not req:
                kw["default"] = TYPES[kind](default) if default not in (_UNSET, None) else None
        elif not unset and not req:
            kw["default"] = (
                (default == "1")
                if (default in ("0", "1") and "/" in flags[0])
                else (None if default is _UNSET else default)
            )
        return opt(*args, **kw)

    OPT_OUT = "--out@out_path!:out"
    OPT_OUT_DIR = "--out@out_dir!:out"
    OPT_CFG = "--config@config_path~:ex"
    OPT_OUT_CFG = f"{OPT_OUT} {OPT_CFG}"
    OPT_CHRONOS = "--device --context-length:int --prediction-length:int --model-path:ex"
    OPT_SCM_COLS = "--date-col --unit-col --outcome-col"
    SCM_PANEL = "ascm|sdid|mcnnm|did|robust"
    SCM_ALL = f"{SCM_PANEL}|deweathered|transport|bayes|chronos"
    CHEM_TAIL = "--method:ch=dml|crossfit|standard --backend --model-config --cutoff-days:float --n-splits:int --n-samples:int --log-transform:flag --unpaired:flag --seed:int"

    @click.group()
    @click.version_option(package_name="normet")
    def cli() -> None:
        """Command-line interface for the normet modelling toolbox."""
        enable_default_logging("INFO")

    def _expand(items: Any) -> list[Any]:
        out: list[Any] = []
        for it in items:
            if isinstance(it, str):
                out.extend(_parse_opt(tok) for tok in it.split())
            elif isinstance(it, (list, tuple)):
                out.extend(_expand(it))
            else:
                out.append(it)
        return out

    def _cmd(name: str, *specs: Any, arg: str | None = "input") -> Any:
        def _wrap(fn: Any) -> Any:
            f = fn
            for d in reversed(_expand(specs)):
                f = d(f)
            if arg is not None:
                f = click.argument(arg, type=P_EX)(f)
            return cli.command(name)(f)

        return _wrap

    def _prep_chronos(df: pd.DataFrame, date_col: str, cols: list[str], tag: str) -> pd.DataFrame:
        from ..foundation import to_regular_index

        work = df.copy()
        if date_col in work.columns:
            work = work.set_index(pd.to_datetime(work[date_col])).drop(columns=[date_col])
        elif not isinstance(work.index, pd.DatetimeIndex):
            raise click.UsageError(
                f"no {date_col!r} column and the index is not datetime; pass --date-col"
            )
        work = work.sort_index()
        sel = list(dict.fromkeys(cols))
        if miss := [c for c in sel if c not in work.columns]:
            raise click.UsageError(f"missing required column(s): {miss}")
        before = len(work)
        work = to_regular_index(work[sel])
        if len(work) != before:
            click.echo(f"[{tag}] re-inserted {len(work) - before} missing timestamps as NaN")
        return work

    def _load_chronos(
        cfg: dict[str, Any], met: list[str], tag: str, *, default_model: str | None = None
    ) -> Any:
        from ..foundation import DEFAULT_MODEL, ChronosEstimator

        if mp := cfg.get("model_path"):
            click.echo(f"[{tag}] loading saved Chronos checkpoint {mp}…")
            est = ChronosEstimator.load(mp, device=cfg.get("device"))
            if met:
                est.met_covariates = list(met)
            for k in ("context_length", "prediction_length"):
                if cfg.get(k) is not None:
                    setattr(est, k, int(cfg[k]))
        else:
            est = ChronosEstimator(
                model_name=cfg.get("model_name") or default_model or DEFAULT_MODEL,
                met_covariates=met,
                device=cfg.get("device"),
                context_length=cfg.get("context_length") or 2048,
                prediction_length=cfg.get("prediction_length") or 168,
            )
            click.echo(f"[{tag}] loading {est.model_name} (first run downloads ~500 MB)…")
        est._load_pipeline()
        click.echo(f"[{tag}] ready on {est.device}")
        return est

    @_cmd("inspect-run", arg="run")
    def inspect_run_cmd(run: Path) -> None:
        """Check a run and print its metadata without loading the model."""
        from ..core.exceptions import DataError
        from ..utils.provenance import inspect_run

        try:
            click.echo(json.dumps(inspect_run(run), indent=2, sort_keys=True))
        except (DataError, OSError) as exc:
            raise click.ClickException(str(exc)) from exc

    @_cmd(
        "autopilot",
        "--target --date-col --covariates --backend --cutoff --unit-col --treated-unit",
        "--seed:int --n-cores:int --n-samples:int --max-correction-rounds:int --model-config",
        opt(
            "--met-shifts",
            "--counterfactual-met-shifts",
            help="Meteorological shifts as a JSON object.",
        ),
        opt("--out", "--output-dir", "--out-dir", type=P_DIR, required=True),
    )
    def autopilot_cmd(input: Path, **opts: Any) -> None:
        """Run diagnostic-driven modelling and write a summary and scientific capsule."""
        from ..core.exceptions import NormetError
        from ..pipeline import AutopilotConfig, run_autopilot

        out = opts.pop("out")
        target = opts.pop("target")
        predictors = _split_csv(opts.pop("covariates"))
        date_col = opts.pop("date_col")
        samples = opts.pop("n_samples")
        settings = _parse_model_config(opts.pop("model_config")) or {}
        try:
            shifts = json.loads(opts["met_shifts"]) if opts.get("met_shifts") else None
            opts.pop("met_shifts", None)
            if shifts is not None and not isinstance(shifts, dict):
                raise ValueError("--met-shifts requires a JSON object")
            cfg = AutopilotConfig(
                output_dir=out,
                model_config=settings,
                normalise_config={"n_samples": samples} if samples is not None else {},
                counterfactual_met_shifts=shifts,
                **{k: v for k, v in opts.items() if v is not None},
            )
            result = run_autopilot(
                _load_table(input), target, config=cfg, covariates=predictors, date_col=date_col
            )
        except (NormetError, ValueError, TypeError, ImportError) as exc:
            raise click.ClickException(str(exc)) from exc
        click.echo(result.summary())
        click.echo(f"Capsule {result.capsule_path}")

    @_cmd(
        "lab",
        "--question! --target --date-col --backend --unit-col --treated-unit --cutoff --site-col",
        "--max-revisions:int --n-cores:int --n-samples:int --seed:int --model-config --memory-db:out",
        opt("--met-cols", "--covariates"),
        opt("--met-shifts", "--counterfactual-met-shifts"),
        opt("--out", "--output-dir", type=P_DIR, required=True),
    )
    def lab_cmd(input: Path, **opts: Any) -> None:
        """Run a preregistered offline study and write its report and capsule."""
        from contextlib import ExitStack

        from ..agent import EpisodicMemoryStore, LabConfig, ScientificLabOrchestrator
        from ..core.exceptions import NormetError

        with ExitStack() as stack:
            db = opts.pop("memory_db")
            question = opts.pop("question")
            target = opts.pop("target")
            met = _split_csv(opts.pop("met_cols"))
            date_col = opts.pop("date_col")
            raw_shifts = opts.pop("met_shifts")
            samples = opts.pop("n_samples")
            raw_settings = opts.pop("model_config")
            out = opts.pop("out")
            try:
                memory = stack.enter_context(EpisodicMemoryStore(db)) if db else None
                shifts = _parse_model_config(raw_shifts)
                settings = _parse_model_config(raw_settings) or {}
                cfg = LabConfig(
                    output_dir=out,
                    memory_store=memory,
                    model_config=settings,
                    normalise_config={"n_samples": samples} if samples is not None else {},
                    counterfactual_met_shifts=shifts,
                    **{k: v for k, v in opts.items() if v is not None},
                )
                result = ScientificLabOrchestrator(cfg).run(
                    _load_table(input), question, target, met_cols=met, date_col=date_col
                )
            except (NormetError, ValueError, TypeError, ImportError, KeyError, OSError) as exc:
                raise click.ClickException(str(exc)) from exc
            click.echo(result.summary())
            click.echo(f"Capsule {result.capsule_path}")

    @_cmd(
        "monitor",
        click.argument("new_data", type=P_EX),
        "--target! --date-col=date --seed:int=42 --auto-investigate:flag=0 --backend=lightgbm --n-samples:int --model-config",
        opt("--met-cols", "--covariates", required=True),
        opt("--state", "--state-path", type=P_OUT),
        opt("--out", "--output-dir", type=P_DIR),
        arg="baseline",
    )
    def monitor_cmd(baseline: Path, new_data: Path, **opts: Any) -> None:
        """Check BASELINE against NEW_DATA. Reuse --state for subsequent batches."""
        from ..agent import ContinuousMonitor, MonitorConfig, MonitorState
        from ..core.exceptions import NormetError
        from ..pipeline import AutopilotConfig

        path = opts["state"]
        samples = opts["n_samples"]
        try:
            state = MonitorState.load(path) if path and path.exists() else MonitorState()
            settings = AutopilotConfig(
                backend=opts["backend"],
                n_cores=1,
                model_config=_parse_model_config(opts["model_config"]) or {},
                normalise_config={"n_samples": samples} if samples is not None else {},
            )
            cfg = MonitorConfig(
                output_dir=opts["out"],
                seed=opts["seed"],
                auto_investigate=opts["auto_investigate"],
                autopilot_config=settings,
            )
            report = ContinuousMonitor(cfg, state).evaluate_batch(
                _load_table(baseline),
                _load_table(new_data),
                opts["target"],
                _split_csv(opts["met_cols"]) or [],
                date_col=opts["date_col"],
            )
            output = json.dumps(report.to_dict(), allow_nan=False)
            if path:
                state.save(path)
        except (NormetError, ValueError, TypeError, KeyError, ImportError, OSError) as exc:
            raise click.ClickException(str(exc)) from exc
        click.echo(output)

    @_cmd("verify-capsule")
    def verify_capsule_cmd(input: Path) -> None:
        """Verify manifest, filenames and digests. Exit nonzero for invalid archives."""
        from ..agent.epistemic import verify_scientific_capsule

        verification = verify_scientific_capsule(input)
        if not verification.ok:
            raise click.ClickException("\n".join(verification.errors))
        click.echo(f"Verified {verification.checked_files} files.")

    # ---- do-all, train, normalise ----
    integration_options = (
        "--paired/--no-paired",
        opt("--method", type=CH(INTEGRATION_METHODS), default=None),
        "--n-strata:int --n-anchors:int",
    )
    split_options = (
        opt("--split-method", type=CH(SPLIT_METHODS), default=None),
        "--embargo:int --train-fraction:float",
    )

    @_cmd(
        "do-all",
        "--target~ --covariates~ --resample-vars~",
        opt("--backend", type=zs_backend_ch, default=None),
        split_options,
        integration_options,
        "--n-samples:int --seed:int --n-cores:int --model-config --normalise-method:ch=standard|dml --cross-fit/--no-cross-fit --cv-folds:int --control-variates:flag --block-mode:ch=independent|markov --block-hours:int --dml-cutoff-days:float --dml-n-harmonics:int --resample-data:ex",
        OPT_OUT,
        "--run-path:out",
        OPT_CFG,
    )
    def do_all_cmd(input: Path, **opts: Any) -> None:
        from dataclasses import fields

        from .. import do_all, make_run, save_run
        from ..pipeline.do_all import SingleConfig

        cfg = _cfg_from_opts(opts)
        target = _require_option(cfg, "target", "--target")
        cfg["model_config"] = _parse_model_config(cfg.get("model_config"))
        if cfg.get("block_mode") == "markov" and not (
            cfg.get("block_hours") is not None and int(cfg["block_hours"]) > 1
        ):
            raise click.UsageError("--block-mode markov needs --block-hours > 1")
        df = _load_table(input)
        explicit = {
            "target",
            "backend",
            "covariates",
            "variables_resample",
            "split_method",
            "train_fraction",
            "n_samples",
            "seed",
            "verbose",
        }
        forwarded = {
            k: v
            for k, v in cfg.items()
            if k in {f.name for f in fields(SingleConfig)} - explicit and v is not None
        }
        if "n_cores" in forwarded:
            nc = int(forwarded["n_cores"])
            forwarded["n_cores"] = nc if nc > 0 else None
        variables = _split_csv(cfg.get("resample_vars")) or _split_csv(
            cfg.get("variables_resample")
        )
        pool_record = None
        if cfg.get("resample_data"):
            if is_chronos_backend(cfg.get("backend")):
                raise click.UsageError(
                    "--resample-data needs a trained model; chronos draws from the record"
                )
            drawn = variables or [
                c for c in _split_csv(cfg.get("covariates")) or [] if c not in _CALENDAR
            ]
            pp = Path(cfg["resample_data"])
            from ..foundation.estimator import is_chronos_backend as _is_ch_be

            pool, dropped = _load_pool(
                pp,
                drawn,
                "do-all",
                need_date=cfg.get("normalise_method") == "dml"
                or _is_ch_be(cfg.get("backend"))
                or (bool(cfg.get("cross_fit")) and cfg.get("backend") != "world_model"),
            )
            forwarded["resample_df"], pool_record = pool, _pool_record(pp, pool, dropped)
        out, model, df_prep = do_all(
            df=df,
            target=target,
            covariates=_split_csv(cfg.get("covariates")),
            variables_resample=variables,
            backend=cfg.get("backend") or "flaml",
            n_samples=int(cfg["n_samples"]) if cfg.get("n_samples") is not None else None,
            split_method=cfg.get("split_method"),
            train_fraction=float(cfg["train_fraction"])
            if cfg.get("train_fraction") is not None
            else None,
            seed=_cfg_int(cfg, "seed", _SEED),
            verbose=True,
            **forwarded,
        )
        run_extra = dict(pool_record or {})
        if "chronos_run_spec" in out.attrs:
            run_extra["chronos_run_spec"] = out.attrs["chronos_run_spec"]
        arc = make_run(
            result=out,
            model=model,
            df_prep=df_prep,
            df=df,
            kind="do_all",
            config=cfg,
            seed=_cfg_int(cfg, "seed", _SEED),
            extra=run_extra or None,
        )
        _save_table(out.reset_index(), Path(cfg["out_path"]), metadata=arc.metadata)
        click.echo(f"[do-all] wrote {cfg['out_path']}")
        if cfg.get("run_path"):
            paths = save_run(arc, cfg["run_path"])
            click.echo(f"[do-all] archived run → {paths['artifact']}")

    @_cmd(
        "train",
        "--target~ --covariates~",
        opt("--backend", type=train_backend_ch, default=None),
        split_options,
        "--seed:int --n-cores:int --model-config --run-path:out --out@out_path:out",
        OPT_CFG,
    )
    def train_cmd(input: Path, **opts: Any) -> None:
        from .. import make_run, save_run
        from ..pipeline.do_all import _fit_single, _stats_for_member, _train_world_model

        cfg = _cfg_from_opts(opts)
        for k, fl in (
            ("target", "--target"),
            ("covariates", "--covariates"),
            ("run_path", "--run-path"),
        ):
            _require_option(cfg, k, fl)
        cfg["model_config"] = _parse_model_config(cfg.get("model_config"))
        if cfg.get("normalise_method") == "dml" or cfg.get("cross_fit"):
            raise click.UsageError(
                "train fits one model; DML and cross-fitting fit their own inside do-all"
            )
        single = _single_config(cfg)
        if single.backend not in (fits := list(train_backend_ch.choices)):
            raise click.UsageError(f"train fits one of {', '.join(fits)}, not {single.backend!r}")
        if len(single.target_cols) > 1:
            raise click.UsageError("train fits one target column at a time")
        df = _load_table(input)
        model: object
        if single.backend == "world_model":
            df_prep, model, stats = _train_world_model(df, single)
        else:
            df_prep, model = _fit_single(df, single)
            stats = _stats_for_member(
                df_prep,
                model,
                log_transform=bool(single.log_transform),
                back_transform=single.back_transform,
                seed_val=single.seed,
            )
            stats = stats.drop(columns="seed") if stats is not None else None
        paths = save_run(
            make_run(
                result=stats,
                model=model,
                df_prep=df_prep,
                df=df,
                kind="train",
                config={**cfg, "backend": single.backend},
                seed=single.seed,
            ),
            cfg["run_path"],
        )
        click.echo(f"[train] archived model → {paths['artifact']}")
        if cfg.get("out_path"):
            if stats is None:
                raise click.ClickException("the model's statistics could not be computed")
            _save_table(stats, Path(cfg["out_path"]))
            click.echo(f"[train] wrote {cfg['out_path']}")

    @_cmd(
        "normalise",
        "--resample-vars~ --resample-data:ex --n-samples:int --seed:int --auto@auto_converge:flag --convergence-metric:ch=series|global --convergence-tol --stability-streak:int --batch-size:int --max-samples:int --history-out:out",
        integration_options,
        OPT_OUT,
        "--run-path:out",
        OPT_CFG,
        arg="run",
    )
    def normalise_cmd(run: Path, **opts: Any) -> None:
        from .. import make_run, save_run
        from ..foundation.estimator import resolve_n_samples
        from ..pipeline.do_all import _normalise_single, _normalise_world_model
        from ..utils.features import extract_features
        from ..utils.provenance import load_run
        from ..world_model.latent_wm import SeparableWorldModel

        loaded = load_run(run)
        world = loaded.model if isinstance(loaded.model, SeparableWorldModel) else None
        if loaded.df_prep is None or not (world or hasattr(loaded.model, "predict")):
            raise click.UsageError(
                "this run archive holds no fitted model to normalise with (DML, cross-fitted and zero-shot runs keep none)"
            )
        base = {
            k: v
            for k, v in dict(loaded.metadata.get("config") or {}).items()
            if k not in ("out_path", "run_path", "config_path", "resample_data")
        }
        base.update(_load_yaml(opts.pop("config_path", None)))
        cfg = _merge_cli_over_yaml(base, opts)
        single = _single_config(cfg)
        features = (
            list(world._met_cols)
            if world is not None
            else [str(f) for f in extract_features(loaded.model)]
        )
        drawn = single.variables_resample or (
            features if world is not None else [c for c in features if c not in _CALENDAR]
        )
        single.covariates = single.covariates or features
        if unknown := [v for v in drawn if v not in features]:
            raise click.UsageError(
                f"the model has no predictor named {', '.join(unknown)}; it was trained on {', '.join(features)}"
            )
        if world is not None and (held := [v for v in features if v not in drawn]):
            raise click.UsageError(
                f"a world model resamples all of its meteorological predictors together; {', '.join(held)} cannot be held at observed values"
            )
        single.n_samples = resolve_n_samples(single.n_samples, single.backend)
        pool_record: dict[str, Any] = {}
        if cfg.get("resample_data"):
            pp = Path(cfg["resample_data"])
            single.resample_df, dropped = _load_pool(pp, drawn, "normalise")
            pool_record = _pool_record(pp, single.resample_df, dropped)
        if cfg.get("auto_converge"):
            from .. import normalise_auto

            akw: dict[str, Any] = {
                "covariates": single.covariates,
                "variables_resample": drawn,
                "resample_df": single.resample_df,
                "convergence_metric": cfg.get("convergence_metric") or "series",
                "convergence_tol": cfg.get("convergence_tol"),
                "stability_streak": cfg.get("stability_streak"),
                "batch_size": int(cfg.get("batch_size") or 100),
                "max_samples": int(cfg.get("max_samples") or 5000),
                "seed": single.seed,
                "return_history": bool(cfg.get("history_out")),
                "return_mc_se": bool(single.return_mc_se),
                **{
                    k: getattr(single, k)
                    for k in (
                        "n_cores",
                        "memory_save",
                        "log_transform",
                        "back_transform",
                        "smearing_factor",
                        "paired",
                        "paired_floor",
                        "stratify_by",
                        "conditional_k",
                        "conditional_on",
                        "resample_pools",
                        "sampling",
                        "block_hours",
                        "control_variates",
                        "block_mode",
                        "cache",
                    )
                },
                **({"method": single.method} if str(single.method) not in ("", "auto") else {}),
            }
            aout = normalise_auto(loaded.df_prep, loaded.model, **akw)
            out = aout["res"].set_index("date") if "date" in aout["res"].columns else aout["res"]
            click.echo(
                f"[normalise] auto: converged={aout['converged']} at n={aout['best_n']} (metric={akw['convergence_metric']})"
            )
            if cfg.get("history_out"):
                _save_table(aout["history"], Path(cfg["history_out"]))
                click.echo(f"[normalise] wrote convergence history → {cfg['history_out']}")
        else:
            out = (
                _normalise_world_model(loaded.df_prep, world, single)
                if world is not None
                else _normalise_single(loaded.df_prep, loaded.model, single)
            )
        arc = make_run(
            result=out,
            model=loaded.model,
            df_prep=loaded.df_prep,
            kind="normalise",
            config=cfg,
            seed=single.seed,
            extra={"model_run": str(run), **pool_record},
        )
        arc.metadata.update(
            {k: loaded.metadata[k] for k in ("data_hash", "data_shape") if k in loaded.metadata}
        )
        _save_table(out.reset_index(), Path(cfg["out_path"]), metadata=arc.metadata)
        click.echo(f"[normalise] wrote {cfg['out_path']}")
        if cfg.get("run_path"):
            click.echo(f"[normalise] archived run → {save_run(arc, cfg['run_path'])['artifact']}")

    # ---- decompose, deweather, finetune, icn-decompose, shapley-interactions ----
    @_cmd(
        "decompose",
        "--target~ --covariates~ --method:ch=emission|meteorology",
        opt("--backend", type=zs_backend_ch, default=None),
        "--n-samples:int --seed:int --n-cores:int --split-method:ch=random|ts|month_ts|season_ts --train-fraction:float --model-config --groups --attribution:ch=auto|sequential|shapley --n-permutations:int --interactions:flag --interactions-out:out",
        OPT_OUT_CFG,
    )
    def decompose_cmd(input: Path, **opts: Any) -> None:
        from .. import decompose

        training = {
            k: v
            for k in ("split_method", "train_fraction", "model_config", "n_cores")
            if (v := opts.pop(k)) is not None
        }
        if "n_cores" in training:
            nc = int(training["n_cores"])
            if nc > 0:
                training["n_cores"] = nc
            else:
                training.pop("n_cores", None)
        if "model_config" in training:
            training["model_config"] = _parse_model_config(training["model_config"])
        cfg = _cfg_from_opts(opts)
        target, method, groups = (
            _require_option(cfg, "target", "--target"),
            cfg.get("method") or "emission",
            _parse_groups(cfg.get("groups")),
        )
        attr = None if cfg.get("attribution") in (None, "", "auto") else cfg.get("attribution")
        extra = {
            k: v
            for k, v in (
                ("groups", groups),
                ("attribution", attr),
                (
                    "n_permutations",
                    int(cfg["n_permutations"]) if cfg.get("n_permutations") is not None else None,
                ),
            )
            if v
        }
        df, out_p, n_s = (
            _load_table(input),
            Path(cfg["out_path"]),
            int(cfg["n_samples"]) if cfg.get("n_samples") is not None else None,
        )
        if cfg.get("interactions"):
            from .. import shapley_interactions

            if method != "meteorology":
                raise click.UsageError("--interactions applies to --method meteorology")
            if is_chronos_backend(cfg.get("backend") or "flaml"):
                raise click.UsageError("--interactions needs an AutoML backend, not chronos")
            _save_interaction_outputs(
                shapley_interactions(
                    df,
                    target=target,
                    covariates=_split_csv(cfg.get("covariates")),
                    backend=cfg.get("backend") or "flaml",
                    n_samples=n_s,
                    seed=_cfg_int(cfg, "seed", _SEED),
                    groups=groups,
                    **training,
                ),
                out_p,
                cfg.get("interactions_out"),
                "decompose",
                click,
            )
            return
        _save_table(
            decompose(
                method=method,
                df=df,
                target=target,
                covariates=_split_csv(cfg.get("covariates")),
                backend=cfg.get("backend") or "flaml",
                n_samples=n_s,
                seed=_cfg_int(cfg, "seed", _SEED),
                verbose=True,
                **extra,
                **training,
            ).reset_index(),
            out_p,
        )
        click.echo(f"[decompose] wrote {cfg['out_path']}")

    @_cmd(
        "deweather",
        "--target~ --met-vars~ --date-col --n-samples:int --quantiles --resample-data:ex",
        OPT_CHRONOS,
        "--method:ch=deweather|icn --task-mode:ch=historical_deweather|origin_forecast|pre_intervention_frozen --freeze-at --direction:ch=forward|reverse|bidirectional --gap-h:int --pairing:ch=auto|additive|ratio|log_ratio|rank --point-estimate:ch=median|quantile_mean --debias/--no-debias --log-transform:flag=0 --include-factual:flag=0 --surprise-tau:float --save-bank:out --bank@bank_path:ex --placebo-audit:flag=0 --placebo-horizon:int --placebo-out:out --placebo-plot:out --seed:int",
        click.option("--estimate", hidden=True),  # removed: says where the paired estimate is
        OPT_OUT_CFG,
    )
    def deweather_cmd(input: Path, **opts: Any) -> None:
        import numpy as np

        from ..core.exceptions import ConfigError
        from ..foundation import (
            ChronosRunner,
            resolve_chronos_run_spec,
        )
        from ..foundation.run_spec import ESTIMATE_REMOVED

        cfg = _cfg_from_opts(opts)
        if cfg.get("estimate") is not None:
            raise click.BadParameter(ESTIMATE_REMOVED)
        df, method, log_tf = (
            _load_table(input),
            cfg.get("method") or "icn",
            bool(cfg.get("log_transform")),
        )
        include_factual = bool(cfg.get("include_factual"))
        if method not in ("deweather", "icn"):
            raise click.BadParameter(f"method must be 'deweather' or 'icn', got {method!r}")
        if log_tf and method != "icn":
            raise click.BadParameter("--log-transform requires --method icn")
        pairing, point_est, debias = (
            cfg.get("pairing"),
            cfg.get("point_estimate"),
            None if cfg.get("debias") is None else bool(cfg["debias"]),
        )
        tau, save_bank, bank_path = (
            cfg.get("surprise_tau"),
            cfg.get("save_bank"),
            cfg.get("bank_path"),
        )
        direction, gap_h = cfg.get("direction"), cfg.get("gap_h")
        placebo_audit_flag = bool(cfg.get("placebo_audit"))
        placebo_horizon = cfg.get("placebo_horizon")
        placebo_out = cfg.get("placebo_out")
        placebo_plot = cfg.get("placebo_plot")
        placebo_requested = bool(
            placebo_audit_flag
            or placebo_out is not None
            or placebo_plot is not None
            or placebo_horizon is not None
        )
        if placebo_requested and (
            method != "icn"
            or cfg.get("task_mode") != "pre_intervention_frozen"
            or not cfg.get("freeze_at")
        ):
            raise click.BadParameter(
                "--placebo-audit/--placebo-horizon/--placebo-out/--placebo-plot "
                "require --method icn --task-mode pre_intervention_frozen --freeze-at"
            )
        if placebo_requested and bank_path:
            raise click.BadParameter(
                "--placebo-audit cannot be combined with --bank (requires a live Chronos estimator)"
            )
        if (pairing, point_est, debias) != (None, None, None) and method != "icn":
            raise click.BadParameter("--pairing/--point-estimate/--debias require --method icn")
        if (tau, save_bank, bank_path, direction, gap_h) != (
            None,
            None,
            None,
            None,
            None,
        ) and method != "icn":
            raise click.BadParameter(
                "--surprise-tau/--save-bank/--bank/--direction/--gap-h require --method icn"
            )
        if save_bank and bank_path:
            raise click.BadParameter("--save-bank and --bank are mutually exclusive")
        if bank_path:
            from ..foundation import ICNDrawBank

            if pairing is not None or point_est is not None:
                raise click.BadParameter(
                    "--pairing/--point-estimate are fixed when the draw bank is built; re-build the bank to change them"
                )
            bank_loaded = ICNDrawBank.load(bank_path)
            icn_res = bank_loaded.aggregate(
                schema="normet", surprise_tau=float(tau) if tau is not None else None
            )
            if debias:
                if not (met := _split_csv(cfg.get("met_vars"))):
                    raise click.UsageError("--debias needs --met-vars")
                from ..foundation import debias_icn_residuals

                icn_res = debias_icn_residuals(
                    icn_res,
                    _prep_chronos(df, cfg.get("date_col") or "date", met, "deweather"),
                    met_cols=met,
                    seed=_cfg_int(cfg, "seed", _SEED),
                )
            out_bank = icn_res.to_normet_frame(include_factual=include_factual)
            import datetime as _dt

            from ..utils.cache import dependency_versions
            from ..utils.provenance import _normet_version, source_fingerprint

            bank_design = getattr(bank_loaded, "design", None)
            bank_meta = {
                "kind": "chronos_deweather_bank",
                "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
                "normet_version": _normet_version(),
                "source_sha256": source_fingerprint(),
                "python_version": sys.version.split()[0],
                "dependencies": dict(dependency_versions()),
                "seed": int(getattr(bank_design, "seed", _cfg_int(cfg, "seed", _SEED))),
                "result_shape": list(out_bank.shape),
                "chronos_run_spec": {
                    "spec_version": 1,
                    "method": "icn",
                    "from_draw_bank": True,
                    "design": dict(bank_design.__dict__) if bank_design is not None else {},
                    "diagnostics": getattr(icn_res, "diagnostics", {}),
                },
            }
            _save_table(out_bank.reset_index(), Path(cfg["out_path"]), metadata=bank_meta)
            click.echo(f"[deweather] re-aggregated bank {bank_path}; wrote {cfg['out_path']}")
            return
        target = _require_option(cfg, "target", "--target")
        if not (met := _split_csv(cfg.get("met_vars"))):
            raise click.UsageError(
                "--met-vars is required: Chronos conditions on meteorology through its covariate channel."
            )
        df = _prep_chronos(df, cfg.get("date_col") or "date", [target, *met], "deweather")
        quantiles = (
            tuple(float(x) for x in (_split_csv(cfg.get("quantiles")) or []))
            if cfg.get("quantiles")
            else (0.1, 0.5, 0.9)
        )
        est, seed = _load_chronos(cfg, met, "deweather"), _cfg_int(cfg, "seed", _SEED)

        pool_frame: pd.DataFrame | None = None
        if cfg.get("resample_data"):
            pp = Path(cfg["resample_data"])
            pool_frame, _ = _load_pool(pp, met, "deweather", need_date=True)

        mcfg: dict[str, Any] = {
            "context_length": est.context_length,
            **(
                {"prediction_length": int(cfg["prediction_length"])}
                if cfg.get("prediction_length") is not None
                else {}
            ),
            **({"surprise_tau": float(tau)} if tau is not None else {}),
            **({"paired_mode": pairing} if pairing is not None else {}),
            **({"point_estimate": point_est} if point_est is not None else {}),
            **({"direction": direction} if direction is not None else {}),
            **({"gap_h": int(gap_h)} if gap_h is not None else {}),
        }
        # For ICN, omit n_samples when unset so ICNDesign.v1 keeps its default (5), matching prior CLI behaviour.
        n_samp_arg = (
            int(cfg["n_samples"])
            if cfg.get("n_samples") is not None
            else (5 if method == "icn" else 8)
        )
        try:
            spec, runtime = resolve_chronos_run_spec(
                method=method,
                task_mode=cfg.get("task_mode"),
                model_config=mcfg,
                covariates=met,
                variables_resample=met,
                n_samples=n_samp_arg,
                seed=seed,
                log_transform=log_tf,
                quantiles=quantiles,
                resample_df=pool_frame,
                estimator=est,
                freeze_at=cfg.get("freeze_at"),
                debias=debias,
            )
        except (ConfigError, ValueError) as exc:
            raise click.BadParameter(str(exc)) from exc
        runner = ChronosRunner.open(spec, runtime)

        if len(df) > est.context_length + est.prediction_length:
            sh = est.covariate_sensitivity(
                df,
                target,
                anchor=df.index[-est.prediction_length],
                horizon=est.prediction_length,
                met_features=met,
                random_state=seed,
            )
            click.echo(
                f"[deweather] covariate sensitivity: shuffling the meteorology moves the median by {sh['mean_abs_shift']:.3f} ({sh['pct_of_prediction']:.2f}% of the prediction)"
            )
            if sh["pct_of_prediction"] < 1.0:
                click.echo(
                    "[deweather] WARNING: no meaningful meteorological response — the model is autoregressing.",
                    err=True,
                )
        else:
            click.echo(
                f"[deweather] WARNING: only {len(df)} rows; need more than {est.context_length + est.prediction_length} to run the sensitivity check",
                err=True,
            )
        icn_diags: dict[str, Any] | None = None
        if spec.method == "icn":
            df_icn = runner.icn_frame(df)
            icn_res = runner.icn(df_icn, target, save_bank=save_bank or None)
            if save_bank:
                click.echo(f"[deweather] saved ICN draw bank → {save_bank}")
            icn_diags = icn_res.diagnostics
            if placebo_requested:
                from ..foundation import (
                    frozen_policy_effect_interval,
                    run_pre_intervention_placebo_audit,
                )

                assert spec.design is not None
                p_h = (
                    int(placebo_horizon)
                    if placebo_horizon is not None
                    else int(spec.design.block_h)
                )
                pa = run_pre_intervention_placebo_audit(
                    est,
                    df_icn,
                    target,
                    freeze_at=str(spec.freeze_at),
                    horizon_hours=p_h,
                    met_features=met,
                    design=spec.design,
                )
                eff_summary = frozen_policy_effect_interval(icn_res, pa)
                cert_path = (
                    Path(placebo_out)
                    if placebo_out is not None
                    else Path(cfg["out_path"]).with_name(
                        f"{Path(cfg['out_path']).stem}_placebo_audit.json"
                    )
                )
                eff_summary.save(cert_path)
                if placebo_plot is not None:
                    import matplotlib.pyplot as plt

                    plot_path = Path(placebo_plot)
                    plot_path.parent.mkdir(parents=True, exist_ok=True)
                    pre_win = df_icn[target].loc[
                        (df_icn.index >= eff_summary.freeze_at - pd.Timedelta(hours=p_h))
                        & (df_icn.index < eff_summary.freeze_at)
                    ]
                    fig = eff_summary.plot(pre_observed=pre_win, ylabel=target)
                    try:
                        fig.savefig(plot_path, dpi=300, bbox_inches="tight")
                    finally:
                        plt.close(fig)
                    click.echo(f"[deweather] wrote placebo audit plot → {plot_path}")
                placebo_p = eff_summary.placebo_p_value
                click.echo(
                    f"[deweather] placebo audit (n={len(pa.windows)}, "
                    f"conformal_valid={eff_summary.conformal_valid}): "
                    f"effect={eff_summary.mean_effect:+.3f}, "
                    f"placebo_p={f'{placebo_p:.4f}' if placebo_p == placebo_p else 'n/a'}; "
                    f"wrote {cert_path}"
                )
            out = icn_res.to_normet_frame(include_factual=include_factual)
            click.echo(
                f"[deweather] ICN: {len(out):,} rows, {int(icn_res.diagnostics['uncovered_hours']):,} uncovered hours"
            )
            if len(tail := out.dropna(subset=["normalised", "observed"])):
                click.echo(
                    f"[deweather] mean(normalised - observed) = {float(np.mean(tail['normalised'] - tail['observed'])):+.3f}"
                )
        else:
            out = runner.deweather(df, target)
            seeded = int(out.attrs.get("seeded_rows", 0))
            if seeded:
                click.echo(
                    f"[deweather] first {seeded:,} of {len(out):,} rows are seeded with the observed values ({100.0 * seeded / len(out):.0f}%)"
                )
            if len(tail := out.iloc[seeded:].dropna(subset=["normalised", "observed"])):
                click.echo(
                    f"[deweather] mean(normalised - observed){' over the rest' if seeded else ''} = {float(np.mean(tail['normalised'] - tail['observed'])):+.3f}"
                )
        manifest_meta = runner.metadata(
            target,
            diagnostics=icn_diags,
            out=out,
            data_shape=df.shape,
            result_shape=out.shape,
        )
        _save_table(out.reset_index(), Path(cfg["out_path"]), metadata=manifest_meta)
        click.echo(f"[deweather] wrote {cfg['out_path']}")

    @_cmd(
        "finetune",
        "--target~ --met-vars~ --date-col --mode:ch=lora|full --steps@num_steps:int --batch-size:int --learning-rate:float --device --context-length:int --prediction-length:int --model-name --model-path:ex --seed:int",
        OPT_OUT_CFG,
    )
    def finetune_cmd(input: Path, **opts: Any) -> None:
        import tempfile

        from ..foundation import FINETUNE_MODEL

        cfg = _cfg_from_opts(opts)
        target = _require_option(cfg, "target", "--target")
        if not (met := _split_csv(cfg.get("met_vars"))):
            raise click.UsageError(
                "--met-vars is required: the checkpoint adapts to the meteorology it will condition on."
            )
        df = _prep_chronos(
            _load_table(input), cfg.get("date_col") or "date", [target, *met], "finetune"
        )
        est, mode, steps = (
            _load_chronos(cfg, met, "finetune", default_model=FINETUNE_MODEL),
            cfg.get("mode") or "lora",
            int(cfg.get("num_steps") or 1000),
        )
        with tempfile.TemporaryDirectory(prefix="normet-finetune-") as scratch:
            est.finetune(
                df,
                target,
                mode=mode,
                model_name=est.model_name,
                num_steps=steps,
                batch_size=int(cfg.get("batch_size") or 32),
                learning_rate=cfg.get("learning_rate"),
                output_dir=scratch,
                **({"seed": int(cfg["seed"])} if cfg.get("seed") is not None else {}),
            ).save(cfg["out_path"])
        click.echo(
            f"[finetune] wrote {cfg['out_path']} ({mode}, {steps} steps); read it back with --model-path"
        )

    @_cmd(
        "icn-decompose",
        "--target~ --met-vars~ --date-col",
        OPT_CHRONOS,
        "--estimate:ch=level|paired --groups --attribution:ch=sequential|shapley --n-permutations:int --interactions:flag --include-diagnostics:flag --seed:int --interactions-out:out",
        OPT_OUT_CFG,
    )
    def icn_decompose_cmd(input: Path, **opts: Any) -> None:
        from ..foundation import ICNDesign, add_calendar_covariates, icn_decompose

        cfg = _cfg_from_opts(opts)
        target = _require_option(cfg, "target", "--target")
        if not (met := _split_csv(cfg.get("met_vars"))):
            raise click.UsageError("--met-vars is required.")
        df = _prep_chronos(
            _load_table(input), cfg.get("date_col") or "date", [target, *met], "icn-decompose"
        )
        est = _load_chronos(cfg, met, "icn-decompose")
        bh = int(cfg["prediction_length"]) if cfg.get("prediction_length") is not None else None
        dkw = {
            "context_length": est.context_length,
            "seed": _cfg_int(cfg, "seed", 0),
            **({"block_h": bh, "stride": max(1, bh // 2)} if bh is not None else {}),
        }
        res = icn_decompose(
            est,
            add_calendar_covariates(df),
            target,
            design=ICNDesign.v1(**dkw),
            met_features=met,
            groups=_parse_groups(cfg.get("groups")),
            attribution=cfg.get("attribution"),
            n_permutations=cfg.get("n_permutations"),
            estimate=cfg.get("estimate") or "level",
            include_diagnostics=bool(cfg.get("include_diagnostics")),
            return_interactions=bool(cfg.get("interactions")),
        )
        out_p = Path(cfg["out_path"])
        if cfg.get("interactions"):
            _save_interaction_outputs(
                res, out_p, cfg.get("interactions_out"), "icn-decompose", click
            )
        else:
            _save_table(res.reset_index(), out_p)
            click.echo(f"[icn-decompose] wrote {out_p}")

    @_cmd(
        "shapley-interactions",
        "--target~ --covariates~ --backend --n-samples:int --groups --seed:int --decomposition-out:out",
        OPT_OUT_CFG,
    )
    def shapley_interactions_cmd(input: Path, **opts: Any) -> None:
        from .. import shapley_interactions

        cfg = _cfg_from_opts(opts)
        res = shapley_interactions(
            _load_table(input),
            target=_require_option(cfg, "target", "--target"),
            covariates=_split_csv(cfg.get("covariates")),
            backend=cfg.get("backend") or "flaml",
            n_samples=int(cfg["n_samples"]) if cfg.get("n_samples") is not None else None,
            groups=_parse_groups(cfg.get("groups")),
            seed=_cfg_int(cfg, "seed", _SEED),
            verbose=True,
        )
        _save_table(res.summary, Path(cfg["out_path"]))
        if cfg.get("decomposition_out"):
            _save_table(res.decomposition.reset_index(), Path(cfg["decomposition_out"]))
        std_p, mean_p = _write_interaction_matrices(res, Path(cfg["out_path"]))
        click.echo(
            f"[shapley-interactions] wrote {cfg['out_path']}\n[shapley-interactions] matrices -> {std_p}, {mean_p}"
        )

    # ---- benchmark, world-benchmark, screen-aq, lag, figure ----
    @_cmd(
        "benchmark",
        "--family:ch=F1_additive|F2_multiplicative|F3_titration|F4_nonstationary|F5_transport|F6_interaction_dial --interaction-lambda:float --floor-clip-quantile:float --n-days:int --freq --start-date --event-start-day:int --event-duration-days:int --event-duration-hours:int --event-reduction-pct:float --null-control:flag=0 --met-memory-hours:float --missing-frac:float --missing-block-hours:int --nonstationary-weather-drift:float --trend-pct-per-year:float --noise-sd:float --seed:int --evaluate@evaluate_path:ex --col --shuffle-control:flag",
        OPT_OUT_DIR,
        OPT_CFG,
        arg=None,
    )
    def benchmark_cmd(**opts: Any) -> None:
        from ..eval.benchmarks import evaluate_benchmark, make_synthetic_benchmark

        cfg = _cfg_from_opts(opts)
        bench = make_synthetic_benchmark(
            cfg.get("family") or "F1_additive",
            n_days=_cfg_int(cfg, "n_days", 180),
            freq=cfg.get("freq") or "h",
            start_date=cfg.get("start_date") or "2023-01-01",
            event_start_day=cfg.get("event_start_day"),
            event_duration_days=cfg.get("event_duration_days"),
            event_duration_hours=cfg.get("event_duration_hours"),
            event_reduction_pct=_cfg_float(cfg, "event_reduction_pct", -30.0),
            null_control=bool(cfg.get("null_control")),
            met_memory_hours=_cfg_float(cfg, "met_memory_hours", 0.0),
            missing_frac=_cfg_float(cfg, "missing_frac", 0.0),
            missing_block_hours=_cfg_int(cfg, "missing_block_hours", 12),
            nonstationary_weather_drift=_cfg_float(cfg, "nonstationary_weather_drift", 0.0),
            trend_pct_per_year=_cfg_float(cfg, "trend_pct_per_year", -5.0),
            noise_sd=_cfg_float(cfg, "noise_sd", 1.5),
            interaction_lambda=_cfg_float(cfg, "interaction_lambda", 0.5),
            floor_clip_quantile=_cfg_float(cfg, "floor_clip_quantile", 0.0),
            seed=_cfg_int(cfg, "seed", 42),
        )
        out_dir = Path(cfg["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        for frame, fn in ((bench.df, "benchmark.csv"), (bench.truth, "truth.csv")):
            f = frame.reset_index()
            _save_table(
                f if "date" in f.columns else f.rename(columns={f.columns[0]: "date"}), out_dir / fn
            )
        _write_json(out_dir / "metadata.json", bench.metadata)
        click.echo(f"[benchmark] wrote {out_dir / 'benchmark.csv'} (family {bench.family})")
        if cfg.get("evaluate_path"):
            _write_json(
                out_dir / "scores.json",
                evaluate_benchmark(
                    bench,
                    _load_table(Path(cfg["evaluate_path"])),
                    col=cfg.get("col") or "normalised",
                    shuffle_control=bool(cfg.get("shuffle_control")),
                    seed=_cfg_int(cfg, "seed", 42),
                ),
            )
            click.echo(f"[benchmark] scores → {out_dir / 'scores.json'}")

    @_cmd(
        "world-benchmark",
        "--families --methods --n-days:int --n-samples:int --noise-sd:float --seed:int --normalise-method --sweep:flag=0 --lambdas --floor-clip-quantile:float",
        OPT_OUT,
        "--summary@summary_path:out",
        OPT_CFG,
        arg=None,
    )
    def world_benchmark_cmd(**opts: Any) -> None:
        from ..utils._config import DEFAULT_SEED
        from ..world_model.benchmarks import benchmark_interaction_sweep, benchmark_world_models

        cfg = _cfg_from_opts(opts)
        methods = _split_csv(cfg.get("methods")) or ["raw_linear", "log1p_linear", "separable_wm"]
        if unk := [
            m
            for m in methods
            if m
            not in {
                "raw_linear",
                "log1p_linear",
                "raw_gam",
                "log1p_gam",
                "separable_wm",
                "torch_wm",
            }
        ]:
            raise click.BadParameter(f"unknown method(s): {', '.join(unk)}")
        kw: dict[str, Any] = {
            "methods": methods,
            "n_days": _cfg_int(cfg, "n_days", 45),
            "n_samples": _cfg_int(cfg, "n_samples", 80),
            "seed": _cfg_int(cfg, "seed", DEFAULT_SEED),
            "normalise_method": cfg.get("normalise_method") or "auto",
        }
        sweep = bool(cfg.get("sweep"))
        if sweep:
            frame, gcol = (
                benchmark_interaction_sweep(
                    lambdas=[
                        float(v)
                        for v in (
                            _split_csv(cfg.get("lambdas")) or ["0", "0.25", "0.5", "0.75", "1"]
                        )
                    ],
                    floor_clip_quantile=_cfg_float(cfg, "floor_clip_quantile", 0.0),
                    **kw,
                ),
                "interaction_lambda",
            )
        else:
            frame, gcol = (
                benchmark_world_models(
                    families=_split_csv(cfg.get("families"))
                    or [
                        "F1_additive",
                        "F2_multiplicative",
                        "F3_titration",
                        "F4_nonstationary",
                        "F5_transport",
                        "F6_interaction_dial",
                    ],
                    noise_sd=_cfg_float(cfg, "noise_sd", 1.2),
                    **kw,
                ),
                "family",
            )
        out_p = Path(cfg["out_path"])
        _save_table(frame, out_p)
        best = [
            {
                "group": str(k),
                "family": str(r["family"]),
                "method": str(r["method"]),
                "nrmse_pct": _finite_or_none(float(r["nrmse_pct"])),
                "event_recovery_pct": _finite_or_none(float(r["event_recovery_pct"])),
            }
            for k, g in frame.groupby(gcol)
            for r in [g.loc[pd.to_numeric(g["nrmse_pct"], errors="coerce").idxmin()]]
        ]
        _write_json(
            Path(cfg["summary_path"]) if cfg.get("summary_path") else out_p.with_suffix(".json"),
            {
                "sweep": sweep,
                "rows": int(len(frame)),
                "families": [str(v) for v in frame["family"].unique()],
                "methods": methods,
                "n_days": kw["n_days"],
                "n_samples": kw["n_samples"],
                "seed": kw["seed"],
                "best": best,
            },
        )
        click.echo(f"[world-benchmark] {len(frame)} rows -> {out_p}")
        for it in best:
            nr = "—" if it["nrmse_pct"] is None else f"{it['nrmse_pct']:.2f}"
            rc = "—" if it["event_recovery_pct"] is None else f"{it['event_recovery_pct']:.1f}"
            click.echo(f"  {it['group']}: {it['method']} (NRMSE {nr} %, event recovery {rc} %)")

    @_cmd(
        "screen-aq",
        "--target! --date-col --min-value:float --max-value:float --negative-action:ch=nan|clip|drop|keep --flatline-window:int --no-flatline:flag=0 --bounds --met-bounds:flag=0 --iqr-multiplier:float --group-col",
        OPT_OUT_DIR,
    )
    def screen_aq_cmd(**opts: Any) -> None:
        from ..utils.featureeng import DEFAULT_MET_BOUNDS, screen_aq_data

        cfg = _merge_cli_over_yaml({}, opts)
        df, dc = _load_table(Path(cfg["input"])), cfg.get("date_col") or "date"
        if dc in df.columns:
            df[dc] = pd.to_datetime(df[dc])
        bounds: dict[str, tuple[float | None, float | None]] = (
            dict(DEFAULT_MET_BOUNDS) if cfg.get("met_bounds") else {}
        )
        if cfg.get("bounds"):
            if not isinstance(extra := json.loads(str(cfg["bounds"])), dict):
                raise click.BadParameter("--bounds must be a JSON object")
            bounds.update({str(k): (v[0], v[1]) for k, v in extra.items()})
        cleaned, flags = screen_aq_data(
            df,
            cfg["target"],
            date_col=dc,
            min_value=_cfg_float(cfg, "min_value", 0.0),
            max_value=None if cfg.get("max_value") is None else float(cfg["max_value"]),
            negative_action=cfg.get("negative_action") or "nan",
            flatline_window=None if cfg.get("no_flatline") else _cfg_int(cfg, "flatline_window", 6),
            bounds=bounds or None,
            iqr_multiplier=None
            if cfg.get("iqr_multiplier") is None
            else float(cfg["iqr_multiplier"]),
            group_col=cfg.get("group_col"),
            return_flags=True,
        )
        out_dir = Path(cfg["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        _save_table(cleaned, out_dir / "cleaned.csv")
        _save_table(flags, out_dir / "flags.csv")
        counts = {str(c): int(flags[c].sum()) for c in flags.columns}
        _write_json(
            out_dir / "summary.json",
            {
                "target": cfg["target"],
                "n_rows": int(len(df)),
                "n_clean": int(len(cleaned)),
                "counts": counts,
                "negative_action": cfg.get("negative_action") or "nan",
            },
        )
        click.echo(
            f"[screen-aq] {counts.get('flag_any', 0)} flagged rows of {len(cleaned)}; wrote {out_dir}"
        )

    @_cmd(
        "lag",
        "--target! --driver --max-lag:int --date-col --prewhiten/--no-prewhiten=1 --max-ar:int --alpha:float --freq",
        OPT_OUT_DIR,
    )
    def lag_cmd(**opts: Any) -> None:
        from ..utils.featureeng import analyze_lag

        cfg = _merge_cli_over_yaml({}, opts)
        df, dc = _load_table(Path(cfg["input"])), cfg.get("date_col") or "date"
        if dc in df.columns:
            df[dc] = pd.to_datetime(df[dc])
        res = analyze_lag(
            df,
            cfg["target"],
            cfg.get("driver") or None,
            max_lag=_cfg_int(cfg, "max_lag", 48),
            date_col=dc,
            prewhiten=bool(cfg.get("prewhiten", True)),
            max_ar=_cfg_int(cfg, "max_ar", 24),
            alpha=_cfg_float(cfg, "alpha", 0.05),
            freq=cfg.get("freq") or None,
        )
        out_dir = Path(cfg["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        for frame, fn in (
            (res.acf, "acf.csv"),
            (res.pacf, "pacf.csv"),
            *([(res.ccf, "ccf.csv")] if res.ccf is not None else []),
        ):
            _save_table(frame, out_dir / fn)
        _write_json(
            out_dir / "summary.json",
            {
                k: getattr(res, k)
                for k in (
                    "target",
                    "driver",
                    "n",
                    "alpha",
                    "band",
                    "target_ar_lags",
                    "driver_lags",
                    "peak_lag",
                    "prewhitened",
                )
            },
        )
        click.echo(
            f"[lag] {res.target}: {len(res.target_ar_lags)} suggested AR lag(s){f', driver {res.driver} leads at lag {res.peak_lag}' if res.driver is not None else ''}; wrote {out_dir}"
        )

    @_cmd(
        "figure",
        "--kind:ch=normalise|decomposition|imputation|clusters|embedding|attention|pdp|chronos-pdp|scm|honest-did|receptor-grid|footprints|world-rollout|separability-landscape|shapley|scm-event-study|scm-placebo|scm-uncertainty|anomalies|polar|roses|cycles|series=normalise --summary@summary_path:ex --labels@labels_path:ex --time@time_path:ex --tsv@tsv_path:ex --show-tsv:flag=0 --cutoff --method@did_method:ch=relative_magnitude|level_magnitude|smoothness --ci-level:float --breakdown-m:float --grid-method:ch=wcwt|wpscf --grid-res:float --receptor-lat:float --receptor-lon:float --n-matched:int --region-file@region_files:multi_ex --contributions@contributions_path:ex --rolling@rolling_path:ex --r2:float --rmse:float --model@model_path:ex --species --gammas --stat:ch=std|mean --std-matrix@std_matrix_path:ex --mean-matrix@mean_matrix_path:ex --band@band_path:ex --score@score_path:ex --events@events_path:ex --value-col --wd-col --ws-col --statistic --columns --cycles --ci-low --ci-high --resample --threshold:float --panel-letters:ch=none|a|(a)|A|(A)=none --panel-start=a --panel-bold/--panel-plain=1 --panel-size:float=8.0 --preset:ch=elsevier|nature|copernicus|acs=elsevier --width-mm:float --height-mm:float --titles/--no-titles --formulas/--no-formulas=1",
        opt(
            "--legend-loc",
            "legend_loc",
            type=CH(["as-drawn", "best", "upper right", "upper left", "lower right", "lower left"]),
            default="as-drawn",
        ),
        "--legend-columns:int=0 --legend-size:float --legend-frame/--no-legend-frame --line-width:float --marker-size:float --tick-size:float --tick-rotation:float --colorbar-width-mm:float --colorbar-height-mm:float --colorbar-loc:ch=as-drawn|right|left|top|bottom=as-drawn --format@fmt:ch=pdf|png|svg|tiff=pdf --dpi:int --title",
        OPT_OUT,
    )
    def figure_cmd(**opts: Any) -> None:
        import matplotlib

        matplotlib.use("Agg", force=True)
        from ..viz.figstyle import (
            PRESETS,
            colorbar_side,
            colorbar_size,
            label_panels,
            preflight,
            restyle,
            save_for_print,
            to_print,
        )

        cfg = _merge_cli_over_yaml({}, opts)
        df = _load_table(Path(cfg["input"]))
        if "date" in df.columns:
            df = df.assign(date=pd.to_datetime(df["date"])).set_index("date")
        ps = str(cfg.get("panel_start") or "a")
        if len(ps) != 1 or not ps.isalpha():
            raise click.UsageError(
                "--panel-start takes one letter (a figure that is panels c and d starts at c)"
            )
        fig, preset = _render_figure(df, cfg, click), PRESETS[cfg["preset"]]
        cbloc = cfg.get("colorbar_loc")
        colorbar_side(fig, None if cbloc in (None, "as-drawn") else cbloc)
        undo = to_print(
            fig,
            preset,
            width=cfg.get("width_mm"),
            height=cfg.get("height_mm"),
            formulas=bool(cfg.get("formulas", True)),
            title=bool(cfg.get("title")) if cfg.get("titles") is None else bool(cfg["titles"]),
        )
        try:
            if (style := str(cfg.get("panel_letters") or "none")) != "none":
                label_panels(
                    fig,
                    style,
                    bold=bool(cfg.get("panel_bold", True)),
                    size=float(cfg.get("panel_size") or 8.0),
                    start=ps,
                )
            lloc = cfg.get("legend_loc")
            restyle(
                fig,
                legend_loc=None if lloc in (None, "as-drawn") else lloc,
                legend_columns=int(cfg.get("legend_columns") or 0) or None,
                legend_size=cfg.get("legend_size"),
                legend_frame=cfg.get("legend_frame"),
                line_width=cfg.get("line_width"),
                marker_size=cfg.get("marker_size"),
                tick_size=cfg.get("tick_size"),
                tick_rotation=cfg.get("tick_rotation"),
            )
            colorbar_size(fig, cfg.get("colorbar_width_mm"), cfg.get("colorbar_height_mm"))
            findings, out_p = preflight(fig, preset), Path(cfg["out_path"])
            out_p.parent.mkdir(parents=True, exist_ok=True)
            save_for_print(fig, out_p, preset, fmt=cfg["fmt"], dpi=cfg.get("dpi"))
        finally:
            undo()
        for fnd in findings:
            if not fnd.ok:
                click.echo(f"[figure] {fnd.about}: {fnd.said}")
        click.echo(f"[figure] wrote {out_p} for {preset.name}")

    # ---- transport ----
    @_cmd(
        "invert-footprints",
        "--footprint@footprints:multi --series@series_path!:ex --date-col --unit-col --value-col --region-cols --spatial-alpha:float --spatial-scale-km:float --n-bootstrap:int --seed:int",
        OPT_OUT_DIR,
        arg=None,
    )
    def invert_footprints_cmd(**opts: Any) -> None:
        from .. import invert_multisite_footprints

        cfg = _merge_cli_over_yaml({}, opts)
        if not cfg.get("footprints"):
            raise click.UsageError("give at least one --footprint SITE=PATH")
        fps: dict[str, pd.DataFrame] = {}
        for spec in cfg["footprints"]:
            if "=" not in spec:
                raise click.BadParameter(f"--footprint must be SITE=PATH, got {spec!r}")
            s, p = spec.split("=", 1)
            fps[s.strip()] = _load_table(Path(p.strip()))
        series, dc = _load_table(Path(cfg["series_path"])), cfg.get("date_col") or "date"
        if dc in series.columns:
            series[dc] = pd.to_datetime(series[dc])
        uc = cfg.get("unit_col")
        s_by_site: dict[str, Any] = (
            {str(s): g for s, g in series.groupby(uc)}
            if (uc and uc in series.columns)
            else {
                s: (series.set_index(dc) if dc in series.columns else series)[s]
                for s in fps
                if s in (series.set_index(dc) if dc in series.columns else series).columns
            }
        )
        if not s_by_site:
            raise click.UsageError(
                "no site matched the series table: pass --unit-col or name columns after --footprint keys"
            )
        res = invert_multisite_footprints(
            fps,
            s_by_site,
            value_col=cfg.get("value_col"),
            date_col=dc,
            region_cols=_split_csv(cfg.get("region_cols")),
            spatial_alpha=_cfg_float(cfg, "spatial_alpha", 0.0),
            spatial_scale_km=_cfg_float(cfg, "spatial_scale_km", 100.0),
            n_bootstrap=_cfg_int(cfg, "n_bootstrap", 200),
            seed=_cfg_int(cfg, "seed", _SEED),
        )
        out_dir = Path(cfg["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        for fr, fn in (
            (res.regions, "regions.csv"),
            (res.site_metrics, "site_metrics.csv"),
            (res.contributions, "contributions.csv"),
        ):
            _save_table(fr, out_dir / fn)
        _write_json(
            out_dir / "summary.json",
            {
                k: getattr(res, k)
                for k in ("alpha", "spatial_alpha", "r2", "rmse", "n_obs", "intercepts")
            },
        )
        click.echo(f"[invert-footprints] wrote {out_dir}")

    @_cmd(
        "invert-source",
        "--series@series_path!:ex --date-col --value-col --region-cols --alpha --signed:flag=0 --n-bootstrap:int --block-length:int --seed:int --window-days:float --step-days:float --min-window-obs:int",
        OPT_OUT_DIR,
        OPT_CFG,
        arg="matrix",
    )
    def invert_source_cmd(**opts: Any) -> None:
        from ..analysis.transport import invert_source_footprints

        cfg = _cfg_from_opts(opts)
        kw = {
            "value_col": cfg.get("value_col") or None,
            "date_col": cfg.get("date_col") or "date",
            "region_cols": _split_csv(cfg.get("region_cols")),
            "alpha": _source_alpha(cfg.get("alpha")),
            "non_negative": not bool(cfg.get("signed")),
            **{
                k: cfg[k]
                for k in (
                    "n_bootstrap",
                    "block_length",
                    "seed",
                    "window_days",
                    "step_days",
                    "min_window_obs",
                )
                if cfg.get(k) is not None
            },
        }
        series = _load_table(Path(cfg["series_path"]))
        if kw["date_col"] in series.columns:
            series[kw["date_col"]] = pd.to_datetime(series[kw["date_col"]])
        res = invert_source_footprints(_load_table(Path(cfg["matrix"])), series, **kw)
        out_dir = Path(cfg["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        regions = res.regions.sort_values("mean_contribution", ascending=False)
        _save_table(regions, out_dir / "regions.csv")
        _save_table(res.contributions, out_dir / "contributions.csv")
        if res.rolling_beta is not None:
            _save_table(res.rolling_beta, out_dir / "rolling_beta.csv")
        top = regions.iloc[0] if len(regions) else None
        _write_json(
            out_dir / "summary.json",
            {
                "intercept": _finite_or_none(res.intercept),
                "alpha": _finite_or_none(res.alpha),
                "r2": _finite_or_none(res.r2),
                "rmse": _finite_or_none(res.rmse),
                "n_obs": res.n_obs,
                "n_regions": int(len(res.regions)),
                "top_region": None if top is None else str(top["region"]),
                "top_share_of_transport": None
                if top is None
                else _finite_or_none(top["share_of_transport"]),
                "window_days": cfg.get("window_days"),
                "step_days": cfg.get("step_days"),
            },
        )
        click.echo(
            f"[invert-source] {len(res.regions)} regions, R2={res.r2:.3f}, RMSE={res.rmse:.2f} (n={res.n_obs}) -> {out_dir}"
        )

    @_cmd(
        "cluster-trajectories",
        "--tdumps! --min-hours:float --site --n-clusters:int --max-clusters:int --n-points:int --z-scale:float --metric:ch=euclidean|angle --backend:ch=python|rust --series@series_path:ex --value-col --date-col --tolerance",
        OPT_OUT_DIR,
        arg=None,
    )
    def cluster_trajectories_cmd(**opts: Any) -> None:
        from ..analysis.transport import cluster_trajectories
        from ..io.trajectory import read_trajectory_endpoints

        cfg = _merge_cli_over_yaml({}, opts)
        ep = read_trajectory_endpoints(
            cfg["tdumps"],
            min_hours=None if cfg.get("min_hours") is None else float(cfg["min_hours"]),
            site=cfg.get("site"),
        )
        if ep.empty:
            raise click.ClickException(f"no trajectories read from {cfg['tdumps']!r}")
        series, dc = None, cfg.get("date_col") or "date"
        if cfg.get("series_path"):
            series = _load_table(Path(cfg["series_path"]))
            if dc in series.columns:
                series[dc] = pd.to_datetime(series[dc])
        res = cluster_trajectories(
            ep,
            n_clusters=None if cfg.get("n_clusters") is None else int(cfg["n_clusters"]),
            max_clusters=_cfg_int(cfg, "max_clusters", 8),
            n_points=None if cfg.get("n_points") is None else int(cfg["n_points"]),
            z_scale=_cfg_float(cfg, "z_scale", 0.0),
            metric=cfg.get("metric") or "euclidean",
            backend=cfg.get("backend") or "python",
            series=series,
            value_col=cfg.get("value_col"),
            date_col=dc,
            tolerance=None if cfg.get("tolerance") is None else pd.Timedelta(cfg["tolerance"]),
        )
        out_dir = Path(cfg["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        for fr, fn in (
            (res.labels.rename_axis("date").reset_index(), "cluster_labels.csv"),
            (res.centroids, "cluster_centroids.csv"),
            (res.summary, "cluster_summary.csv"),
            (res.tsv, "cluster_tsv.csv"),
        ):
            _save_table(fr, out_dir / fn)
        click.echo(
            f"[cluster-trajectories] {int(res.summary['n_trajectories'].sum())} trajectories in {res.n_clusters} cluster(s); wrote {out_dir}"
        )

    @_cmd(
        "footprint-matrix",
        "--tdumps! --region-file!:ex --min-hours:float --no-blh-coupled:flag=0 --blh-factor:float --decay-hours:float --scavenging-coeff:float",
        OPT_OUT_CFG,
        arg=None,
    )
    def footprint_matrix_cmd(**opts: Any) -> None:
        from ..analysis.transport import build_footprint_matrix
        from ..io.trajectory import load_source_regions, read_trajectory_endpoints

        cfg = _cfg_from_opts(opts)
        ep = read_trajectory_endpoints(
            cfg["tdumps"],
            min_hours=None if cfg.get("min_hours") is None else float(cfg["min_hours"]),
        )
        if ep.empty:
            raise click.ClickException(f"no trajectories read from {cfg['tdumps']!r}")
        mat = build_footprint_matrix(
            ep,
            load_source_regions(Path(cfg["region_file"])),
            blh_coupled=not bool(cfg.get("no_blh_coupled")),
            **{
                k: cfg[k]
                for k in ("blh_factor", "decay_hours", "scavenging_coeff")
                if cfg.get(k) is not None
            },
        )
        _save_table(mat.reset_index(), Path(cfg["out_path"]))
        click.echo(
            f"[footprint-matrix] {len(mat)} times x {len(mat.columns)} regions -> {cfg['out_path']}"
        )

    # ---- chemistry & causal-physics ----
    @_cmd(
        "normalise-ox",
        "--o3-col=O3 --no2-col=NO2 --no-col=NO --covariates~ --resample-vars~ --unit:ch=ug_m3|ppb",
        CHEM_TAIL,
        "--ox-out:out --nox-out:out",
        OPT_OUT_CFG,
    )
    def normalise_ox_cmd(input: Path, **opts: Any) -> None:
        from .. import normalise_ox_invariant

        cfg = _cfg_from_opts(opts)
        no_raw = cfg.get("no_col")
        res = normalise_ox_invariant(
            _load_table(input),
            o3_col=cfg.get("o3_col") or "O3",
            no2_col=cfg.get("no2_col") or "NO2",
            no_col=None if str(no_raw or "").strip().lower() in ("", "none") else str(no_raw),
            covariates=_split_csv(cfg.get("covariates")) or [],
            variables_resample=_split_csv(cfg.get("resample_vars")),
            unit=cfg.get("unit") or "ug_m3",
            method=cfg.get("method") or "dml",
            backend=cfg.get("backend") or "lightgbm",
            model_config=_parse_model_config(cfg.get("model_config")),
            cutoff_days=_cfg_float(cfg, "cutoff_days", 30.0),
            n_splits=_cfg_int(cfg, "n_splits", 5),
            n_samples=_cfg_int(cfg, "n_samples", 300),
            log_transform=bool(cfg.get("log_transform")),
            use_paired=not bool(cfg.get("unpaired")),
            seed=_cfg_int(cfg, "seed", _SEED),
            verbose=True,
        )
        sp = res.species.copy()
        for src_c, dst_c in (("O3_observed", "observed"), ("O3_normalised", "normalised")):
            if src_c in sp.columns and dst_c not in sp.columns:
                sp[dst_c] = sp[src_c]
        _save_table(sp.reset_index(), Path(cfg["out_path"]))
        for k, fr in (("ox_out", res.ox_result), ("nox_out", res.nox_result)):
            if cfg.get(k):
                _save_table(fr.reset_index(), Path(cfg[k]))
        click.echo(
            f"[normalise-ox] wrote {cfg['out_path']} (max conservation error {res.conservation_max_err:.3g} mol m^-3)"
        )

    @_cmd(
        "normalise-regime",
        "--target~ --precursors~ --covariates~ --resample-vars~",
        CHEM_TAIL,
        "--precursors-out:out",
        OPT_OUT_CFG,
    )
    def normalise_regime_cmd(input: Path, **opts: Any) -> None:
        from .. import normalise_regime_conditioned

        cfg = _cfg_from_opts(opts)
        target = _require_option(cfg, "target", "--target")
        if not (precursors := _split_csv(cfg.get("precursors"))):
            raise click.UsageError(
                "--precursors is required (the primary tracers defining regime)."
            )
        res = normalise_regime_conditioned(
            _load_table(input),
            target,
            precursors,
            covariates=_split_csv(cfg.get("covariates")) or [],
            variables_resample=_split_csv(cfg.get("resample_vars")),
            method=cfg.get("method") or "dml",
            backend=cfg.get("backend") or "lightgbm",
            model_config=_parse_model_config(cfg.get("model_config")),
            cutoff_days=_cfg_float(cfg, "cutoff_days", 30.0),
            n_splits=_cfg_int(cfg, "n_splits", 5),
            n_samples=_cfg_int(cfg, "n_samples", 300),
            log_transform=bool(cfg.get("log_transform")),
            use_paired=not bool(cfg.get("unpaired")),
            seed=_cfg_int(cfg, "seed", _SEED),
            verbose=True,
        )
        _save_table(res.normalised.reset_index(), Path(cfg["out_path"]))
        if cfg.get("precursors_out"):
            _save_table(res.precursors.reset_index(), Path(cfg["precursors_out"]))
        click.echo(f"[normalise-regime] wrote {cfg['out_path']}")

    @_cmd(
        "normalise-path",
        "--target~ --dispersion-vars~ --thermal-vars~ --activity-vars --method:ch=standard|crossfit|dml --backend --model-config --conditional-k:int --stratify-by --n-samples:int --log-transform:flag --back-transform:ch=arithmetic|geometric|smearing --paired:flag --no-full-reference:flag --decouple-direct-thermal:flag --temp-col --heating-base@heating_base_c:float --include-warm-kink:flag --cooling-base@cooling_base_c:float --smooth-degree:ch=1|2 --cutoff-days:float --n-splits:int --seed:int --summary-out:out",
        OPT_OUT_CFG,
    )
    def normalise_path_cmd(input: Path, **opts: Any) -> None:
        from .. import normalise_path_conditional

        cfg = _cfg_from_opts(opts)
        target = _require_option(cfg, "target", "--target")
        disp, therm = _split_csv(cfg.get("dispersion_vars")), _split_csv(cfg.get("thermal_vars"))
        if not disp:
            raise click.UsageError("--dispersion-vars is required.")
        if not therm:
            raise click.UsageError("--thermal-vars is required.")
        res = normalise_path_conditional(
            _load_table(input),
            target=target,
            dispersion_vars=disp,
            thermal_vars=therm,
            activity_vars=_split_csv(cfg.get("activity_vars")),
            method=cfg.get("method") or "standard",
            backend=cfg.get("backend") or "lightgbm",
            model_config=_parse_model_config(cfg.get("model_config")),
            conditional_k=int(cfg["conditional_k"])
            if cfg.get("conditional_k") is not None
            else None,
            stratify_by=_split_csv(cfg.get("stratify_by")),
            n_samples=_cfg_int(cfg, "n_samples", 200),
            log_transform=bool(cfg.get("log_transform")),
            back_transform=cfg.get("back_transform") or "arithmetic",
            paired=bool(cfg.get("paired")),
            compute_full_reference=not bool(cfg.get("no_full_reference")),
            decouple_direct_thermal=bool(cfg.get("decouple_direct_thermal")),
            temp_col=cfg.get("temp_col") or None,
            heating_base_c=float(cfg["heating_base_c"])
            if cfg.get("heating_base_c") is not None
            else None,
            include_warm_kink=bool(cfg.get("include_warm_kink")),
            cooling_base_c=_cfg_float(cfg, "cooling_base_c", 24.0),
            smooth_degree=_cfg_int(cfg, "smooth_degree", 1),
            cutoff_days=_cfg_float(cfg, "cutoff_days", 30.0),
            n_splits=_cfg_int(cfg, "n_splits", 5),
            seed=_cfg_int(cfg, "seed", _SEED),
        )
        _save_table(res.df.reset_index(), Path(cfg["out_path"]))
        if cfg.get("summary_out"):
            _write_text(Path(cfg["summary_out"]), res.summary() + "\n")
        click.echo(f"[normalise-path] wrote {cfg['out_path']}\n{res.summary()}")

    @_cmd(
        "normalise-tracer",
        "--target~ --tracer@tracer_col~ --target-bg --tracer-bg --bg-quantile:float --bg-window-days:float --min-tracer-excess:float --reference-excess --chem-vars --dispersion-vars",
        OPT_OUT_CFG,
    )
    def normalise_tracer_cmd(input: Path, **opts: Any) -> None:
        from .. import normalise_tracer_ratio

        cfg = _cfg_from_opts(opts)

        def _pbg(v: Any) -> float | str:
            s = str(v).strip() if v is not None else ""
            return (
                "quantile" if not s else (s if s in ("quantile", "rolling_quantile") else float(s))
            )

        rs = (
            str(cfg.get("reference_excess")).strip()
            if cfg.get("reference_excess") is not None
            else ""
        )
        ref: float | str = rs if rs in ("median", "mean") else (float(rs) if rs else "median")
        res = normalise_tracer_ratio(
            _load_table(input),
            target=_require_option(cfg, "target", "--target"),
            tracer_col=_require_option(cfg, "tracer_col", "--tracer"),
            target_bg=_pbg(cfg.get("target_bg")),
            tracer_bg=_pbg(cfg.get("tracer_bg")),
            bg_quantile=_cfg_float(cfg, "bg_quantile", 0.05),
            bg_window_days=_cfg_float(cfg, "bg_window_days", 30.0),
            min_tracer_excess=float(cfg["min_tracer_excess"])
            if cfg.get("min_tracer_excess") is not None
            else None,
            reference_tracer_excess=ref,
            chem_vars=_split_csv(cfg.get("chem_vars")),
            dispersion_vars=_split_csv(cfg.get("dispersion_vars")),
        )
        _save_table(res.df.reset_index(), Path(cfg["out_path"]))
        click.echo(f"[normalise-tracer] wrote {cfg['out_path']}\n{res.summary()}")

    @_cmd(
        "audit-mediation",
        "--target~ --temp-col --dispersion-vars --heating-base:float --include-warm-kink:flag --cooling-base:float --smooth-degree:ch=1|2 --log-transform:flag --raw-scale:flag --switch-dates --rdd-window-days:float --json-out:out",
        OPT_OUT_CFG,
    )
    def audit_mediation_cmd(input: Path, **opts: Any) -> None:
        from .. import audit_thermal_mediation

        cfg = _cfg_from_opts(opts)
        res = audit_thermal_mediation(
            _load_table(input),
            target=_require_option(cfg, "target", "--target"),
            temp_col=cfg.get("temp_col") or "t2m",
            dispersion_vars=_split_csv(cfg.get("dispersion_vars")),
            heating_base_c=float(cfg["heating_base"])
            if cfg.get("heating_base") is not None
            else None,
            include_warm_kink=bool(cfg.get("include_warm_kink")),
            cooling_base_c=_cfg_float(cfg, "cooling_base", 24.0),
            smooth_degree=int(cfg["smooth_degree"])
            if cfg.get("smooth_degree") is not None
            else None,
            log_transform=(
                True if cfg.get("log_transform") else (False if cfg.get("raw_scale") else "auto")
            ),
            switch_dates=_split_csv(cfg.get("switch_dates")),
            rdd_window_days=_cfg_float(cfg, "rdd_window_days", 14.0),
        )
        _write_audit_output(res, cfg, "audit-mediation", click)

    @_cmd(
        "calibrate-met",
        "--met-col=blh --reference-col --reference-file:ex --conditioning-cols --model-type:ch=ridge|lightgbm=ridge --no-log-positive:flag=0 --replace:flag=0 --output-col --summary-out:out",
        OPT_OUT,
    )
    def calibrate_met_cmd(input: Path, **opts: Any) -> None:
        from .. import calibrate_met_errors

        res = calibrate_met_errors(
            _load_table(input),
            met_col=opts["met_col"],
            reference_col=opts["reference_col"],
            reference_df=_load_table(opts["reference_file"])
            if opts["reference_file"] is not None
            else None,
            conditioning_cols=_split_csv(opts["conditioning_cols"]),
            log_positive=not opts["no_log_positive"],
            model_type=opts["model_type"],
            output_col=opts["output_col"],
            replace=opts["replace"],
        )
        _save_table(res.df, opts["out_path"])
        if opts["summary_out"] is not None:
            _write_json(opts["summary_out"], res.to_dict(), newline=True)
        click.echo(f"[calibrate-met] wrote {opts['out_path']}\n{res.summary()}")

    @_cmd(
        "fuse-blh",
        "--blh-col=blh --proxy-cols --ws-col=ws --temp-col=t2m --model-type:ch=ridge|lightgbm=ridge --kalman-tau-hours:float=4.0 --day-noise-fraction:float=0.15 --night-noise-ratio:float --replace:flag=0 --output-col --summary-out:out",
        OPT_OUT,
    )
    def fuse_blh_cmd(input: Path, **opts: Any) -> None:
        from .. import fuse_latent_blh

        res = fuse_latent_blh(
            _load_table(input),
            blh_col=opts["blh_col"],
            proxy_cols=_split_csv(opts["proxy_cols"]),
            ws_col=opts["ws_col"],
            temp_col=opts["temp_col"],
            model_type=opts["model_type"],
            kalman_tau_hours=opts["kalman_tau_hours"],
            day_noise_fraction=opts["day_noise_fraction"],
            night_noise_ratio=opts["night_noise_ratio"],
            output_col=opts["output_col"],
            replace=opts["replace"],
        )
        _save_table(res.df, opts["out_path"])
        if opts["summary_out"] is not None:
            _write_json(opts["summary_out"], res.to_dict(), newline=True)
        click.echo(f"[fuse-blh] wrote {opts['out_path']}\n{res.summary()}")

    @_cmd(
        "simex-deweather",
        "--target~ --covariates~ --noise-sd --reanalysis-cols --noise-mode:ch=multiplicative|additive --diurnal-night-multiplier:float --error-autocorr:float --error-tau-hours:float --lambdas --n-sim:int --extrapolant:ch=quadratic|rational|linear --trend-estimator:ch=theil_sen|ols --method:ch=world_model|standard|dml --backend --n-samples:int --log-transform:flag --paired:flag --seed:int --curve-out:out --summary-out:out",
        OPT_OUT_CFG,
    )
    def simex_deweather_cmd(input: Path, **opts: Any) -> None:
        from .. import simex_deweather

        cfg = _cfg_from_opts(opts)

        def _jobj(raw: Any, flag: str) -> dict[str, Any] | None:
            if raw is None or isinstance(raw, dict):
                return raw
            if not (txt := str(raw).strip()):
                return None
            if not isinstance(parsed := json.loads(txt), dict):
                raise click.UsageError(f"{flag} must be a JSON object.")
            return parsed

        nmap, rmap, lraw = (
            _jobj(cfg.get("noise_sd"), "--noise-sd"),
            _jobj(cfg.get("reanalysis_cols"), "--reanalysis-cols"),
            _split_csv(cfg.get("lambdas")),
        )
        res = simex_deweather(
            _load_table(input),
            target=_require_option(cfg, "target", "--target"),
            covariates=_split_csv(_require_option(cfg, "covariates", "--covariates")) or [],
            noise_sd={k: float(v) for k, v in nmap.items()} if nmap else None,
            reanalysis_cols=rmap,
            noise_mode=cfg.get("noise_mode") or "multiplicative",
            diurnal_night_multiplier=_cfg_float(cfg, "diurnal_night_multiplier", 1.0),
            error_autocorr=_cfg_float(cfg, "error_autocorr", 0.0),
            error_tau_hours=float(cfg["error_tau_hours"])
            if cfg.get("error_tau_hours") is not None
            else None,
            lambdas=tuple(float(x) for x in lraw) if lraw else (0.0, 0.5, 1.0, 1.5, 2.0),
            n_sim=_cfg_int(cfg, "n_sim", 8),
            extrapolant=cfg.get("extrapolant") or "quadratic",
            trend_estimator=cfg.get("trend_estimator") or "theil_sen",
            method=cfg.get("method") or "world_model",
            backend=cfg.get("backend") or "lightgbm",
            n_samples=_cfg_int(cfg, "n_samples", 100),
            log_transform=bool(cfg.get("log_transform")),
            paired=bool(cfg.get("paired")),
            seed=_cfg_int(cfg, "seed", _SEED),
        )
        _save_table(res.df.reset_index(), Path(cfg["out_path"]))
        if cfg.get("curve_out"):
            _save_table(res.curve, Path(cfg["curve_out"]))
        if cfg.get("summary_out"):
            _write_json(Path(cfg["summary_out"]), res.to_dict(), newline=True)
        click.echo(f"[simex-deweather] wrote {cfg['out_path']}\n{res.summary()}")

    @_cmd(
        "audit-eiv",
        "--met@met_path:ex --normalised-col --observed-col --stability-proxies --blh-col --ws-col --temp-col --day-hours --night-hours --json-out:out",
        OPT_OUT_CFG,
    )
    def audit_eiv_cmd(input: Path, **opts: Any) -> None:
        from .. import audit_diurnal_eiv

        cfg = _cfg_from_opts(opts)
        dh, nh = _split_csv(cfg.get("day_hours")), _split_csv(cfg.get("night_hours"))
        res = audit_diurnal_eiv(
            _load_table(input),
            _load_table(Path(cfg["met_path"])) if cfg.get("met_path") else None,
            normalised_col=cfg.get("normalised_col") or "normalised",
            observed_col=cfg.get("observed_col") or "observed",
            stability_proxy_cols=_split_csv(cfg.get("stability_proxies")),
            blh_col=cfg.get("blh_col") or "blh",
            ws_col=cfg.get("ws_col") or "ws",
            temp_col=cfg.get("temp_col") or "t2m",
            day_hours=tuple(int(h) for h in dh) if dh else (13, 14, 15, 16),
            night_hours=tuple(int(h) for h in nh) if nh else (22, 23, 0, 1, 2, 3, 4, 5),
        )
        _write_audit_output(res, cfg, "audit-eiv", click)

    # ---- impute, backtest, calibration, events, met-features ----
    @_cmd(
        "impute",
        "--target~ --met-vars --date-col --direction:ch=bidirectional|forward|backward --max-gap:int --quantiles --calibrate:flag",
        OPT_CHRONOS,
        OPT_OUT_CFG,
    )
    def impute_cmd(input: Path, **opts: Any) -> None:
        from ..foundation import calibrate_quantiles

        cfg = _cfg_from_opts(opts)
        target, met, direction = (
            _require_option(cfg, "target", "--target"),
            _split_csv(cfg.get("met_vars")) or [],
            cfg.get("direction") or "bidirectional",
        )
        if direction not in ("bidirectional", "forward", "backward"):
            raise click.BadParameter(
                f"direction must be 'bidirectional', 'forward', or 'backward', got {direction!r}"
            )
        df_reg = _prep_chronos(
            _load_table(input), cfg.get("date_col") or "date", [target, *met], "impute"
        )
        qs = (
            tuple(float(x) for x in (_split_csv(cfg.get("quantiles")) or []))
            if cfg.get("quantiles")
            else (0.1, 0.5, 0.9)
        )
        est = _load_chronos(cfg, met, "impute")
        cal = (
            calibrate_quantiles(
                est, df_reg, target, df_reg.index[-1], quantiles=qs, covariates=met or None
            )
            if cfg.get("calibrate")
            else None
        )
        out = est.impute(
            df_reg,
            target,
            covariates=met,
            direction=direction,
            quantiles=qs,
            max_gap=int(cfg["max_gap"]) if cfg.get("max_gap") is not None else None,
            calibration=cal,
        )
        out.index.name = "date"
        _save_table(out.reset_index(), Path(cfg["out_path"]))
        click.echo(f"[impute] filled {int(out['is_imputed'].sum()):,} rows → {cfg['out_path']}")

    @_cmd(
        "backtest",
        "--target~ --met-vars --date-col --horizon:int --stride:int --calibrate:flag --calibration-frac:float --predictions-out:out --target-aggregation:ch=max|mean --vintage-data:ex --weather-source:ch=era5_reanalysis|historical_obs|operational_forecast|climatology|synthetic|unknown --thresholds --site --lead-offsets --stratified-out:out --manifest-out:out",
        OPT_CHRONOS,
        OPT_OUT_CFG,
    )
    def backtest_cmd(input: Path, **opts: Any) -> None:
        from .. import make_run

        cfg = _cfg_from_opts(opts)
        target, met = (
            _require_option(cfg, "target", "--target"),
            _split_csv(cfg.get("met_vars")) or [],
        )
        df_reg = _prep_chronos(
            _load_table(input), cfg.get("date_col") or "date", [target, *met], "backtest"
        )
        vintage_tbl = _load_table(Path(cfg["vintage_data"])) if cfg.get("vintage_data") else None
        raw_thr = _split_csv(cfg.get("thresholds"))
        thr_vals = [float(x) for x in raw_thr] if raw_thr else None
        raw_lo = _split_csv(cfg.get("lead_offsets"))
        lo_vals = [int(x) for x in raw_lo] if raw_lo else None
        bt_kwargs: dict[str, Any] = {
            "covariates": met,
            "horizon": int(cfg["horizon"]) if cfg.get("horizon") is not None else None,
            "stride": int(cfg["stride"]) if cfg.get("stride") is not None else None,
            "calibrate": bool(cfg.get("calibrate")),
            "calibration_frac": _cfg_float(cfg, "calibration_frac", 0.5),
        }
        if cfg.get("target_aggregation") is not None:
            bt_kwargs["target_aggregation"] = cfg["target_aggregation"]
        if vintage_tbl is not None:
            bt_kwargs["vintage_df"] = vintage_tbl
        if cfg.get("weather_source") is not None:
            bt_kwargs["weather_source"] = cfg["weather_source"]
        if thr_vals is not None:
            bt_kwargs["thresholds"] = thr_vals
        if cfg.get("site") is not None:
            bt_kwargs["site"] = str(cfg["site"])
        if lo_vals is not None:
            bt_kwargs["lead_offsets"] = lo_vals
        if cfg.get("stratified_out") or cfg.get("manifest_out"):
            bt_kwargs["track_resources"] = True

        res = _load_chronos(cfg, met, "backtest").backtest(df_reg, target, **bt_kwargs)
        out_path = Path(cfg["out_path"])
        run_meta: dict[str, Any] | None = None
        if res.get("metadata") is not None or cfg.get("manifest_out"):
            run_meta = make_run(
                result=res["by_lead"],
                df=df_reg,
                kind="backtest",
                config={
                    "target_aggregation": cfg.get("target_aggregation"),
                    "weather_source": cfg.get("weather_source"),
                    "horizon": bt_kwargs["horizon"],
                    "stride": bt_kwargs["stride"],
                    "calibrate": bt_kwargs["calibrate"],
                },
                extra={
                    "chronos_backtest": {
                        "summary": res["summary"],
                        "calibrated_summary": res.get("calibrated_summary"),
                        "holdout_uncalibrated_summary": res.get("holdout_uncalibrated_summary"),
                        "resources": res.get("resources"),
                        "metadata": res.get("metadata"),
                    }
                },
            ).metadata
        _save_table(
            res["by_lead"],
            out_path,
            metadata=run_meta,
            manifest_path=Path(cfg["manifest_out"]) if cfg.get("manifest_out") else None,
        )
        if cfg.get("predictions_out"):
            _save_table(res["predictions"], Path(cfg["predictions_out"]))
        if cfg.get("stratified_out") and res.get("stratified") is not None:
            _save_table(res["stratified"], Path(cfg["stratified_out"]))
        s = res["summary"]
        msg = (
            f"[backtest] CRPS={s['crps']:.3f} (skill against climatology {s['crps_skill']:.3f}), MAE={s['mae']:.3f}, PIT KS={s['pit_ks_stat']:.3f}"
            + (f", cov80={s['coverage_80']:.2%}" if "coverage_80" in s else "")
            + (f", IS80={s['interval_score_80']:.3f}" if "interval_score_80" in s else "")
            + (f", Brier={s['brier_score']:.4f}" if "brier_score" in s else "")
        )
        if res.get("calibrated_summary") and "coverage_80" in res["calibrated_summary"]:
            msg += f" (calibrated cov80={res['calibrated_summary']['coverage_80']:.2%})"
        click.echo(f"{msg}\n[backtest] wrote {cfg['out_path']}")

    @_cmd(
        "calibration",
        "--observed@obs_col --predicted@pred_col --bins:int --strategy:ch=quantile|uniform",
        OPT_OUT_CFG,
    )
    def calibration_cmd(input: Path, **opts: Any) -> None:
        from .. import calibration_curve

        cfg = _cfg_from_opts(opts)
        df, oc, pc = (
            _load_table(input),
            cfg.get("obs_col") or "observed",
            cfg.get("pred_col") or "q50",
        )
        for name in (oc, pc):
            if name not in df.columns:
                raise click.UsageError(
                    f"the table has no {name!r} column (columns: {', '.join(map(str, df.columns))})"
                )
        fr = calibration_curve(
            df[pc],
            df[oc],
            n_bins=int(cfg["bins"]) if cfg.get("bins") is not None else 10,
            strategy=cfg.get("strategy") or "quantile",
        )
        _save_table(fr, Path(cfg["out_path"]))
        click.echo(
            f"[calibration] {len(fr)} bins, max |bias|={float(fr['bias'].abs().max()):.3f}\n[calibration] wrote {cfg['out_path']}"
        )

    @_cmd(
        "events",
        "--value-col,--target@value_col~ --date-col --method:ch=iqr|isolation|stl_residual|chronos --covariates --k:float --alpha:float --min-length:int --direction:ch=both|high|low --adaptive:flag --seed:int",
        OPT_CHRONOS,
        OPT_OUT_CFG,
    )
    def events_cmd(input: Path, **opts: Any) -> None:
        from .. import detect_events

        cfg = _cfg_from_opts(opts)
        vc, df = _require_option(cfg, "value_col", "--value-col"), _load_table(input)
        if vc == "long-term" and vc not in df.columns:
            from .. import long_term_series

            if miss := [c for c in ("date_unix", "emi_base") if c not in df.columns]:
                raise click.UsageError(
                    f"--value-col long-term needs the emission decomposition's {' and '.join(miss)} column(s) in {input.name}"
                )
            df = df.assign(**{"long-term": long_term_series(df).to_numpy()})
        dc, method, min_len, direction = (
            cfg.get("date_col") or "date",
            cfg.get("method") or "iqr",
            _cfg_int(cfg, "min_length", 1),
            cfg.get("direction") or "both",
        )
        if method == "chronos":
            covs = _split_csv(cfg.get("covariates")) or []
            df_reg = _prep_chronos(df, dc, [vc, *covs], "events")
            out = detect_events(
                df_reg,
                value_col=vc,
                method="chronos",
                estimator=_load_chronos(cfg, covs, "events"),
                covariates=covs,
                alpha=_cfg_float(cfg, "alpha", 0.05),
                min_length=min_len,
                direction=direction,
                adaptive=bool(cfg.get("adaptive")),
            )
        else:
            for k, fl in (("model_path", "--model-path"), ("adaptive", "--adaptive")):
                if cfg.get(k):
                    raise click.BadParameter(f"{fl} is only supported with --method chronos")
            work = df.copy()
            if dc in work.columns:
                work[dc] = pd.to_datetime(work[dc])
                work = work.set_index(dc).sort_index()
            elif isinstance(work.index, pd.DatetimeIndex):
                work = work.sort_index()
            else:
                raise click.UsageError(
                    f"no {dc!r} column and the index is not datetime; pass --date-col"
                )
            if vc not in work.columns:
                raise click.UsageError(f"missing required column: {vc!r}")
            out = detect_events(
                work,
                value_col=vc,
                method=method,
                k=_cfg_float(cfg, "k", 3.0),
                min_length=min_len,
                seed=_cfg_int(cfg, "seed", _SEED),
            )
        _save_table(out, Path(cfg["out_path"]))
        click.echo(f"[events] detected {len(out):,} event(s) ({method}) → {cfg['out_path']}")

    @_cmd(
        "met-features",
        "--include-memory~:flag --include-stability~:flag --upper-temp@upper_temp_col --upper-height-m:float=100.0 --upper-pressure-hpa:float --surface-pressure-hpa:float=1013.25 --net-lw@net_lw_col --friction-velocity@friction_velocity_col --heating-base@heating_base_c:float=18.0 --cooling-base@cooling_base_c:float=24.0 --group-col --residence-tau-hours:float=12.0 --temp-unit:ch=auto|C|K=auto",
        OPT_OUT,
    )
    def met_features_cmd(input: Path, out_path: Path, **opts: Any) -> None:
        from .. import add_met_physics_features

        df = _load_table(input)
        out = add_met_physics_features(df, **opts)
        added = [c for c in out.columns if c not in df.columns]
        _save_table(out, out_path)
        click.echo(
            f"[met-features] added {len(added)} column(s){': ' + ', '.join(added) if added else ''} → {out_path}"
        )

    # ---- world-model & world-rollout ----
    @_cmd(
        "world-model",
        "--target@targets~ --met@met_vars~ --met-head:ch=gam|linear|poly|tree --model-backend@wm_backend:ch=separable|torch --n-samples:int --method@wm_method:ch=auto|exact|mc --met-interactions:flag --background --bg-quantile:float --unpaired:flag --seed:int",
        OPT_OUT,
        "--summary@summary_path:out --model-out:out",
        OPT_CFG,
    )
    def world_model_cmd(input: Path, **opts: Any) -> None:
        from ..world_model import WorldModelConfig, fit_world_model

        cfg = _cfg_from_opts(opts)
        targets, met_vars = (
            _split_csv(_require_option(cfg, "targets", "--target")) or [],
            _split_csv(_require_option(cfg, "met_vars", "--met")) or [],
        )
        if not targets:
            raise click.UsageError("--target must name at least one column")
        if not met_vars:
            raise click.UsageError("--met must name at least one column")

        def _pbg(raw: Any) -> float | str | dict[str, Any] | None:
            if raw is None or isinstance(raw, dict):
                return raw
            if isinstance(raw, (int, float)):
                return float(raw)
            txt = str(raw).strip()
            if not txt or txt.lower() in ("none", "off"):
                return None
            if txt.lower() in ("auto", "quantile"):
                return txt.lower()
            if txt.startswith("{"):
                if not isinstance(parsed := json.loads(txt), dict):
                    raise click.UsageError("--background JSON must be a mapping.")
                return parsed
            try:
                return float(txt)
            except ValueError as exc:
                raise click.UsageError(
                    "--background must be 'auto', 'quantile', a number, or a JSON mapping."
                ) from exc

        df, wm_method = _load_table(input), str(cfg.get("wm_method") or "auto")
        config = WorldModelConfig(
            met_head=str(cfg.get("met_head") or "gam"),
            backend=str(cfg.get("wm_backend") or "separable"),
            met_interactions=True if cfg.get("met_interactions") else "auto",
            background=_pbg(cfg.get("background")),
            bg_quantile=_cfg_float(cfg, "bg_quantile", 0.05),
            seed=_cfg_int(cfg, "seed", _SEED),
        )
        model = fit_world_model(df, targets, met_vars, config=config)
        res = model.normalise(
            df,
            n_samples=_cfg_int(cfg, "n_samples", 100),
            paired=not bool(cfg.get("unpaired")),
            seed=_cfg_int(cfg, "seed", _SEED),
            method=wm_method,
        )
        _save_table(res.df.rename_axis("date").reset_index(), Path(cfg["out_path"]))
        mp = str(model.save(Path(cfg["model_out"]))) if cfg.get("model_out") else None
        gain = {k: float(v) for k, v in res.separability_gain.items()}
        summary: dict[str, Any] = {
            "species": list(res.species),
            "met_vars": met_vars,
            "rows": int(len(res.df)),
            "met_head": config.met_head,
            "backend": config.backend,
            "method": wm_method,
            "normalise_integration": getattr(res, "integration", None),
            "met_interactions": config.met_interactions,
            "background": config.background,
            "bg_quantile": float(config.bg_quantile),
            "n_samples": _cfg_int(cfg, "n_samples", 100),
            "paired": not bool(cfg.get("unpaired")),
            "separability_gain": gain,
            **({"model_path": mp} if mp is not None else {}),
        }
        if (bg_arr := getattr(model, "_bg_offset", None)) is not None and len(bg_arr) == len(
            res.species
        ):
            summary["bg_offset"] = {s: float(b) for s, b in zip(res.species, bg_arr, strict=True)}
        if cfg.get("summary_path"):
            _write_json(Path(cfg["summary_path"]), summary, newline=True)
        click.echo(
            f"[world-model] {len(res.species)} species × {len(res.df):,} rows → {cfg['out_path']}; rho_lb_reduction {gain.get('rho_lb_reduction', float('nan')):+.3f}"
            + (f"; model -> {mp}" if mp else "")
        )

    @_cmd(
        "world-rollout",
        "--model@model_path!:ex --start! --end! --scenario@scenario_path:ex",
        opt("--shift", "shifts", multiple=True, metavar="COL=+VAL|*VAL"),
        "--disturbance-scale:float",
        opt("--species-scale", "species_scales", multiple=True, metavar="SPECIES=FACTOR"),
        "--no-ar-carryover:flag=0 --n-boot:int --block-hours:int --seed:int",
        OPT_OUT,
        "--summary@summary_path:out",
        OPT_CFG,
    )
    def world_rollout_cmd(input: Path, **opts: Any) -> None:
        from ..world_model.latent_wm import SeparableWorldModel

        cfg = _cfg_from_opts(opts)

        def _entries(k: str) -> list[str]:
            raw = cfg.get(k)
            return (
                []
                if raw is None
                else [
                    p.strip()
                    for it in ([raw] if isinstance(raw, str) else raw)
                    for p in str(it).split(",")
                    if p.strip()
                ]
            )

        def _pshift(entry: str) -> tuple[str, float | tuple[str, float]]:
            if "=" not in entry:
                raise click.UsageError(f"--shift expects COL=+VAL or COL=*VAL, got {entry!r}")
            col, rhs = (p.strip() for p in entry.split("=", 1))
            if not col or not rhs:
                raise click.UsageError(f"--shift expects COL=+VAL or COL=*VAL, got {entry!r}")
            return (
                (col, (rhs[0], float(rhs[1:] if len(rhs) > 1 else "nan")))
                if rhs[0] in ("*", "+")
                else (col, float(rhs))
            )

        shifts = dict(_pshift(e) for e in _entries("shifts"))
        sp_scale: dict[str, float] = {}
        for e in _entries("species_scales"):
            if "=" not in e:
                raise click.UsageError(f"--species-scale expects SPECIES=FACTOR, got {e!r}")
            s, fac = (p.strip() for p in e.split("=", 1))
            sp_scale[s] = float(fac)
        df, model, scenario = (
            _load_table(input),
            SeparableWorldModel.load(Path(cfg["model_path"])),
            None,
        )
        if cfg.get("scenario_path"):
            scenario = _load_table(Path(cfg["scenario_path"]))
            if not isinstance(scenario.index, pd.DatetimeIndex):
                scenario = scenario.set_index(
                    pd.to_datetime(
                        scenario["date" if "date" in scenario.columns else scenario.columns[0]]
                    )
                )
        rollout = model.counterfactual_rollout(
            df,
            start=str(cfg["start"]),
            end=str(cfg["end"]),
            weather_scenario=scenario,
            met_shifts=shifts or None,
            disturbance_scale=_cfg_float(cfg, "disturbance_scale", 1.0),
            species_scale=sp_scale or None,
            ar_carryover=not bool(cfg.get("no_ar_carryover")),
            n_boot=_cfg_int(cfg, "n_boot", 0),
            block_hours=_cfg_int(cfg, "block_hours", 24),
            seed=None if cfg.get("seed") is None else int(cfg["seed"]),
        )
        wide = rollout.actual.rename(columns=lambda c: f"{c}_actual")
        for s in rollout.species:
            wide[f"{s}_counterfactual"], wide[f"{s}_difference"] = (
                rollout.counterfactual[s],
                rollout.difference[s],
            )
            if rollout.counterfactual_p10 is not None and rollout.counterfactual_p90 is not None:
                wide[f"{s}_p10"], wide[f"{s}_p90"] = (
                    rollout.counterfactual_p10[s],
                    rollout.counterfactual_p90[s],
                )
        _save_table(wide.rename_axis("date").reset_index(), Path(cfg["out_path"]))
        m = rollout.summary_metrics
        if cfg.get("summary_path"):
            _write_json(
                Path(cfg["summary_path"]),
                {
                    "species": list(rollout.species),
                    "start": pd.Timestamp(rollout.start).isoformat(),
                    "end": pd.Timestamp(rollout.end).isoformat(),
                    "n_steps": int(m["n_steps"]),
                    "disturbance_scale": _cfg_float(cfg, "disturbance_scale", 1.0),
                    "met_shifts": {
                        c: list(v) if isinstance(v, tuple) else v for c, v in shifts.items()
                    },
                    "species_scale": sp_scale,
                    "ar_carryover": not bool(cfg.get("no_ar_carryover")),
                    "n_boot": _cfg_int(cfg, "n_boot", 0),
                    "block_hours": _cfg_int(cfg, "block_hours", 24),
                    "seed": None if cfg.get("seed") is None else int(cfg["seed"]),
                    "summary_metrics": m,
                    "separability_certificate": {
                        k: (bool(v) if isinstance(v, bool) else float(v))
                        for k, v in rollout.separability_certificate.items()
                    },
                },
                newline=True,
            )
        click.echo(
            f"[world-rollout] {len(rollout.species)} species × {int(m['n_steps'])} steps → {cfg['out_path']}; {m['primary_species']} mean diff={m['mean_diff']:+.3f} ({m['pct_change']:+.1f} %)"
        )

    # ---- trend, trend-breaks, diagnose, rolling, pdp ----
    @_cmd(
        "trend",
        "--value-col,--target@value_col~ --date-col --seasonal-period:int --block-length:int --n-bootstrap:int --estimator:ch=ols|theil-sen --bootstrap-scheme:ch=moving|residual --aggregate:ch=none|monthly --seed:int",
        OPT_OUT_CFG,
    )
    def trend_cmd(input: Path, **opts: Any) -> None:
        from .. import trend

        cfg = _cfg_from_opts(opts)
        vc = _require_option(cfg, "value_col", "--value-col")
        series = _load_dated_series(_load_table(input), vc, cfg.get("date_col") or "date", click)
        if (cfg.get("aggregate") or "none") == "monthly":
            series = series.resample("ME").mean().dropna()
        res = trend(
            series,
            name=vc,
            n_bootstrap=_cfg_int(cfg, "n_bootstrap", 1000),
            seed=_cfg_int(cfg, "seed", _SEED),
            replicate_estimator=cfg.get("estimator") or "ols",
            bootstrap_scheme=cfg.get("bootstrap_scheme") or "moving",
            **{
                k: int(cfg[k])
                for k in ("seasonal_period", "block_length")
                if cfg.get(k) is not None
            },
        )
        _save_table(res.summary(), Path(cfg["out_path"]))
        click.echo(f"[trend] {res!s} → {cfg['out_path']}")

    @_cmd(
        "trend-breaks",
        "--value-col,--target@value_col~ --date-col --max-segments:int --n-bootstrap:int --alpha:float --seasonal-period --seed:int",
        OPT_OUT_CFG,
    )
    def trend_breaks_cmd(input: Path, **opts: Any) -> None:
        from .. import detect_trend_breaks
        from ..analysis.trend import parse_seasonal_period

        cfg = _cfg_from_opts(opts)
        vc = _require_option(cfg, "value_col", "--value-col")
        res = detect_trend_breaks(
            _load_dated_series(_load_table(input), vc, cfg.get("date_col") or "date", click),
            name=vc,
            max_segments=_cfg_int(cfg, "max_segments", 2),
            n_bootstrap=_cfg_int(cfg, "n_bootstrap", 500),
            seed=_cfg_int(cfg, "seed", _SEED),
            alpha=_cfg_float(cfg, "alpha", 0.05),
            seasonal_period=parse_seasonal_period(cfg.get("seasonal_period")),
        )
        _save_table(res.summary(), Path(cfg["out_path"]))
        click.echo(f"[trend-breaks] {res!s} → {cfg['out_path']}")

    @_cmd(
        "diagnose",
        "--met@met_path:ex --resample-data@resample_path:ex --train-data@train_path:ex --met-vars --normalised-col --observed-col --model@model_path:ex --no-nonlinear:flag --no-audit-mediation:flag --no-audit-eiv:flag --temp-col --seed:int",
        OPT_OUT_CFG,
    )
    def diagnose_cmd(input: Path, **opts: Any) -> None:
        from .. import diagnose_normalisation, load_run
        from ..agent.readings import separability_report

        cfg = _cfg_from_opts(opts)
        df_norm = _load_table(input)
        loaded_run = load_run(Path(cfg["model_path"])) if cfg.get("model_path") else None
        run_prep = (
            loaded_run.df_prep
            if (loaded_run is not None and isinstance(loaded_run.df_prep, pd.DataFrame))
            else None
        )
        meta = (
            loaded_run.metadata
            if (loaded_run is not None and isinstance(loaded_run.metadata, dict))
            else {}
        )
        raw_extra = meta.get("extra")
        extra: dict[str, Any] = raw_extra if isinstance(raw_extra, dict) else {}
        saved_pool = extra.get("resample_data")
        df_met = (
            _load_table(Path(cfg["met_path"]))
            if cfg.get("met_path")
            else (run_prep if run_prep is not None else df_norm)
        )
        resample_df = (
            _load_table(Path(cfg["resample_path"]))
            if cfg.get("resample_path")
            else (
                _load_table(Path(str(saved_pool)))
                if (saved_pool and Path(str(saved_pool)).is_file())
                else None
            )
        )
        met_cols = _split_csv(cfg.get("met_vars")) or None
        train_df: pd.DataFrame | None = (
            _load_table(Path(cfg["train_path"])) if cfg.get("train_path") else None
        )
        if (
            train_df is None
            and run_prep is not None
            and (cfg.get("met_path") or resample_df is not None)
        ):
            tr_cand = run_prep
            if "set" in run_prep.columns:
                tr_m = run_prep["set"].astype(str).str.strip().str.lower() == "training"
                if bool(tr_m.any()):
                    tr_cand = run_prep.loc[tr_m]
            probe_cols = met_cols or [
                c for c in df_met.columns if pd.api.types.is_numeric_dtype(df_met[c])
            ]
            if len(tr_cand) > 0 and any(
                c in tr_cand.columns and pd.api.types.is_numeric_dtype(tr_cand[c])
                for c in probe_cols
            ):
                train_df = tr_cand
        diag = diagnose_normalisation(
            df_norm,
            df_met,
            met_cols=met_cols,
            normalised_col=cfg.get("normalised_col") or "normalised",
            observed_col=cfg.get("observed_col") or "observed",
            resample_df=resample_df,
            train_df=train_df,
            model=loaded_run.model if loaded_run is not None else None,
            nonlinear_mrf=not bool(cfg.get("no_nonlinear")),
            audit_mediation=not bool(cfg.get("no_audit_mediation")),
            audit_eiv=not bool(cfg.get("no_audit_eiv")),
            temp_col=cfg.get("temp_col") or None,
            seed=_cfg_int(cfg, "seed", _SEED),
        )
        _write_text(Path(cfg["out_path"]), separability_report(diag) + "\n")
        click.echo(f"[diagnose] → {cfg['out_path']}")

    @_cmd(
        "rolling",
        "--target~ --covariates~ --resample-vars --window-days:int --step-days:int --n-samples:int --backend --coresh@n_cores:int --seed:int",
        OPT_OUT_CFG,
    )
    def rolling_cmd(input: Path, **opts: Any) -> None:
        from .. import rolling

        cfg = _cfg_from_opts(opts)
        fr = rolling(
            _load_table(input),
            target=_require_option(cfg, "target", "--target"),
            covariates=_split_csv(_require_option(cfg, "covariates", "--covariates")) or [],
            backend=cfg.get("backend") or "lightgbm",
            variables_resample=_split_csv(cfg.get("resample_vars")),
            window_days=_cfg_int(cfg, "window_days", 14),
            rolling_every=_cfg_int(cfg, "step_days", 7),
            n_samples=_cfg_int(cfg, "n_samples", 300),
            n_cores=cfg.get("n_cores"),
            seed=_cfg_int(cfg, "seed", _SEED),
        )
        _save_table(fr.reset_index(), Path(cfg["out_path"]))
        click.echo(f"[rolling] wrote {cfg['out_path']}")

    @_cmd(
        "pdp", "--vars@var_list --kind:ch=pdp|ale --grid-points:int --bins:int", OPT_OUT, arg="run"
    )
    def pdp_cmd(run: Path, **opts: Any) -> None:
        from .. import ale, pdp
        from ..utils.provenance import load_run

        kind, loaded = opts.get("kind") or "pdp", load_run(run)
        if loaded.model is None or loaded.df_prep is None:
            raise click.UsageError("this run archive holds no model and prepared table")
        variables = [
            v for v in (_split_csv(opts.get("var_list")) or []) if v in loaded.df_prep.columns
        ] or None
        fr = (
            ale(
                loaded.df_prep,
                loaded.model,
                var_list=variables,
                n_bins=int(opts["bins"]) if opts.get("bins") is not None else 20,
            )
            if kind == "ale"
            else pdp(
                loaded.df_prep,
                loaded.model,
                var_list=variables,
                grid_points=opts.get("grid_points") or 50,
            )
        )
        _save_table(fr, Path(opts["out_path"]))
        click.echo(f"[{kind}] wrote {opts['out_path']}")

    # ---- chronos-pdp, chronos-attention, embed-sites, uncertainty ----
    @_cmd(
        "chronos-pdp",
        "--target~ --met-vars --date-col --vars@var_list --grid-points:int --n-anchors:int --quantile-range --horizon:int --quantiles --past-only --device --model-path:ex --context-length:int --prediction-length:int",
        OPT_OUT_CFG,
    )
    def chronos_pdp_cmd(input: Path, **opts: Any) -> None:
        from .. import chronos_pdp

        cfg = _cfg_from_opts(opts)
        target, met = (
            _require_option(cfg, "target", "--target"),
            _split_csv(cfg.get("met_vars")) or [],
        )
        df_reg = _prep_chronos(
            _load_table(input), cfg.get("date_col") or "date", [target, *met], "chronos-pdp"
        )
        qr, qs = (
            _split_csv(cfg.get("quantile_range")) or ["0.01", "0.99"],
            _split_csv(cfg.get("quantiles")) or ["0.1", "0.5", "0.9"],
        )
        if len(qr) != 2:
            raise click.UsageError("--quantile-range needs two values LO,HI")
        if len(qs) != 3:
            raise click.UsageError("--quantiles needs three values LO,MID,HI")
        fr = chronos_pdp(
            _load_chronos(cfg, met, "chronos-pdp"),
            df_reg,
            target,
            var_list=_split_csv(cfg.get("var_list")) or None,
            grid_points=_cfg_int(cfg, "grid_points", 25),
            quantile_range=(float(qr[0]), float(qr[1])),
            n_anchors=_cfg_int(cfg, "n_anchors", 8),
            horizon=int(cfg["horizon"]) if cfg.get("horizon") is not None else None,
            quantiles=tuple(float(v) for v in qs),
            past_only_covariates=_split_csv(cfg.get("past_only")) or None,
        )
        _save_table(fr, Path(cfg["out_path"]))
        click.echo(
            f"[chronos-pdp] {fr['variable'].nunique() if not fr.empty else 0} variable(s), {len(fr)} grid points -> {cfg['out_path']}"
        )

    @_cmd(
        "chronos-attention",
        "--target~ --anchor --met-vars --date-col --horizon:int --past-only --layers --device --model-name --model-path:ex --context-length:int --prediction-length:int --out@out_path!:dir",
        OPT_CFG,
    )
    def chronos_attention_cmd(input: Path, **opts: Any) -> None:
        from .. import chronos_attention_attribution
        from ..foundation import FINETUNE_MODEL

        cfg = _cfg_from_opts(opts)
        target, met = (
            _require_option(cfg, "target", "--target"),
            _split_csv(cfg.get("met_vars")) or [],
        )
        df_reg = _prep_chronos(
            _load_table(input), cfg.get("date_col") or "date", [target, *met], "chronos-attention"
        )
        est, horizon = (
            _load_chronos(cfg, met, "chronos-attention", default_model=FINETUNE_MODEL),
            int(cfg["horizon"]) if cfg.get("horizon") is not None else None,
        )
        anchor = cfg.get("anchor") or str(
            df_reg.index[-max(1, min(int(horizon or est.prediction_length), len(df_reg) - 1))]
        )
        lraw = cfg.get("layers")
        layers: Any = (
            "all"
            if lraw is None or str(lraw).strip().lower() in {"", "all"}
            else (
                [int(p) for p in str(lraw).split(",") if p.strip()]
                if "," in str(lraw)
                else int(str(lraw).strip())
            )
        )
        res = chronos_attention_attribution(
            est,
            df_reg,
            target,
            anchor,
            horizon=horizon,
            covariates=met or None,
            past_only_covariates=_split_csv(cfg.get("past_only")) or None,
            layers=layers,
        )
        out_dir = Path(cfg["out_path"])
        out_dir.mkdir(parents=True, exist_ok=True)
        with atomic_output(out_dir / "attention_groups.csv") as tmp:
            res["group_weights"].to_csv(tmp, index=False)
        with atomic_output(out_dir / "attention_time.csv") as tmp:
            res["time_weights"].to_csv(tmp, index=False)
        ts, cs, nl, cp, op = (
            float(res["target_self_share"]),
            float(res["covariate_share"]),
            int(res["n_layers"]),
            int(res["num_context_patches"]),
            int(res["num_output_patches"]),
        )
        _write_json(
            out_dir / "attention_summary.json",
            {
                "target_self_share": ts,
                "covariate_share": cs,
                "n_layers": nl,
                "layers": list(res["layers"]),
                "num_context_patches": cp,
                "num_output_patches": op,
                "anchor": str(anchor),
                "horizon": horizon,
            },
        )
        click.echo(
            f"[chronos-attention] self={100 * ts:.1f} % covariates={100 * cs:.1f} %, {nl} layers, patches {cp}/{op} -> {out_dir}"
        )

    @_cmd(
        "embed-sites",
        "--site-col --value-col --date-col --context-length:int --batch-size:int --min-coverage:float --device --group-col --k-range --metric --projection --components:int --seed:int --figure@figure_path:out --out@out_path!:dir",
        OPT_CFG,
    )
    def embed_sites_cmd(input: Path, **opts: Any) -> None:
        import numpy as np

        from .. import embed_multisite, embedding_projection, silhouette_curve

        cfg = _cfg_from_opts(opts)
        sc, vc, df = (
            str(cfg.get("site_col") or "ID"),
            str(cfg.get("value_col") or "value"),
            _load_table(input),
        )
        for name in (sc, vc):
            if name not in df.columns:
                raise click.UsageError(f"no column {name!r} in {input}")
        dc = str(cfg.get("date_col") or "date")
        if dc not in df.columns:
            dc = next(
                (
                    str(c)
                    for c in df.columns
                    if str(c).lower() in {"date", "time", "datetime", "timestamp"}
                ),
                "",
            )
        if not dc:
            raise click.UsageError(f"no timestamp column in {input}; pass --date-col")
        points = int(pd.to_datetime(df[dc], errors="coerce").dropna().nunique())
        ctx_len = (
            min(2048, points)
            if cfg.get("context_length") in (None, 0, "0", "")
            else int(cfg["context_length"])
        )
        bs, min_cov, gcol, group_of = (
            _cfg_int(cfg, "batch_size", 32),
            0.1 if cfg.get("min_coverage") is None else float(cfg["min_coverage"]),
            str(cfg.get("group_col") or "").strip(),
            {},
        )
        if gcol:
            if gcol not in df.columns:
                raise click.UsageError(f"no column {gcol!r} in the table")
            for site, grp in df.groupby(sc, dropna=False):
                vals = sorted({str(v) for v in grp[gcol].dropna().unique()})
                if not vals:
                    raise click.UsageError(f"site {site!r} has no {gcol!r} label")
                if len(vals) > 1:
                    raise click.UsageError(f"site {site!r} carries several {gcol!r} labels: {vals}")
                group_of[str(site)] = vals[0]
        vectors = embed_multisite(
            df,
            sc,
            vc,
            date_col=dc,
            context_length=ctx_len,
            batch_size=bs,
            device=cfg.get("device") or None,
            min_coverage=min_cov,
        )
        if len(vectors) < 2:
            raise click.UsageError(
                f"embedding needs at least two sites; {input} has {len(vectors)}"
            )
        sites, groups, kr = (
            [str(s) for s in vectors],
            [group_of[str(s)] for s in vectors] if group_of else None,
            cfg.get("k_range"),
        )
        if kr is None or (isinstance(kr, str) and not kr.strip()):
            lo, hi = 2, 11
        else:
            parts = (
                [str(p) for p in kr] if isinstance(kr, (list, tuple)) else (_split_csv(kr) or [])
            )
            if len(parts) != 2:
                raise click.UsageError("--k-range needs two values LO,HI (inclusive)")
            lo, hi = int(parts[0]), int(parts[1])
            if lo < 2 or hi < lo:
                raise click.UsageError("--k-range needs 2 <= LO <= HI")
        metric, method, comps, seed = (
            str(cfg.get("metric") or "euclidean"),
            str(cfg.get("projection") or "pca"),
            _cfg_int(cfg, "components", 2),
            _cfg_int(cfg, "seed", 0),
        )
        curve, proj, mat, out_dir = (
            silhouette_curve(vectors, k_range=range(lo, hi + 1), metric=metric, seed=seed),
            np.asarray(
                embedding_projection(vectors, method=method, n_components=comps, seed=seed),
                dtype=float,
            ),
            np.vstack([np.asarray(v, dtype=float) for v in vectors.values()]),
            Path(cfg["out_path"]),
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        for arr, pref, fn in (
            (mat, "dim", "embedding_vectors.csv"),
            (proj, "component", "embedding_projection.csv"),
        ):
            f = pd.DataFrame(
                arr,
                columns=[
                    f"{pref}_{i + (1 if pref == 'component' else 0)}" for i in range(arr.shape[1])
                ],
            )
            f.insert(0, "site", sites)
            if groups is not None:
                f.insert(1, "group", groups)
            with atomic_output(out_dir / fn) as tmp:
                f.to_csv(tmp, index=False)
        with atomic_output(out_dir / "silhouette_curve.csv") as tmp:
            curve.to_csv(tmp, index=False)
        _write_json(
            out_dir / "embedding_summary.json",
            {
                "sites": len(sites),
                "dims": int(mat.shape[1]),
                "context_length": ctx_len,
                "batch_size": bs,
                "min_coverage": min_cov,
                "k_range": [lo, hi],
                "metric": metric,
                "projection": method,
                "components": comps,
                "seed": seed,
                "groups": sorted(set(groups)) if groups is not None else [],
            },
        )
        if cfg.get("figure_path"):
            import matplotlib
            import matplotlib.pyplot as plt

            matplotlib.use("Agg", force=True)
            from .. import plot_embedding_diagnostics

            drawn, fp = (
                plot_embedding_diagnostics(
                    vectors,
                    method=method,
                    k_range=range(lo, hi + 1),
                    metric=metric,
                    seed=seed,
                    groups=groups,
                ),
                Path(cfg["figure_path"]),
            )
            fp.parent.mkdir(parents=True, exist_ok=True)
            drawn.savefig(fp, dpi=150, bbox_inches="tight")
            plt.close(drawn)
        click.echo(
            f"[embed-sites] {len(sites)} sites x {mat.shape[1]} dims, context {ctx_len}, K {lo}-{hi} -> {out_dir}"
        )

    @_cmd(
        "uncertainty", "--covariates --n-models:int --n-samples:int --seed:int", OPT_OUT, arg="run"
    )
    def uncertainty_cmd(run: Path, **opts: Any) -> None:
        from .. import decompose_uncertainty
        from ..utils.provenance import load_run
        from ..world_model.latent_wm import SeparableWorldModel

        loaded = load_run(run)
        if loaded.df_prep is None:
            raise click.UsageError("this run archive holds no prepared table")
        if isinstance(loaded.model, SeparableWorldModel):
            raise click.UsageError(
                "uncertainty trains an ensemble of tree models, and this run holds a world model"
            )
        raw = (
            opts.get("covariates")
            or dict(loaded.metadata.get("config") or {}).get("covariates")
            or []
        )
        if not (covs := [c.strip() for c in raw.split(",")] if isinstance(raw, str) else list(raw)):
            raise click.UsageError("the run records no covariates; pass --covariates")
        res = decompose_uncertainty(
            loaded.df_prep,
            "value" if "value" in loaded.df_prep.columns else "observed",
            covariates=covs,
            n_models=opts.get("n_models") or 10,
            n_samples=opts.get("n_samples") or 300,
            seed=opts.get("seed") or _SEED,
        )
        _save_table(res.summary(), Path(opts["out_path"]))
        click.echo(f"[uncertainty] wrote {opts['out_path']}")

    # ---- SCM family ----
    @_cmd(
        "scm",
        "--treated~ --donors~ --cutoff~",
        OPT_SCM_COLS,
        f"--backend@scm_backend:ch={SCM_ALL} --covariates~ --resample-vars~ --deweather-method:ch=dml|crossfit|standard --spillover-exposure --model-path:ex --draws:int",
        OPT_OUT_CFG,
    )
    def scm_cmd(input: Path, **opts: Any) -> None:
        from .. import run_scm

        cfg = _cfg_from_opts(opts)
        treated, cutoff, df, sb, kw = (
            _require_option(cfg, "treated", "--treated"),
            _require_option(cfg, "cutoff", "--cutoff"),
            _load_table(input),
            cfg.get("scm_backend") or "ascm",
            dict[str, Any](),
        )
        if sb == "deweathered":
            kw.update(
                covariates=_split_csv(cfg.get("covariates")),
                variables_resample=_split_csv(cfg.get("resample_vars")),
                **(
                    {"deweather_method": cfg["deweather_method"]}
                    if cfg.get("deweather_method")
                    else {}
                ),
            )
        elif sb == "transport":
            if not cfg.get("spillover_exposure"):
                raise click.BadParameter(
                    "--spillover-exposure is required with --backend transport"
                )
            kw["spillover_exposure"] = cfg["spillover_exposure"]
        if sb == "bayes":
            if cfg.get("draws") is not None:
                kw["draws"] = int(cfg["draws"])
        elif cfg.get("draws") is not None:
            raise click.BadParameter("--draws is only supported with --backend bayes")
        if cfg.get("model_path"):
            if sb != "chronos":
                raise click.BadParameter("--model-path is only supported with --backend chronos")
            kw["model_config"] = {"model_path": str(cfg["model_path"])}
        out = run_scm(
            df=df,
            date_col=cfg.get("date_col") or "date",
            unit_col=cfg.get("unit_col") or "ID",
            outcome_col=cfg.get("outcome_col") or "value",
            treated_unit=treated,
            cutoff_date=cutoff,
            donors=_split_csv(cfg.get("donors")),
            scm_backend=sb,
            **kw,
        )
        diag = out.attrs.get("mcmc_diagnostics") if sb == "bayes" else None
        _save_table(out.reset_index(), Path(cfg["out_path"]))
        if diag:
            click.echo(
                f"[scm] bayes: max r_hat={float(diag.get('max_r_hat', float('nan'))):.3f}, divergences={int(diag.get('n_divergences', 0)):d}, converged={bool(diag.get('converged', False))}"
            )
        click.echo(f"[scm] wrote {cfg['out_path']}")

    @_cmd(
        "select-donors",
        "--treated~ --cutoff~ --method@donor_method:ch=correlation|embedding --met-vars --donors~",
        OPT_SCM_COLS,
        "--device",
        OPT_OUT_CFG,
    )
    def select_donors_cmd(input: Path, **opts: Any) -> None:
        cfg = _cfg_from_opts(opts)
        treated, cutoff, df = (
            _require_option(cfg, "treated", "--treated"),
            _require_option(cfg, "cutoff", "--cutoff"),
            _load_table(input),
        )
        dc, uc, oc = (
            cfg.get("date_col") or "date",
            cfg.get("unit_col") or "ID",
            cfg.get("outcome_col") or "value",
        )
        dmethod, mc = cfg.get("donor_method") or "correlation", _split_csv(cfg.get("met_vars"))
        if dmethod == "correlation":
            from .. import select_donors

            if absent := [c for c in mc or [] if c not in df.columns]:
                raise click.BadParameter(f"--met-vars not in {input.name}: {', '.join(absent)}")
            table = select_donors(
                df,
                date_col=dc,
                unit_col=uc,
                outcome_col=oc,
                met_cols=mc,
                treated_unit=treated,
                cutoff_date=cutoff,
                donors=_split_csv(cfg.get("donors")),
            )
        else:
            if mc:
                raise click.BadParameter("--met-vars is only supported with --method correlation")
            from ..gui._chronos import donor_similarity

            table = donor_similarity(df, dc, uc, oc, treated, cutoff, device=cfg.get("device"))
        _save_table(table, Path(cfg["out_path"]))
        click.echo(f"[select-donors] {len(table)} units ranked -> {cfg['out_path']}")

    @_cmd(
        "scm-donut",
        "--treated~ --cutoff~ --donors~",
        OPT_SCM_COLS,
        f"--backend@scm_backend:ch={SCM_PANEL} --radii --lat-col --lon-col --min-donors:int",
        OPT_OUT_CFG,
    )
    def scm_donut_cmd(input: Path, **opts: Any) -> None:
        from .. import donut_hole_sensitivity

        cfg = _cfg_from_opts(opts)
        radii = [float(x) for x in str(cfg.get("radii") or "").split(",") if x.strip()] or [
            0.0,
            25.0,
            50.0,
            100.0,
        ]
        table = donut_hole_sensitivity(
            _load_table(input),
            date_col=cfg.get("date_col") or "date",
            unit_col=cfg.get("unit_col") or "ID",
            outcome_col=cfg.get("outcome_col") or "value",
            treated_unit=_require_option(cfg, "treated", "--treated"),
            cutoff_date=_require_option(cfg, "cutoff", "--cutoff"),
            donors=_split_csv(cfg.get("donors")),
            lat_col=cfg.get("lat_col") or "lat",
            lon_col=cfg.get("lon_col") or "lon",
            radii_km=radii,
            min_donors=int(cfg.get("min_donors") or 3),
            scm_backend=cfg.get("scm_backend") or "ascm",
        )
        _save_table(table, Path(cfg["out_path"]))
        click.echo(f"[scm-donut] {len(table)} specifications -> {cfg['out_path']}")

    @_cmd(
        "honest-did",
        "--cutoff! --date-col --method:ch=relative_magnitude|level_magnitude|smoothness --m-grid --ci-level:float --se:float --maxlags:int --horizon:int",
        OPT_OUT_CFG,
    )
    def honest_did_cmd(input: Path, **opts: Any) -> None:
        from ..causal import honest_did_bounds

        cfg = _cfg_from_opts(opts)
        df, dc = _load_table(input), cfg.get("date_col") or "date"
        if dc not in df.columns:
            raise click.UsageError(f"the table has no {dc!r} column")
        df = df.assign(**{dc: pd.to_datetime(df[dc], errors="coerce")})
        df = df.loc[df[dc].notna()].set_index(dc).sort_index()
        grid = (
            [float(x) for x in str(cfg["m_grid"]).split(",") if x.strip()]
            if cfg.get("m_grid") is not None
            else None
        )
        res = honest_did_bounds(
            {"synthetic": df},
            str(cfg["cutoff"]),
            method=cfg.get("method") or "relative_magnitude",
            m_grid=grid,
            ci_level=float(cfg.get("ci_level") or 0.95),
            se=None if cfg.get("se") is None else float(cfg["se"]),
            maxlags=None if cfg.get("maxlags") is None else int(cfg["maxlags"]),
            horizon=None if cfg.get("horizon") is None else int(cfg["horizon"]),
        )
        _save_table(res.table, Path(cfg["out_path"]))

        def _mt(v: float) -> str:
            return "inf" if math.isinf(v) else f"{v:.3g}"

        click.echo(
            f"[honest-did] {res.method}: ATT={res.att:+.3f}, breakdown M (CI)={_mt(res.breakdown_m)}, (identified set)={_mt(res.breakdown_m_id)} -> {cfg['out_path']}"
        )

    @_cmd(
        "scm-staggered",
        "--treated! --cutoffs! --donors~",
        OPT_SCM_COLS,
        f"--backend@scm_backend:ch={SCM_ALL} --post-agg:ch=mean|sum --include-not-yet-treated:flag=0 --horizon:int --max-permutations:int --seed:int --cores@n_cores:int --met-vars --events-out:out",
        OPT_OUT_CFG,
    )
    def scm_staggered_cmd(input: Path, **opts: Any) -> None:
        from ..causal import run_scm_staggered

        cfg = _cfg_from_opts(opts)
        treated, entries = _split_csv(cfg.get("treated")), _split_csv(cfg.get("cutoffs"))
        if not treated:
            raise click.UsageError("--treated names the staggered treated units")
        if not entries:
            raise click.UsageError("--cutoffs names each treated unit's cutoff")
        cutoffs: list[str] | dict[str, str] = (
            {e.split("=", 1)[0].strip(): e.split("=", 1)[1].strip() for e in entries}
            if all("=" in e for e in entries)
            else entries
        )
        sb, kw = cfg.get("scm_backend") or "ascm", {}
        if mv := _split_csv(cfg.get("met_vars")):
            if sb != "deweathered":
                raise click.UsageError("--met-vars is only supported with --backend deweathered")
            kw["covariates"] = mv
        summary = run_scm_staggered(
            _load_table(input),
            treated_units=treated,
            cutoff_dates=cutoffs,
            date_col=cfg.get("date_col") or "date",
            unit_col=cfg.get("unit_col") or "ID",
            outcome_col=cfg.get("outcome_col") or "value",
            donors=_split_csv(cfg.get("donors")),
            scm_backend=sb,
            post_agg=cfg.get("post_agg") or "mean",
            include_not_yet_treated=bool(cfg.get("include_not_yet_treated")),
            horizon=None if cfg.get("horizon") is None else int(cfg["horizon"]),
            max_permutations=int(cfg.get("max_permutations") or 2000),
            random_state=int(cfg["seed"]) if cfg.get("seed") is not None else _SEED,
            n_cores=None if cfg.get("n_cores") is None else int(cfg["n_cores"]),
            **kw,
        )
        _save_table(summary, Path(cfg["out_path"]))
        if cfg.get("events_out") and isinstance(
            ev := summary.attrs.get("event_study"), pd.DataFrame
        ):
            _save_table(
                ev if "event_time" in ev.columns else ev.reset_index(), Path(cfg["events_out"])
            )
        pooled = summary.loc[summary["unit"] == "mean"]
        click.echo(
            f"[scm-staggered] {len(treated)} units -> {cfg['out_path']}"
            if pooled.empty
            else f"[scm-staggered] {len(treated)} units, pooled effect={float(pooled['effect'].iloc[0]):+.3f}, p={float(pooled['p_value'].iloc[0]):.3f} -> {cfg['out_path']}"
        )

    @_cmd(
        "scm-screen",
        "--treated~ --donors~",
        OPT_SCM_COLS,
        "--lat-col --lon-col --min-distance-km:float --max-distance-km:float --exclude-sectors --n-sectors:int",
        OPT_OUT_CFG,
    )
    def scm_screen_cmd(input: Path, **opts: Any) -> None:
        from .. import screen_donors

        cfg = _cfg_from_opts(opts)
        treated, df, uc = (
            _require_option(cfg, "treated", "--treated"),
            _load_table(input),
            cfg.get("unit_col") or "ID",
        )
        donors = _split_csv(cfg.get("donors")) or [
            str(u) for u in sorted(df[uc].astype(str).unique()) if str(u) != treated
        ]
        res = screen_donors(
            df,
            donors,
            treated,
            unit_col=uc,
            lat_col=cfg.get("lat_col") or "lat",
            lon_col=cfg.get("lon_col") or "lon",
            min_distance_km=cfg.get("min_distance_km"),
            max_distance_km=cfg.get("max_distance_km"),
            exclude_sectors=_split_csv(cfg.get("exclude_sectors")) or None,
            n_sectors=int(cfg.get("n_sectors") or 8),
        )
        _save_table(res["summary"].reset_index(), Path(cfg["out_path"]))
        click.echo(
            f"[scm-screen] kept {len(res['kept_donors'])}/{len(donors)} donors -> {cfg['out_path']}"
        )
        if res["dropped_donors"]:
            click.echo(
                "[scm-screen] dropped: "
                + ", ".join(
                    f"{d} ({','.join(res['reasons'].get(d, []))})" for d in res["dropped_donors"]
                )
            )

    @_cmd(
        "prepare-panel",
        "--treated~ --cutoff~",
        OPT_SCM_COLS,
        "--min-coverage:float --date-from --date-to --freq --max-donor-ratio:float --max-gap:int --no-split-interpolation:flag=0",
        OPT_OUT_CFG,
    )
    def prepare_panel_cmd(input: Path, **opts: Any) -> None:
        from .. import prepare_panel

        cfg = _cfg_from_opts(opts)
        uc = cfg.get("unit_col") or "ID"
        panel = prepare_panel(
            _load_table(input),
            date_col=cfg.get("date_col") or "date",
            unit_col=uc,
            outcome_col=cfg.get("outcome_col") or "value",
            cutoff_date=_require_option(cfg, "cutoff", "--cutoff"),
            treated_unit=cfg.get("treated") or None,
            freq=cfg.get("freq") or "D",
            split_interpolation=not bool(cfg.get("no_split_interpolation")),
            **{
                k: cfg[k]
                for k in ("min_coverage", "date_from", "date_to", "max_donor_ratio", "max_gap")
                if cfg.get(k) is not None
            },
        )
        _save_table(panel, Path(cfg["out_path"]))
        units = int(panel[uc].nunique())
        click.echo(
            f"[prepare-panel] {units} units, {len(panel) // max(units, 1)} rows/unit, donor_ratio={float(panel.attrs.get('donor_ratio', float('nan'))):.2f} -> {cfg['out_path']}"
        )

    # ---- cv, report, info ----
    @_cmd(
        "cv",
        "--target~ --covariates~ --n-splits:int --gap:int",
        opt("--backend", type=backend_ch, default=None),
        "--model-config --seed:int --n-cores:int",
        OPT_OUT_CFG,
    )
    def cv_cmd(input: Path, **opts: Any) -> None:
        from .. import cv_score, prepare_data

        cfg = _cfg_from_opts(opts)
        feats = _split_csv(cfg.get("covariates")) or []
        raw_cores = cfg.get("n_cores")
        n_cores = int(raw_cores) if raw_cores is not None and int(raw_cores) > 0 else None
        df_prep = prepare_data(
            _load_table(input),
            target=_require_option(cfg, "target", "--target"),
            covariates=feats,
            split_method="ts",
            train_fraction=0.999,
        )
        _save_table(
            cv_score(
                df_prep,
                target="value",
                covariates=feats,
                backend=cfg.get("backend") or "flaml",
                n_splits=cfg.get("n_splits") or 5,
                gap=cfg.get("gap") or 0,
                model_config=_parse_model_config(cfg.get("model_config")),
                seed=_SEED if cfg.get("seed") is None else int(cfg["seed"]),
                n_cores=n_cores,
                verbose=True,
            ),
            Path(cfg["out_path"]),
        )
        click.echo(f"[cv] wrote {cfg['out_path']}")

    @_cmd(
        "report",
        OPT_OUT,
        "--title --extra-image@extra_images:multi_ex",
        opt("--lang", type=CH(["en", "zh"]), default="en", show_default=True),
        arg="run_path",
    )
    def report_cmd(
        run_path: Path, out_path: Path, title: str | None, extra_images: tuple[Path, ...], lang: str
    ) -> None:
        from .. import load_run
        from ..reporting.report import generate_html, report_to_markdown

        run, op = load_run(run_path), Path(out_path)
        if op.suffix.lower() == ".md":
            if extra_images:
                raise click.UsageError("--extra-image embeds in HTML; use an .html output")
            path = report_to_markdown(run, op, title=title)
        else:
            path = generate_html(
                run, op, title=title, lang=lang, extra_images=[str(i) for i in extra_images] or None
            )
        click.echo(f"[report] wrote {path}")

    @cli.command("info")
    def info_cmd() -> None:
        import importlib.metadata as md

        def _v(pkg: str) -> str:
            try:
                return md.version(pkg)
            except Exception:
                return "(not installed)"

        click.echo(
            json.dumps(
                {
                    "normet": _v("normet"),
                    "python": sys.version.split()[0],
                    "deps": {
                        p: _v(p)
                        for p in (
                            "numpy",
                            "pandas",
                            "scipy",
                            "scikit-learn",
                            "joblib",
                            "matplotlib",
                        )
                    },
                    "optional": {
                        p: _v(p)
                        for p in (
                            "flaml",
                            "lightgbm",
                            "cdsapi",
                            "click",
                            "chronos-forecasting",
                            "torch",
                            "PySide6",
                        )
                    },
                    "backends": backend_registry.available,
                },
                indent=2,
            )
        )

    return cli


def main() -> None:
    """Run the ``normet`` console-script entry point."""
    _build_cli()(standalone_mode=True)


if __name__ == "__main__":
    main()
