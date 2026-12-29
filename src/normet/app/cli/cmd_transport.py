"""Trajectory clustering, footprints and source inversion."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from ._common import (
    _SEED,
    OPT_CFG,
    OPT_OUT_CFG,
    OPT_OUT_DIR,
    CommandBuilder,
    _cfg_float,
    _cfg_from_opts,
    _cfg_int,
    _finite_or_none,
    _load_table,
    _merge_cli_over_yaml,
    _save_table,
    _source_alpha,
    _split_csv,
    _write_json,
)


def _register(builder: CommandBuilder) -> None:
    click = builder.click

    @builder.command(
        "invert-footprints",
        "--footprint@footprints:multi --series@series_path!:ex --date-col --unit-col --value-col --region-cols --spatial-alpha:float --spatial-scale-km:float --n-bootstrap:int --seed:int",
        OPT_OUT_DIR,
        arg=None,
    )
    def invert_footprints_cmd(**opts: Any) -> None:
        from ... import invert_multisite_footprints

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

    @builder.command(
        "invert-source",
        "--series@series_path!:ex --date-col --value-col --region-cols --alpha --signed:flag=0 --n-bootstrap:int --block-length:int --seed:int --window-days:float --step-days:float --min-window-obs:int",
        OPT_OUT_DIR,
        OPT_CFG,
        arg="matrix",
    )
    def invert_source_cmd(**opts: Any) -> None:
        from ...analysis.transport import invert_source_footprints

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

    @builder.command(
        "cluster-trajectories",
        "--tdumps! --min-hours:float --site --n-clusters:int --max-clusters:int --n-points:int --z-scale:float --metric:ch=euclidean|angle --backend:ch=python|rust --series@series_path:ex --value-col --date-col --tolerance",
        OPT_OUT_DIR,
        arg=None,
    )
    def cluster_trajectories_cmd(**opts: Any) -> None:
        from ...analysis.transport import cluster_trajectories
        from ...io.trajectory import read_trajectory_endpoints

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

    @builder.command(
        "footprint-matrix",
        "--tdumps! --region-file!:ex --min-hours:float --no-blh-coupled:flag=0 --blh-factor:float --decay-hours:float --scavenging-coeff:float",
        OPT_OUT_CFG,
        arg=None,
    )
    def footprint_matrix_cmd(**opts: Any) -> None:
        from ...analysis.transport import build_footprint_matrix
        from ...io.trajectory import load_source_regions, read_trajectory_endpoints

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
