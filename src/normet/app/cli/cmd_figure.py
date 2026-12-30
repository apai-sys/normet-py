"""Plot rendering and publication figure export."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from ._common import (
    OPT_OUT,
    CommandBuilder,
    _date_indexed_frame,
    _interaction_matrix_paths,
    _load_table,
    _merge_cli_over_yaml,
    _read_json_dict,
    _split_csv,
)


def _render_figure(df: pd.DataFrame, cfg: dict[str, Any], click: Any) -> Any:
    import numpy as np

    from ...viz import plotting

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
        from ... import plot_embedding_diagnostics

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
        from ...analysis.transport import ReceptorGridResult
        from ...io.trajectory import load_source_regions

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
        from ...analysis.transport import FootprintInversionResult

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
        from ...viz.world_model_plots import plot_rollout as plot_world_rollout
        from ...world_model.latent_wm import TrajectoryRolloutResult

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
        from ...viz.world_model_plots import (
            plot_separability_landscape as plot_world_landscape,
        )
        from ...world_model.latent_wm import SeparableWorldModel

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
        from ...causal import plot_event_study

        kw: dict[str, Any] = {
            "band": _date_indexed_frame(_load_table(Path(cfg["band_path"])))
            if cfg.get("band_path")
            else None,
            **({"title": title} if title is not None else {}),
        }
        return getattr(d := plot_event_study(df, cutoff_date=_need_cutoff(), **kw), "figure", d)
    if kind == "scm-placebo":
        from ...causal import plot_effect_with_bands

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
        from ...causal import plot_uncertainty_bands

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
        from ...viz.plotting import plot_anomaly_scores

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
    from ...analysis.transport import TrajectoryClusterResult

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


def _register(builder: CommandBuilder) -> None:
    click = builder.click

    @builder.command(
        "figure",
        "--kind:ch=normalise|decomposition|imputation|clusters|embedding|attention|pdp|chronos-pdp|scm|honest-did|receptor-grid|footprints|world-rollout|separability-landscape|shapley|scm-event-study|scm-placebo|scm-uncertainty|anomalies|polar|roses|cycles|series=normalise --summary@summary_path:ex --labels@labels_path:ex --time@time_path:ex --tsv@tsv_path:ex --show-tsv:flag=0 --cutoff --method@did_method:ch=relative_magnitude|level_magnitude|smoothness --ci-level:float --breakdown-m:float --grid-method:ch=wcwt|wpscf --grid-res:float --receptor-lat:float --receptor-lon:float --n-matched:int --region-file@region_files:multi_ex --contributions@contributions_path:ex --rolling@rolling_path:ex --r2:float --rmse:float --model@model_path:ex --species --gammas --stat:ch=std|mean --std-matrix@std_matrix_path:ex --mean-matrix@mean_matrix_path:ex --band@band_path:ex --score@score_path:ex --events@events_path:ex --value-col --wd-col --ws-col --statistic --columns --cycles --ci-low --ci-high --resample --threshold:float --panel-letters:ch=none|a|(a)|A|(A)=none --panel-start=a --panel-bold/--panel-plain=1 --panel-size:float=8.0 --preset:ch=elsevier|nature|copernicus|acs=elsevier --width-mm:float --height-mm:float --titles/--no-titles --formulas/--no-formulas=1",
        click.option(
            "--legend-loc",
            "legend_loc",
            type=click.Choice(
                ["as-drawn", "best", "upper right", "upper left", "lower right", "lower left"]
            ),
            default="as-drawn",
        ),
        "--legend-columns:int=0 --legend-size:float --legend-frame/--no-legend-frame --line-width:float --marker-size:float --tick-size:float --tick-rotation:float --colorbar-width-mm:float --colorbar-height-mm:float --colorbar-loc:ch=as-drawn|right|left|top|bottom=as-drawn --format@fmt:ch=pdf|png|svg|tiff=pdf --dpi:int --title",
        OPT_OUT,
    )
    def figure_cmd(**opts: Any) -> None:
        """Render a finished result table at publication print dimensions."""
        import matplotlib

        matplotlib.use("Agg", force=True)
        from ...viz.figstyle import (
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
