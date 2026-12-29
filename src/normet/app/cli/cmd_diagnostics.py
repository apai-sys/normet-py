"""Partial dependence, attribution, site embeddings and uncertainty."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from ...utils._atomic import atomic_output
from ._common import (
    _SEED,
    OPT_CFG,
    OPT_OUT,
    OPT_OUT_CFG,
    CommandBuilder,
    _cfg_from_opts,
    _cfg_int,
    _load_table,
    _require_option,
    _save_table,
    _split_csv,
    _write_json,
)
from .cmd_foundation import _load_chronos, _prep_chronos


def _register_analyse(builder: CommandBuilder) -> None:
    click = builder.click

    @builder.command(
        "pdp", "--vars@var_list --kind:ch=pdp|ale --grid-points:int --bins:int", OPT_OUT, arg="run"
    )
    def pdp_cmd(run: Path, **opts: Any) -> None:
        from ... import ale, pdp
        from ...utils.provenance import load_run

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

    @builder.command(
        "uncertainty", "--covariates --n-models:int --n-samples:int --seed:int", OPT_OUT, arg="run"
    )
    def uncertainty_cmd(run: Path, **opts: Any) -> None:
        from ... import decompose_uncertainty
        from ...utils.provenance import load_run
        from ...world_model.latent_wm import SeparableWorldModel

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


def _register_chronos(builder: CommandBuilder) -> None:
    click = builder.click

    @builder.command(
        "pdp",
        "--target~ --met-vars --date-col --vars@var_list --grid-points:int --n-anchors:int --quantile-range --horizon:int --quantiles --past-only --device --model-path:ex --context-length:int --prediction-length:int",
        OPT_OUT_CFG,
    )
    def chronos_pdp_cmd(input: Path, **opts: Any) -> None:
        from ... import chronos_pdp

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

    @builder.command(
        "attention",
        "--target~ --anchor --met-vars --date-col --horizon:int --past-only --layers --device --model-name --model-path:ex --context-length:int --prediction-length:int --out@out_path!:dir",
        OPT_CFG,
    )
    def chronos_attention_cmd(input: Path, **opts: Any) -> None:
        from ... import chronos_attention_attribution
        from ...foundation import FINETUNE_MODEL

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

    @builder.command(
        "embed-sites",
        "--site-col --value-col --date-col --context-length:int --batch-size:int --min-coverage:float --device --group-col --k-range --metric --projection --components:int --seed:int --figure@figure_path:out --out@out_path!:dir",
        OPT_CFG,
    )
    def embed_sites_cmd(input: Path, **opts: Any) -> None:
        import numpy as np

        from ... import embed_multisite, embedding_projection, silhouette_curve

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
            from ... import plot_embedding_diagnostics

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
