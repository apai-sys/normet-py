"""Training, normalisation, attribution and trend commands."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from ...core._choices import INTEGRATION_METHODS, SPLIT_METHODS
from ._common import (
    _CALENDAR,
    _SEED,
    OPT_CFG,
    OPT_OUT,
    OPT_OUT_CFG,
    CommandBuilder,
    _cfg_float,
    _cfg_from_opts,
    _cfg_int,
    _load_dated_series,
    _load_pool,
    _load_table,
    _load_yaml,
    _merge_cli_over_yaml,
    _parse_groups,
    _parse_model_config,
    _pool_record,
    _require_option,
    _save_interaction_outputs,
    _save_table,
    _single_config,
    _split_csv,
    _write_interaction_matrices,
    _write_text,
)


def _register(builder: CommandBuilder) -> None:
    from ...backends import backend_registry
    from ...pipeline import CHRONOS_BACKEND, CHRONOS_BACKEND_ALIASES, is_chronos_backend

    click = builder.click
    train_backend_ch = click.Choice([*backend_registry.available, "world_model"])
    zs_backend_ch = click.Choice(
        [*backend_registry.available, "world_model", CHRONOS_BACKEND, *CHRONOS_BACKEND_ALIASES]
    )

    integration_options = (
        "--paired/--no-paired",
        click.option("--method", type=click.Choice(INTEGRATION_METHODS), default=None),
        "--n-strata:int --n-anchors:int",
    )
    split_options = (
        click.option("--split-method", type=click.Choice(SPLIT_METHODS), default=None),
        "--embargo:int --train-fraction:float",
    )

    @builder.command(
        "do-all",
        "--target~ --covariates~ --resample-vars~",
        click.option("--backend", type=zs_backend_ch, default=None),
        split_options,
        integration_options,
        "--n-samples:int --seed:int --n-cores:int --model-config --normalise-method:ch=standard|dml --cross-fit/--no-cross-fit --cv-folds:int --control-variates:flag --block-mode:ch=independent|markov --block-hours:int --dml-cutoff-days:float --dml-n-harmonics:int --resample-data:ex",
        OPT_OUT,
        "--run-path:out",
        OPT_CFG,
    )
    def do_all_cmd(input: Path, **opts: Any) -> None:
        from dataclasses import fields

        from ... import do_all, make_run, save_run
        from ...pipeline.do_all import SingleConfig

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
            from ...foundation.estimator import is_chronos_backend as _is_ch_be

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

    @builder.command(
        "train",
        "--target~ --covariates~",
        click.option("--backend", type=train_backend_ch, default=None),
        split_options,
        "--seed:int --n-cores:int --model-config --run-path:out --out@out_path:out",
        OPT_CFG,
    )
    def train_cmd(input: Path, **opts: Any) -> None:
        from ... import make_run, save_run
        from ...pipeline.do_all import _fit_single, _stats_for_member, _train_world_model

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

    @builder.command(
        "normalise",
        "--resample-vars~ --resample-data:ex --n-samples:int --seed:int --auto@auto_converge:flag --convergence-metric:ch=series|global --convergence-tol --stability-streak:int --batch-size:int --max-samples:int --history-out:out",
        integration_options,
        OPT_OUT,
        "--run-path:out",
        OPT_CFG,
        arg="run",
    )
    def normalise_cmd(run: Path, **opts: Any) -> None:
        from ... import make_run, save_run
        from ...foundation.estimator import resolve_n_samples
        from ...pipeline.do_all import _normalise_single, _normalise_world_model
        from ...utils.features import extract_features
        from ...utils.provenance import load_run
        from ...world_model.latent_wm import SeparableWorldModel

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
            from ... import normalise_auto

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
    @builder.command(
        "decompose",
        "--target~ --covariates~ --method:ch=emission|meteorology",
        click.option("--backend", type=zs_backend_ch, default=None),
        "--n-samples:int --seed:int --n-cores:int --split-method:ch=random|ts|month_ts|season_ts --train-fraction:float --model-config --groups --attribution:ch=auto|sequential|shapley --n-permutations:int --interactions:flag --interactions-out:out",
        OPT_OUT_CFG,
    )
    def decompose_cmd(input: Path, **opts: Any) -> None:
        from ... import decompose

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
            from ... import shapley_interactions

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


def _register_interactions(builder: CommandBuilder) -> None:
    click = builder.click

    @builder.command(
        "shapley-interactions",
        "--target~ --covariates~ --backend --n-samples:int --groups --seed:int --decomposition-out:out",
        OPT_OUT_CFG,
    )
    def shapley_interactions_cmd(input: Path, **opts: Any) -> None:
        from ... import shapley_interactions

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


def _register_trends(builder: CommandBuilder) -> None:
    click = builder.click

    @builder.command(
        "trend",
        "--value-col,--target@value_col~ --date-col --seasonal-period:int --block-length:int --n-bootstrap:int --estimator:ch=ols|theil-sen --bootstrap-scheme:ch=moving|residual --aggregate:ch=none|monthly --seed:int",
        OPT_OUT_CFG,
    )
    def trend_cmd(input: Path, **opts: Any) -> None:
        from ... import trend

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

    @builder.command(
        "trend-breaks",
        "--value-col,--target@value_col~ --date-col --max-segments:int --n-bootstrap:int --alpha:float --seasonal-period --seed:int",
        OPT_OUT_CFG,
    )
    def trend_breaks_cmd(input: Path, **opts: Any) -> None:
        from ... import detect_trend_breaks
        from ...analysis.trend import parse_seasonal_period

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

    @builder.command(
        "diagnose",
        "--met@met_path:ex --resample-data@resample_path:ex --train-data@train_path:ex --met-vars --normalised-col --observed-col --model@model_path:ex --no-nonlinear:flag --no-audit-mediation:flag --no-audit-eiv:flag --temp-col --seed:int",
        OPT_OUT_CFG,
    )
    def diagnose_cmd(input: Path, **opts: Any) -> None:
        from ... import diagnose_normalisation, load_run
        from ...agent.readings import separability_report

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

    @builder.command(
        "rolling",
        "--target~ --covariates~ --resample-vars --window-days:int --step-days:int --n-samples:int --backend --coresh@n_cores:int --seed:int",
        OPT_OUT_CFG,
    )
    def rolling_cmd(input: Path, **opts: Any) -> None:
        from ... import rolling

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
