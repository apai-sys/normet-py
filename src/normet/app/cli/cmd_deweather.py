"""Unified normalisation, two-step training, decomposition, trends and diagnosis commands."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from ...core._choices import (
    CLI_INTEGRATION_METHODS,
    CLIMATE_MODES,
    DO_ALL_ENGINES,
    SPLIT_METHODS,
)
from ._common import (
    _CALENDAR,
    _SEED,
    OPT_CFG,
    OPT_CHRONOS,
    OPT_OUT,
    OPT_OUT_CFG,
    CommandBuilder,
    _cfg_float,
    _cfg_from_opts,
    _cfg_int,
    _json_clean,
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
    _write_json,
    _write_text,
)

_TREE_ONLY_OPTS = (
    "tree_backend",
    "n_strata",
    "n_anchors",
    "sampling",
    "control_variates",
    "block_mode",
    "block_hours",
)
_DML_ONLY_OPTS = ("dml_cutoff_days", "dml_n_harmonics")
_WM_ONLY_OPTS = ("wm_backend", "met_interactions", "background", "bg_quantile", "model_out")
_CHRONOS_ONLY_OPTS = (
    "chronos_mode",
    "task_mode",
    "freeze_at",
    "direction",
    "gap_h",
    "pairing",
    "point_estimate",
    "debias",
    "include_factual",
    "surprise_tau",
    "save_bank",
    "bank_path",
    "placebo_audit",
    "placebo_horizon",
    "placebo_out",
    "placebo_plot",
    "quantiles",
    "device",
    "context_length",
    "prediction_length",
    "model_name",
    "model_path",
)
_SHOCK_ONLY_OPTS = (
    "transform",
    "train_size",
    "no_gaps",
    "n_knots",
    "rounds",
    "lambda_1",
    "lambda_2",
    "n_boot",
    "events_out",
    "states_out",
)
_IV_ONLY_OPTS = ("synoptic", "feedback_vars", "iv_mode")
_INTEGRATION_ENGINES = frozenset({"tree", "crossfit", "dml", "world_model"})
_TREE_ENGINES = frozenset({"tree", "crossfit", "dml"})
_FLAG_NAMES = {
    "bank_path": "--bank",
    "summary_path": "--summary",
}


def _flag_label(key: str) -> str:
    return _FLAG_NAMES.get(key, f"--{key.replace('_', '-')}")


_TRISTATE_OPTS = frozenset({"paired", "debias"})


def _is_set(cfg: dict[str, Any], key: str) -> bool:
    v = cfg.get(key)
    if key in _TRISTATE_OPTS:
        return v is not None
    return v is not None and v is not False


def _validate_do_all_opts(cfg: dict[str, Any], engine: str, climate: str, click: Any) -> None:
    def _reject(keys: tuple[str, ...], reason: str) -> None:
        if bad := [_flag_label(k) for k in keys if _is_set(cfg, k)]:
            raise click.UsageError(f"{', '.join(bad)} {reason}")

    if engine not in _TREE_ENGINES:
        _reject(_TREE_ONLY_OPTS, "only apply to --engine tree|crossfit|dml")
    if engine != "dml":
        _reject(_DML_ONLY_OPTS, "only apply to --engine dml")
    if engine != "world_model":
        _reject(_WM_ONLY_OPTS, "only apply to --engine world_model")
    if engine not in ("world_model", "shock_ssm") and _is_set(cfg, "met_head"):
        raise click.UsageError("--met-head only applies to --engine world_model or shock_ssm")
    if engine != "chronos":
        _reject(_CHRONOS_ONLY_OPTS, "only apply to --engine chronos")
    if engine != "shock_ssm":
        _reject(_SHOCK_ONLY_OPTS, "only apply to --engine shock_ssm")
    if engine != "iv":
        _reject(_IV_ONLY_OPTS, "only apply to --engine iv")
    if engine not in _INTEGRATION_ENGINES and _is_set(cfg, "integration"):
        raise click.UsageError(
            f"--integration does not apply to --engine {engine}; "
            "it applies to tree, crossfit, dml, or world_model"
        )
    if engine in ("shock_ssm", "iv"):
        _reject(
            (
                "resample_data",
                "stratify_by",
                "run_path",
                "n_samples",
                "split_method",
                "train_fraction",
                "log_transform",
            ),
            f"do not apply to --engine {engine}",
        )
        if engine == "iv":
            _reject(
                ("covariates", "resample_vars", "paired", "seed", "n_cores"),
                "do not apply to --engine iv",
            )
        if engine == "shock_ssm":
            _reject(("cv_folds", "n_cores"), "do not apply to --engine shock_ssm")
    if engine == "chronos":
        _reject(
            ("split_method", "train_fraction", "embargo", "cv_folds", "n_cores", "stratify_by"),
            "do not apply to --engine chronos",
        )
    if engine == "world_model":
        _reject(
            ("cv_folds", "log_transform", "stratify_by", "n_cores"),
            "do not apply to --engine world_model",
        )
    if engine == "tree" and _is_set(cfg, "cv_folds"):
        raise click.UsageError("--cv-folds requires --engine crossfit, dml, or iv")

    if cfg.get("climate") == "record" and _is_set(cfg, "resample_data"):
        raise click.UsageError(
            "--climate record conflicts with --resample-data; omit --climate or use --climate static"
        )
    if climate != "record" and engine in ("shock_ssm", "iv"):
        raise click.UsageError(f"--climate {climate} does not apply to --engine {engine}")
    if climate in ("shifting", "dual_penalty") and engine != "tree":
        raise click.UsageError(f"--climate {climate} requires --engine tree")
    if (
        climate == "static"
        and engine == "chronos"
        and (_is_set(cfg, "static_start") or _is_set(cfg, "static_end"))
    ):
        raise click.UsageError(
            "--engine chronos with --climate static uses --resample-data, not --static-start/--static-end"
        )
    if climate not in ("static", "dual_penalty"):
        _reject(("static_start", "static_end"), "require --climate static or dual_penalty")
    if climate not in ("shifting", "dual_penalty"):
        _reject(("shifting_years",), "requires --climate shifting or dual_penalty")
    if climate != "dual_penalty":
        _reject(("trends_out",), "requires --climate dual_penalty")
    if climate == "static":
        has_win = _is_set(cfg, "static_start") or _is_set(cfg, "static_end")
        has_pool = _is_set(cfg, "resample_data")
        if has_win and has_pool:
            raise click.UsageError(
                "--climate static accepts either --resample-data or --static-start/--static-end, not both"
            )
        if not has_win and not has_pool:
            raise click.UsageError(
                "--climate static requires --resample-data or both --static-start and --static-end"
            )
        if has_win and not (_is_set(cfg, "static_start") and _is_set(cfg, "static_end")):
            raise click.UsageError(
                "--climate static window requires both --static-start and --static-end"
            )
        if has_win and engine in ("crossfit", "dml"):
            raise click.UsageError(
                "--static-start/--static-end require --engine tree or world_model"
            )
    if climate in ("shifting", "dual_penalty"):
        if _is_set(cfg, "resample_data"):
            raise click.UsageError(f"--climate {climate} cannot be combined with --resample-data")
        if climate == "dual_penalty":
            _require_option(cfg, "static_start", "--static-start")
            _require_option(cfg, "static_end", "--static-end")
    if cfg.get("block_mode") == "markov" and not (
        cfg.get("block_hours") is not None and int(cfg["block_hours"]) > 1
    ):
        raise click.UsageError("--block-mode markov needs --block-hours > 1")


def _register_core(builder: CommandBuilder) -> None:
    from ...backends import backend_registry
    from . import cmd_foundation, cmd_physics, cmd_world_model

    click = builder.click
    tree_backend_ch = click.Choice(backend_registry.available)
    train_backend_ch = click.Choice([*backend_registry.available, "world_model"])
    engine_ch = click.Choice(DO_ALL_ENGINES)
    integration_ch = click.Choice(CLI_INTEGRATION_METHODS)
    climate_ch = click.Choice(CLIMATE_MODES)

    integration_options = (
        "--paired/--no-paired",
        click.option("--integration", type=integration_ch, default=None),
        "--n-strata:int --n-anchors:int",
    )
    split_options = (
        click.option("--split-method", type=click.Choice(SPLIT_METHODS), default=None),
        "--embargo:int --train-fraction:float",
    )

    @builder.command(
        "do-all",
        "--target~ --covariates~ --resample-vars~ --date-col",
        click.option("--engine", type=engine_ch, default=None),
        click.option("--tree-backend", type=tree_backend_ch, default=None),
        click.option("--climate", type=climate_ch, default=None),
        split_options,
        integration_options,
        "--n-samples:int --seed:int --n-cores:int --model-config --log-transform:flag --cv-folds:int",
        "--sampling:ch=iid|balanced --control-variates:flag --block-mode:ch=independent|markov --block-hours:int --dml-cutoff-days:float --dml-n-harmonics:int",
        "--resample-data:ex --static-start~ --static-end~ --shifting-years:int --stratify-by --trends-out:out",
        "--met-head:ch=gam|linear|poly|tree --wm-backend:ch=separable|torch --met-interactions:flag --background --bg-quantile:float --model-out:out",
        "--chronos-mode:ch=icn|deweather --task-mode:ch=historical_deweather|origin_forecast|pre_intervention_frozen --freeze-at --direction:ch=forward|reverse|bidirectional --gap-h:int --pairing:ch=auto|additive|ratio|log_ratio|rank --point-estimate:ch=median|quantile_mean --debias/--no-debias --include-factual:flag --surprise-tau:float --save-bank:out --bank@bank_path:ex --placebo-audit:flag --placebo-horizon:int --placebo-out:out --placebo-plot:out --quantiles --model-name",
        OPT_CHRONOS,
        "--transform:ch=log|identity --train-size:int --no-gaps:flag --n-knots:int --rounds:int --lambda-1:float --lambda-2:float --n-boot:int --events-out:out --states-out:out",
        "--synoptic --feedback-vars --iv-mode:ch=2sls|control_function",
        OPT_OUT,
        "--run-path:out --summary@summary_path:out",
        OPT_CFG,
    )
    def do_all_cmd(input: Path, **opts: Any) -> None:
        """Unified meteorological normalisation across all engines, integration modes and climates."""
        from dataclasses import fields

        from ... import do_all, make_run, save_run
        from ...core.exceptions import ConfigError
        from ...core.specs import ReferenceClimateSpec
        from ...pipeline.do_all import SingleConfig

        cfg = _cfg_from_opts(opts)
        engine = str(cfg.get("engine") or "tree")
        climate = str(cfg.get("climate") or "record")
        _validate_do_all_opts(cfg, engine, climate, click)

        if engine == "chronos":
            cmd_foundation._run_chronos_do_all(input, cfg, click)
            return
        if engine == "world_model":
            cmd_world_model._run_world_model_do_all(input, cfg, click)
            return
        if engine == "shock_ssm":
            cmd_world_model._run_shock_ssm_do_all(input, cfg, click)
            return
        if engine == "iv":
            cmd_physics._run_iv_do_all(input, cfg, click)
            return

        target = _require_option(cfg, "target", "--target")
        covs = _split_csv(_require_option(cfg, "covariates", "--covariates")) or []
        tree_backend = str(cfg.get("tree_backend") or "lightgbm")
        cfg["model_config"] = _parse_model_config(cfg.get("model_config"))
        df = _load_table(input)
        variables = _split_csv(cfg.get("resample_vars")) or _split_csv(
            cfg.get("variables_resample")
        )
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
            "method",
            "cross_fit",
            "normalise_method",
            "stratify_by",
        }
        forwarded = {
            k: v
            for k, v in cfg.items()
            if k in {f.name for f in fields(SingleConfig)} - explicit and v is not None
        }
        if "n_cores" in forwarded:
            nc = int(forwarded["n_cores"])
            forwarded["n_cores"] = nc if nc > 0 else None
        strata = _split_csv(cfg.get("stratify_by"))
        pool_record = None
        if cfg.get("resample_data"):
            drawn = variables or [c for c in covs if c not in _CALENDAR]
            pp = Path(cfg["resample_data"])
            pool, dropped = _load_pool(
                pp,
                drawn,
                "do-all",
                need_date=engine in ("dml", "crossfit"),
            )
            forwarded["resample_df"], pool_record = pool, _pool_record(pp, pool, dropped)

        climate_spec: ReferenceClimateSpec | None = None
        split_method = cfg.get("split_method")
        train_fraction = (
            float(cfg["train_fraction"]) if cfg.get("train_fraction") is not None else None
        )
        n_samples = int(cfg["n_samples"]) if cfg.get("n_samples") is not None else None
        if climate == "static" and cfg.get("static_start"):
            climate_spec = ReferenceClimateSpec(
                mode="static_climatology",
                static_window=(str(cfg["static_start"]), str(cfg["static_end"])),
                stratify_by=tuple(strata) if strata else None,
            )
        elif climate == "shifting":
            climate_spec = ReferenceClimateSpec(
                mode="shifting_climatology",
                shifting_window_years=_cfg_int(cfg, "shifting_years", 1),
                stratify_by=tuple(strata) if strata else None,
            )
            split_method = split_method or "ts"
            train_fraction = 0.8 if train_fraction is None else train_fraction
            forwarded.setdefault("embargo", 1)
            n_samples = 200 if n_samples is None else n_samples
        elif climate == "dual_penalty":
            climate_spec = ReferenceClimateSpec(
                mode="dual_climate_penalty",
                static_window=(str(cfg["static_start"]), str(cfg["static_end"])),
                shifting_window_years=_cfg_int(cfg, "shifting_years", 1),
                stratify_by=tuple(strata) if strata else None,
            )
            split_method = split_method or "ts"
            train_fraction = 0.8 if train_fraction is None else train_fraction
            forwarded.setdefault("embargo", 1)
            n_samples = 200 if n_samples is None else n_samples
        elif strata:
            forwarded["stratify_by"] = strata

        try:
            out, model, df_prep = do_all(
                df=df,
                target=target,
                engine=engine,
                tree_backend=tree_backend,
                integration=cfg.get("integration"),
                covariates=covs,
                variables_resample=variables,
                n_samples=n_samples,
                split_method=split_method,
                train_fraction=train_fraction,
                climate_spec=climate_spec,
                seed=_cfg_int(cfg, "seed", _SEED),
                verbose=True,
                **forwarded,
            )
        except ConfigError as exc:
            raise click.UsageError(str(exc)) from exc

        run_cfg = {
            **cfg,
            "engine": engine,
            "tree_backend": tree_backend,
            "backend": tree_backend,
            "integration": cfg.get("integration") or "auto",
            "climate": climate,
        }
        arc = make_run(
            result=out,
            model=model,
            df_prep=df_prep,
            df=df,
            kind="do_all",
            config=run_cfg,
            seed=_cfg_int(cfg, "seed", _SEED),
            extra=dict(pool_record) if pool_record else None,
        )
        out_p = Path(cfg["out_path"])
        _save_table(out.rename_axis("date").reset_index(), out_p, metadata=arc.metadata)
        if climate == "dual_penalty":
            cp = dict(out.attrs.get("climate_penalty") or {})
            if cfg.get("trends_out") and isinstance(cp.get("trends"), dict):
                trends_df = (
                    pd.DataFrame.from_dict(cp["trends"], orient="index")
                    .rename_axis("component")
                    .reset_index()
                )
                _save_table(trends_df, Path(cfg["trends_out"]))
            if cfg.get("summary_path"):
                _write_json(Path(cfg["summary_path"]), _json_clean(cp), newline=True)
            ratio = cp.get("climate_offset_ratio")
            ratio_txt = "n/a" if ratio is None else f"{100 * float(ratio):.1f}%"
            click.echo(
                f"[do-all:dual_penalty] {len(out):,} rows -> {out_p}; "
                f"offset_ratio={ratio_txt}, dominant={cp.get('climate_penalty_dominant')}"
            )
        else:
            if cfg.get("summary_path"):
                _write_json(Path(cfg["summary_path"]), _json_clean(arc.metadata), newline=True)
            click.echo(f"[do-all] wrote {out_p}")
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
        """Fit and archive a reusable tree or world model (step 1 of two-step normalisation)."""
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
        """Normalise a record using a saved run archive (step 2 of two-step normalisation)."""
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


def _register_analyse(builder: CommandBuilder) -> None:
    from ...backends import backend_registry
    from ...pipeline import CHRONOS_BACKEND, is_chronos_backend

    click = builder.click
    decomp_backend_ch = click.Choice([*backend_registry.available, "world_model", CHRONOS_BACKEND])

    @builder.command(
        "decompose",
        "--target~ --covariates~ --method:ch=emission|meteorology",
        click.option("--backend", type=decomp_backend_ch, default=None),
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
        backend = cfg.get("backend") or "lightgbm"
        if cfg.get("interactions"):
            from ... import shapley_interactions

            if method != "meteorology":
                raise click.UsageError("--interactions applies to --method meteorology")
            if is_chronos_backend(backend):
                raise click.UsageError("--interactions needs a regression backend, not chronos")
            _save_interaction_outputs(
                shapley_interactions(
                    df,
                    target=target,
                    covariates=_split_csv(cfg.get("covariates")),
                    backend=backend,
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
                backend=backend,
                n_samples=n_s,
                seed=_cfg_int(cfg, "seed", _SEED),
                verbose=True,
                **extra,
                **training,
            ).reset_index(),
            out_p,
        )
        click.echo(f"[decompose] wrote {cfg['out_path']}")

    @builder.command(
        "shapley",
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
            backend=cfg.get("backend") or "lightgbm",
            n_samples=int(cfg["n_samples"]) if cfg.get("n_samples") is not None else None,
            groups=_parse_groups(cfg.get("groups")),
            seed=_cfg_int(cfg, "seed", _SEED),
            verbose=True,
        )
        _save_table(res.summary, Path(cfg["out_path"]))
        if cfg.get("decomposition_out"):
            _save_table(res.decomposition.reset_index(), Path(cfg["decomposition_out"]))
        std_p, mean_p = _write_interaction_matrices(res, Path(cfg["out_path"]))
        click.echo(f"[shapley] wrote {cfg['out_path']}\n[shapley] matrices -> {std_p}, {mean_p}")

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
        "rolling",
        "--target~ --covariates~ --resample-vars --window-days:int --step-days:int --n-samples:int --backend --n-cores:int --seed:int",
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


def _register_diagnose(builder: CommandBuilder) -> None:
    click = builder.click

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
