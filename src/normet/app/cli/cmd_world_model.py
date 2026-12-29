"""World model benchmarks, fitting and rollout."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from ._common import (
    _SEED,
    OPT_CFG,
    OPT_OUT,
    CommandBuilder,
    _cfg_float,
    _cfg_from_opts,
    _cfg_int,
    _finite_or_none,
    _json_clean,
    _load_pool,
    _load_table,
    _parse_model_config,
    _pool_record,
    _require_option,
    _save_table,
    _split_csv,
    _write_json,
)


def _register_benchmark(builder: CommandBuilder) -> None:
    click = builder.click

    @builder.command(
        "world-benchmark",
        "--families --methods --n-days:int --n-samples:int --noise-sd:float --seed:int --normalise-method --sweep:flag=0 --lambdas --floor-clip-quantile:float",
        OPT_OUT,
        "--summary@summary_path:out",
        OPT_CFG,
        arg=None,
    )
    def world_benchmark_cmd(**opts: Any) -> None:
        from ...utils._config import DEFAULT_SEED
        from ...world_model.benchmarks import benchmark_interaction_sweep, benchmark_world_models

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


def _parse_wm_background(raw: Any, click: Any) -> float | str | dict[str, Any] | None:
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


def _run_world_model_do_all(input_path: Path, cfg: dict[str, Any], click: Any) -> None:
    from ... import do_all, make_run, save_run
    from ...core.exceptions import ConfigError
    from ...core.specs import ReferenceClimateSpec

    targets = _split_csv(_require_option(cfg, "target", "--target")) or []
    covs = _split_csv(_require_option(cfg, "covariates", "--covariates")) or []
    if not targets:
        raise click.UsageError("--target must name at least one column")
    if not covs:
        raise click.UsageError("--covariates must name at least one column")
    mcfg = dict(_parse_model_config(cfg.get("model_config")) or {})
    explicit_wm: dict[str, Any] = {}
    if cfg.get("met_head") is not None:
        explicit_wm["met_head"] = str(cfg["met_head"])
    if cfg.get("wm_backend") is not None:
        explicit_wm["backend"] = str(cfg["wm_backend"])
    if cfg.get("met_interactions"):
        explicit_wm["met_interactions"] = True
    if cfg.get("background") is not None:
        explicit_wm["background"] = _parse_wm_background(cfg["background"], click)
    if cfg.get("bg_quantile") is not None:
        explicit_wm["bg_quantile"] = float(cfg["bg_quantile"])
    for k, v in explicit_wm.items():
        if k in mcfg and mcfg[k] != v:
            raise click.UsageError(f"--{k.replace('_', '-')} conflicts with --model-config[{k!r}]")
        mcfg[k] = v
    df = _load_table(input_path)
    variables = _split_csv(cfg.get("resample_vars")) or _split_csv(cfg.get("variables_resample"))
    pool_df = None
    pool_record: dict[str, Any] = {}
    if cfg.get("resample_data"):
        pp = Path(cfg["resample_data"])
        drawn = variables or [
            c for c in covs if c not in ("date_unix", "day_julian", "weekday", "hour")
        ]
        pool_df, dropped = _load_pool(pp, drawn, "do-all")
        pool_record = _pool_record(pp, pool_df, dropped)
    climate_spec = None
    if cfg.get("climate") == "static" and cfg.get("static_start"):
        climate_spec = ReferenceClimateSpec(
            mode="static_climatology",
            static_window=(str(cfg["static_start"]), str(cfg["static_end"])),
        )
    seed = _cfg_int(cfg, "seed", _SEED)
    do_kw: dict[str, Any] = {
        "engine": "world_model",
        "covariates": covs,
        "variables_resample": variables,
        "model_config": mcfg or None,
        "n_samples": int(cfg["n_samples"]) if cfg.get("n_samples") is not None else None,
        "paired": cfg.get("paired"),
        "integration": cfg.get("integration"),
        "resample_df": pool_df,
        "split_method": cfg.get("split_method"),
        "train_fraction": float(cfg["train_fraction"])
        if cfg.get("train_fraction") is not None
        else None,
        "embargo": int(cfg["embargo"]) if cfg.get("embargo") is not None else None,
        "climate_spec": climate_spec,
        "seed": seed,
        "verbose": True,
    }
    try:
        out, model, df_prep = do_all(
            df=df,
            target=targets if len(targets) > 1 else targets[0],
            **{k: v for k, v in do_kw.items() if v is not None},
        )
    except ConfigError as exc:
        raise click.UsageError(str(exc)) from exc
    arc = make_run(
        result=out,
        model=model,
        df_prep=df_prep,
        df=df,
        kind="do_all",
        config={**cfg, "engine": "world_model", "backend": "world_model"},
        seed=seed,
        extra=pool_record or None,
    )
    out_p = Path(cfg["out_path"])
    _save_table(out.rename_axis("date").reset_index(), out_p, metadata=arc.metadata)
    mp = str(model.save(Path(cfg["model_out"]))) if cfg.get("model_out") else None
    if cfg.get("run_path"):
        paths = save_run(arc, cfg["run_path"])
        click.echo(f"[do-all:world_model] archived run → {paths['artifact']}")
    gain = {
        k: float(v)
        for k, v in (
            model.audit(df_prep, nonlinear=False).get("separability_gain") or {}
            if hasattr(model, "audit")
            else {}
        ).items()
    }
    wm_meta = dict(out.attrs.get("normalise_integration") or {})
    wm_cfg = getattr(model, "config", None)
    summary: dict[str, Any] = {
        "species": list(getattr(model, "_species", targets)),
        "met_vars": list(getattr(model, "_met_cols", covs)),
        "rows": int(len(out)),
        "met_head": getattr(wm_cfg, "met_head", mcfg.get("met_head", "gam")),
        "backend": getattr(wm_cfg, "backend", mcfg.get("backend", "separable")),
        "integration": cfg.get("integration") or "auto",
        "normalise_integration": wm_meta.get("route"),
        "met_interactions": getattr(wm_cfg, "met_interactions", "auto"),
        "background": getattr(wm_cfg, "background", None),
        "bg_quantile": float(getattr(wm_cfg, "bg_quantile", 0.05)),
        "n_samples": _cfg_int(cfg, "n_samples", 100),
        "paired": cfg.get("paired") is not False,
        "separability_gain": gain,
        **({"model_path": mp} if mp is not None else {}),
    }
    if (bg_arr := getattr(model, "_bg_offset", None)) is not None and len(bg_arr) == len(
        summary["species"]
    ):
        summary["bg_offset"] = {
            s: float(b) for s, b in zip(summary["species"], bg_arr, strict=True)
        }
    if cfg.get("summary_path"):
        _write_json(Path(cfg["summary_path"]), _json_clean(summary), newline=True)
    click.echo(
        f"[do-all:world_model] {len(summary['species'])} species × {len(out):,} rows → {out_p}; "
        f"rho_lb_reduction {gain.get('rho_lb_reduction', float('nan')):+.3f}"
        + (f"; model -> {mp}" if mp else "")
    )


def _run_shock_ssm_do_all(input_path: Path, cfg: dict[str, Any], click: Any) -> None:
    from ...core.exceptions import ConfigError
    from ...world_model.shock_ssm import ShockSSMConfig, ShockSSMWorldModel

    target = _require_option(cfg, "target", "--target")
    met_vars = _split_csv(_require_option(cfg, "covariates", "--covariates")) or []
    if not met_vars:
        raise click.UsageError("--covariates must name at least one meteorological column")
    mcfg = dict(_parse_model_config(cfg.get("model_config")) or {})
    if cfg.get("met_head") is not None:
        if "met_head" in mcfg and str(mcfg["met_head"]) != str(cfg["met_head"]):
            raise click.UsageError("--met-head conflicts with --model-config['met_head']")
        met_head = str(cfg["met_head"])
    else:
        met_head = str(mcfg.get("met_head") or "gam")
    if met_head not in ("gam", "tree"):
        raise click.UsageError(
            f"--engine shock_ssm supports --met-head gam or tree, got {met_head!r}"
        )
    ssm_kw: dict[str, Any] = {
        **mcfg,
        "train_size": int(cfg["train_size"])
        if cfg.get("train_size") is not None
        else mcfg.get("train_size"),
        "embargo": _cfg_int(cfg, "embargo", int(mcfg.get("embargo", 1))),
        "transform": cfg.get("transform") or mcfg.get("transform", "log"),
        "met_head": met_head,
        "allow_gaps": not bool(cfg.get("no_gaps"))
        if cfg.get("no_gaps") is not None
        else bool(mcfg.get("allow_gaps", True)),
        "n_knots": _cfg_int(cfg, "n_knots", int(mcfg.get("n_knots", 4))),
        "rounds": _cfg_int(cfg, "rounds", int(mcfg.get("rounds", 3))),
        "lambda_1": float(cfg["lambda_1"])
        if cfg.get("lambda_1") is not None
        else mcfg.get("lambda_1"),
        "lambda_2": float(cfg["lambda_2"])
        if cfg.get("lambda_2") is not None
        else mcfg.get("lambda_2"),
        "n_boot": _cfg_int(cfg, "n_boot", int(mcfg.get("n_boot", 499))),
        "seed": _cfg_int(cfg, "seed", int(mcfg.get("seed", 42))),
    }
    try:
        ssm_cfg = ShockSSMConfig(**ssm_kw)
        res = (
            ShockSSMWorldModel(ssm_cfg)
            .fit(_load_table(input_path), target, met_vars)
            .normalise(paired=cfg.get("paired") is not False)
        )
    except (ConfigError, TypeError) as exc:
        raise click.UsageError(str(exc)) from exc
    out_p = Path(cfg["out_path"])
    _save_table(res.df.rename_axis("date").reset_index(), out_p)
    if cfg.get("events_out"):
        _save_table(res.events, Path(cfg["events_out"]))
    if cfg.get("states_out"):
        _save_table(res.states.rename_axis("date").reset_index(), Path(cfg["states_out"]))
    if cfg.get("summary_path"):
        _write_json(
            Path(cfg["summary_path"]),
            _json_clean(
                {
                    "target": target,
                    "met_vars": met_vars,
                    "rows": int(len(res.df)),
                    "n_events": int(len(res.events)),
                    "metadata": dict(res.metadata),
                    "events": res.events.to_dict("records"),
                }
            ),
            newline=True,
        )
    click.echo(
        f"[do-all:shock_ssm] {len(res.df):,} rows, {len(res.events)} event(s) "
        f"(met_head={ssm_cfg.met_head}, missing={res.metadata['n_missing_steps']}) -> {out_p}"
    )


def _register_rollout(builder: CommandBuilder) -> None:
    click = builder.click

    @builder.command(
        "rollout",
        "--model@model_path!:ex --start! --end! --scenario@scenario_path:ex",
        click.option("--shift", "shifts", multiple=True, metavar="COL=+VAL|*VAL"),
        "--disturbance-scale:float",
        click.option("--species-scale", "species_scales", multiple=True, metavar="SPECIES=FACTOR"),
        "--no-ar-carryover:flag=0 --n-boot:int --block-hours:int --seed:int",
        OPT_OUT,
        "--summary@summary_path:out",
        OPT_CFG,
    )
    def world_rollout_cmd(input: Path, **opts: Any) -> None:
        from ...world_model.latent_wm import SeparableWorldModel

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
