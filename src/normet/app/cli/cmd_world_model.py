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
    _load_table,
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


def _register(builder: CommandBuilder) -> None:
    click = builder.click

    @builder.command(
        "world-model",
        "--target@targets~ --met@met_vars~ --met-head:ch=gam|linear|poly|tree --model-backend@wm_backend:ch=separable|torch --n-samples:int --method@wm_method:ch=auto|exact|mc --met-interactions:flag --background --bg-quantile:float --unpaired:flag --seed:int",
        OPT_OUT,
        "--summary@summary_path:out --model-out:out",
        OPT_CFG,
    )
    def world_model_cmd(input: Path, **opts: Any) -> None:
        from ...world_model import WorldModelConfig, fit_world_model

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

    @builder.command(
        "world-rollout",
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

    @builder.command(
        "shock-ssm",
        "--target~ --met@met_vars~ --met-head:ch=gam|tree --transform:ch=log|identity --train-size:int --embargo:int --no-gaps:flag=0 --n-knots:int --rounds:int --lambda-1:float --lambda-2:float --n-boot:int --unpaired:flag --seed:int --events-out:out --states-out:out --summary@summary_path:out",
        OPT_OUT,
        OPT_CFG,
    )
    def shock_ssm_cmd(input: Path, **opts: Any) -> None:
        from ...world_model.shock_ssm import ShockSSMConfig, ShockSSMWorldModel

        cfg = _cfg_from_opts(opts)
        target = _require_option(cfg, "target", "--target")
        met_vars = _split_csv(_require_option(cfg, "met_vars", "--met")) or []
        if not met_vars:
            raise click.UsageError("--met must name at least one meteorological column")
        ssm_cfg = ShockSSMConfig(
            train_size=int(cfg["train_size"]) if cfg.get("train_size") is not None else None,
            embargo=_cfg_int(cfg, "embargo", 1),
            transform=cfg.get("transform") or "log",
            met_head=cfg.get("met_head") or "gam",
            allow_gaps=not bool(cfg.get("no_gaps")),
            n_knots=_cfg_int(cfg, "n_knots", 4),
            rounds=_cfg_int(cfg, "rounds", 3),
            lambda_1=float(cfg["lambda_1"]) if cfg.get("lambda_1") is not None else None,
            lambda_2=float(cfg["lambda_2"]) if cfg.get("lambda_2") is not None else None,
            n_boot=_cfg_int(cfg, "n_boot", 499),
            seed=_cfg_int(cfg, "seed", 42),
        )
        res = (
            ShockSSMWorldModel(ssm_cfg)
            .fit(_load_table(input), target, met_vars)
            .normalise(paired=not bool(cfg.get("unpaired")))
        )
        out_p = Path(cfg["out_path"])
        _save_table(res.df.rename_axis("date").reset_index(), out_p)
        if cfg.get("events_out"):
            _save_table(res.events, Path(cfg["events_out"]))
        if cfg.get("states_out"):
            _save_table(res.states.rename_axis("date").reset_index(), Path(cfg["states_out"]))
        if cfg.get("summary_path"):
            import numpy as np

            def _clean(v: Any) -> Any:
                if isinstance(v, pd.Timestamp):
                    return v.isoformat()
                if isinstance(v, (bool, np.bool_)):
                    return bool(v)
                if isinstance(v, (int, np.integer)):
                    return int(v)
                if isinstance(v, (float, np.floating)):
                    return _finite_or_none(float(v))
                return v

            meta_json = {str(k): _clean(v) for k, v in res.metadata.items()}
            events_json = [
                {str(k): _clean(v) for k, v in row.items()} for row in res.events.to_dict("records")
            ]
            _write_json(
                Path(cfg["summary_path"]),
                {
                    "target": target,
                    "met_vars": met_vars,
                    "rows": int(len(res.df)),
                    "n_events": int(len(res.events)),
                    "metadata": meta_json,
                    "events": events_json,
                },
                newline=True,
            )
        click.echo(
            f"[shock-ssm] {len(res.df):,} rows, {len(res.events)} event(s) "
            f"(met_head={ssm_cfg.met_head}, missing={res.metadata['n_missing_steps']}) -> {out_p}"
        )
