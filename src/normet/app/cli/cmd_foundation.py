"""Chronos inference, fine-tuning, imputation and evaluation commands."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd

from ...utils._lazy import require
from ._common import (
    _SEED,
    OPT_CHRONOS,
    OPT_OUT_CFG,
    CommandBuilder,
    _cfg_float,
    _cfg_from_opts,
    _cfg_int,
    _load_pool,
    _load_table,
    _parse_groups,
    _require_option,
    _save_interaction_outputs,
    _save_table,
    _split_csv,
)


def _prep_chronos(df: pd.DataFrame, date_col: str, cols: list[str], tag: str) -> pd.DataFrame:
    from ...foundation import to_regular_index

    click = require("click", hint="pip install click")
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
    from ...foundation import DEFAULT_MODEL, ChronosEstimator

    click = require("click", hint="pip install click")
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


def _register(builder: CommandBuilder) -> None:
    click = builder.click

    @builder.command(
        "deweather",
        "--target~ --met-vars~ --date-col --n-samples:int --quantiles --resample-data:ex",
        OPT_CHRONOS,
        "--method:ch=deweather|icn --task-mode:ch=historical_deweather|origin_forecast|pre_intervention_frozen --freeze-at --direction:ch=forward|reverse|bidirectional --gap-h:int --pairing:ch=auto|additive|ratio|log_ratio|rank --point-estimate:ch=median|quantile_mean --debias/--no-debias --log-transform:flag=0 --include-factual:flag=0 --surprise-tau:float --save-bank:out --bank@bank_path:ex --placebo-audit:flag=0 --placebo-horizon:int --placebo-out:out --placebo-plot:out --seed:int",
        click.option("--estimate", hidden=True),  # removed: says where the paired estimate is
        OPT_OUT_CFG,
    )
    def deweather_cmd(input: Path, **opts: Any) -> None:
        import numpy as np

        from ...core.exceptions import ConfigError
        from ...foundation import (
            ChronosRunner,
            resolve_chronos_run_spec,
        )
        from ...foundation.run_spec import ESTIMATE_REMOVED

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
            from ...foundation import ICNDrawBank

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
                from ...foundation import debias_icn_residuals

                icn_res = debias_icn_residuals(
                    icn_res,
                    _prep_chronos(df, cfg.get("date_col") or "date", met, "deweather"),
                    met_cols=met,
                    seed=_cfg_int(cfg, "seed", _SEED),
                )
            out_bank = icn_res.to_normet_frame(include_factual=include_factual)
            import datetime as _dt

            from ...utils.cache import dependency_versions
            from ...utils.provenance import _normet_version, source_fingerprint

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
                from ...foundation import (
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

    @builder.command(
        "finetune",
        "--target~ --met-vars~ --date-col --mode:ch=lora|full --steps@num_steps:int --batch-size:int --learning-rate:float --device --context-length:int --prediction-length:int --model-name --model-path:ex --seed:int",
        OPT_OUT_CFG,
    )
    def finetune_cmd(input: Path, **opts: Any) -> None:
        import tempfile

        from ...foundation import FINETUNE_MODEL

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

    @builder.command(
        "icn-decompose",
        "--target~ --met-vars~ --date-col",
        OPT_CHRONOS,
        "--estimate:ch=level|paired --groups --attribution:ch=sequential|shapley --n-permutations:int --interactions:flag --include-diagnostics:flag --seed:int --interactions-out:out",
        OPT_OUT_CFG,
    )
    def icn_decompose_cmd(input: Path, **opts: Any) -> None:
        from ...foundation import ICNDesign, add_calendar_covariates, icn_decompose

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


def _register_evaluation(builder: CommandBuilder) -> None:
    click = builder.click

    @builder.command(
        "impute",
        "--target~ --met-vars --date-col --direction:ch=bidirectional|forward|backward --max-gap:int --quantiles --calibrate:flag",
        OPT_CHRONOS,
        OPT_OUT_CFG,
    )
    def impute_cmd(input: Path, **opts: Any) -> None:
        from ...foundation import calibrate_quantiles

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

    @builder.command(
        "backtest",
        "--target~ --met-vars --date-col --horizon:int --stride:int --calibrate:flag --calibration-frac:float --predictions-out:out --target-aggregation:ch=max|mean --vintage-data:ex --weather-source:ch=era5_reanalysis|historical_obs|operational_forecast|climatology|synthetic|unknown --thresholds --site --lead-offsets --stratified-out:out --manifest-out:out",
        OPT_CHRONOS,
        OPT_OUT_CFG,
    )
    def backtest_cmd(input: Path, **opts: Any) -> None:
        from ... import make_run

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

    @builder.command(
        "calibration",
        "--observed@obs_col --predicted@pred_col --bins:int --strategy:ch=quantile|uniform",
        OPT_OUT_CFG,
    )
    def calibration_cmd(input: Path, **opts: Any) -> None:
        from ... import calibration_curve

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

    @builder.command(
        "events",
        "--value-col,--target@value_col~ --date-col --method:ch=iqr|isolation|stl_residual|chronos --covariates --k:float --alpha:float --min-length:int --direction:ch=both|high|low --adaptive:flag --seed:int",
        OPT_CHRONOS,
        OPT_OUT_CFG,
    )
    def events_cmd(input: Path, **opts: Any) -> None:
        from ... import detect_events

        cfg = _cfg_from_opts(opts)
        vc, df = _require_option(cfg, "value_col", "--value-col"), _load_table(input)
        if vc == "long-term" and vc not in df.columns:
            from ... import long_term_series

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
