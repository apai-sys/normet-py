"""Chemistry, mediation and meteorological measurement error commands."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ._common import (
    _SEED,
    OPT_OUT,
    OPT_OUT_CFG,
    CommandBuilder,
    _cfg_float,
    _cfg_from_opts,
    _cfg_int,
    _finite_or_none,
    _load_table,
    _parse_model_config,
    _require_option,
    _save_table,
    _split_csv,
    _write_audit_output,
    _write_json,
    _write_text,
)

CHEM_TAIL = "--method:ch=dml|crossfit|standard --backend --model-config --cutoff-days:float --n-splits:int --n-samples:int --log-transform:flag --unpaired:flag --seed:int"


def _register(builder: CommandBuilder) -> None:
    click = builder.click

    @builder.command(
        "normalise-ox",
        "--o3-col=O3 --no2-col=NO2 --no-col=NO --covariates~ --resample-vars~ --unit:ch=ug_m3|ppb",
        CHEM_TAIL,
        "--ox-out:out --nox-out:out",
        OPT_OUT_CFG,
    )
    def normalise_ox_cmd(input: Path, **opts: Any) -> None:
        from ... import normalise_ox_invariant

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

    @builder.command(
        "normalise-regime",
        "--target~ --precursors~ --covariates~ --resample-vars~",
        CHEM_TAIL,
        "--precursors-out:out",
        OPT_OUT_CFG,
    )
    def normalise_regime_cmd(input: Path, **opts: Any) -> None:
        from ... import normalise_regime_conditioned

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

    @builder.command(
        "normalise-path",
        "--target~ --dispersion-vars~ --thermal-vars~ --activity-vars --method:ch=standard|crossfit|dml --backend --model-config --conditional-k:int --stratify-by --n-samples:int --log-transform:flag --back-transform:ch=arithmetic|geometric|smearing --paired:flag --no-full-reference:flag --decouple-direct-thermal:flag --temp-col --heating-base@heating_base_c:float --include-warm-kink:flag --cooling-base@cooling_base_c:float --smooth-degree:ch=1|2 --cutoff-days:float --n-splits:int --seed:int --summary-out:out",
        OPT_OUT_CFG,
    )
    def normalise_path_cmd(input: Path, **opts: Any) -> None:
        from ... import normalise_path_conditional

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

    @builder.command(
        "normalise-tracer",
        "--target~ --tracer@tracer_col~ --target-bg --tracer-bg --bg-quantile:float --bg-window-days:float --min-tracer-excess:float --reference-excess --chem-vars --dispersion-vars",
        OPT_OUT_CFG,
    )
    def normalise_tracer_cmd(input: Path, **opts: Any) -> None:
        from ... import normalise_tracer_ratio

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

    @builder.command(
        "audit-mediation",
        "--target~ --temp-col --dispersion-vars --heating-base:float --include-warm-kink:flag --cooling-base:float --smooth-degree:ch=1|2 --log-transform:flag --raw-scale:flag --switch-dates --rdd-window-days:float --json-out:out",
        OPT_OUT_CFG,
    )
    def audit_mediation_cmd(input: Path, **opts: Any) -> None:
        from ... import audit_thermal_mediation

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

    @builder.command(
        "calibrate-met",
        "--met-col=blh --reference-col --reference-file:ex --conditioning-cols --model-type:ch=ridge|lightgbm=ridge --no-log-positive:flag=0 --replace:flag=0 --output-col --summary-out:out",
        OPT_OUT,
    )
    def calibrate_met_cmd(input: Path, **opts: Any) -> None:
        from ... import calibrate_met_errors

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

    @builder.command(
        "fuse-blh",
        "--blh-col=blh --proxy-cols --ws-col=ws --temp-col=t2m --model-type:ch=ridge|lightgbm=ridge --kalman-tau-hours:float=4.0 --day-noise-fraction:float=0.15 --night-noise-ratio:float --replace:flag=0 --output-col --summary-out:out",
        OPT_OUT,
    )
    def fuse_blh_cmd(input: Path, **opts: Any) -> None:
        from ... import fuse_latent_blh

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

    @builder.command(
        "simex-deweather",
        "--target~ --covariates~ --noise-sd --reanalysis-cols --noise-mode:ch=multiplicative|additive --diurnal-night-multiplier:float --error-autocorr:float --error-tau-hours:float --lambdas --n-sim:int --extrapolant:ch=quadratic|rational|linear --trend-estimator:ch=theil_sen|ols --method:ch=world_model|standard|dml --backend --n-samples:int --log-transform:flag --paired:flag --seed:int --curve-out:out --summary-out:out",
        OPT_OUT_CFG,
    )
    def simex_deweather_cmd(input: Path, **opts: Any) -> None:
        from ... import simex_deweather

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

    @builder.command(
        "audit-eiv",
        "--met@met_path:ex --normalised-col --observed-col --stability-proxies --blh-col --ws-col --temp-col --day-hours --night-hours --json-out:out",
        OPT_OUT_CFG,
    )
    def audit_eiv_cmd(input: Path, **opts: Any) -> None:
        from ... import audit_diurnal_eiv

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

    def _feedback_schema(cfg: dict[str, Any]) -> Any:
        from ...core.specs import CausalMetSchema

        syn = _split_csv(cfg.get("synoptic"))
        fb = _split_csv(cfg.get("feedback_vars"))
        if bool(syn) != bool(fb):
            raise click.UsageError(
                "Supply both --synoptic and --feedback-vars when specifying a custom feedback schema."
            )
        if not syn or not fb:
            return None
        return CausalMetSchema(exogenous_synoptic=tuple(syn), feedback_prone=tuple(fb))

    def _json_clean(obj: Any) -> Any:
        import numpy as np

        if isinstance(obj, dict):
            return {str(k): _json_clean(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_json_clean(v) for v in obj]
        if isinstance(obj, (bool, np.bool_)):
            return bool(obj)
        if isinstance(obj, (int, np.integer)):
            return int(obj)
        if isinstance(obj, (float, np.floating)):
            return _finite_or_none(float(obj))
        return obj

    @builder.command(
        "audit-feedback",
        "--target~ --synoptic --feedback-vars --n-splits:int --embargo:int --json-out:out",
        OPT_OUT_CFG,
    )
    def audit_feedback_cmd(input: Path, **opts: Any) -> None:
        from ... import audit_aerosol_feedback

        cfg = _cfg_from_opts(opts)
        res = audit_aerosol_feedback(
            _load_table(input),
            target=_require_option(cfg, "target", "--target"),
            schema=_feedback_schema(cfg),
            n_splits=_cfg_int(cfg, "n_splits", 5),
            embargo=_cfg_int(cfg, "embargo", 0),
        )
        payload = _json_clean(res.to_dict())
        lines = [
            "Trap 3 Aerosol-BLH Feedback Audit",
            f"  severity: {res.severity} (collider={res.collider_severity}, weak_iv={res.weak_iv_warning})",
            f"  first_stage_f: {res.first_stage_f:.2f}, first_stage_r2_oof: {res.first_stage_r2_oof:.3f}",
            f"  exclusion_status: {res.exclusion_status}"
            + (
                f" (Hansen J={res.overid_stat:.2f}, p={res.overid_p_value:.3g})"
                if res.overid_stat is not None and res.overid_p_value is not None
                else ""
            ),
            f"  synoptic: {', '.join(res.schema.exogenous_synoptic)}",
            f"  feedback_prone: {', '.join(res.schema.feedback_prone)}",
        ]
        summary_txt = "\n".join(lines)
        out_p = Path(cfg["out_path"])
        if out_p.suffix.lower() == ".json":
            _write_json(out_p, payload, newline=True)
        else:
            _write_text(out_p, summary_txt + "\n")
        if cfg.get("json_out"):
            _write_json(Path(cfg["json_out"]), payload, newline=True)
        click.echo(f"[audit-feedback] wrote {out_p}\n{summary_txt}")

    @builder.command(
        "normalise-iv",
        "--target~ --synoptic --feedback-vars --mode:ch=2sls|control_function --n-splits:int --embargo:int --summary@summary_path:out",
        OPT_OUT_CFG,
    )
    def normalise_iv_cmd(input: Path, **opts: Any) -> None:
        from ... import normalise_exogenous_iv

        cfg = _cfg_from_opts(opts)
        res = normalise_exogenous_iv(
            _load_table(input),
            target=_require_option(cfg, "target", "--target"),
            schema=_feedback_schema(cfg),
            mode=cfg.get("mode") or "2sls",
            n_splits=_cfg_int(cfg, "n_splits", 5),
            embargo=_cfg_int(cfg, "embargo", 0),
        )
        out_p = Path(cfg["out_path"])
        _save_table(res.df.rename_axis("date").reset_index(), out_p)
        if cfg.get("summary_path"):
            _write_json(Path(cfg["summary_path"]), _json_clean(res.to_dict()), newline=True)
        share_txt = "n/a" if res.feedback_share is None else f"{100 * res.feedback_share:.1f}%"
        click.echo(
            f"[normalise-iv] point_identified={res.point_identified}, "
            f"exclusion={res.exclusion_status}, F={res.audit.first_stage_f:.2f}, "
            f"feedback_share={share_txt} -> {out_p}" + (f" ({res.reason})" if res.reason else "")
        )
