"""Feature engineering, screening and model evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from ._common import (
    _SEED,
    OPT_CFG,
    OPT_OUT,
    OPT_OUT_CFG,
    OPT_OUT_DIR,
    CommandBuilder,
    _cfg_float,
    _cfg_from_opts,
    _cfg_int,
    _finite_or_none,
    _load_table,
    _merge_cli_over_yaml,
    _parse_model_config,
    _require_option,
    _save_table,
    _split_csv,
    _write_json,
)


def _register_benchmark(builder: CommandBuilder) -> None:
    click = builder.click

    @builder.command(
        "benchmark",
        "--family:ch=F1_additive|F2_multiplicative|F3_titration|F4_nonstationary|F5_transport|F6_interaction_dial --interaction-lambda:float --floor-clip-quantile:float --n-days:int --freq --start-date --event-start-day:int --event-duration-days:int --event-duration-hours:int --event-reduction-pct:float --null-control:flag=0 --met-memory-hours:float --missing-frac:float --missing-block-hours:int --nonstationary-weather-drift:float --trend-pct-per-year:float --noise-sd:float --seed:int --evaluate@evaluate_path:ex --col --shuffle-control:flag",
        OPT_OUT_DIR,
        OPT_CFG,
        arg=None,
    )
    def benchmark_cmd(**opts: Any) -> None:
        from ...eval.benchmarks import evaluate_benchmark, make_synthetic_benchmark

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


def _register_screening(builder: CommandBuilder) -> None:
    click = builder.click

    @builder.command(
        "screen-aq",
        "--target! --date-col --min-value:float --max-value:float --negative-action:ch=nan|clip|drop|keep --flatline-window:int --no-flatline:flag=0 --bounds --met-bounds:flag=0 --iqr-multiplier:float --group-col",
        OPT_OUT_DIR,
    )
    def screen_aq_cmd(**opts: Any) -> None:
        from ...utils.featureeng import DEFAULT_MET_BOUNDS, screen_aq_data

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

    @builder.command(
        "lag",
        "--target! --driver --max-lag:int --date-col --prewhiten/--no-prewhiten=1 --max-ar:int --alpha:float --freq",
        OPT_OUT_DIR,
    )
    def lag_cmd(**opts: Any) -> None:
        from ...utils.featureeng import analyze_lag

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


def _register_features(builder: CommandBuilder) -> None:
    click = builder.click

    @builder.command(
        "met-features",
        "--include-memory~:flag --include-stability~:flag --upper-temp@upper_temp_col --upper-height-m:float=100.0 --upper-pressure-hpa:float --surface-pressure-hpa:float=1013.25 --net-lw@net_lw_col --friction-velocity@friction_velocity_col --heating-base@heating_base_c:float=18.0 --cooling-base@cooling_base_c:float=24.0 --group-col --residence-tau-hours:float=12.0 --temp-unit:ch=auto|C|K=auto",
        OPT_OUT,
    )
    def met_features_cmd(input: Path, out_path: Path, **opts: Any) -> None:
        from ... import add_met_physics_features

        df = _load_table(input)
        out = add_met_physics_features(df, **opts)
        added = [c for c in out.columns if c not in df.columns]
        _save_table(out, out_path)
        click.echo(
            f"[met-features] added {len(added)} column(s){': ' + ', '.join(added) if added else ''} → {out_path}"
        )


def _register_cv(builder: CommandBuilder) -> None:
    from ...backends import backend_registry

    click = builder.click
    backend_ch = click.Choice(backend_registry.available)

    @builder.command(
        "cv",
        "--target~ --covariates~ --n-splits:int --gap:int",
        click.option("--backend", type=backend_ch, default=None),
        "--model-config --seed:int --n-cores:int",
        OPT_OUT_CFG,
    )
    def cv_cmd(input: Path, **opts: Any) -> None:
        from ... import cv_score, prepare_data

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


def _register_climate(builder: CommandBuilder) -> None:
    click = builder.click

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
        if isinstance(obj, pd.Timestamp):
            return obj.isoformat()
        return obj

    @builder.command(
        "climate-penalty",
        "--target~ --covariates~ --resample-vars --static-start~ --static-end~ --shifting-years:int --stratify-by --backend --train-fraction:float --embargo:int --n-samples:int --sampling:ch=iid|balanced --model-config --seed:int --n-cores:int --trends-out:out --summary@summary_path:out",
        OPT_OUT_CFG,
    )
    def climate_penalty_cmd(input: Path, **opts: Any) -> None:
        from ... import do_all
        from ...core.specs import ReferenceClimateSpec, TreeEngineSpec

        cfg = _cfg_from_opts(opts)
        target = _require_option(cfg, "target", "--target")
        covs = _split_csv(_require_option(cfg, "covariates", "--covariates")) or []
        static_start = _require_option(cfg, "static_start", "--static-start")
        static_end = _require_option(cfg, "static_end", "--static-end")
        strata = _split_csv(cfg.get("stratify_by"))
        raw_cores = cfg.get("n_cores")
        n_cores = int(raw_cores) if raw_cores is not None and int(raw_cores) > 0 else None
        climate_spec = ReferenceClimateSpec(
            mode="dual_climate_penalty",
            static_window=(str(static_start), str(static_end)),
            shifting_window_years=_cfg_int(cfg, "shifting_years", 1),
            stratify_by=tuple(strata) if strata else None,
        )
        engine_spec = TreeEngineSpec(
            backend=str(cfg.get("backend") or "lightgbm"),
            n_samples=_cfg_int(cfg, "n_samples", 200),
            model_config=_parse_model_config(cfg.get("model_config")),
        )
        do_kw: dict[str, Any] = {
            "covariates": covs,
            "variables_resample": _split_csv(cfg.get("resample_vars")),
            "train_fraction": _cfg_float(cfg, "train_fraction", 0.8),
            "embargo": _cfg_int(cfg, "embargo", 1),
            "seed": _cfg_int(cfg, "seed", _SEED),
            "n_cores": n_cores,
            "climate_spec": climate_spec,
            "engine_spec": engine_spec,
        }
        if cfg.get("sampling"):
            do_kw["sampling"] = str(cfg["sampling"])
        dual, _, _ = do_all(_load_table(input), target, **do_kw)
        out_p = Path(cfg["out_path"])
        _save_table(dual.rename_axis("date").reset_index(), out_p)
        cp = dict(dual.attrs.get("climate_penalty") or {})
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
            f"[climate-penalty] {len(dual):,} rows -> {out_p}; "
            f"offset_ratio={ratio_txt}, dominant={cp.get('climate_penalty_dominant')}"
        )

    @builder.command(
        "tail-extremes",
        "--draw-cols --date-col --tail-method:ch=mixture_quantile|wasserstein_barycenter|pot_gpd --period:ch=year|season --threshold --pollutant --calibration-end --pot-quantile:float --min-hours-per-day:int --n-samples:int --seed:int --summary@summary_path:out",
        OPT_OUT_CFG,
    )
    def tail_extremes_cmd(input: Path, **opts: Any) -> None:
        import numpy as np

        from ... import normalise_distributional_tails
        from ...core.engine import EngineFit, resolve_engine
        from ...utils.provenance import load_run

        cfg = _cfg_from_opts(opts)
        raw_thr = cfg.get("threshold")
        if raw_thr is None or str(raw_thr).strip().upper() == "WHO2021":
            threshold: float | Any = "WHO2021"
        else:
            try:
                threshold = float(raw_thr)
            except (TypeError, ValueError) as exc:
                raise click.UsageError("--threshold must be 'WHO2021' or a finite number.") from exc

        pollutant = cfg.get("pollutant") or None
        n_samples = _cfg_int(cfg, "n_samples", 200)
        seed = _cfg_int(cfg, "seed", _SEED)
        suffix = input.suffix.lower()
        if suffix == ".joblib":
            from ...world_model.latent_wm import SeparableWorldModel

            loaded = load_run(input)
            if loaded.model is None or loaded.df_prep is None:
                raise click.UsageError("this run archive holds no model and prepared table")
            if isinstance(loaded.model, SeparableWorldModel) or not callable(
                getattr(loaded.model, "predict", None)
            ):
                raise click.UsageError(
                    "tail-extremes from a .joblib archive requires a single fitted tree model; "
                    "pass a wide draws CSV or NPZ file for world-model or cross-fit draws"
                )
            run_cfg = dict(loaded.metadata.get("config") or {})
            covs = list(run_cfg.get("covariates") or [])
            if not covs:
                raise click.UsageError("the run archive records no covariates")
            target_name = str(run_cfg.get("target") or "value")
            df_prep = loaded.df_prep
            has_split = "set" in df_prep.columns
            eval_df = df_prep.loc[df_prep["set"] == "testing"].copy() if has_split else df_prep
            pool_df = df_prep.loc[df_prep["set"] == "training"].copy() if has_split else df_prep
            if eval_df.empty or pool_df.empty:
                raise click.UsageError("run archive requires non-empty training and testing rows")
            fit = EngineFit(
                eval_df,
                loaded.model,
                (target_name,),
                {
                    "covariates": covs,
                    "log_transform": bool(run_cfg.get("log_transform", False)),
                },
            )
            intervene_kw: dict[str, Any] = {
                "resample_df": pool_df,
                "aggregate": False,
                "n_samples": n_samples,
                "seed": seed,
                "paired": False,
            }
            if run_cfg.get("variables_resample") is not None:
                intervene_kw["variables_resample"] = list(run_cfg["variables_resample"])
            if run_cfg.get("back_transform") is not None:
                intervene_kw["back_transform"] = run_cfg["back_transform"]
            cf = resolve_engine("tree").intervene(fit, **intervene_kw)
            res = normalise_distributional_tails(
                cf,
                tail_method=cfg.get("tail_method") or "mixture_quantile",
                period=cfg.get("period") or "year",
                threshold=threshold,
                pollutant=pollutant,
                calibration_end=cfg.get("calibration_end") or None,
                pot_quantile=float(cfg["pot_quantile"])
                if cfg.get("pot_quantile") is not None
                else None,
                min_hours_per_day=_cfg_int(cfg, "min_hours_per_day", 18),
            )
        elif suffix == ".npz":
            with np.load(input, allow_pickle=False) as archive:
                if "draws" not in archive or "dates" not in archive:
                    raise click.UsageError("NPZ input must contain 'draws' and 'dates' arrays.")
                draws_arr = np.asarray(archive["draws"], dtype=float)
                dates_idx = pd.DatetimeIndex(pd.to_datetime(archive["dates"]))
            res = normalise_distributional_tails(
                draws_arr,
                dates=dates_idx,
                tail_method=cfg.get("tail_method") or "mixture_quantile",
                period=cfg.get("period") or "year",
                threshold=threshold,
                pollutant=pollutant,
                calibration_end=cfg.get("calibration_end") or None,
                pot_quantile=float(cfg["pot_quantile"])
                if cfg.get("pot_quantile") is not None
                else None,
                min_hours_per_day=_cfg_int(cfg, "min_hours_per_day", 18),
            )
        else:
            df = _load_table(input)
            dc = str(cfg.get("date_col") or "date")
            if dc in df.columns:
                dates_idx = pd.DatetimeIndex(pd.to_datetime(df[dc]))
            elif isinstance(df.index, pd.DatetimeIndex):
                dates_idx = df.index
            else:
                raise click.UsageError(f"no timestamp column {dc!r} in {input}")
            dcols = _split_csv(cfg.get("draw_cols"))
            if not dcols:
                dcols = [
                    str(c)
                    for c in df.columns
                    if str(c) not in (dc, "observed", "set")
                    and pd.api.types.is_numeric_dtype(df[c])
                ]
            if not dcols:
                raise click.UsageError("no numeric draw columns found; pass --draw-cols")
            draws_arr = df[dcols].to_numpy(dtype=float).T
            res = normalise_distributional_tails(
                draws_arr,
                dates=dates_idx,
                tail_method=cfg.get("tail_method") or "mixture_quantile",
                period=cfg.get("period") or "year",
                threshold=threshold,
                pollutant=pollutant,
                calibration_end=cfg.get("calibration_end") or None,
                pot_quantile=float(cfg["pot_quantile"])
                if cfg.get("pot_quantile") is not None
                else None,
                min_hours_per_day=_cfg_int(cfg, "min_hours_per_day", 18),
            )

        out_p = Path(cfg["out_path"])
        out_df = res.df.reset_index()
        _save_table(out_df, out_p)
        if cfg.get("summary_path"):
            _write_json(
                Path(cfg["summary_path"]),
                _json_clean(
                    {
                        "tail_method": res.tail_method,
                        "threshold": float(res.threshold),
                        "tail_mean_divergence": res.tail_mean_divergence,
                        "metadata": res.metadata,
                        "periods": out_df.to_dict("records"),
                    }
                ),
                newline=True,
            )
        click.echo(
            f"[tail-extremes] {len(out_df)} period(s) ({res.tail_method}, threshold={res.threshold:g}, "
            f"divergence={res.tail_mean_divergence}) -> {out_p}"
        )
