"""Synthetic controls, donor selection and treatment effect diagnostics."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd

from ._common import (
    _SEED,
    OPT_OUT_CFG,
    CommandBuilder,
    _cfg_from_opts,
    _load_table,
    _require_option,
    _save_table,
    _split_csv,
)

OPT_SCM_COLS = "--date-col --unit-col --outcome-col"
SCM_PANEL = "ascm|sdid|mcnnm|did|robust"
SCM_ALL = f"auto|{SCM_PANEL}|harmonic|deweathered|transport|bayes|chronos"


def _register(builder: CommandBuilder) -> None:
    click = builder.click

    @builder.command(
        "run",
        "--treated~ --donors~ --cutoff~",
        OPT_SCM_COLS,
        f"--backend@scm_backend:ch={SCM_ALL} --covariates~ --resample-vars~ --deweather-method:ch=dml|crossfit|standard --spillover-exposure --model-path:ex --draws:int",
        OPT_OUT_CFG,
    )
    def scm_cmd(input: Path, **opts: Any) -> None:
        from ... import run_scm

        cfg = _cfg_from_opts(opts)
        treated, cutoff, df, sb, kw = (
            _require_option(cfg, "treated", "--treated"),
            _require_option(cfg, "cutoff", "--cutoff"),
            _load_table(input),
            cfg.get("scm_backend") or "ascm",
            dict[str, Any](),
        )
        if sb == "deweathered":
            kw.update(
                covariates=_split_csv(cfg.get("covariates")),
                variables_resample=_split_csv(cfg.get("resample_vars")),
                **(
                    {"deweather_method": cfg["deweather_method"]}
                    if cfg.get("deweather_method")
                    else {}
                ),
            )
        elif sb == "transport":
            if not cfg.get("spillover_exposure"):
                raise click.BadParameter(
                    "--spillover-exposure is required with --backend transport"
                )
            kw["spillover_exposure"] = cfg["spillover_exposure"]
        elif sb == "auto" and cfg.get("spillover_exposure"):
            kw["spillover_exposure"] = cfg["spillover_exposure"]
        if sb == "bayes":
            if cfg.get("draws") is not None:
                kw["draws"] = int(cfg["draws"])
        elif cfg.get("draws") is not None:
            raise click.BadParameter("--draws is only supported with --backend bayes")
        if cfg.get("model_path"):
            if sb != "chronos":
                raise click.BadParameter("--model-path is only supported with --backend chronos")
            kw["model_config"] = {"model_path": str(cfg["model_path"])}
        out = run_scm(
            df=df,
            date_col=cfg.get("date_col") or "date",
            unit_col=cfg.get("unit_col") or "ID",
            outcome_col=cfg.get("outcome_col") or "value",
            treated_unit=treated,
            cutoff_date=cutoff,
            donors=_split_csv(cfg.get("donors")),
            scm_backend=sb,
            **kw,
        )
        diag = out.attrs.get("mcmc_diagnostics") if sb == "bayes" else None
        _save_table(out.reset_index(), Path(cfg["out_path"]))
        if diag:
            click.echo(
                f"[scm] bayes: max r_hat={float(diag.get('max_r_hat', float('nan'))):.3f}, divergences={int(diag.get('n_divergences', 0)):d}, converged={bool(diag.get('converged', False))}"
            )
        click.echo(f"[scm] wrote {cfg['out_path']}")

    @builder.command(
        "select-donors",
        "--treated~ --cutoff~ --method@donor_method:ch=correlation|embedding --met-vars --donors~",
        OPT_SCM_COLS,
        "--device",
        OPT_OUT_CFG,
    )
    def select_donors_cmd(input: Path, **opts: Any) -> None:
        cfg = _cfg_from_opts(opts)
        treated, cutoff, df = (
            _require_option(cfg, "treated", "--treated"),
            _require_option(cfg, "cutoff", "--cutoff"),
            _load_table(input),
        )
        dc, uc, oc = (
            cfg.get("date_col") or "date",
            cfg.get("unit_col") or "ID",
            cfg.get("outcome_col") or "value",
        )
        dmethod, mc = cfg.get("donor_method") or "correlation", _split_csv(cfg.get("met_vars"))
        if dmethod == "correlation":
            from ... import select_donors

            if absent := [c for c in mc or [] if c not in df.columns]:
                raise click.BadParameter(f"--met-vars not in {input.name}: {', '.join(absent)}")
            table = select_donors(
                df,
                date_col=dc,
                unit_col=uc,
                outcome_col=oc,
                met_cols=mc,
                treated_unit=treated,
                cutoff_date=cutoff,
                donors=_split_csv(cfg.get("donors")),
            )
        else:
            if mc:
                raise click.BadParameter("--met-vars is only supported with --method correlation")
            from ...gui._chronos import donor_similarity

            table = donor_similarity(df, dc, uc, oc, treated, cutoff, device=cfg.get("device"))
        _save_table(table, Path(cfg["out_path"]))
        click.echo(f"[select-donors] {len(table)} units ranked -> {cfg['out_path']}")

    @builder.command(
        "donut",
        "--treated~ --cutoff~ --donors~",
        OPT_SCM_COLS,
        f"--backend@scm_backend:ch={SCM_PANEL} --radii --lat-col --lon-col --min-donors:int",
        OPT_OUT_CFG,
    )
    def scm_donut_cmd(input: Path, **opts: Any) -> None:
        from ... import donut_hole_sensitivity

        cfg = _cfg_from_opts(opts)
        radii = [float(x) for x in str(cfg.get("radii") or "").split(",") if x.strip()] or [
            0.0,
            25.0,
            50.0,
            100.0,
        ]
        table = donut_hole_sensitivity(
            _load_table(input),
            date_col=cfg.get("date_col") or "date",
            unit_col=cfg.get("unit_col") or "ID",
            outcome_col=cfg.get("outcome_col") or "value",
            treated_unit=_require_option(cfg, "treated", "--treated"),
            cutoff_date=_require_option(cfg, "cutoff", "--cutoff"),
            donors=_split_csv(cfg.get("donors")),
            lat_col=cfg.get("lat_col") or "lat",
            lon_col=cfg.get("lon_col") or "lon",
            radii_km=radii,
            min_donors=int(cfg.get("min_donors") or 3),
            scm_backend=cfg.get("scm_backend") or "ascm",
        )
        _save_table(table, Path(cfg["out_path"]))
        click.echo(f"[scm-donut] {len(table)} specifications -> {cfg['out_path']}")

    @builder.command(
        "honest-did",
        "--cutoff! --date-col --method:ch=relative_magnitude|level_magnitude|smoothness --m-grid --ci-level:float --se:float --maxlags:int --horizon:int",
        OPT_OUT_CFG,
    )
    def honest_did_cmd(input: Path, **opts: Any) -> None:
        from ...causal import honest_did_bounds

        cfg = _cfg_from_opts(opts)
        df, dc = _load_table(input), cfg.get("date_col") or "date"
        if dc not in df.columns:
            raise click.UsageError(f"the table has no {dc!r} column")
        df = df.assign(**{dc: pd.to_datetime(df[dc], errors="coerce")})
        df = df.loc[df[dc].notna()].set_index(dc).sort_index()
        grid = (
            [float(x) for x in str(cfg["m_grid"]).split(",") if x.strip()]
            if cfg.get("m_grid") is not None
            else None
        )
        res = honest_did_bounds(
            {"synthetic": df},
            str(cfg["cutoff"]),
            method=cfg.get("method") or "relative_magnitude",
            m_grid=grid,
            ci_level=float(cfg.get("ci_level") or 0.95),
            se=None if cfg.get("se") is None else float(cfg["se"]),
            maxlags=None if cfg.get("maxlags") is None else int(cfg["maxlags"]),
            horizon=None if cfg.get("horizon") is None else int(cfg["horizon"]),
        )
        _save_table(res.table, Path(cfg["out_path"]))

        def _mt(v: float) -> str:
            return "inf" if math.isinf(v) else f"{v:.3g}"

        click.echo(
            f"[honest-did] {res.method}: ATT={res.att:+.3f}, breakdown M (CI)={_mt(res.breakdown_m)}, (identified set)={_mt(res.breakdown_m_id)} -> {cfg['out_path']}"
        )

    @builder.command(
        "staggered",
        "--treated! --cutoffs! --donors~",
        OPT_SCM_COLS,
        f"--backend@scm_backend:ch={SCM_ALL} --post-agg:ch=mean|sum --include-not-yet-treated:flag=0 --horizon:int --max-permutations:int --seed:int --cores@n_cores:int --met-vars --events-out:out",
        OPT_OUT_CFG,
    )
    def scm_staggered_cmd(input: Path, **opts: Any) -> None:
        from ...causal import run_scm_staggered

        cfg = _cfg_from_opts(opts)
        treated, entries = _split_csv(cfg.get("treated")), _split_csv(cfg.get("cutoffs"))
        if not treated:
            raise click.UsageError("--treated names the staggered treated units")
        if not entries:
            raise click.UsageError("--cutoffs names each treated unit's cutoff")
        cutoffs: list[str] | dict[str, str] = (
            {e.split("=", 1)[0].strip(): e.split("=", 1)[1].strip() for e in entries}
            if all("=" in e for e in entries)
            else entries
        )
        sb, kw = cfg.get("scm_backend") or "ascm", {}
        if mv := _split_csv(cfg.get("met_vars")):
            if sb != "deweathered":
                raise click.UsageError("--met-vars is only supported with --backend deweathered")
            kw["covariates"] = mv
        summary = run_scm_staggered(
            _load_table(input),
            treated_units=treated,
            cutoff_dates=cutoffs,
            date_col=cfg.get("date_col") or "date",
            unit_col=cfg.get("unit_col") or "ID",
            outcome_col=cfg.get("outcome_col") or "value",
            donors=_split_csv(cfg.get("donors")),
            scm_backend=sb,
            post_agg=cfg.get("post_agg") or "mean",
            include_not_yet_treated=bool(cfg.get("include_not_yet_treated")),
            horizon=None if cfg.get("horizon") is None else int(cfg["horizon"]),
            max_permutations=int(cfg.get("max_permutations") or 2000),
            random_state=int(cfg["seed"]) if cfg.get("seed") is not None else _SEED,
            n_cores=None if cfg.get("n_cores") is None else int(cfg["n_cores"]),
            **kw,
        )
        _save_table(summary, Path(cfg["out_path"]))
        if cfg.get("events_out") and isinstance(
            ev := summary.attrs.get("event_study"), pd.DataFrame
        ):
            _save_table(
                ev if "event_time" in ev.columns else ev.reset_index(), Path(cfg["events_out"])
            )
        pooled = summary.loc[summary["unit"] == "mean"]
        click.echo(
            f"[scm-staggered] {len(treated)} units -> {cfg['out_path']}"
            if pooled.empty
            else f"[scm-staggered] {len(treated)} units, pooled effect={float(pooled['effect'].iloc[0]):+.3f}, p={float(pooled['p_value'].iloc[0]):.3f} -> {cfg['out_path']}"
        )

    @builder.command(
        "screen",
        "--treated~ --donors~",
        OPT_SCM_COLS,
        "--lat-col --lon-col --min-distance-km:float --max-distance-km:float --exclude-sectors --n-sectors:int",
        OPT_OUT_CFG,
    )
    def scm_screen_cmd(input: Path, **opts: Any) -> None:
        from ... import screen_donors

        cfg = _cfg_from_opts(opts)
        treated, df, uc = (
            _require_option(cfg, "treated", "--treated"),
            _load_table(input),
            cfg.get("unit_col") or "ID",
        )
        donors = _split_csv(cfg.get("donors")) or [
            str(u) for u in sorted(df[uc].astype(str).unique()) if str(u) != treated
        ]
        res = screen_donors(
            df,
            donors,
            treated,
            unit_col=uc,
            lat_col=cfg.get("lat_col") or "lat",
            lon_col=cfg.get("lon_col") or "lon",
            min_distance_km=cfg.get("min_distance_km"),
            max_distance_km=cfg.get("max_distance_km"),
            exclude_sectors=_split_csv(cfg.get("exclude_sectors")) or None,
            n_sectors=int(cfg.get("n_sectors") or 8),
        )
        _save_table(res["summary"].reset_index(), Path(cfg["out_path"]))
        click.echo(
            f"[scm-screen] kept {len(res['kept_donors'])}/{len(donors)} donors -> {cfg['out_path']}"
        )
        if res["dropped_donors"]:
            click.echo(
                "[scm-screen] dropped: "
                + ", ".join(
                    f"{d} ({','.join(res['reasons'].get(d, []))})" for d in res["dropped_donors"]
                )
            )

    @builder.command(
        "prepare-panel",
        "--treated~ --cutoff~",
        OPT_SCM_COLS,
        "--min-coverage:float --date-from --date-to --freq --max-donor-ratio:float --max-gap:int --no-split-interpolation:flag=0",
        OPT_OUT_CFG,
    )
    def prepare_panel_cmd(input: Path, **opts: Any) -> None:
        from ... import prepare_panel

        cfg = _cfg_from_opts(opts)
        uc = cfg.get("unit_col") or "ID"
        panel = prepare_panel(
            _load_table(input),
            date_col=cfg.get("date_col") or "date",
            unit_col=uc,
            outcome_col=cfg.get("outcome_col") or "value",
            cutoff_date=_require_option(cfg, "cutoff", "--cutoff"),
            treated_unit=cfg.get("treated") or None,
            freq=cfg.get("freq") or "D",
            split_interpolation=not bool(cfg.get("no_split_interpolation")),
            **{
                k: cfg[k]
                for k in ("min_coverage", "date_from", "date_to", "max_donor_ratio", "max_gap")
                if cfg.get(k) is not None
            },
        )
        _save_table(panel, Path(cfg["out_path"]))
        units = int(panel[uc].nunique())
        click.echo(
            f"[prepare-panel] {units} units, {len(panel) // max(units, 1)} rows/unit, donor_ratio={float(panel.attrs.get('donor_ratio', float('nan'))):.2f} -> {cfg['out_path']}"
        )
