"""Automation, scientific capsules and environment inspection."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from ._common import (
    OPT_OUT,
    CommandBuilder,
    _load_table,
    _parse_model_config,
    _split_csv,
)


def _register(builder: CommandBuilder) -> None:
    click = builder.click

    @builder.command("inspect-run", arg="run")
    def inspect_run_cmd(run: Path) -> None:
        """Check a run and print its metadata without loading the model."""
        from ...core.exceptions import DataError
        from ...utils.provenance import inspect_run

        try:
            click.echo(json.dumps(inspect_run(run), indent=2, sort_keys=True))
        except (DataError, OSError) as exc:
            raise click.ClickException(str(exc)) from exc

    @builder.command(
        "autopilot",
        "--target --date-col --covariates --backend --cutoff --unit-col --treated-unit",
        "--seed:int --n-cores:int --n-samples:int --max-correction-rounds:int --model-config",
        click.option(
            "--met-shifts",
            "--counterfactual-met-shifts",
            help="Meteorological shifts as a JSON object.",
        ),
        click.option("--out", "--output-dir", "--out-dir", type=builder.directory, required=True),
    )
    def autopilot_cmd(input: Path, **opts: Any) -> None:
        """Run diagnostic-driven modelling and write a summary and scientific capsule."""
        from ...core.exceptions import NormetError
        from ...pipeline import AutopilotConfig, run_autopilot

        out = opts.pop("out")
        target = opts.pop("target")
        predictors = _split_csv(opts.pop("covariates"))
        date_col = opts.pop("date_col")
        samples = opts.pop("n_samples")
        settings = _parse_model_config(opts.pop("model_config")) or {}
        try:
            shifts = json.loads(opts["met_shifts"]) if opts.get("met_shifts") else None
            opts.pop("met_shifts", None)
            if shifts is not None and not isinstance(shifts, dict):
                raise ValueError("--met-shifts requires a JSON object")
            cfg = AutopilotConfig(
                output_dir=out,
                model_config=settings,
                normalise_config={"n_samples": samples} if samples is not None else {},
                counterfactual_met_shifts=shifts,
                **{k: v for k, v in opts.items() if v is not None},
            )
            result = run_autopilot(
                _load_table(input), target, config=cfg, covariates=predictors, date_col=date_col
            )
        except (NormetError, ValueError, TypeError, ImportError) as exc:
            raise click.ClickException(str(exc)) from exc
        click.echo(result.summary())
        click.echo(f"Capsule {result.capsule_path}")

    @builder.command(
        "study",
        "--question! --target --date-col --backend --unit-col --treated-unit --cutoff --site-col",
        "--max-revisions:int --n-cores:int --n-samples:int --seed:int --model-config --memory-db:out",
        click.option("--met-cols", "--covariates"),
        click.option("--met-shifts", "--counterfactual-met-shifts"),
        click.option("--out", "--output-dir", type=builder.directory, required=True),
    )
    def study_cmd(input: Path, **opts: Any) -> None:
        """Run a preregistered offline study and write its report and capsule."""
        from contextlib import ExitStack

        from ...agent import EpisodicMemoryStore, LabConfig, ScientificLabOrchestrator
        from ...core.exceptions import NormetError

        with ExitStack() as stack:
            db = opts.pop("memory_db")
            question = opts.pop("question")
            target = opts.pop("target")
            met = _split_csv(opts.pop("met_cols"))
            date_col = opts.pop("date_col")
            raw_shifts = opts.pop("met_shifts")
            samples = opts.pop("n_samples")
            raw_settings = opts.pop("model_config")
            out = opts.pop("out")
            try:
                memory = stack.enter_context(EpisodicMemoryStore(db)) if db else None
                shifts = _parse_model_config(raw_shifts)
                settings = _parse_model_config(raw_settings) or {}
                cfg = LabConfig(
                    output_dir=out,
                    memory_store=memory,
                    model_config=settings,
                    normalise_config={"n_samples": samples} if samples is not None else {},
                    counterfactual_met_shifts=shifts,
                    **{k: v for k, v in opts.items() if v is not None},
                )
                result = ScientificLabOrchestrator(cfg).run(
                    _load_table(input), question, target, met_cols=met, date_col=date_col
                )
            except (NormetError, ValueError, TypeError, ImportError, KeyError, OSError) as exc:
                raise click.ClickException(str(exc)) from exc
            click.echo(result.summary())
            click.echo(f"Capsule {result.capsule_path}")

    @builder.command(
        "monitor",
        click.argument("new_data", type=builder.input_path),
        "--target! --date-col=date --seed:int=42 --auto-investigate:flag=0 --backend=lightgbm --n-samples:int --model-config",
        click.option("--met-cols", "--covariates", required=True),
        click.option("--state", "--state-path", type=builder.output_path),
        click.option("--out", "--output-dir", type=builder.directory),
        arg="baseline",
    )
    def monitor_cmd(baseline: Path, new_data: Path, **opts: Any) -> None:
        """Check BASELINE against NEW_DATA. Reuse --state for subsequent batches."""
        from ...agent import ContinuousMonitor, MonitorConfig, MonitorState
        from ...core.exceptions import NormetError
        from ...pipeline import AutopilotConfig

        path = opts["state"]
        samples = opts["n_samples"]
        try:
            state = MonitorState.load(path) if path and path.exists() else MonitorState()
            settings = AutopilotConfig(
                backend=opts["backend"],
                n_cores=1,
                model_config=_parse_model_config(opts["model_config"]) or {},
                normalise_config={"n_samples": samples} if samples is not None else {},
            )
            cfg = MonitorConfig(
                output_dir=opts["out"],
                seed=opts["seed"],
                auto_investigate=opts["auto_investigate"],
                autopilot_config=settings,
            )
            report = ContinuousMonitor(cfg, state).evaluate_batch(
                _load_table(baseline),
                _load_table(new_data),
                opts["target"],
                _split_csv(opts["met_cols"]) or [],
                date_col=opts["date_col"],
            )
            output = json.dumps(report.to_dict(), allow_nan=False)
            if path:
                state.save(path)
        except (NormetError, ValueError, TypeError, KeyError, ImportError, OSError) as exc:
            raise click.ClickException(str(exc)) from exc
        click.echo(output)

    @builder.command("verify-capsule")
    def verify_capsule_cmd(input: Path) -> None:
        """Verify manifest, filenames and digests. Exit nonzero for invalid archives."""
        from ...agent.epistemic import verify_scientific_capsule

        verification = verify_scientific_capsule(input)
        if not verification.ok:
            raise click.ClickException("\n".join(verification.errors))
        click.echo(f"Verified {verification.checked_files} files.")


def _register_reporting(builder: CommandBuilder) -> None:
    from ...backends import backend_registry

    click = builder.click

    @builder.command(
        "report",
        OPT_OUT,
        "--title --extra-image@extra_images:multi_ex",
        click.option("--lang", type=click.Choice(["en", "zh"]), default="en", show_default=True),
        arg="run_path",
    )
    def report_cmd(
        run_path: Path, out_path: Path, title: str | None, extra_images: tuple[Path, ...], lang: str
    ) -> None:
        """Render a saved run archive as an HTML or Markdown provenance report."""
        from ... import load_run
        from ...reporting.report import generate_html, report_to_markdown

        run, op = load_run(run_path), Path(out_path)
        if op.suffix.lower() == ".md":
            if extra_images:
                raise click.UsageError("--extra-image embeds in HTML; use an .html output")
            path = report_to_markdown(run, op, title=title)
        else:
            path = generate_html(
                run, op, title=title, lang=lang, extra_images=[str(i) for i in extra_images] or None
            )
        click.echo(f"[report] wrote {path}")

    @builder.command("info", arg=None)
    def info_cmd() -> None:
        """Show installed package versions, dependencies and available backends."""
        import importlib.metadata as md

        def _v(pkg: str) -> str:
            try:
                return md.version(pkg)
            except Exception:
                return "(not installed)"

        click.echo(
            json.dumps(
                {
                    "normet": _v("normet"),
                    "python": sys.version.split()[0],
                    "deps": {
                        p: _v(p)
                        for p in (
                            "numpy",
                            "pandas",
                            "scipy",
                            "scikit-learn",
                            "joblib",
                            "matplotlib",
                        )
                    },
                    "optional": {
                        p: _v(p)
                        for p in (
                            "flaml",
                            "lightgbm",
                            "cdsapi",
                            "click",
                            "chronos-forecasting",
                            "torch",
                            "PySide6",
                        )
                    },
                    "backends": backend_registry.available,
                },
                indent=2,
            )
        )
