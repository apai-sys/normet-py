"""Automation, scientific capsules and environment inspection."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from ._common import (
    OPT_OUT,
    CommandBuilder,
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

    @builder.command("verify-capsule")
    def verify_capsule_cmd(input: Path) -> None:
        """Verify manifest, filenames and digests. Exit nonzero for invalid archives."""
        from ...core.epistemic import verify_scientific_capsule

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
