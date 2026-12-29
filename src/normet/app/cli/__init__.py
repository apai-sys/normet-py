"""Command-line interface for ``normet``."""

from __future__ import annotations

import json as json
import math as math
import sys as sys
from pathlib import Path as Path
from typing import Any as Any

import pandas as pd  # noqa: F401

from ...core._choices import INTEGRATION_METHODS as INTEGRATION_METHODS
from ...core._choices import SPLIT_METHODS as SPLIT_METHODS
from ...io.tables import _load_table as _load_table
from ...utils._atomic import atomic_output as atomic_output
from ...utils._lazy import require
from ...utils.logging import enable_default_logging
from ...utils.logging import get_logger as get_logger
from . import (
    _common,
    cmd_agent,
    cmd_analysis,
    cmd_causal,
    cmd_deweather,
    cmd_diagnostics,
    cmd_figure,
    cmd_foundation,
    cmd_physics,
    cmd_transport,
    cmd_world_model,
)

# Keep historical module-level helpers available through both CLI import paths.
from ._common import (  # noqa: F401 - compatibility exports
    _CALENDAR,
    _SEED,
    _UNSET,
    _cfg_float,
    _cfg_from_opts,
    _cfg_int,
    _date_indexed_frame,
    _finite_or_none,
    _interaction_matrix_paths,
    _load_dated_series,
    _load_pool,
    _load_yaml,
    _merge_cli_over_yaml,
    _parse_groups,
    _parse_model_config,
    _pool_record,
    _read_json_dict,
    _require_option,
    _save_interaction_outputs,
    _save_table,
    _single_config,
    _source_alpha,
    _split_csv,
    _write_audit_output,
    _write_interaction_matrices,
    _write_json,
    _write_text,
    log,
)
from .cmd_figure import _render_figure as _render_figure


def _build_cli() -> Any:
    click = require("click", hint="pip install click")

    @click.group()
    @click.version_option(package_name="normet")
    def cli() -> None:
        """Command-line interface for the normet modelling toolbox."""
        enable_default_logging("INFO")

    # Registration order is visible through the Click group and its metadata.
    builder = _common.CommandBuilder(click, cli)
    cmd_agent._register(builder)
    cmd_deweather._register(builder)
    cmd_foundation._register(builder)
    cmd_deweather._register_interactions(builder)
    cmd_analysis._register_benchmark(builder)
    cmd_world_model._register_benchmark(builder)
    cmd_analysis._register_screening(builder)
    cmd_figure._register(builder)
    cmd_transport._register(builder)
    cmd_physics._register(builder)
    cmd_foundation._register_evaluation(builder)
    cmd_analysis._register_features(builder)
    cmd_world_model._register(builder)
    cmd_deweather._register_trends(builder)
    cmd_diagnostics._register(builder)
    cmd_causal._register(builder)
    cmd_analysis._register_cv(builder)
    cmd_analysis._register_climate(builder)
    cmd_agent._register_reporting(builder)
    return cli


def main() -> None:
    """Run the ``normet`` console-script entry point."""
    _build_cli()(standalone_mode=True)
