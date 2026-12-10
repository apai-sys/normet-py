# src/normet/cli.py
"""
Command-line interface for ``normet``.

Subcommands wrap the most common library entry points:

- ``normet do-all <input.csv> ...``
- ``normet train <input.csv> ...``
- ``normet normalise <run.joblib> ...``
- ``normet decompose <input.csv> ...``
- ``normet deweather <input.csv> ...``
- ``normet impute <input.csv> ...``
- ``normet backtest <input.csv> ...``
- ``normet events <input.csv> ...``
- ``normet scm <panel.csv> ...``
- ``normet cv <input.csv> ...``
- ``normet report <run.joblib> ...``
- ``normet info``

The data subcommands (``do-all``, ``train``, ``normalise``, ``decompose``,
``deweather``, ``impute``, ``backtest``, ``events``, ``scm``, ``cv``) can read
their options from a YAML file via ``--config foo.yaml``; CLI flags take
precedence over file values.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from ..utils._lazy import require
from ..utils.logging import enable_default_logging, get_logger

log = get_logger(__name__)

#: The calendar predictors the engine derives from the timestamps.
_CALENDAR = ("date_unix", "day_julian", "weekday", "hour")


# ---------- helpers ----------


def _load_table(path: Path) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    suffix = p.suffix.lower()
    if suffix in {".csv", ".txt"}:
        return pd.read_csv(p, parse_dates=True)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(p)
    if suffix in {".feather", ".ft"}:
        return pd.read_feather(p)
    raise ValueError(f"Unsupported input format: {suffix}")


def _save_table(df: pd.DataFrame, path: Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    suffix = p.suffix.lower()
    if suffix in {".csv", ".txt"}:
        df.to_csv(p, index=isinstance(df.index, pd.DatetimeIndex))
    elif suffix in {".parquet", ".pq"}:
        df.to_parquet(p)
    elif suffix in {".feather", ".ft"}:
        df.reset_index().to_feather(p)
    else:
        raise ValueError(f"Unsupported output format: {suffix}")


def _interaction_matrix_paths(summary_path: Path) -> tuple[Path, Path]:
    """Where a Shapley summary's two interaction matrices live.

    ``figure --kind shapley`` takes the summary as its input and finds the
    matrices by this convention (``<stem>_std_matrix.csv`` and
    ``<stem>_mean_matrix.csv``), so a finished figure can be redrawn
    without the model that produced it.
    """
    p = Path(summary_path)
    stem = p.with_suffix("") if p.suffix else p
    return (
        stem.with_name(f"{stem.name}_std_matrix.csv"),
        stem.with_name(f"{stem.name}_mean_matrix.csv"),
    )


def _date_indexed_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """A frame with a datetime index, from a written date (or index) column.

    Results the bridge writes beside their input keep the date as a column,
    and a frame that was already reset keeps pandas' unnamed index column;
    the causal band plots want the dates as the index and those leftovers
    gone. A frame that fails the date parse is returned unchanged, so the
    plot's own error names the real problem.
    """
    if isinstance(frame.index, pd.DatetimeIndex):
        drop = [
            column
            for column in frame.columns
            if str(column) == "date" or str(column).startswith("Unnamed") or str(column) == ""
        ]
        return frame.drop(columns=drop) if drop else frame
    leftovers = [
        column for column in frame.columns if str(column).startswith("Unnamed") or str(column) == ""
    ]
    # A written "date" column wins over the unnamed integer index: the
    # latter parses as 1970 nanosecond stamps, which silently reindexes the
    # band to the wrong century.
    if "date" in frame.columns:
        values = pd.to_datetime(frame["date"], errors="coerce")
        if values.notna().all():
            return frame.drop(columns=[*leftovers, "date"]).set_index(pd.DatetimeIndex(values))
    for column in leftovers:
        values = pd.to_datetime(frame[column], errors="coerce")
        if values.notna().all():
            return frame.drop(columns=[column]).set_index(pd.DatetimeIndex(values))
    return frame


def _write_interaction_matrices(res: Any, summary_path: Path) -> tuple[Path, Path]:
    """Write the temporal-σ and signed-mean matrices beside their summary.

    The matrices carry the feature labels in a ``feature`` column; the
    summary alone holds only the time-averaged numbers, so these two
    tables are what the interaction heatmap needs.
    """
    std_path, mean_path = _interaction_matrix_paths(summary_path)
    for frame, path in ((res.std_matrix, std_path), (res.mean_matrix, mean_path)):
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.rename_axis("feature").to_csv(path)
    return std_path, mean_path


def _split_csv(s: Any) -> list[str] | None:
    """Normalise a comma-separated flag or an already-parsed YAML list.

    Both feed the same option: ``--covariates t2m,blh`` arrives as a string,
    while ``covariates: [t2m, blh]`` in a config file arrives as a list and used
    to hit ``AttributeError: 'list' object has no attribute 'split'``.
    """
    if not s:
        return None
    if isinstance(s, str):
        return [x.strip() for x in s.split(",") if x.strip()]
    return [str(x).strip() for x in s if str(x).strip()]


def _load_yaml(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    yaml = require("yaml", hint="pip install pyyaml")
    click = require("click", hint="pip install click")
    with open(path) as f:
        try:
            data = yaml.safe_load(f)
        except yaml.YAMLError as exc:
            raise click.BadParameter(
                f"invalid YAML in {path}: {exc}", param_hint="--config"
            ) from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise click.UsageError(f"--config file {path} must hold a YAML mapping")
    return data


def _parse_model_config(value: Any) -> dict[str, Any] | None:
    """The backend's settings: a mapping from a YAML file, or JSON text from the flag."""
    if value is None or isinstance(value, dict):
        return value
    click = require("click", hint="pip install click")
    try:
        parsed = json.loads(str(value))
    except json.JSONDecodeError as exc:
        raise click.UsageError(f"--model-config is not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise click.UsageError("--model-config must be a JSON object, e.g. '{\"n_trials\": 6}'")
    return parsed


def _parse_groups(spec: Any) -> dict[str, list[str]] | None:
    """Parse ``name=col1,col2;name2=col3`` into an ordered mapping of groups."""
    if not spec:
        return None
    groups: dict[str, list[str]] = {}
    for part in str(spec).split(";"):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"group must be name=col1,col2, got {part!r}")
        name, cols = part.split("=", 1)
        members = [c.strip() for c in cols.split(",") if c.strip()]
        if not name.strip() or not members:
            raise ValueError(f"group must name a group and at least one column, got {part!r}")
        groups[name.strip()] = members
    return groups or None


def _single_config(cfg: dict[str, Any]) -> Any:
    """The :class:`~normet.pipeline.do_all.SingleConfig` that CLI and YAML settings name."""
    from dataclasses import fields

    from ..pipeline.do_all import SingleConfig

    known = {f.name for f in fields(SingleConfig)}
    explicit = {"target", "covariates", "variables_resample", "resample_df"}
    given = {k: v for k, v in cfg.items() if k in known and k not in explicit and v is not None}
    given["target"] = cfg.get("target") or "value"
    given["covariates"] = _split_csv(cfg.get("covariates"))
    given["variables_resample"] = _split_csv(cfg.get("resample_vars")) or _split_csv(
        cfg.get("variables_resample")
    )
    given.setdefault("backend", "flaml")
    # A YAML file may hand a number over as a string.
    for name, kind in (("seed", int), ("n_samples", int), ("train_fraction", float)):
        if name in given:
            given[name] = kind(given[name])
    given["verbose"] = True
    return SingleConfig(**given)


def _load_pool(
    path: Path, variables: list[str], command: str, *, need_date: bool = False
) -> tuple[pd.DataFrame, int]:
    """A weather dataset of the user's own, ready to draw the resampled variables from.

    Calendar variables that are resampled but not stored are derived from the
    file's ``date`` column. Rows missing any resampled variable are left out, so
    that every draw is a complete observation (the record's own pool has had its
    gaps filled by the preparation, which this file has not been through).
    Returns the pool and the number of rows left out.
    """
    from ..io.tables import read_table
    from ..utils.prepare import add_date_variables

    click = require("click", hint="pip install click")
    pool = read_table(path)
    rows = len(pool)
    if need_date and "date" not in pool.columns:
        raise click.UsageError(
            f"{path.name} needs a 'date' column: the DML and cross-fitted engines read it"
        )
    derive = [v for v in variables if v in _CALENDAR and v not in pool.columns]
    if derive:
        if "date" not in pool.columns:
            raise click.UsageError(
                f"{path.name} needs a 'date' column to derive {', '.join(derive)} from"
            )
        dated = pool.assign(date=pd.to_datetime(pool["date"], errors="coerce"))
        dated = dated.dropna(subset=["date"])
        calendar = add_date_variables(dated)
        pool = dated.assign(**{v: calendar[v] for v in derive})
    elif "date" in pool.columns:
        pool = pool.assign(date=pd.to_datetime(pool["date"], errors="coerce"))
    missing = [v for v in variables if v not in pool.columns]
    if missing:
        raise click.UsageError(
            f"{path.name} has no column for the resampled variable(s): {', '.join(missing)}"
        )
    complete = pool.dropna(subset=variables).reset_index(drop=True)
    if complete.empty:
        raise click.UsageError(f"{path.name} has no row with every resampled variable present")
    dropped = rows - len(complete)
    note = f", {dropped} incomplete row(s) left out" if dropped else ""
    click.echo(f"[{command}] weather drawn from {path.name}: {len(complete)} rows{note}")
    return complete, dropped


def _pool_record(path: Path, pool: pd.DataFrame, dropped: int) -> dict[str, Any]:
    """What a run archive keeps about the weather dataset it was normalised with."""
    from ..utils.cache import dataframe_hash

    return {
        "resample_data": str(path),
        "resample_rows": len(pool),
        "resample_rows_dropped": dropped,
        "resample_hash": dataframe_hash(pool),
    }


def _cfg_float(cfg: dict[str, Any], key: str, default: float) -> float:
    """Read a float option, falling back to ``default`` when absent or None.

    The obvious spelling, ``cfg.get(k) if cfg.get(k) is not None else d``, reads
    the dict twice; a type checker only sees the second read and so cannot tell
    the None branch is already excluded. Reading once also lets the value be
    coerced, which matters because a YAML config can hand over ``"0.75"``.
    """
    value = cfg.get(key)
    return default if value is None else float(value)


def _cfg_int(cfg: dict[str, Any], key: str, default: int) -> int:
    """Read an integer option. See :func:`_cfg_float`."""
    value = cfg.get(key)
    return default if value is None else int(value)


def _source_alpha(value: Any) -> float | str | list[float]:
    """The inversion's ridge penalty: ``auto``, one value, or a candidate grid.

    A comma separates candidates, which the engine scores by blocked CV -- the
    same three spellings its ``alpha`` argument takes.
    """
    if value is None or str(value).strip().lower() in {"", "auto"}:
        return "auto"
    text = str(value)
    if "," in text:
        return [float(part) for part in text.split(",") if part.strip()]
    return float(text)


def _finite_or_none(value: float) -> float | None:
    """A JSON-safe float: NaN and infinities become null."""
    import math

    number = float(value)
    return number if math.isfinite(number) else None


def _merge_cli_over_yaml(yaml_cfg: Any, cli_args: dict[str, Any]) -> dict[str, Any]:
    """CLI args win; None values fall back to YAML."""
    if not isinstance(yaml_cfg, dict):
        click = require("click", hint="pip install click")
        raise click.UsageError("--config must hold a YAML mapping")
    out = dict(yaml_cfg)
    for k, v in cli_args.items():
        if v is not None:
            out[k] = v
    return out


def _require_option(cfg: dict[str, Any], key: str, flag: str) -> Any:
    """Return *cfg[key]* when set and non-empty, else raise ``click.UsageError``."""
    value = cfg.get(key)
    if value is None or (isinstance(value, str) and not value.strip()):
        click = require("click", hint="pip install click")
        raise click.UsageError(f"{flag} is required")
    return value


# ---------- CLI ----------


def _build_cli() -> Any:
    click = require("click", hint="pip install click")

    from ..backends import backend_registry
    from ..pipeline import CHRONOS_BACKEND, CHRONOS_BACKEND_ALIASES, is_chronos_backend

    # The registry is the single source of truth for what --backend accepts;
    # the literal that used to sit here had gone stale and offered only flaml
    # long after the lightgbm backend was registered. Importing the registry is
    # cheap: both backend modules defer their heavy imports to `require`.
    backend_choice = click.Choice(backend_registry.available)
    # The world model is not in the registry either: it normalises with its own
    # quadrature rather than through ``predict``. train fits one; cv does not.
    train_backend_choice = click.Choice([*backend_registry.available, "world_model"])
    # do-all and decompose also accept the zero-shot backend, which is
    # deliberately absent from the registry: that contract is train/save/load
    # and Chronos does none of the three. cv has no zero-shot counterpart.
    zero_shot_backend_choice = click.Choice(
        [*backend_registry.available, "world_model", CHRONOS_BACKEND, *CHRONOS_BACKEND_ALIASES]
    )

    @click.group()
    @click.version_option(package_name="normet")
    def cli() -> None:
        """Command-line interface for the normet modelling toolbox."""
        enable_default_logging("INFO")

    def _prepare_chronos_frame(
        df: pd.DataFrame, date_col: str, cols: list[str], cmd_name: str
    ) -> pd.DataFrame:
        from ..foundation import to_regular_index

        work = df.copy()
        if date_col in work.columns:
            work = work.set_index(pd.to_datetime(work[date_col])).drop(columns=[date_col])
        elif not isinstance(work.index, pd.DatetimeIndex):
            raise click.UsageError(
                f"no {date_col!r} column and the index is not datetime; pass --date-col"
            )
        work = work.sort_index()
        sel = list(dict.fromkeys(cols))
        missing = [c for c in sel if c not in work.columns]
        if missing:
            raise click.UsageError(f"missing required column(s): {missing}")
        before = len(work)
        work = to_regular_index(work[sel])
        if len(work) != before:
            click.echo(f"[{cmd_name}] re-inserted {len(work) - before} missing timestamps as NaN")
        return work

    def _load_chronos_estimator(
        cfg: dict[str, Any],
        met: list[str],
        cmd_name: str,
        *,
        default_model: str | None = None,
    ) -> Any:
        from ..foundation import DEFAULT_MODEL, ChronosEstimator

        model_path = cfg.get("model_path")
        if model_path:
            click.echo(f"[{cmd_name}] loading saved Chronos checkpoint {model_path}…")
            est = ChronosEstimator.load(model_path, device=cfg.get("device"))
            if met:
                est.met_covariates = list(met)
            if cfg.get("context_length") is not None:
                est.context_length = int(cfg["context_length"])
            if cfg.get("prediction_length") is not None:
                est.prediction_length = int(cfg["prediction_length"])
        else:
            est = ChronosEstimator(
                model_name=cfg.get("model_name") or default_model or DEFAULT_MODEL,
                met_covariates=met,
                device=cfg.get("device"),
                context_length=cfg.get("context_length") or 2048,
                prediction_length=cfg.get("prediction_length") or 168,
            )
            click.echo(f"[{cmd_name}] loading {est.model_name} (first run downloads ~500 MB)…")
        est._load_pipeline()
        click.echo(f"[{cmd_name}] ready on {est.device}")
        return est

    # ---- do-all ----
    @cli.command("do-all")
    @click.argument("input", type=click.Path(exists=True, path_type=Path))
    @click.option("--target", help="Target column name (e.g., PM2.5).")
    @click.option("--covariates", help="Comma-separated predictor columns.")
    @click.option(
        "--resample-vars", "resample_vars", help="Comma-separated subset of features to resample."
    )
    @click.option("--backend", type=zero_shot_backend_choice, default=None)
    @click.option("--n-samples", "n_samples", type=int, default=None)
    @click.option(
        "--split-method",
        "split_method",
        type=click.Choice(["random", "ts", "month_ts", "season_ts"]),
        default=None,
    )
    @click.option("--train-fraction", "train_fraction", type=float, default=None)
    @click.option("--seed", type=int, default=None)
    @click.option(
        "--model-config",
        "model_config",
        default=None,
        help='Backend settings as a JSON object, e.g. \'{"n_trials": 6, "nrounds": 400}\'.',
    )
    @click.option(
        "--normalise-method",
        "normalise_method",
        type=click.Choice(["standard", "dml"]),
        default=None,
        help="Deweathering engine: standard Monte-Carlo normalise, or the "
        "orthogonal Double-ML estimator (blocked out-of-fold).",
    )
    @click.option(
        "--cross-fit/--no-cross-fit",
        "cross_fit",
        default=None,
        help="Temporally blocked, embargoed out-of-fold normalisation "
        "(nm.crossfit_normalise) instead of one model over the whole record; "
        "incompatible with --normalise-method dml.",
    )
    @click.option(
        "--cv-folds",
        "cv_folds",
        type=int,
        default=None,
        help="Contiguous blocks for --cross-fit (default 5).",
    )
    @click.option(
        "--method",
        "method",
        type=click.Choice(["auto", "fast", "exact", "mc"]),
        default=None,
        help="Integration method inside that engine: 'auto' (fast deterministic track "
        "by default, MC only for options it cannot express), 'fast'/'quantized' "
        "(response-guided strata), 'exact' (SeparableWorldModel analytical), or "
        "'mc' (Monte Carlo). Distinct from --normalise-method, which picks the engine.",
    )
    @click.option(
        "--n-strata",
        "n_strata",
        type=int,
        default=None,
        help="Strata for --method fast/auto (default 160: 35 lower tail, 91 core, 34 upper).",
    )
    @click.option(
        "--control-variates",
        "control_variates",
        is_flag=True,
        default=None,
        help="Use Monte-Carlo control variates (variance reduction).",
    )
    @click.option(
        "--block-mode",
        "block_mode",
        type=click.Choice(["independent", "markov"]),
        default=None,
        help="Block resampling: independent blocks or a Markov bridge.",
    )
    @click.option("--block-hours", "block_hours", type=int, default=None)
    @click.option("--dml-cutoff-days", "dml_cutoff_days", type=float, default=None)
    @click.option("--dml-n-harmonics", "dml_n_harmonics", type=int, default=None)
    @click.option(
        "--resample-data",
        "resample_data",
        type=click.Path(exists=True, path_type=Path),
        default=None,
        help="Table to draw the resampled variables from, instead of the record itself.",
    )
    @click.option(
        "--out",
        "out_path",
        type=click.Path(path_type=Path),
        required=True,
        help="Output table for the normalised series.",
    )
    @click.option(
        "--run-path",
        "run_path",
        type=click.Path(path_type=Path),
        default=None,
        help="Optional. If set, also save a NormetRun archive (.joblib + .meta.json).",
    )
    @click.option(
        "--config",
        "config_path",
        type=click.Path(exists=True, path_type=Path),
        help="YAML config that supplies any of the above options.",
    )
    def do_all_cmd(input: Path, **opts: Any) -> None:
        from dataclasses import fields

        from .. import do_all, make_run, save_run
        from ..pipeline.do_all import SingleConfig

        cfg = _merge_cli_over_yaml(_load_yaml(opts.pop("config_path", None)), opts)
        target = _require_option(cfg, "target", "--target")
        cfg["model_config"] = _parse_model_config(cfg.get("model_config"))
        if cfg.get("block_mode") == "markov" and not (
            cfg.get("block_hours") is not None and int(cfg["block_hours"]) > 1
        ):
            # The library treats markov with no usable block length as
            # independent draws, which made --block-mode markov a silent no-op.
            raise click.UsageError("--block-mode markov needs --block-hours > 1")
        df = _load_table(input)

        # Every SingleConfig field the config file names reaches do_all, not
        # only the handful the CLI had flags for. The YAML route used to look
        # generic while the wrapper silently dropped sampling, block_hours,
        # paired, cross_fit and model_config on the floor.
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
        }
        known = {f.name for f in fields(SingleConfig)}
        forwarded = {
            k: v for k, v in cfg.items() if k in known and k not in explicit and v is not None
        }
        variables = _split_csv(cfg.get("resample_vars")) or _split_csv(
            cfg.get("variables_resample")
        )
        pool_record: dict[str, Any] | None = None
        if cfg.get("resample_data"):
            if is_chronos_backend(cfg.get("backend")):
                raise click.UsageError(
                    "--resample-data needs a trained model; chronos draws from the record"
                )
            drawn = variables or [
                c for c in _split_csv(cfg.get("covariates")) or [] if c not in _CALENDAR
            ]
            pool_path = Path(cfg["resample_data"])
            own_folds = cfg.get("normalise_method") == "dml" or bool(cfg.get("cross_fit"))
            pool, dropped = _load_pool(pool_path, drawn, "do-all", need_date=own_folds)
            forwarded["resample_df"] = pool
            pool_record = _pool_record(pool_path, pool, dropped)

        out, model, df_prep = do_all(
            df=df,
            target=target,
            covariates=_split_csv(cfg.get("covariates")),
            variables_resample=variables,
            backend=cfg.get("backend") or "flaml",
            n_samples=int(cfg["n_samples"]) if cfg.get("n_samples") is not None else None,
            split_method=cfg.get("split_method") or "random",
            train_fraction=_cfg_float(cfg, "train_fraction", 0.75),
            seed=_cfg_int(cfg, "seed", 7_654_321),
            verbose=True,
            **forwarded,
        )
        _save_table(out.reset_index(), Path(cfg["out_path"]))
        click.echo(f"[do-all] wrote {cfg['out_path']}")

        if cfg.get("run_path"):
            run = make_run(
                result=out,
                model=model,
                df_prep=df_prep,
                df=df,
                kind="do_all",
                config=cfg,
                seed=cfg.get("seed"),
                extra=pool_record,
            )
            paths = save_run(run, cfg["run_path"])
            click.echo(f"[do-all] archived run → {paths['artifact']}")

    # ---- train, then normalise: do-all's two steps on their own ----
    @cli.command("train")
    @click.argument("input", type=click.Path(exists=True, path_type=Path))
    @click.option("--target", help="Target column name (e.g., PM2.5).")
    @click.option("--covariates", help="Comma-separated predictor columns.")
    @click.option("--backend", type=train_backend_choice, default=None)
    @click.option(
        "--split-method",
        "split_method",
        type=click.Choice(["random", "ts", "month_ts", "season_ts"]),
        default=None,
    )
    @click.option("--train-fraction", "train_fraction", type=float, default=None)
    @click.option("--seed", type=int, default=None)
    @click.option(
        "--model-config",
        "model_config",
        default=None,
        help='Backend settings as a JSON object, e.g. \'{"n_trials": 6, "nrounds": 400}\'.',
    )
    @click.option(
        "--run-path",
        "run_path",
        type=click.Path(path_type=Path),
        default=None,
        help="Where to save the run archive (.joblib + .meta.json) holding the model.",
    )
    @click.option(
        "--out",
        "out_path",
        type=click.Path(path_type=Path),
        default=None,
        help="Optional table of the model's statistics on each split.",
    )
    @click.option(
        "--config",
        "config_path",
        type=click.Path(exists=True, path_type=Path),
        help="YAML config that supplies any of the above options.",
    )
    def train_cmd(input: Path, **opts: Any) -> None:
        """Prepare the data and fit one model, without normalising (``nm.build_model``).

        With ``--backend world_model`` the saved model is fitted on every row, as
        do-all fits it, and its statistics come from a second fit to the training
        rows alone.
        """
        from .. import make_run, save_run
        from ..pipeline.do_all import _fit_single, _stats_for_member, _train_world_model

        cfg = _merge_cli_over_yaml(_load_yaml(opts.pop("config_path", None)), opts)
        _require_option(cfg, "target", "--target")
        _require_option(cfg, "covariates", "--covariates")
        _require_option(cfg, "run_path", "--run-path")
        cfg["model_config"] = _parse_model_config(cfg.get("model_config"))
        if cfg.get("normalise_method") == "dml" or cfg.get("cross_fit"):
            raise click.UsageError(
                "train fits one model; DML and cross-fitting fit their own inside do-all"
            )
        single = _single_config(cfg)
        fits = list(train_backend_choice.choices)
        if single.backend not in fits:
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
            if stats is not None:
                stats = stats.drop(columns="seed")
        run = make_run(
            result=stats,
            model=model,
            df_prep=df_prep,
            df=df,
            kind="train",
            config={**cfg, "backend": single.backend},
            seed=single.seed,
        )
        paths = save_run(run, cfg["run_path"])
        click.echo(f"[train] archived model → {paths['artifact']}")
        if cfg.get("out_path"):
            if stats is None:
                raise click.ClickException("the model's statistics could not be computed")
            _save_table(stats, Path(cfg["out_path"]))
            click.echo(f"[train] wrote {cfg['out_path']}")

    @cli.command("normalise")
    @click.argument("run", type=click.Path(exists=True, path_type=Path))
    @click.option(
        "--resample-vars",
        "resample_vars",
        help="Comma-separated predictors to resample; every non-calendar one by default.",
    )
    @click.option(
        "--resample-data",
        "resample_data",
        type=click.Path(exists=True, path_type=Path),
        default=None,
        help="Table to draw the resampled variables from, instead of the record itself.",
    )
    @click.option("--n-samples", "n_samples", type=int, default=None)
    @click.option("--seed", type=int, default=None)
    @click.option(
        "--auto",
        "auto_converge",
        is_flag=True,
        default=None,
        help="Draw in batches and stop when the Monte-Carlo convergence criterion holds "
        "(nm.normalise_auto). --n-samples is ignored; --batch-size sets the draws per batch.",
    )
    @click.option(
        "--convergence-metric",
        type=click.Choice(["series", "global"]),
        default=None,
        help="series: the per-date relative standard error (default 3%); "
        "global: batch-to-batch change of the global mean (default 0.5%).",
    )
    @click.option(
        "--convergence-tol",
        default=None,
        help='Stopping threshold, e.g. "3%" or 0.03; the default follows the metric.',
    )
    @click.option(
        "--stability-streak",
        "stability_streak",
        type=int,
        default=None,
        help="Consecutive checks below tolerance required to stop (3 series, 5 global).",
    )
    @click.option(
        "--batch-size",
        "batch_size",
        type=int,
        default=None,
        help="Draws per batch under --auto (default 100).",
    )
    @click.option(
        "--max-samples",
        "max_samples",
        type=int,
        default=None,
        help="Hard stop on the total draws under --auto (default 5000).",
    )
    @click.option(
        "--history-out",
        "history_out",
        type=click.Path(path_type=Path),
        default=None,
        help="Under --auto, write the per-check convergence history here.",
    )
    @click.option(
        "--method",
        "method",
        type=click.Choice(["auto", "fast", "exact", "mc"]),
        default=None,
        help="Integration method: see do-all --method.",
    )
    @click.option(
        "--n-strata",
        "n_strata",
        type=int,
        default=None,
        help="Strata for the fast integration track (default 160: 35 lower tail, "
        "91 core, 34 upper tail); rows are averaged exactly when fewer than this.",
    )
    @click.option(
        "--out",
        "out_path",
        type=click.Path(path_type=Path),
        required=True,
        help="Output table for the normalised series.",
    )
    @click.option(
        "--run-path",
        "run_path",
        type=click.Path(path_type=Path),
        default=None,
        help="Optional. If set, also save a run archive holding the model and this result.",
    )
    @click.option(
        "--config",
        "config_path",
        type=click.Path(exists=True, path_type=Path),
        help="YAML config that supplies any of the above options.",
    )
    def normalise_cmd(run: Path, **opts: Any) -> None:
        """Normalise a saved model's record (``nm.normalise``).

        RUN is an archive written by ``train`` or ``do-all --run-path``. The
        settings it was trained with are the defaults, so a ``train`` followed by
        ``normalise`` gives what ``do-all`` gives under the same settings. A world
        model resamples all of its meteorology together, and draws at random
        (``--n-samples``) only with ``--method mc``.
        """
        from .. import make_run, save_run
        from ..foundation.estimator import resolve_n_samples
        from ..pipeline.do_all import _normalise_single, _normalise_world_model
        from ..utils.features import extract_features
        from ..utils.provenance import load_run
        from ..world_model.latent_wm import SeparableWorldModel

        loaded = load_run(run)
        world = loaded.model if isinstance(loaded.model, SeparableWorldModel) else None
        if loaded.df_prep is None or not (world or hasattr(loaded.model, "predict")):
            raise click.UsageError(
                "this run archive holds no fitted model to normalise with "
                "(DML, cross-fitted and zero-shot runs keep none)"
            )
        # What the model was trained with, less where it was read from and written to.
        base = {
            k: v
            for k, v in dict(loaded.metadata.get("config") or {}).items()
            if k not in ("out_path", "run_path", "config_path", "resample_data")
        }
        base.update(_load_yaml(opts.pop("config_path", None)))
        cfg = _merge_cli_over_yaml(base, opts)
        single = _single_config(cfg)
        if world is not None:
            features = list(world._met_cols)
            drawn = single.variables_resample or features
        else:
            features = [str(f) for f in extract_features(loaded.model)]
            drawn = single.variables_resample or [c for c in features if c not in _CALENDAR]
        single.covariates = single.covariates or features
        unknown = [v for v in drawn if v not in features]
        if unknown:
            raise click.UsageError(
                f"the model has no predictor named {', '.join(unknown)}; "
                f"it was trained on {', '.join(features)}"
            )
        held = [v for v in features if v not in drawn]
        if world is not None and held:
            raise click.UsageError(
                "a world model resamples all of its meteorological predictors together; "
                f"{', '.join(held)} cannot be held at observed values"
            )
        single.n_samples = resolve_n_samples(single.n_samples, single.backend)
        pool_record: dict[str, Any] = {}
        if cfg.get("resample_data"):
            pool_path = Path(cfg["resample_data"])
            pool, dropped = _load_pool(pool_path, drawn, "normalise")
            single.resample_df = pool
            pool_record = _pool_record(pool_path, pool, dropped)

        if cfg.get("auto_converge"):
            from .. import normalise_auto

            # normalise_auto draws the batches itself and aggregates them, so
            # here only the settings that change a single draw pass through;
            # n_samples, aggregate, seed and verbose are the function's own.
            auto_kwargs: dict[str, Any] = {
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
                "n_cores": single.n_cores,
                "memory_save": single.memory_save,
                "log_transform": single.log_transform,
                "back_transform": single.back_transform,
                "smearing_factor": single.smearing_factor,
                "paired": single.paired,
                "paired_floor": single.paired_floor,
                "stratify_by": single.stratify_by,
                "conditional_k": single.conditional_k,
                "conditional_on": single.conditional_on,
                "resample_pools": single.resample_pools,
                "sampling": single.sampling,
                "block_hours": single.block_hours,
                "control_variates": single.control_variates,
                "block_mode": single.block_mode,
                "cache": single.cache,
            }
            # "auto" would pick the fast track; normalise_auto's own default
            # is the MC engine its convergence check measures.
            if str(single.method) not in ("", "auto"):
                auto_kwargs["method"] = single.method
            auto_out = normalise_auto(loaded.df_prep, loaded.model, **auto_kwargs)
            out = auto_out["res"]
            if "date" in out.columns:
                out = out.set_index("date")
            click.echo(
                f"[normalise] auto: converged={auto_out['converged']} "
                f"at n={auto_out['best_n']} (metric={auto_kwargs['convergence_metric']})"
            )
            if cfg.get("history_out"):
                _save_table(auto_out["history"], Path(cfg["history_out"]))
                click.echo(f"[normalise] wrote convergence history → {cfg['history_out']}")
        elif world is not None:
            out = _normalise_world_model(loaded.df_prep, world, single)
        else:
            out = _normalise_single(loaded.df_prep, loaded.model, single)
        _save_table(out.reset_index(), Path(cfg["out_path"]))
        click.echo(f"[normalise] wrote {cfg['out_path']}")

        if cfg.get("run_path"):
            archive = make_run(
                result=out,
                model=loaded.model,
                df_prep=loaded.df_prep,
                kind="normalise",
                config=cfg,
                seed=single.seed,
                extra={"model_run": str(run), **pool_record},
            )
            for key in ("data_hash", "data_shape"):
                if key in loaded.metadata:
                    archive.metadata[key] = loaded.metadata[key]
            paths = save_run(archive, cfg["run_path"])
            click.echo(f"[normalise] archived run → {paths['artifact']}")

    # ---- decompose ----
    @cli.command("decompose")
    @click.argument("input", type=click.Path(exists=True, path_type=Path))
    @click.option("--target", required=False)
    @click.option("--covariates", help="Comma-separated predictor columns.")
    @click.option("--method", type=click.Choice(["emission", "meteorology"]), default=None)
    @click.option("--backend", type=zero_shot_backend_choice, default=None)
    @click.option("--n-samples", "n_samples", type=int, default=None)
    @click.option("--seed", type=int, default=None)
    @click.option(
        "--split-method",
        "split_method",
        type=click.Choice(["random", "ts", "month_ts", "season_ts"]),
        default=None,
    )
    @click.option("--train-fraction", "train_fraction", type=float, default=None)
    @click.option(
        "--model-config",
        "model_config",
        default=None,
        help='Backend settings as a JSON object, e.g. \'{"n_trials": 6, "nrounds": 400}\'.',
    )
    @click.option(
        "--groups",
        default=None,
        help="Named groups as name=col1,col2;name2=col3,... (meteorology only).",
    )
    @click.option(
        "--attribution",
        type=click.Choice(["auto", "sequential", "shapley"]),
        default=None,
        help="How the meteorological effect is split among the players (meteorology only).",
    )
    @click.option(
        "--n-permutations",
        "n_permutations",
        type=int,
        default=None,
        help="Shapley from this many random orders (default: exact, all 2**k coalitions).",
    )
    @click.option(
        "--interactions",
        is_flag=True,
        default=None,
        help="Also fit exact pairwise Grabisch-Roubens interactions (meteorology, "
        "AutoML backends).",
    )
    @click.option(
        "--interactions-out",
        "interactions_out",
        type=click.Path(path_type=Path),
        default=None,
        help="Where the interaction summary goes (default: beside --out).",
    )
    @click.option("--out", "out_path", type=click.Path(path_type=Path), required=True)
    @click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path))
    def decompose_cmd(input: Path, **opts: Any) -> None:
        from .. import decompose

        # The training settings count only when given as flags: a config file's
        # have never reached decompose, and its results must not move.
        training = {
            name: opts.pop(name) for name in ("split_method", "train_fraction", "model_config")
        }
        training = {k: v for k, v in training.items() if v is not None}
        if "model_config" in training:
            training["model_config"] = _parse_model_config(training["model_config"])
        cfg = _merge_cli_over_yaml(_load_yaml(opts.pop("config_path", None)), opts)
        target = _require_option(cfg, "target", "--target")
        method = cfg.get("method") or "emission"
        groups = _parse_groups(cfg.get("groups"))
        attribution = cfg.get("attribution")
        if attribution in (None, "", "auto"):
            attribution = None
        options: dict[str, Any] = {}
        if groups:
            options["groups"] = groups
        if attribution:
            options["attribution"] = attribution
        if cfg.get("n_permutations") is not None:
            options["n_permutations"] = int(cfg["n_permutations"])
        df = _load_table(input)
        out_path = Path(cfg["out_path"])

        if cfg.get("interactions"):
            # The second-order indices need the exact Shapley coalition bank,
            # which `shapley_interactions` evaluates in one pass.
            from .. import shapley_interactions

            if method != "meteorology":
                raise click.UsageError("--interactions applies to --method meteorology")
            if is_chronos_backend(cfg.get("backend") or "flaml"):
                raise click.UsageError("--interactions needs an AutoML backend, not chronos")
            res = shapley_interactions(
                df,
                target=target,
                covariates=_split_csv(cfg.get("covariates")),
                backend=cfg.get("backend") or "flaml",
                n_samples=int(cfg["n_samples"]) if cfg.get("n_samples") is not None else None,
                seed=_cfg_int(cfg, "seed", 7_654_321),
                groups=groups,
                **training,
            )
            _save_table(res.decomposition.reset_index(), out_path)
            summary_path = (
                Path(cfg["interactions_out"])
                if cfg.get("interactions_out")
                else out_path.with_name(f"{out_path.stem}_interactions.csv")
            )
            _save_table(res.summary, summary_path)
            _write_interaction_matrices(res, summary_path)
            click.echo(f"[decompose] wrote {out_path} and interactions {summary_path}")
            return

        out = decompose(
            method=method,
            df=df,
            target=target,
            covariates=_split_csv(cfg.get("covariates")),
            backend=cfg.get("backend") or "flaml",
            n_samples=int(cfg["n_samples"]) if cfg.get("n_samples") is not None else None,
            seed=_cfg_int(cfg, "seed", 7_654_321),
            verbose=True,
            **options,
            **training,
        )
        _save_table(out.reset_index(), out_path)
        click.echo(f"[decompose] wrote {cfg['out_path']}")

    # ---- deweather (zero-shot, Chronos) ----
    @cli.command("deweather")
    @click.argument("input", type=click.Path(exists=True, path_type=Path))
    @click.option("--target", required=False, help="Target column name (e.g. PM2.5).")
    @click.option(
        "--met-vars",
        "met_vars",
        help="Comma-separated meteorological columns to condition on and marginalise over.",
    )
    @click.option("--date-col", "date_col", default=None, help="Timestamp column. Default: date.")
    @click.option(
        "--n-samples",
        "n_samples",
        type=int,
        default=None,
        help="Monte-Carlo weather resamples. Each one is a full forward pass. Default: 8.",
    )
    @click.option(
        "--quantiles",
        default=None,
        help="Comma-separated levels, e.g. 0.1,0.5,0.9. Default: 0.1,0.5,0.9.",
    )
    @click.option(
        "--device",
        default=None,
        help="torch device: cpu, cuda, mps. Default: cuda, else mps, else cpu.",
    )
    @click.option("--context-length", "context_length", type=int, default=None)
    @click.option("--prediction-length", "prediction_length", type=int, default=None)
    @click.option(
        "--model-path",
        "model_path",
        type=click.Path(exists=True, path_type=Path),
        default=None,
        help="Path to a saved Chronos checkpoint or LoRA adapter directory.",
    )
    @click.option(
        "--method",
        type=click.Choice(["deweather", "icn"]),
        default=None,
        help="Normalisation mode: legacy past+future 'deweather' (default) or future-only 'icn'.",
    )
    @click.option(
        "--estimate",
        type=click.Choice(["level", "paired"]),
        default=None,
        help="For --method icn: output counterfactual 'level' (default) or event-preserving 'paired'.",
    )
    @click.option(
        "--pairing",
        type=click.Choice(["auto", "additive", "ratio", "log_ratio", "rank"]),
        default=None,
        help="For --method icn: how the observed series is re-based onto the "
        "counterfactual weather (default auto: log_ratio with --log-transform, else ratio).",
    )
    @click.option(
        "--point-estimate",
        "point_estimate",
        type=click.Choice(["median", "quantile_mean"]),
        default=None,
        help="For --method icn: the predictive fan's point forecast, median (default) "
        "or its quantile mean.",
    )
    @click.option(
        "--debias/--no-debias",
        "debias",
        default=None,
        help="For --method icn: remove out-of-fold predictable structure from the "
        "factual residuals (residual debiasing).",
    )
    @click.option(
        "--log-transform",
        "log_transform",
        is_flag=True,
        default=False,
        help="Run --method icn in log1p space (additive pairing, non-negative).",
    )
    @click.option(
        "--surprise-tau",
        "surprise_tau",
        type=float,
        default=None,
        help="For --method icn: gate anchor draws by exp(-(err/tau)^2).",
    )
    @click.option(
        "--save-bank",
        "save_bank",
        type=click.Path(path_type=Path),
        default=None,
        help="For --method icn: persist the raw ICN draw bank for offline re-aggregation.",
    )
    @click.option(
        "--bank",
        "bank_path",
        type=click.Path(exists=True, path_type=Path),
        default=None,
        help="Re-aggregate a saved ICN draw bank instead of running the model.",
    )
    @click.option("--seed", type=int, default=None)
    @click.option("--out", "out_path", type=click.Path(path_type=Path), required=True)
    @click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path))
    def deweather_cmd(input: Path, **opts: Any) -> None:
        """Zero-shot meteorological normalisation with Chronos.

        Nothing is trained: the checkpoint conditions on the meteorology through
        its covariate channel and the weather is marginalised out by resampling,
        as in ``normalise`` (or via future-only ``--method icn``). Needs the
        ``foundation`` extra.
        """
        import numpy as np

        from ..foundation import ICNDesign, add_calendar_covariates

        cfg = _merge_cli_over_yaml(_load_yaml(opts.pop("config_path", None)), opts)
        df = _load_table(input)

        method = cfg.get("method") or "deweather"
        estimate = cfg.get("estimate") or "level"
        log_transform = bool(cfg.get("log_transform"))
        if method not in ("deweather", "icn"):
            raise click.BadParameter(f"method must be 'deweather' or 'icn', got {method!r}")
        if estimate not in ("level", "paired"):
            raise click.BadParameter(f"estimate must be 'level' or 'paired', got {estimate!r}")
        if log_transform and method != "icn":
            raise click.BadParameter("--log-transform requires --method icn")
        pairing = cfg.get("pairing")
        point_estimate = cfg.get("point_estimate")
        debias = cfg.get("debias")
        if debias is not None:
            debias = bool(debias)
        if (pairing, point_estimate, debias) != (None, None, None) and method != "icn":
            raise click.BadParameter("--pairing/--point-estimate/--debias require --method icn")
        surprise_tau = cfg.get("surprise_tau")
        save_bank = cfg.get("save_bank")
        bank_path = cfg.get("bank_path")
        if (surprise_tau, save_bank, bank_path) != (None, None, None) and method != "icn":
            raise click.BadParameter("--surprise-tau/--save-bank/--bank require --method icn")
        if save_bank and bank_path:
            raise click.BadParameter("--save-bank and --bank are mutually exclusive")
        if bank_path:
            from ..foundation import ICNDrawBank

            bank = ICNDrawBank.load(bank_path)
            # The bank stores draws, not an aggregate: a supplied tau must
            # re-weight them here, otherwise --surprise-tau was silently
            # dropped on the re-aggregation path.
            overrides: dict[str, Any] = {"schema": "normet"}
            if surprise_tau is not None:
                overrides["surprise_tau"] = float(surprise_tau)
            if pairing is not None or point_estimate is not None:
                raise click.BadParameter(
                    "--pairing/--point-estimate are fixed when the draw bank is built; "
                    "re-build the bank to change them"
                )
            icn_res = bank.aggregate(**overrides)
            if debias:
                met = _split_csv(cfg.get("met_vars"))
                if not met:
                    raise click.UsageError("--debias needs --met-vars")
                date_col = cfg.get("date_col") or "date"
                df_met = _prepare_chronos_frame(df, date_col, met, "deweather")
                from ..foundation import debias_icn_residuals

                icn_res = debias_icn_residuals(
                    icn_res,
                    df_met,
                    met_cols=met,
                    seed=_cfg_int(cfg, "seed", 7_654_321),
                )
            out = icn_res.to_normet_frame(estimate=estimate)
            _save_table(out.reset_index(), Path(cfg["out_path"]))
            click.echo(
                f"[deweather] re-aggregated bank {bank_path} ({estimate}); wrote {cfg['out_path']}"
            )
            return
        target = _require_option(cfg, "target", "--target")
        met = _split_csv(cfg.get("met_vars"))
        if not met:
            raise click.UsageError(
                "--met-vars is required: Chronos conditions on meteorology through its "
                "covariate channel, and with none supplied the run is a plain forecast "
                "rather than a de-weathering."
            )
        date_col = cfg.get("date_col") or "date"
        df = _prepare_chronos_frame(df, date_col, [target, *met], "deweather")

        quantiles = (
            tuple(float(x) for x in _split_csv(cfg.get("quantiles")) or [])
            if cfg.get("quantiles")
            else (0.1, 0.5, 0.9)
        )
        est = _load_chronos_estimator(cfg, met, "deweather")

        seed = _cfg_int(cfg, "seed", 7_654_321)
        horizon = est.prediction_length
        if len(df) > est.context_length + horizon:
            shift = est.covariate_sensitivity(
                df,
                target,
                anchor=df.index[-horizon],
                horizon=horizon,
                met_features=met,
                random_state=seed,
            )
            # The honest quality gate: if shuffling the future weather barely
            # moves the forecast, the model is autoregressing and the
            # "normalised" series below means nothing.
            click.echo(
                f"[deweather] covariate sensitivity: shuffling the meteorology moves the "
                f"median by {shift['mean_abs_shift']:.3f} "
                f"({shift['pct_of_prediction']:.2f}% of the prediction)"
            )
            if shift["pct_of_prediction"] < 1.0:
                click.echo(
                    "[deweather] WARNING: no meaningful meteorological response — the model "
                    "is autoregressing. Check the --met-vars columns before using this output.",
                    err=True,
                )
        else:
            click.echo(
                f"[deweather] WARNING: only {len(df)} rows; need more than "
                f"{est.context_length + horizon} to run the sensitivity check",
                err=True,
            )

        if method == "icn":
            df_icn = add_calendar_covariates(df)
            design_overrides: dict[str, Any] = {
                "context_length": est.context_length,
                "seed": seed,
            }
            if cfg.get("n_samples") is not None:
                design_overrides["n_resamples"] = int(cfg["n_samples"])
            if cfg.get("prediction_length") is not None:
                bh = int(cfg["prediction_length"])
                design_overrides["block_h"] = bh
                design_overrides["stride"] = max(1, bh // 2)
            if log_transform:
                design_overrides["log_transform"] = True
            if surprise_tau is not None:
                design_overrides["surprise_tau"] = float(surprise_tau)
            if pairing is not None:
                design_overrides["paired_mode"] = pairing
            if point_estimate is not None:
                design_overrides["point_estimate"] = point_estimate
            design = ICNDesign.v1(**design_overrides)
            if save_bank:
                from ..foundation import build_icn_draw_bank

                bank = build_icn_draw_bank(
                    est,
                    df_icn,
                    target,
                    design=design,
                    met_features=met,
                    schema="normet",
                    quantiles=quantiles,
                )
                bank.save(Path(save_bank))
                click.echo(f"[deweather] saved ICN draw bank → {save_bank}")
                icn_res = bank.aggregate(schema="normet")
            else:
                icn_res = est.normalise_in_context(
                    df_icn,
                    target,
                    design=design,
                    met_features=met,
                    quantiles=quantiles,
                )
            if debias:
                from ..foundation import debias_icn_residuals

                icn_res = debias_icn_residuals(icn_res, df_icn, met_cols=met, seed=seed)
            out = icn_res.to_normet_frame(estimate=estimate)
            uncovered = int(icn_res.diagnostics["uncovered_hours"])
            click.echo(
                f"[deweather] ICN-v1 ({estimate}): {len(out):,} rows, {uncovered:,} uncovered hours"
            )
            tail = out.dropna(subset=["normalised", "observed"])
            if len(tail):
                delta = float(np.mean(tail["normalised"] - tail["observed"]))
                click.echo(f"[deweather] mean(normalised - observed) = {delta:+.3f}")
        else:
            out = est.deweather(
                df,
                target,
                met_features=met,
                n_samples=cfg.get("n_samples") or 8,
                quantiles=quantiles,
                random_state=seed,
                schema="normet",
            )
            out.index.name = "date"
            # The leading context_length rows are seeded with the observed values --
            # Chronos has no history to condition on until then, so the two series
            # coincide there by construction rather than by result.
            seeded = min(est.context_length, len(out))
            click.echo(
                f"[deweather] first {seeded:,} of {len(out):,} rows are seeded with the observed "
                f"values ({100.0 * seeded / len(out):.0f}%); the normalisation starts after them"
            )
            tail = out.iloc[seeded:]
            if len(tail):
                delta = float(np.mean(tail["normalised"] - tail["observed"]))
                click.echo(f"[deweather] mean(normalised - observed) over the rest = {delta:+.3f}")
        _save_table(out.reset_index(), Path(cfg["out_path"]))
        click.echo(f"[deweather] wrote {cfg['out_path']}")

    # ---- finetune (Chronos adaptation) ----
    @cli.command("finetune")
    @click.argument("input", type=click.Path(exists=True, path_type=Path))
    @click.option("--target", required=False, help="Target column name (e.g. PM2.5).")
    @click.option(
        "--met-vars",
        "met_vars",
        help="Comma-separated meteorological columns the checkpoint conditions on.",
    )
    @click.option("--date-col", "date_col", default=None, help="Timestamp column. Default: date.")
    @click.option(
        "--mode",
        type=click.Choice(["lora", "full"]),
        default=None,
        help="lora trains low-rank adapters on the base weights (default); full updates all.",
    )
    @click.option(
        "--steps",
        "num_steps",
        type=int,
        default=None,
        help="Optimiser steps. Default: 1000.",
    )
    @click.option("--batch-size", "batch_size", type=int, default=None)
    @click.option("--learning-rate", "learning_rate", type=float, default=None)
    @click.option(
        "--device",
        default=None,
        help="torch device: cpu, cuda, mps. Default: cuda, else mps, else cpu.",
    )
    @click.option("--context-length", "context_length", type=int, default=None)
    @click.option("--prediction-length", "prediction_length", type=int, default=None)
    @click.option(
        "--model-name",
        "model_name",
        default=None,
        help="Checkpoint to adapt. Default: amazon/chronos-2 (Chronos-3 cannot be fine-tuned).",
    )
    @click.option(
        "--model-path",
        "model_path",
        type=click.Path(exists=True, path_type=Path),
        default=None,
        help="Start from a saved checkpoint or adapter instead of the published one.",
    )
    @click.option("--seed", type=int, default=None)
    @click.option(
        "--out",
        "out_path",
        type=click.Path(path_type=Path),
        required=True,
        help="Directory the adapted checkpoint is written to.",
    )
    @click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path))
    def finetune_cmd(input: Path, **opts: Any) -> None:
        """Adapt a Chronos checkpoint to one record and save it.

        Everything else in the Chronos path is zero-shot; this is the one
        command that trains. The checkpoint adapted is ``--model-name``
        (default ``amazon/chronos-2``; Chronos-3's ``fit`` is not implemented),
        or the one ``--model-path`` holds. The adapted directory is then read
        back by ``normet deweather --model-path`` or ``normet icn-decompose
        --model-path``. Needs ``normet[finetune]``; LoRA also needs ``peft``.
        """
        import tempfile

        from ..foundation import FINETUNE_MODEL

        cfg = _merge_cli_over_yaml(_load_yaml(opts.pop("config_path", None)), opts)
        target = _require_option(cfg, "target", "--target")
        met = _split_csv(cfg.get("met_vars"))
        if not met:
            raise click.UsageError(
                "--met-vars is required: the checkpoint adapts to the meteorology it will "
                "be asked to condition on."
            )
        df = _load_table(input)
        date_col = cfg.get("date_col") or "date"
        df = _prepare_chronos_frame(df, date_col, [target, *met], "finetune")
        est = _load_chronos_estimator(cfg, met, "finetune", default_model=FINETUNE_MODEL)
        mode = cfg.get("mode") or "lora"
        steps = int(cfg.get("num_steps") or 1000)
        trainer_kwargs: dict[str, Any] = {}
        if cfg.get("seed") is not None:
            trainer_kwargs["seed"] = int(cfg["seed"])
        # The trainer writes its own checkpoint copy; keep it in a scratch
        # folder and save the tuned estimator itself to --out.
        with tempfile.TemporaryDirectory(prefix="normet-finetune-") as scratch:
            tuned = est.finetune(
                df,
                target,
                mode=mode,
                model_name=est.model_name,
                num_steps=steps,
                batch_size=int(cfg.get("batch_size") or 32),
                learning_rate=cfg.get("learning_rate"),
                output_dir=scratch,
                **trainer_kwargs,
            )
            tuned.save(cfg["out_path"])
        click.echo(
            f"[finetune] wrote {cfg['out_path']} ({mode}, {steps} steps); "
            "read it back with --model-path"
        )

    # ---- icn-decompose (in-context group Shapley) ----
    @cli.command("icn-decompose")
    @click.argument("input", type=click.Path(exists=True, path_type=Path))
    @click.option("--target", required=False, help="Target column name.")
    @click.option("--met-vars", "met_vars", help="Comma-separated meteorological columns.")
    @click.option("--date-col", "date_col", default=None)
    @click.option("--device", default=None)
    @click.option("--context-length", "context_length", type=int, default=None)
    @click.option("--prediction-length", "prediction_length", type=int, default=None)
    @click.option(
        "--model-path",
        "model_path",
        type=click.Path(exists=True, path_type=Path),
        default=None,
    )
    @click.option("--estimate", type=click.Choice(["level", "paired"]), default=None)
    @click.option(
        "--groups",
        default=None,
        help="Groups as name=col1,col2;name2=col3,... (default: one player per met variable).",
    )
    @click.option(
        "--attribution",
        type=click.Choice(["sequential", "shapley"]),
        default=None,
    )
    @click.option("--n-permutations", "n_permutations", type=int, default=None)
    @click.option("--interactions", is_flag=True, default=None)
    @click.option("--include-diagnostics", "include_diagnostics", is_flag=True, default=None)
    @click.option("--seed", type=int, default=None)
    @click.option(
        "--interactions-out", "interactions_out", type=click.Path(path_type=Path), default=None
    )
    @click.option("--out", "out_path", type=click.Path(path_type=Path), required=True)
    @click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path))
    def icn_decompose_cmd(input: Path, **opts: Any) -> None:
        """In-context meteorological attribution (``icn_decompose``)."""
        from ..foundation import ICNDesign, add_calendar_covariates, icn_decompose

        cfg = _merge_cli_over_yaml(_load_yaml(opts.pop("config_path", None)), opts)
        target = _require_option(cfg, "target", "--target")
        met = _split_csv(cfg.get("met_vars"))
        if not met:
            raise click.UsageError("--met-vars is required.")
        df = _load_table(input)
        date_col = cfg.get("date_col") or "date"
        df = _prepare_chronos_frame(df, date_col, [target, *met], "icn-decompose")
        est = _load_chronos_estimator(cfg, met, "icn-decompose")
        design_kw: dict[str, Any] = {
            "context_length": est.context_length,
            "seed": _cfg_int(cfg, "seed", 0),
        }
        if cfg.get("prediction_length") is not None:
            bh = int(cfg["prediction_length"])
            design_kw["block_h"] = bh
            design_kw["stride"] = max(1, bh // 2)
        design = ICNDesign.v1(**design_kw)
        res = icn_decompose(
            est,
            add_calendar_covariates(df),
            target,
            design=design,
            met_features=met,
            groups=_parse_groups(cfg.get("groups")),
            attribution=cfg.get("attribution"),
            n_permutations=cfg.get("n_permutations"),
            estimate=cfg.get("estimate") or "level",
            include_diagnostics=bool(cfg.get("include_diagnostics")),
            return_interactions=bool(cfg.get("interactions")),
        )
        out_path = Path(cfg["out_path"])
        if cfg.get("interactions"):
            _save_table(res.decomposition.reset_index(), out_path)
            summary_path = (
                Path(cfg["interactions_out"])
                if cfg.get("interactions_out")
                else out_path.with_name(f"{out_path.stem}_interactions.csv")
            )
            _save_table(res.summary, summary_path)
            _write_interaction_matrices(res, summary_path)
            click.echo(f"[icn-decompose] wrote {out_path} and interactions {summary_path}")
        else:
            _save_table(res.reset_index(), out_path)
            click.echo(f"[icn-decompose] wrote {out_path}")

    # ---- shapley-interactions (second-order Shapley indices) ----
    @cli.command("shapley-interactions")
    @click.argument("input", type=click.Path(exists=True, path_type=Path))
    @click.option("--target", required=False)
    @click.option("--covariates", help="Comma-separated meteorological/calendar covariates.")
    @click.option("--backend", default=None)
    @click.option("--n-samples", "n_samples", type=int, default=None)
    @click.option("--groups", default=None, help="Groups as name=col1,col2;name2=col3,...")
    @click.option("--seed", type=int, default=None)
    @click.option(
        "--decomposition-out", "decomposition_out", type=click.Path(path_type=Path), default=None
    )
    @click.option("--out", "out_path", type=click.Path(path_type=Path), required=True)
    @click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path))
    def shapley_interactions_cmd(input: Path, **opts: Any) -> None:
        """Main effects plus pairwise Grabisch-Roubens Shapley interactions."""
        from .. import shapley_interactions

        cfg = _merge_cli_over_yaml(_load_yaml(opts.pop("config_path", None)), opts)
        target = _require_option(cfg, "target", "--target")
        df = _load_table(input)
        res = shapley_interactions(
            df,
            target=target,
            covariates=_split_csv(cfg.get("covariates")),
            backend=cfg.get("backend") or "flaml",
            n_samples=int(cfg["n_samples"]) if cfg.get("n_samples") is not None else None,
            groups=_parse_groups(cfg.get("groups")),
            seed=_cfg_int(cfg, "seed", 7_654_321),
            verbose=True,
        )
        _save_table(res.summary, Path(cfg["out_path"]))
        if cfg.get("decomposition_out"):
            _save_table(res.decomposition.reset_index(), Path(cfg["decomposition_out"]))
        std_path, mean_path = _write_interaction_matrices(res, Path(cfg["out_path"]))
        click.echo(f"[shapley-interactions] wrote {cfg['out_path']}")
        click.echo(f"[shapley-interactions] matrices -> {std_path}, {mean_path}")

    # ---- benchmark (synthetic ground truth) ----
    @cli.command("benchmark")
    @click.option(
        "--family",
        type=click.Choice(
            [
                "F1_additive",
                "F2_multiplicative",
                "F3_titration",
                "F4_nonstationary",
                "F5_transport",
                "F6_interaction_dial",
            ]
        ),
        default=None,
    )
    @click.option(
        "--interaction-lambda",
        "interaction_lambda",
        type=float,
        default=None,
        help="F6 only: 0 separable, 1 strongly interacting (default 0.5).",
    )
    @click.option(
        "--floor-clip-quantile",
        "floor_clip_quantile",
        type=float,
        default=None,
        help="F6 only: quantile at which concentrations are clipped (default 0).",
    )
    @click.option("--n-days", "n_days", type=int, default=None)
    @click.option("--freq", default=None)
    @click.option("--start-date", "start_date", default=None)
    @click.option("--event-start-day", "event_start_day", type=int, default=None)
    @click.option("--event-duration-days", "event_duration_days", type=int, default=None)
    @click.option("--event-reduction-pct", "event_reduction_pct", type=float, default=None)
    @click.option("--trend-pct-per-year", "trend_pct_per_year", type=float, default=None)
    @click.option("--noise-sd", "noise_sd", type=float, default=None)
    @click.option("--seed", type=int, default=None)
    @click.option(
        "--evaluate",
        "evaluate_path",
        type=click.Path(exists=True, path_type=Path),
        default=None,
        help="Score this normalised table against the generated truth.",
    )
    @click.option("--col", default=None, help="Normalised column to score (default normalised).")
    @click.option(
        "--shuffle-control",
        "shuffle_control",
        is_flag=True,
        default=None,
        help="Also score a shuffled copy of the normalised series: the null R².",
    )
    @click.option(
        "--out",
        "out_dir",
        type=click.Path(path_type=Path),
        required=True,
        help="Output directory (benchmark.csv, truth.csv, metadata.json, scores.json).",
    )
    @click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path))
    def benchmark_cmd(**opts: Any) -> None:
        """Generate a synthetic benchmark and optionally score a normalised series."""
        from ..eval.benchmarks import evaluate_benchmark, make_synthetic_benchmark

        cfg = _merge_cli_over_yaml(_load_yaml(opts.pop("config_path", None)), opts)
        bench = make_synthetic_benchmark(
            cfg.get("family") or "F1_additive",
            n_days=_cfg_int(cfg, "n_days", 180),
            freq=cfg.get("freq") or "h",
            start_date=cfg.get("start_date") or "2023-01-01",
            event_start_day=cfg.get("event_start_day"),
            event_duration_days=cfg.get("event_duration_days"),
            event_reduction_pct=_cfg_float(cfg, "event_reduction_pct", -30.0),
            trend_pct_per_year=_cfg_float(cfg, "trend_pct_per_year", -5.0),
            noise_sd=_cfg_float(cfg, "noise_sd", 1.5),
            interaction_lambda=_cfg_float(cfg, "interaction_lambda", 0.5),
            floor_clip_quantile=_cfg_float(cfg, "floor_clip_quantile", 0.0),
            seed=_cfg_int(cfg, "seed", 42),
        )
        out_dir = Path(cfg["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        bench_df = bench.df.reset_index()
        if "date" not in bench_df.columns:
            bench_df = bench_df.rename(columns={bench_df.columns[0]: "date"})
        _save_table(bench_df, out_dir / "benchmark.csv")
        truth_df = bench.truth.reset_index()
        if "date" not in truth_df.columns:
            truth_df = truth_df.rename(columns={truth_df.columns[0]: "date"})
        _save_table(truth_df, out_dir / "truth.csv")
        (out_dir / "metadata.json").write_text(json.dumps(bench.metadata, indent=2, default=str))
        click.echo(f"[benchmark] wrote {out_dir / 'benchmark.csv'} (family {bench.family})")
        if cfg.get("evaluate_path"):
            result = _load_table(Path(cfg["evaluate_path"]))
            scores = evaluate_benchmark(
                bench,
                result,
                col=cfg.get("col") or "normalised",
                shuffle_control=bool(cfg.get("shuffle_control")),
                seed=_cfg_int(cfg, "seed", 42),
            )
            (out_dir / "scores.json").write_text(json.dumps(scores, indent=2, default=str))
            click.echo(f"[benchmark] scores → {out_dir / 'scores.json'}")

    # ---- world-benchmark (F1-F6 across world-model variants) ----
    @cli.command("world-benchmark")
    @click.option(
        "--families",
        "families",
        default=None,
        help="Comma-separated F1-F6 families (default all six).",
    )
    @click.option(
        "--methods",
        "methods",
        default=None,
        help=(
            "Comma-separated raw_linear, log1p_linear, raw_gam, log1p_gam, "
            "separable_wm or torch_wm (default the first two and separable_wm)."
        ),
    )
    @click.option("--n-days", "n_days", type=int, default=None)
    @click.option("--n-samples", "n_samples", type=int, default=None)
    @click.option("--noise-sd", "noise_sd", type=float, default=None)
    @click.option("--seed", type=int, default=None)
    @click.option("--normalise-method", "normalise_method", default=None)
    @click.option(
        "--sweep",
        is_flag=True,
        default=False,
        help="Sweep F6's interaction strength instead of the F1-F6 families.",
    )
    @click.option(
        "--lambdas",
        "lambdas",
        default=None,
        help="Sweep strengths, comma separated (default 0,0.25,0.5,0.75,1).",
    )
    @click.option("--floor-clip-quantile", "floor_clip_quantile", type=float, default=None)
    @click.option(
        "--out",
        "out_path",
        type=click.Path(path_type=Path),
        required=True,
        help="Output CSV: one row per family (or lambda) and method.",
    )
    @click.option(
        "--summary",
        "summary_path",
        type=click.Path(path_type=Path),
        default=None,
        help="Summary JSON (default: beside --out).",
    )
    @click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path))
    def world_benchmark_cmd(**opts: Any) -> None:
        """Benchmark the world model against coordinate-fixed baselines (F1-F6)."""
        from ..utils._config import DEFAULT_SEED
        from ..world_model.benchmarks import benchmark_interaction_sweep, benchmark_world_models

        cfg = _merge_cli_over_yaml(_load_yaml(opts.pop("config_path", None)), opts)
        methods = _split_csv(cfg.get("methods")) or [
            "raw_linear",
            "log1p_linear",
            "separable_wm",
        ]
        allowed = {
            "raw_linear",
            "log1p_linear",
            "raw_gam",
            "log1p_gam",
            "separable_wm",
            "torch_wm",
        }
        unknown = [method for method in methods if method not in allowed]
        if unknown:
            raise click.BadParameter(f"unknown method(s): {', '.join(unknown)}")
        kwargs: dict[str, Any] = {
            "methods": methods,
            "n_days": _cfg_int(cfg, "n_days", 45),
            "n_samples": _cfg_int(cfg, "n_samples", 80),
            "seed": _cfg_int(cfg, "seed", DEFAULT_SEED),
            "normalise_method": cfg.get("normalise_method") or "auto",
        }
        sweep = bool(cfg.get("sweep"))
        if sweep:
            lambdas = [
                float(value)
                for value in (_split_csv(cfg.get("lambdas")) or ["0", "0.25", "0.5", "0.75", "1"])
            ]
            frame = benchmark_interaction_sweep(
                lambdas=lambdas,
                floor_clip_quantile=_cfg_float(cfg, "floor_clip_quantile", 0.0),
                **kwargs,
            )
            group_col = "interaction_lambda"
        else:
            families = _split_csv(cfg.get("families")) or [
                "F1_additive",
                "F2_multiplicative",
                "F3_titration",
                "F4_nonstationary",
                "F5_transport",
                "F6_interaction_dial",
            ]
            frame = benchmark_world_models(
                families=families,
                noise_sd=_cfg_float(cfg, "noise_sd", 1.2),
                **kwargs,
            )
            group_col = "family"
        out_path = Path(cfg["out_path"])
        _save_table(frame, out_path)
        best: list[dict[str, Any]] = []
        for key, group in frame.groupby(group_col):
            row = group.loc[pd.to_numeric(group["nrmse_pct"], errors="coerce").idxmin()]
            best.append(
                {
                    "group": str(key),
                    "family": str(row["family"]),
                    "method": str(row["method"]),
                    "nrmse_pct": _finite_or_none(float(row["nrmse_pct"])),
                    "event_recovery_pct": _finite_or_none(float(row["event_recovery_pct"])),
                }
            )
        summary = {
            "sweep": sweep,
            "rows": int(len(frame)),
            "families": [str(value) for value in frame["family"].unique()],
            "methods": methods,
            "n_days": kwargs["n_days"],
            "n_samples": kwargs["n_samples"],
            "seed": kwargs["seed"],
            "best": best,
        }
        summary_path = (
            Path(cfg["summary_path"]) if cfg.get("summary_path") else out_path.with_suffix(".json")
        )
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2))
        click.echo(f"[world-benchmark] {len(frame)} rows -> {out_path}")
        for item in best:
            nrmse = item["nrmse_pct"]
            recovery = item["event_recovery_pct"]
            nrmse_text = "—" if nrmse is None else f"{nrmse:.2f}"
            recovery_text = "—" if recovery is None else f"{recovery:.1f}"
            click.echo(
                f"  {item['group']}: {item['method']} "
                f"(NRMSE {nrmse_text} %, event recovery {recovery_text} %)"
            )

    # ---- screen-aq (observation QA/QC) ----
    @cli.command("screen-aq")
    @click.argument("input", type=click.Path(exists=True, path_type=Path))
    @click.option("--target", required=True, help="Observation column to screen.")
    @click.option("--date-col", "date_col", default=None)
    @click.option(
        "--min-value",
        "min_value",
        type=float,
        default=None,
        help="Lower validity bound (the engine's default is 0).",
    )
    @click.option("--max-value", "max_value", type=float, default=None)
    @click.option(
        "--negative-action",
        "negative_action",
        type=click.Choice(["nan", "clip", "drop", "keep"]),
        default=None,
        help="What to do with below-minimum values in the cleaned table.",
    )
    @click.option("--flatline-window", "flatline_window", type=int, default=None)
    @click.option(
        "--no-flatline",
        "no_flatline",
        is_flag=True,
        default=False,
        help="Do not flag stuck-sensor plateaus.",
    )
    @click.option(
        "--bounds",
        default=None,
        help='Extra column bounds as JSON, e.g. \'{"ws": [0, 40], "temp": [-90, 60]}\'.',
    )
    @click.option(
        "--met-bounds",
        "met_bounds",
        is_flag=True,
        default=False,
        help="Apply the library's default meteorological plausibility bounds.",
    )
    @click.option("--iqr-multiplier", "iqr_multiplier", type=float, default=None)
    @click.option("--group-col", "group_col", default=None)
    @click.option("--out", "out_dir", type=click.Path(path_type=Path), required=True)
    def screen_aq_cmd(**opts: Any) -> None:
        """Screen observations for QA/QC anomalies and write a cleaned table."""
        from ..utils.featureeng import DEFAULT_MET_BOUNDS, screen_aq_data

        cfg = _merge_cli_over_yaml({}, opts)
        df = _load_table(Path(cfg["input"]))
        date_col = cfg.get("date_col") or "date"
        if date_col in df.columns:
            df[date_col] = pd.to_datetime(df[date_col])
        bounds: dict[str, tuple[float | None, float | None]] = {}
        if cfg.get("met_bounds"):
            bounds.update(DEFAULT_MET_BOUNDS)
        if cfg.get("bounds"):
            extra = json.loads(str(cfg["bounds"]))
            if not isinstance(extra, dict):
                raise click.BadParameter("--bounds must be a JSON object")
            bounds.update({str(k): (v[0], v[1]) for k, v in extra.items()})
        # The engine's own default lower bound is 0; passing the flag through
        # only when given keeps that default rather than None (which disables
        # the negative check).
        cleaned, flags = screen_aq_data(
            df,
            cfg["target"],
            date_col=date_col,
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
        counts = {str(column): int(flags[column].sum()) for column in flags.columns}
        summary = {
            "target": cfg["target"],
            "n_rows": int(len(df)),
            "n_clean": int(len(cleaned)),
            "counts": counts,
            "negative_action": cfg.get("negative_action") or "nan",
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
        click.echo(
            f"[screen-aq] {counts.get('flag_any', 0)} flagged rows of {len(cleaned)}; "
            f"wrote {out_dir}"
        )

    # ---- lag (ACF/PACF/CCF diagnostics) ----
    @cli.command("lag")
    @click.argument("input", type=click.Path(exists=True, path_type=Path))
    @click.option("--target", required=True, help="Response column.")
    @click.option("--driver", default=None, help="Optional driver column for the CCF.")
    @click.option("--max-lag", "max_lag", type=int, default=None)
    @click.option("--date-col", "date_col", default=None)
    @click.option(
        "--prewhiten/--no-prewhiten",
        "prewhiten",
        default=True,
        help="Pre-whiten the CCF (Box–Jenkins); on by default.",
    )
    @click.option("--max-ar", "max_ar", type=int, default=None)
    @click.option("--alpha", type=float, default=None)
    @click.option(
        "--freq",
        default=None,
        help="Regular frequency to reindex onto before the analysis (e.g. h).",
    )
    @click.option("--out", "out_dir", type=click.Path(path_type=Path), required=True)
    def lag_cmd(**opts: Any) -> None:
        """Diagnose a series' ACF/PACF and its lead-lag with a driver (CCF)."""
        from ..utils.featureeng import analyze_lag

        cfg = _merge_cli_over_yaml({}, opts)
        df = _load_table(Path(cfg["input"]))
        date_col = cfg.get("date_col") or "date"
        if date_col in df.columns:
            df[date_col] = pd.to_datetime(df[date_col])
        res = analyze_lag(
            df,
            cfg["target"],
            cfg.get("driver") or None,
            max_lag=_cfg_int(cfg, "max_lag", 48),
            date_col=date_col,
            prewhiten=bool(cfg.get("prewhiten", True)),
            max_ar=_cfg_int(cfg, "max_ar", 24),
            alpha=_cfg_float(cfg, "alpha", 0.05),
            freq=cfg.get("freq") or None,
        )
        out_dir = Path(cfg["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        _save_table(res.acf, out_dir / "acf.csv")
        _save_table(res.pacf, out_dir / "pacf.csv")
        summary = {
            "target": res.target,
            "driver": res.driver,
            "n": res.n,
            "alpha": res.alpha,
            "band": res.band,
            "target_ar_lags": res.target_ar_lags,
            "driver_lags": res.driver_lags,
            "peak_lag": res.peak_lag,
            "prewhitened": res.prewhitened,
        }
        if res.ccf is not None:
            _save_table(res.ccf, out_dir / "ccf.csv")
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
        click.echo(
            f"[lag] {res.target}: {len(res.target_ar_lags)} suggested AR lag(s)"
            + (
                f", driver {res.driver} leads at lag {res.peak_lag}"
                if res.driver is not None
                else ""
            )
            + f"; wrote {out_dir}"
        )

    # ---- figure (a result laid out for print) ----
    @cli.command("figure")
    @click.argument("input", type=click.Path(exists=True, path_type=Path))
    @click.option(
        "--kind",
        type=click.Choice(
            [
                "normalise",
                "decomposition",
                "imputation",
                "clusters",
                "embedding",
                "attention",
                "pdp",
                "chronos-pdp",
                "scm",
                "honest-did",
                "receptor-grid",
                "footprints",
                "world-rollout",
                "separability-landscape",
                "shapley",
                "scm-event-study",
                "scm-placebo",
                "scm-uncertainty",
                "jepa-anomalies",
                "polar",
                "roses",
                "cycles",
                "series",
            ]
        ),
        default="normalise",
        help="Which result the figure draws.",
    )
    @click.option(
        "--summary",
        "summary_path",
        type=click.Path(exists=True, path_type=Path),
        default=None,
        help="Cluster summary CSV, attention summary JSON, inversion summary "
        "JSON, or world-rollout summary JSON.",
    )
    @click.option(
        "--labels",
        "labels_path",
        type=click.Path(exists=True, path_type=Path),
        default=None,
        help="Cluster labels CSV (optional, with --kind clusters).",
    )
    @click.option(
        "--time",
        "time_path",
        type=click.Path(exists=True, path_type=Path),
        default=None,
        help="Context-lag attention CSV (optional; attention_time.csv beside the "
        "groups CSV is picked up automatically).",
    )
    @click.option(
        "--tsv",
        "tsv_path",
        type=click.Path(exists=True, path_type=Path),
        default=None,
        help="Cluster TSV CSV (optional; --show-tsv draws it).",
    )
    @click.option("--show-tsv", "show_tsv", is_flag=True, default=False)
    @click.option(
        "--cutoff",
        default=None,
        help="Treatment cutoff date, with --kind scm (required there).",
    )
    @click.option(
        "--method",
        "did_method",
        type=click.Choice(["relative_magnitude", "level_magnitude", "smoothness"]),
        default=None,
        help="Restriction class, with --kind honest-did (default relative_magnitude).",
    )
    @click.option(
        "--ci-level",
        "ci_level",
        type=float,
        default=None,
        help="Displayed interval level, with --kind scm or --kind honest-did.",
    )
    @click.option(
        "--breakdown-m",
        "breakdown_m",
        type=float,
        default=None,
        help="Breakdown M*, marked on the --kind honest-did figure.",
    )
    @click.option(
        "--grid-method",
        "grid_method",
        type=click.Choice(["wcwt", "wpscf"]),
        default=None,
        help="Receptor method, with --kind receptor-grid (default from the summary "
        "beside the table, or wcwt).",
    )
    @click.option(
        "--grid-res",
        "grid_res",
        type=float,
        default=None,
        help="Grid spacing in degrees, with --kind receptor-grid (default: the "
        "summary beside the table, or the cells' own spacing).",
    )
    @click.option(
        "--receptor-lat",
        "receptor_lat",
        type=float,
        default=None,
        help="Receptor latitude to mark, with --kind receptor-grid.",
    )
    @click.option(
        "--receptor-lon",
        "receptor_lon",
        type=float,
        default=None,
        help="Receptor longitude to mark, with --kind receptor-grid.",
    )
    @click.option(
        "--n-matched",
        "n_matched",
        type=int,
        default=None,
        help="Matched trajectories for the title, with --kind receptor-grid.",
    )
    @click.option(
        "--region-file",
        "region_files",
        multiple=True,
        type=click.Path(exists=True, path_type=Path),
        help="Source regions to outline, with --kind receptor-grid (GeoJSON/Shapefile).",
    )
    @click.option(
        "--contributions",
        "contributions_path",
        type=click.Path(exists=True, path_type=Path),
        default=None,
        help="Observed/predicted contributions, with --kind footprints (default "
        "beside the region table).",
    )
    @click.option(
        "--rolling",
        "rolling_path",
        type=click.Path(exists=True, path_type=Path),
        default=None,
        help="Sliding-window intensities, with --kind footprints (default beside "
        "the region table).",
    )
    @click.option(
        "--r2",
        "r2",
        type=float,
        default=None,
        help="Fit R² for the panel title, with --kind footprints.",
    )
    @click.option(
        "--rmse",
        "rmse",
        type=float,
        default=None,
        help="Fit RMSE for the panel title, with --kind footprints.",
    )
    @click.option(
        "--model",
        "model_path",
        type=click.Path(exists=True, path_type=Path),
        default=None,
        help="Saved world model (world-model --model-out), with --kind separability-landscape.",
    )
    @click.option(
        "--species",
        "species",
        default=None,
        help="Species to draw, with --kind world-rollout or "
        "--kind separability-landscape (default: the first fitted).",
    )
    @click.option(
        "--gammas",
        "gammas",
        default=None,
        help="Shifted-power grid as comma-separated values, with "
        "--kind separability-landscape (default 0..1 in nine steps).",
    )
    @click.option(
        "--stat",
        "stat",
        type=click.Choice(["std", "mean"]),
        default=None,
        help="Interaction matrix to draw, with --kind shapley (default "
        "temporal std; mean is the signed time average).",
    )
    @click.option(
        "--std-matrix",
        "std_matrix_path",
        type=click.Path(exists=True, path_type=Path),
        default=None,
        help="Temporal-σ matrix, with --kind shapley (default beside the summary).",
    )
    @click.option(
        "--mean-matrix",
        "mean_matrix_path",
        type=click.Path(exists=True, path_type=Path),
        default=None,
        help="Signed-mean matrix, with --kind shapley (default beside the summary).",
    )
    @click.option(
        "--band",
        "band_path",
        type=click.Path(exists=True, path_type=Path),
        default=None,
        help="Placebo band table to shade, with --kind scm-event-study.",
    )
    @click.option(
        "--score",
        "score_path",
        type=click.Path(exists=True, path_type=Path),
        default=None,
        help="Innovation-score CSV, with --kind jepa-anomalies "
        "(the events run's <stem>_scores.csv).",
    )
    @click.option(
        "--events",
        "events_path",
        type=click.Path(exists=True, path_type=Path),
        default=None,
        help="Episodes table (start/end), with --kind jepa-anomalies.",
    )
    @click.option(
        "--value-col",
        "value_col",
        default=None,
        help="Observed column to draw, with --kind jepa-anomalies, polar, roses "
        "or cycles (default: value).",
    )
    @click.option(
        "--wd-col",
        "wd_col",
        default=None,
        help="Wind-direction column, with --kind polar or roses (default: wd).",
    )
    @click.option(
        "--ws-col",
        "ws_col",
        default=None,
        help="Wind-speed column, with --kind polar or roses (default: ws).",
    )
    @click.option(
        "--statistic",
        "statistic",
        default=None,
        help="Per-cell statistic, with --kind polar (default: mean; p95 draws "
        "the 95th percentile).",
    )
    @click.option(
        "--columns",
        "columns",
        default=None,
        help="Comma-separated series to profile, with --kind cycles (default: --value-col).",
    )
    @click.option(
        "--cycles",
        "cycles",
        default=None,
        help="Comma-separated cycles to draw, with --kind cycles (hour, "
        "weekday, month; default those the record can show).",
    )
    @click.option(
        "--ci-low",
        "ci_low",
        default=None,
        help="Lower interval column to shade, with --kind series.",
    )
    @click.option(
        "--ci-high",
        "ci_high",
        default=None,
        help="Upper interval column to shade, with --kind series.",
    )
    @click.option(
        "--resample",
        "resample",
        default=None,
        help="Pandas resample rule (D, W, MS), with --kind series.",
    )
    @click.option(
        "--threshold",
        "threshold",
        type=float,
        default=None,
        help="Threshold to mark, with --kind jepa-anomalies (default: the "
        "score file's threshold column).",
    )
    @click.option(
        "--panel-letters",
        "panel_letters",
        type=click.Choice(["none", "a", "(a)", "A", "(A)"]),
        default="none",
        help="Letter the figure's panels a b c, (a) (b) (c), A B C or (A) (B) (C).",
    )
    @click.option(
        "--panel-start",
        "panel_start",
        default="a",
        help="The first panel's letter, for a figure that is panels c and d of a composite.",
    )
    @click.option(
        "--panel-bold/--panel-plain",
        "panel_bold",
        default=True,
        help="Bold panel letters (the default) or plain ones.",
    )
    @click.option(
        "--panel-size",
        "panel_size",
        type=float,
        default=8.0,
        help="Panel letter size in points (default 8).",
    )
    @click.option(
        "--preset",
        type=click.Choice(["elsevier", "nature", "copernicus", "acs"]),
        default="elsevier",
        help="The publisher's artwork guide.",
    )
    @click.option(
        "--width-mm",
        "width_mm",
        type=float,
        default=None,
        help="Print width in mm; omit for the guide's suggested column.",
    )
    @click.option(
        "--height-mm",
        "height_mm",
        type=float,
        default=None,
        help="Print height in mm; omit for the height the figure's panels need.",
    )
    @click.option(
        "--titles/--no-titles",
        "titles",
        default=None,
        help="Draw the figure's and the panels' titles (the default when --title is "
        "given) or leave them to the caption.",
    )
    @click.option(
        "--formulas/--no-formulas",
        "formulas",
        default=True,
        help="Write chemical formulas as chemistry writes them (SO₄²⁻, the default) or plain.",
    )
    @click.option(
        "--legend-loc",
        "legend_loc",
        type=click.Choice(
            ["as-drawn", "best", "upper right", "upper left", "lower right", "lower left"]
        ),
        default="as-drawn",
        help="Where every legend sits; as-drawn keeps the layout's place.",
    )
    @click.option(
        "--legend-columns",
        "legend_columns",
        type=int,
        default=0,
        help="The legends' entries in this many columns; 0 keeps the layout's own.",
    )
    @click.option(
        "--legend-size",
        "legend_size",
        type=float,
        default=None,
        help="Legend text size in points; omit for the guide's.",
    )
    @click.option(
        "--legend-frame/--no-legend-frame",
        "legend_frame",
        default=None,
        help="Draw a frame around every legend or not; omit to keep the figure's own.",
    )
    @click.option(
        "--line-width",
        "line_width",
        type=float,
        default=None,
        help="The data lines' width in points; omit to keep theirs.",
    )
    @click.option(
        "--marker-size",
        "marker_size",
        type=float,
        default=None,
        help="The data lines' marker size in points; a line without markers takes "
        "round ones when it is raised.",
    )
    @click.option(
        "--tick-size",
        "tick_size",
        type=float,
        default=None,
        help="Every tick label's size in points; omit for the guide's.",
    )
    @click.option(
        "--tick-rotation",
        "tick_rotation",
        type=float,
        default=None,
        help="Every tick label's rotation in degrees; omit for the figure's own.",
    )
    @click.option(
        "--colorbar-width-mm",
        "colorbar_width_mm",
        type=float,
        default=None,
        help="Every colour bar this wide across the page, with --colorbar-height-mm.",
    )
    @click.option(
        "--colorbar-height-mm",
        "colorbar_height_mm",
        type=float,
        default=None,
        help="Every colour bar this tall up the page, with --colorbar-width-mm.",
    )
    @click.option(
        "--colorbar-loc",
        "colorbar_loc",
        type=click.Choice(["as-drawn", "right", "left", "top", "bottom"]),
        default="as-drawn",
        help="Every colour bar to this side of its panel; as-drawn keeps it where made.",
    )
    @click.option(
        "--format",
        "fmt",
        type=click.Choice(["pdf", "png", "svg", "tiff"]),
        default="pdf",
    )
    @click.option("--dpi", type=int, default=None, help="Raster resolution for PNG/TIFF.")
    @click.option("--title", default=None)
    @click.option("--out", "out_path", type=click.Path(path_type=Path), required=True)
    def figure_cmd(**opts: Any) -> None:
        """Lay a result's figure out at a journal's print size and save it."""
        import matplotlib

        matplotlib.use("Agg", force=True)

        from ..viz import plotting
        from ..viz.figstyle import (
            PRESETS,
            colorbar_side,
            colorbar_size,
            label_panels,
            preflight,
            restyle,
            save_for_print,
            to_print,
        )

        cfg = _merge_cli_over_yaml({}, opts)
        df = _load_table(Path(cfg["input"]))
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
            df = df.set_index("date")
        title = cfg.get("title")
        panel_start = str(cfg.get("panel_start") or "a")
        if len(panel_start) != 1 or not panel_start.isalpha():
            # panel_letters takes the letter's code point; a word would raise
            # from inside the layout pass instead of naming the flag.
            raise click.UsageError(
                "--panel-start takes one letter (a figure that is panels c and d starts at c)"
            )
        kind = cfg["kind"]
        if kind == "normalise":
            fig = plotting.normalise_plot(df, title=title).figure
        elif kind == "decomposition":
            fig = plotting.decomposition_stack(df, title=title).figure
        elif kind == "imputation":
            drawn = plotting.plot_imputation(df, title=title)
            fig = getattr(drawn, "figure", drawn)
        elif kind == "embedding":
            import numpy as np

            from .. import plot_embedding_diagnostics

            dims = [str(c) for c in df.columns if str(c).startswith("dim_")]
            if "site" not in df.columns or not dims:
                raise click.UsageError(
                    "--kind embedding wants the vectors CSV embed-sites writes "
                    "(site and dim_* columns)"
                )
            sidecar = Path(cfg["input"]).with_name("embedding_summary.json")
            meta: dict[str, Any] = {}
            if sidecar.exists():
                loaded = json.loads(sidecar.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    meta = loaded
            sites = [str(site) for site in df["site"]]
            vectors = {
                site: np.asarray(row, dtype=float)
                for site, row in zip(sites, df[dims].to_numpy(dtype=float), strict=True)
            }
            groups: list[str] | None = None
            if "group" in df.columns:
                group_labels = ["" if pd.isna(g) else str(g) for g in df["group"]]
                if any(group_labels):
                    groups = group_labels
            bounds = meta.get("k_range") or [2, 11]
            lo, hi = int(bounds[0]), int(bounds[1])
            fig = plot_embedding_diagnostics(
                vectors,
                method=str(meta.get("projection") or "pca"),
                k_range=range(lo, hi + 1),
                metric=str(meta.get("metric") or "euclidean"),
                seed=int(meta.get("seed") or 0),
                groups=groups,
                title=title,
            )
        elif kind == "attention":
            # The attention command writes three files: the variable shares
            # (the input), the context-lag profile and a JSON summary. The
            # latter two are looked up beside the input so the command the
            # app runs needs no extra arguments; --time/--summary override
            # them when the folder was rearranged.
            time_path = cfg.get("time_path")
            if not time_path:
                beside = Path(cfg["input"]).with_name("attention_time.csv")
                if beside.exists():
                    time_path = beside
            time_df = (
                _load_table(Path(time_path))
                if time_path
                else pd.DataFrame(columns=["patch_idx", "date", "attention", "share"])
            )
            summary_path = cfg.get("summary_path")
            if not summary_path:
                beside = Path(cfg["input"]).with_name("attention_summary.json")
                if beside.exists():
                    summary_path = beside
            attribution: dict[str, Any] = {"group_weights": df, "time_weights": time_df}
            if summary_path:
                loaded = json.loads(Path(summary_path).read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    for key in ("target_self_share", "covariate_share"):
                        if key in loaded:
                            attribution[key] = float(loaded[key])
            fig = plotting.plot_attention_attribution(attribution, title=title)
        elif kind in ("pdp", "chronos-pdp"):
            # Both commands write the same long grid (variable, value,
            # pdp_mean, and the quantile envelope when the model gives one);
            # one panel per variable reads either result.
            fig = plotting.pdp_grid(df, title=title)
        elif kind == "scm":
            # run_scm writes one table whatever the backend. The Bayesian fit
            # is the one that adds synthetic_low/high, so the bands, not a
            # backend name the table no longer carries, choose the drawing.
            if not cfg.get("cutoff"):
                raise click.UsageError("--kind scm needs --cutoff")
            if {"synthetic_low", "synthetic_high"} <= set(df.columns):
                fig = plotting.plot_bayesian_scm(
                    df,
                    cutoff_date=str(cfg["cutoff"]),
                    ci_level=float(cfg.get("ci_level") or 0.95),
                    title=title or "Bayesian SCM",
                )
            else:
                fig = plotting.scm_dashboard(
                    df,
                    cutoff_date=str(cfg["cutoff"]),
                    title=title or "SCM dashboard",
                )
        elif kind == "honest-did":
            # The fitted bounds are the table; the restriction class, the
            # level and the breakdown are annotations the honest-did command
            # reports but does not write, so they come from the caller or
            # take the plotting defaults.
            from types import SimpleNamespace

            drawn = plotting.plot_honest_did(
                SimpleNamespace(
                    table=df,
                    method=str(cfg.get("did_method") or "relative_magnitude"),
                    ci_level=float(cfg.get("ci_level") or 0.95),
                    breakdown_m=float(cfg.get("breakdown_m") or float("nan")),
                ),
                title=title,
            )
            fig = getattr(drawn, "figure", drawn)
        elif kind == "receptor-grid":
            # The long table holds only the non-empty cells; the map's frame
            # (its spacing, the receptor to mark, the method and the match
            # count) is the summary written beside it by the receptor step.
            import numpy as np

            from ..analysis.transport import ReceptorGridResult
            from ..io.trajectory import load_source_regions

            required = {
                "lat",
                "lon",
                "value",
                "weighted",
                "weight",
                "exposure",
                "count",
            }
            missing = required - set(df.columns)
            if missing:
                raise click.UsageError(
                    "--kind receptor-grid wants the long table receptor_grid_*.csv "
                    f"writes; missing {', '.join(sorted(missing))}"
                )
            grid_meta: dict[str, Any] = {}
            beside = Path(cfg["input"]).with_suffix(".json")
            if beside.exists():
                loaded = json.loads(beside.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    grid_meta = loaded
            method = str(cfg.get("grid_method") or grid_meta.get("method") or "wcwt")

            def centres(column: str) -> Any:
                values = np.unique(np.round(df[column].to_numpy(dtype=float), 10))
                return values[np.isfinite(values)]

            lat_centers = centres("lat")
            lon_centers = centres("lon")

            def spacing(values: Any) -> float:
                diffs = np.diff(values)
                positive = diffs[diffs > 0]
                return float(positive.min()) if positive.size else 1.0

            grid_res = cfg.get("grid_res") or grid_meta.get("grid_res")
            if not grid_res:
                grid_res = min(spacing(lat_centers), spacing(lon_centers))
            res = float(grid_res)
            lat_edges = np.concatenate([lat_centers - res / 2.0, [lat_centers[-1] + res / 2.0]])
            lon_edges = np.concatenate([lon_centers - res / 2.0, [lon_centers[-1] + res / 2.0]])
            shape = (len(lat_centers), len(lon_centers))
            field = np.zeros(shape)
            weighted = np.zeros(shape)
            weight_matrix = np.zeros(shape)
            exposure = np.zeros(shape)
            count = np.zeros(shape)
            lat_at = {round(float(v), 10): i for i, v in enumerate(lat_centers)}
            lon_at = {round(float(v), 10): j for j, v in enumerate(lon_centers)}
            cells = df[["lat", "lon", "value", "weighted", "weight", "exposure", "count"]].to_numpy(
                dtype=float
            )
            for lat_v, lon_v, value_v, weighted_v, weight_v, exposure_v, count_v in cells:
                i = lat_at.get(round(lat_v, 10))
                j = lon_at.get(round(lon_v, 10))
                if i is None or j is None:
                    continue
                field[i, j] = value_v
                weighted[i, j] = weighted_v
                weight_matrix[i, j] = weight_v
                exposure[i, j] = exposure_v
                count[i, j] = count_v

            receptor_lat = cfg.get("receptor_lat")
            receptor_lon = cfg.get("receptor_lon")
            if receptor_lat is None:
                receptor_lat = grid_meta.get("receptor_lat")
            if receptor_lon is None:
                receptor_lon = grid_meta.get("receptor_lon")
            if receptor_lat is None or receptor_lon is None:
                raise click.UsageError(
                    "--kind receptor-grid needs --receptor-lat/--receptor-lon, or "
                    "the summary JSON beside the table"
                )
            n_matched = cfg.get("n_matched")
            if n_matched is None:
                n_matched = grid_meta.get("n_matched")
            grid = ReceptorGridResult(
                method=method,
                lon_edges=lon_edges,
                lat_edges=lat_edges,
                lon_centers=lon_centers,
                lat_centers=lat_centers,
                field=field,
                weighted=weighted,
                weight_matrix=weight_matrix,
                exposure=exposure,
                count=count,
                receptor_lat=float(receptor_lat),
                receptor_lon=float(receptor_lon),
                threshold=None,
                n_matched_trajectories=int(n_matched or 0),
            )
            regions: dict[str, Any] = {}
            for region_path in cfg.get("region_files") or ():
                regions.update(load_source_regions(Path(region_path)))
            grid_title = title or f"{method.upper()} transport source map"
            if title is None and n_matched is not None:
                grid_title += f" ({int(n_matched)} trajectories)"
            fig = plotting.plot_receptor_grid(grid, regions=regions or None, title=grid_title)
        elif kind == "footprints":
            # The region table, the contributions and (when the inversion
            # used a window) the sliding intensities are three files beside
            # the summary; the figure reads the run's own numbers from them.
            import numpy as np

            from ..analysis.transport import FootprintInversionResult

            folder = Path(cfg["input"]).parent
            summary_path = cfg.get("summary_path") or (folder / "source_inversion_summary.json")
            inversion_summary: dict[str, Any] = {}
            if Path(summary_path).exists():
                loaded = json.loads(Path(summary_path).read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    inversion_summary = loaded
            contributions_path = cfg.get("contributions_path") or (
                folder / "source_inversion_contributions.csv"
            )
            if not Path(contributions_path).exists():
                raise click.UsageError(
                    "--kind footprints needs the contributions table beside the "
                    "region table, or --contributions"
                )
            contributions = _date_indexed_frame(_load_table(Path(contributions_path)))
            rolling_path = cfg.get("rolling_path") or (folder / "source_inversion_rolling_beta.csv")
            rolling = (
                _date_indexed_frame(_load_table(Path(rolling_path)))
                if Path(rolling_path).exists()
                else None
            )
            r2 = cfg.get("r2")
            if r2 is None:
                r2 = inversion_summary.get("r2")
            rmse = cfg.get("rmse")
            if rmse is None:
                rmse = inversion_summary.get("rmse")
            n_obs = inversion_summary.get("n_obs")
            if (r2 is None or rmse is None) and {"observed", "predicted"} <= set(
                contributions.columns
            ):
                observed = pd.to_numeric(contributions["observed"], errors="coerce").to_numpy(
                    dtype=float
                )
                predicted = pd.to_numeric(contributions["predicted"], errors="coerce").to_numpy(
                    dtype=float
                )
                finite = np.isfinite(observed) & np.isfinite(predicted)
                if finite.any():
                    resid = observed[finite] - predicted[finite]
                    if rmse is None:
                        rmse = float(np.sqrt(np.mean(resid * resid)))
                    if r2 is None:
                        total = float(np.sum((observed[finite] - observed[finite].mean()) ** 2))
                        r2 = (
                            float(1.0 - np.sum(resid * resid) / total)
                            if total > 0.0
                            else float("nan")
                        )
                    if n_obs is None:
                        n_obs = int(finite.sum())
            inversion = FootprintInversionResult(
                intercept=float(inversion_summary.get("intercept") or 0.0),
                regions=df,
                contributions=contributions,
                alpha=float(inversion_summary.get("alpha") or 0.0),
                r2=float("nan") if r2 is None else float(r2),
                rmse=float("nan") if rmse is None else float(rmse),
                n_obs=int(n_obs or 0),
                rolling_beta=rolling,
            )
            fig = plotting.plot_footprint_inversion(inversion, title=title)
        elif kind == "world-rollout":
            # The rollout command writes one wide block per species; the
            # summary JSON the app also asks for carries the window bounds
            # and the separability certificate the title badge shows. It is
            # optional: the table alone redraws the curve (with no badge).
            from ..world_model.latent_wm import TrajectoryRolloutResult
            from ..world_model.plotting import plot_rollout as plot_world_rollout

            if not isinstance(df.index, pd.DatetimeIndex):
                raise click.UsageError(
                    "--kind world-rollout wants the wide table world-rollout "
                    "writes (a date column and <species>_actual columns)"
                )
            summary_path = cfg.get("summary_path")
            if not summary_path:
                beside = Path(cfg["input"]).with_name("world_rollout_summary.json")
                if beside.exists():
                    summary_path = beside
            rollout_meta: dict[str, Any] = {}
            if summary_path:
                loaded = json.loads(Path(summary_path).read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    rollout_meta = loaded
            species_order = [str(s) for s in (rollout_meta.get("species") or [])]
            if not species_order:
                species_order = [
                    str(c)[: -len("_actual")] for c in df.columns if str(c).endswith("_actual")
                ]
            if not species_order:
                raise click.UsageError("--kind world-rollout wants <species>_actual columns")
            missing_cols = [
                f"{sp}_{suffix}"
                for sp in species_order
                for suffix in ("counterfactual", "difference")
                if f"{sp}_{suffix}" not in df.columns
            ]
            if missing_cols:
                raise click.UsageError(f"--kind world-rollout is missing {', '.join(missing_cols)}")

            def species_frame(suffix: str) -> pd.DataFrame:
                return pd.DataFrame(
                    {sp: df[f"{sp}_{suffix}"].to_numpy(dtype=float) for sp in species_order},
                    index=df.index,
                )

            has_band = all(
                f"{sp}_p10" in df.columns and f"{sp}_p90" in df.columns for sp in species_order
            )
            rollout = TrajectoryRolloutResult(
                start=pd.Timestamp(rollout_meta.get("start") or df.index[0]),
                end=pd.Timestamp(rollout_meta.get("end") or df.index[-1]),
                species=species_order,
                actual=species_frame("actual"),
                counterfactual=species_frame("counterfactual"),
                difference=species_frame("difference"),
                latent_disturbance=pd.DataFrame(index=df.index),
                separability_certificate=rollout_meta.get("separability_certificate") or {},
                summary_metrics=rollout_meta.get("summary_metrics") or {},
                counterfactual_p10=species_frame("p10") if has_band else None,
                counterfactual_p90=species_frame("p90") if has_band else None,
            )
            fig = plot_world_rollout(rollout, species=cfg.get("species"))[0]
        elif kind == "separability-landscape":
            # The landscape re-scores the shifted-power coordinate on the
            # record, so both the fitted archive (which holds the selected
            # gamma) and the table come in; nothing is refitted.
            from ..world_model.latent_wm import SeparableWorldModel
            from ..world_model.plotting import (
                plot_separability_landscape as plot_world_landscape,
            )

            model_path = cfg.get("model_path")
            if not model_path:
                raise click.UsageError(
                    "--kind separability-landscape needs --model (the "
                    "world-model --model-out archive)"
                )
            gammas = None
            if cfg.get("gammas"):
                gammas = [float(part) for part in str(cfg["gammas"]).split(",") if part.strip()]
            wm = SeparableWorldModel.load(Path(model_path))
            fig = plot_world_landscape(wm, df, species=cfg.get("species"), gammas=gammas)[0]
        elif kind == "shapley":
            # The summary averages time away; the heatmap is drawn from the
            # two matrices shapley-interactions (and decompose --interactions)
            # writes beside it, labelled by their ``feature`` column.
            from types import SimpleNamespace

            input_path = Path(cfg["input"])
            default_std, default_mean = _interaction_matrix_paths(input_path)
            std_path = Path(cfg.get("std_matrix_path") or default_std)
            mean_path = Path(cfg.get("mean_matrix_path") or default_mean)

            def interaction_matrix(path: Path) -> pd.DataFrame:
                frame = _load_table(path)
                if "feature" in frame.columns:
                    frame = frame.set_index("feature")
                frame.index = [str(value) for value in frame.index]
                frame.columns = [str(column) for column in frame.columns]
                return frame.apply(pd.to_numeric, errors="coerce")

            if not std_path.exists() or not mean_path.exists():
                raise click.UsageError(
                    "--kind shapley needs the matrices shapley-interactions "
                    f"writes beside the summary ({std_path.name}, "
                    f"{mean_path.name}), or --std-matrix/--mean-matrix"
                )
            fig = plotting.plot_shapley_interactions(
                SimpleNamespace(
                    std_matrix=interaction_matrix(std_path),
                    mean_matrix=interaction_matrix(mean_path),
                ),
                stat=str(cfg.get("stat") or "std"),
                title=title,
            )
        elif kind == "scm-event-study":
            # The fitted effect path is the scm table; the placebo band and
            # the cutoff are what the Qt Fit Checks tab shades and marks.
            from ..causal import plot_event_study

            if not cfg.get("cutoff"):
                raise click.UsageError("--kind scm-event-study needs --cutoff")
            band = (
                _date_indexed_frame(_load_table(Path(cfg["band_path"])))
                if cfg.get("band_path")
                else None
            )
            kwargs: dict[str, Any] = {"band": band}
            if title is not None:
                kwargs["title"] = title
            drawn = plot_event_study(df, cutoff_date=str(cfg["cutoff"]), **kwargs)
            fig = getattr(drawn, "figure", drawn)
        elif kind == "scm-placebo":
            # The placebo tables carry the treated effect and its placebo
            # quantiles; the plot shades the 95 % band (p2_5/p97_5 when the
            # pivotal lower/upper columns are absent, as older files are).
            from ..causal import plot_effect_with_bands

            if not cfg.get("cutoff"):
                raise click.UsageError("--kind scm-placebo needs --cutoff")
            bands_df = _date_indexed_frame(df)
            if "effect" not in bands_df.columns:
                raise click.UsageError(
                    "--kind scm-placebo wants the table the placebo run wrote "
                    "(scm_placebo_space.csv or scm_placebo_time.csv)"
                )
            columns = {str(column) for column in bands_df.columns}
            if not ({"lower", "upper"} <= columns or {"low", "high"} <= columns):
                for low_name, high_name in (("p2_5", "p97_5"), ("p10", "p90")):
                    if {low_name, high_name} <= columns:
                        bands_df = bands_df.rename(columns={low_name: "lower", high_name: "upper"})
                        break
            default_title = (
                "Placebo-in-time effect bands"
                if "time" in Path(cfg["input"]).stem
                else "Placebo-in-space effect bands"
            )
            drawn = plot_effect_with_bands(
                bands_df,
                cutoff_date=str(cfg["cutoff"]),
                title=title or default_title,
            )
            fig = getattr(drawn, "figure", drawn)
        elif kind == "scm-uncertainty":
            # Donor-resampling bands around the effect path (date, effect,
            # low, high); the method names the band, the run made it.
            from ..causal import plot_uncertainty_bands

            if not cfg.get("cutoff"):
                raise click.UsageError("--kind scm-uncertainty needs --cutoff")
            frame = _date_indexed_frame(df)
            missing_band = {"effect", "low", "high"} - {str(c) for c in frame.columns}
            if missing_band:
                raise click.UsageError(
                    "--kind scm-uncertainty wants the table the uncertainty "
                    "step wrote (date, effect, low, high); missing "
                    f"{', '.join(sorted(missing_band))}"
                )
            out_bands: dict[str, Any] = {
                "treated": frame[["effect"]],
                "low": pd.to_numeric(frame["low"], errors="coerce"),
                "high": pd.to_numeric(frame["high"], errors="coerce"),
            }
            stem = Path(cfg["input"]).stem
            if "jackknife" in stem:
                # The plot labels the band from this marker; the resampling
                # itself is not repeated for a redraw.
                out_bands["jackknife_effects"] = pd.DataFrame()
            method = stem.rsplit("_", 1)[-1]
            default_title = (
                f"SCM effect with {method} bands"
                if method in {"jackknife", "bootstrap"}
                else "SCM effect with uncertainty bands"
            )
            drawn = plot_uncertainty_bands(
                out_bands,
                cutoff_date=str(cfg["cutoff"]),
                title=title or default_title,
            )
            fig = getattr(drawn, "figure", drawn)
        elif kind == "jepa-anomalies":
            # Two panels: the observed series and the innovation z-score
            # strip, with the detected episodes shaded.
            from ..world_model.plotting import plot_jepa_anomalies

            score_path = cfg.get("score_path")
            events_path = cfg.get("events_path")
            if not score_path or not events_path:
                raise click.UsageError(
                    "--kind jepa-anomalies needs --score (the run's "
                    "<stem>_scores.csv) and --events (its episodes table)"
                )
            scores_frame = _load_table(Path(score_path))
            date_column = "date" if "date" in scores_frame.columns else scores_frame.columns[0]
            scores = pd.Series(
                pd.to_numeric(scores_frame["score"], errors="coerce").to_numpy(dtype=float),
                index=pd.DatetimeIndex(pd.to_datetime(scores_frame[date_column])),
            )
            threshold = cfg.get("threshold")
            if threshold is None:
                threshold = 3.0
                if "threshold" in scores_frame.columns:
                    known = pd.to_numeric(scores_frame["threshold"], errors="coerce").dropna()
                    if len(known):
                        threshold = float(known.iloc[0])
            events_frame = _load_table(Path(events_path)).copy()
            for column in ("start", "end"):
                if column in events_frame.columns:
                    events_frame[column] = pd.to_datetime(events_frame[column])
            value_col = cfg.get("value_col")
            if not value_col:
                # A classical score strip is written by the app's bridge
                # beside a JSON record naming the column it scored; without
                # the flag, draw that column rather than guess "value".
                sidecar = Path(str(score_path) + ".json")
                if sidecar.exists():
                    record = json.loads(sidecar.read_text(encoding="utf-8"))
                    if isinstance(record, dict) and record.get("column"):
                        value_col = str(record["column"])
            value_col = str(value_col or "value")
            if value_col not in df.columns:
                raise click.UsageError(f"the record has no {value_col!r} column; pass --value-col")
            drawn = plot_jepa_anomalies(
                df,
                scores,
                value_col=value_col,
                events=events_frame,
                threshold=float(threshold),
            )
            fig = drawn[0]
        elif kind == "polar":
            # The data tab's polar plot at print size: the same per-cell
            # statistic (mean, median, p95 or max) the window bins.
            value_col = str(cfg.get("value_col") or "value")
            ws_col = str(cfg.get("ws_col") or "ws")
            wd_col = str(cfg.get("wd_col") or "wd")
            absent = [c for c in (value_col, ws_col, wd_col) if c not in df.columns]
            if absent:
                raise click.UsageError(
                    f"the record has no {', '.join(absent)} column(s); pass "
                    "--value-col/--ws-col/--wd-col"
                )
            drawn = plotting.polar_plot(
                df,
                target=value_col,
                ws_col=ws_col,
                wd_col=wd_col,
                statistic=str(cfg.get("statistic") or "mean"),
                title=title,
            )
            fig = getattr(drawn, "figure", drawn)
        elif kind == "roses":
            # The polar window's other two views: how often the wind blows
            # from each direction by speed class, and where the high values
            # come from by direction.
            import matplotlib.pyplot as plt

            value_col = str(cfg.get("value_col") or "value")
            ws_col = str(cfg.get("ws_col") or "ws")
            wd_col = str(cfg.get("wd_col") or "wd")
            absent = [c for c in (value_col, ws_col, wd_col) if c not in df.columns]
            if absent:
                raise click.UsageError(
                    f"the record has no {', '.join(absent)} column(s); pass "
                    "--value-col/--ws-col/--wd-col"
                )
            fig, axes = plt.subplots(
                1,
                2,
                figsize=(9.2, 3.8),
                layout="constrained",
                subplot_kw={"projection": "polar"},
            )
            plotting.wind_rose(df, ws_col=ws_col, wd_col=wd_col, ax=axes[0])
            plotting.pollution_rose(df, target=value_col, wd_col=wd_col, ax=axes[1])
            if title:
                fig.suptitle(title)
        elif kind == "cycles":
            # Diurnal, weekly and seasonal profiles (openair's timeVariation):
            # one column or several side by side, each mean with the record's
            # own 95 % band.
            profile_cols = _split_csv(cfg.get("columns")) or _split_csv(cfg.get("value_col"))
            if not profile_cols:
                raise click.UsageError("--kind cycles needs --value-col or --columns")
            absent = [c for c in profile_cols if c not in df.columns]
            if absent:
                raise click.UsageError(
                    f"the record has no {', '.join(absent)} column(s); pass --value-col/--columns"
                )
            cycles = _split_csv(cfg.get("cycles"))
            if cycles:
                unknown = [c for c in cycles if c not in {"hour", "weekday", "month"}]
                if unknown:
                    raise click.UsageError(
                        f"unknown cycle(s): {', '.join(unknown)}; choose hour, weekday or month"
                    )
            fig = plotting.cycle_profiles(df, profile_cols, cycles=cycles)
            if title:
                fig.suptitle(title)
        elif kind == "series":
            # One record column at print size, with the interval columns a
            # run wrote beside it and an optional resample.
            value_col = str(cfg.get("value_col") or "value")
            if value_col not in df.columns:
                raise click.UsageError(f"the record has no {value_col!r} column; pass --value-col")
            ci_low = cfg.get("ci_low")
            ci_high = cfg.get("ci_high")
            for interval in (ci_low, ci_high):
                if interval and interval not in df.columns:
                    raise click.UsageError(f"the record has no {interval!r} column")
            drawn = plotting.time_series_plot(
                df,
                value_col,
                ci_low=ci_low or None,
                ci_high=ci_high or None,
                resample=cfg.get("resample") or None,
                title=title,
            )
            fig = getattr(drawn, "figure", drawn)
        else:
            if not cfg.get("summary_path"):
                raise click.UsageError("--kind clusters needs --summary")
            from ..analysis.transport import TrajectoryClusterResult

            summary = _load_table(Path(cfg["summary_path"]))
            labels = pd.Series(dtype=int)
            if cfg.get("labels_path"):
                frame = _load_table(Path(cfg["labels_path"]))
                column = "traj_cluster" if "traj_cluster" in frame.columns else frame.columns[-1]
                labels = frame.set_index(pd.to_datetime(frame["date"]))[column].astype(int)
            tsv = _load_table(Path(cfg["tsv_path"])) if cfg.get("tsv_path") else pd.DataFrame()
            result = TrajectoryClusterResult(
                labels=labels,
                centroids=df,
                summary=summary,
                tsv=tsv,
                n_clusters=int(summary["cluster"].nunique()),
            )
            fig = plotting.plot_trajectory_clusters(
                result, show_tsv=bool(cfg.get("show_tsv")), title=title
            )
        preset = PRESETS[cfg["preset"]]
        # A bar put on another side before the layout pass, so the page is laid
        # out around its new place, as the Qt print view's bar menu does.
        colorbar_loc = cfg.get("colorbar_loc")
        colorbar_side(fig, None if colorbar_loc in (None, "as-drawn") else colorbar_loc)
        # Titles are a caption's by default; a --title is a title the caller
        # means to see, so asking for one draws the figure's and the panels'
        # titles too, as the Qt print view's Titles switch does.
        drawn_titles = cfg.get("titles")
        if drawn_titles is None:
            drawn_titles = bool(title)
        undo = to_print(
            fig,
            preset,
            width=cfg.get("width_mm"),
            height=cfg.get("height_mm"),
            formulas=bool(cfg.get("formulas", True)),
            title=bool(drawn_titles),
        )
        try:
            style = str(cfg.get("panel_letters") or "none")
            if style != "none":
                # Letter the panels on the print-sized figure, as the Qt
                # print view does, so each letter sits beyond the final
                # layout's tick labels; preflight then measures them too.
                label_panels(
                    fig,
                    style,
                    bold=bool(cfg.get("panel_bold", True)),
                    size=float(cfg.get("panel_size") or 8.0),
                    start=panel_start,
                )
            legend_loc = cfg.get("legend_loc")
            if legend_loc in (None, "as-drawn"):
                legend_loc = None
            restyle(
                fig,
                legend_loc=legend_loc,
                legend_columns=int(cfg.get("legend_columns") or 0) or None,
                legend_size=cfg.get("legend_size"),
                legend_frame=cfg.get("legend_frame"),
                line_width=cfg.get("line_width"),
                marker_size=cfg.get("marker_size"),
                tick_size=cfg.get("tick_size"),
                tick_rotation=cfg.get("tick_rotation"),
            )
            colorbar_size(
                fig,
                cfg.get("colorbar_width_mm"),
                cfg.get("colorbar_height_mm"),
            )
            findings = preflight(fig, preset)
            out_path = Path(cfg["out_path"])
            out_path.parent.mkdir(parents=True, exist_ok=True)
            save_for_print(fig, out_path, preset, fmt=cfg["fmt"], dpi=cfg.get("dpi"))
        finally:
            undo()
        for finding in findings:
            if not finding.ok:
                click.echo(f"[figure] {finding.about}: {finding.said}")
        click.echo(f"[figure] wrote {out_path} for {preset.name}")

    # ---- invert-footprints (multi-receptor inversion) ----
    @cli.command("invert-footprints")
    @click.option(
        "--footprint",
        "footprints",
        multiple=True,
        help="SITE=PATH footprint table (repeat once per receptor).",
    )
    @click.option(
        "--series",
        "series_path",
        type=click.Path(exists=True, path_type=Path),
        required=True,
        help="Long table (date, unit, value) or wide table (date index, one column per site).",
    )
    @click.option("--date-col", "date_col", default=None)
    @click.option("--unit-col", "unit_col", default=None)
    @click.option("--value-col", "value_col", default=None)
    @click.option("--region-cols", "region_cols", default=None)
    @click.option("--spatial-alpha", "spatial_alpha", type=float, default=None)
    @click.option("--spatial-scale-km", "spatial_scale_km", type=float, default=None)
    @click.option("--n-bootstrap", "n_bootstrap", type=int, default=None)
    @click.option("--seed", type=int, default=None)
    @click.option("--out", "out_dir", type=click.Path(path_type=Path), required=True)
    def invert_footprints_cmd(**opts: Any) -> None:
        """Joint multi-receptor footprint inversion (``invert_multisite_footprints``)."""
        from .. import invert_multisite_footprints

        cfg = _merge_cli_over_yaml({}, opts)
        if not cfg.get("footprints"):
            raise click.UsageError("give at least one --footprint SITE=PATH")
        footprints: dict[str, pd.DataFrame] = {}
        for spec in cfg["footprints"]:
            if "=" not in spec:
                raise click.BadParameter(f"--footprint must be SITE=PATH, got {spec!r}")
            site, path = spec.split("=", 1)
            footprints[site.strip()] = _load_table(Path(path.strip()))
        series = _load_table(Path(cfg["series_path"]))
        date_col = cfg.get("date_col") or "date"
        if date_col in series.columns:
            # ``_load_table`` reads CSVs with ``parse_dates=True``, which only
            # parses the index: a named date column stays a string, and the wide
            # path below indexes on it, so the estimator received a string index
            # and raised "must have a DatetimeIndex". Coerce it here.
            series[date_col] = pd.to_datetime(series[date_col])
        unit_col = cfg.get("unit_col")
        series_by_site: dict[str, pd.Series | pd.DataFrame] = {}
        if unit_col and unit_col in series.columns:
            for site, group in series.groupby(unit_col):
                series_by_site[str(site)] = group
        else:
            wide = series.set_index(date_col) if date_col in series.columns else series
            for site in footprints:
                if site in wide.columns:
                    series_by_site[site] = wide[site]
        if not series_by_site:
            raise click.UsageError(
                "no site matched the series table: pass --unit-col for a long table, "
                "or name the wide columns as the --footprint site keys"
            )
        res = invert_multisite_footprints(
            footprints,
            series_by_site,
            value_col=cfg.get("value_col"),
            date_col=date_col,
            region_cols=_split_csv(cfg.get("region_cols")),
            spatial_alpha=_cfg_float(cfg, "spatial_alpha", 0.0),
            spatial_scale_km=_cfg_float(cfg, "spatial_scale_km", 100.0),
            n_bootstrap=_cfg_int(cfg, "n_bootstrap", 200),
            seed=_cfg_int(cfg, "seed", 7_654_321),
        )
        out_dir = Path(cfg["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        _save_table(res.regions, out_dir / "regions.csv")
        _save_table(res.site_metrics, out_dir / "site_metrics.csv")
        _save_table(res.contributions, out_dir / "contributions.csv")
        summary = {
            "alpha": res.alpha,
            "spatial_alpha": res.spatial_alpha,
            "r2": res.r2,
            "rmse": res.rmse,
            "n_obs": res.n_obs,
            "intercepts": res.intercepts,
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
        click.echo(f"[invert-footprints] wrote {out_dir}")

    # ---- invert-source (single-receptor regularised inversion) ----
    @cli.command("invert-source")
    @click.argument("matrix", type=click.Path(exists=True, path_type=Path))
    @click.option(
        "--series",
        "series_path",
        type=click.Path(exists=True, path_type=Path),
        required=True,
        help="Observed target table (a date column plus one value column).",
    )
    @click.option("--date-col", "date_col", default=None)
    @click.option("--value-col", "value_col", default=None)
    @click.option(
        "--region-cols",
        "region_cols",
        default=None,
        help="Comma-separated region columns; empty takes every footprint column.",
    )
    @click.option(
        "--alpha",
        default=None,
        help="Ridge penalty: 'auto' (blocked CV), one value, or comma-separated candidates.",
    )
    @click.option(
        "--signed",
        is_flag=True,
        default=False,
        help="Allow negative intensities; the default constrains them to zero or more.",
    )
    @click.option("--n-bootstrap", "n_bootstrap", type=int, default=None)
    @click.option("--block-length", "block_length", type=int, default=None)
    @click.option("--seed", type=int, default=None)
    @click.option(
        "--window-days",
        "window_days",
        type=float,
        default=None,
        help="Also fit sliding windows this many days wide (rolling intensities).",
    )
    @click.option("--step-days", "step_days", type=float, default=None)
    @click.option("--min-window-obs", "min_window_obs", type=int, default=None)
    @click.option("--out", "out_dir", type=click.Path(path_type=Path), required=True)
    @click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path))
    def invert_source_cmd(**opts: Any) -> None:
        """Regularised single-receptor source inversion (``invert_source_footprints``)."""
        from ..analysis.transport import invert_source_footprints

        cfg = _merge_cli_over_yaml(_load_yaml(opts.pop("config_path", None)), opts)
        kwargs: dict[str, Any] = {
            "value_col": cfg.get("value_col") or None,
            "date_col": cfg.get("date_col") or "date",
            "region_cols": _split_csv(cfg.get("region_cols")),
            "alpha": _source_alpha(cfg.get("alpha")),
            "non_negative": not bool(cfg.get("signed")),
        }
        for key in (
            "n_bootstrap",
            "block_length",
            "seed",
            "window_days",
            "step_days",
            "min_window_obs",
        ):
            if cfg.get(key) is not None:
                kwargs[key] = cfg[key]
        series = _load_table(Path(cfg["series_path"]))
        if kwargs["date_col"] in series.columns:
            # _load_table parses only the index; a named date column stays a
            # string and the engine needs a DatetimeIndex.
            series[kwargs["date_col"]] = pd.to_datetime(series[kwargs["date_col"]])
        res = invert_source_footprints(_load_table(Path(cfg["matrix"])), series, **kwargs)
        out_dir = Path(cfg["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        regions = res.regions.sort_values("mean_contribution", ascending=False)
        _save_table(regions, out_dir / "regions.csv")
        _save_table(res.contributions, out_dir / "contributions.csv")
        if res.rolling_beta is not None:
            _save_table(res.rolling_beta, out_dir / "rolling_beta.csv")
        top = regions.iloc[0] if len(regions) else None
        summary = {
            "intercept": _finite_or_none(res.intercept),
            "alpha": _finite_or_none(res.alpha),
            "r2": _finite_or_none(res.r2),
            "rmse": _finite_or_none(res.rmse),
            "n_obs": res.n_obs,
            "n_regions": int(len(res.regions)),
            "top_region": None if top is None else str(top["region"]),
            "top_share_of_transport": (
                None if top is None else _finite_or_none(top["share_of_transport"])
            ),
            "window_days": cfg.get("window_days"),
            "step_days": cfg.get("step_days"),
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
        click.echo(
            f"[invert-source] {len(res.regions)} regions, R2={res.r2:.3f}, "
            f"RMSE={res.rmse:.2f} (n={res.n_obs}) -> {out_dir}"
        )

    # ---- cluster-trajectories (back-trajectory air-mass groups) ----
    @cli.command("cluster-trajectories")
    @click.option(
        "--tdumps",
        required=True,
        help="Glob pattern for HYSPLIT tdump files (quote it, e.g. '/data/tdump_*').",
    )
    @click.option(
        "--min-hours",
        "min_hours",
        type=float,
        default=None,
        help="Drop trajectories reaching back less than this many hours.",
    )
    @click.option("--site", default=None, help="Tag every endpoint with this site name.")
    @click.option(
        "--n-clusters",
        "n_clusters",
        type=int,
        default=None,
        help="Cluster count; omit to take the TSV elbow.",
    )
    @click.option("--max-clusters", "max_clusters", type=int, default=None)
    @click.option(
        "--n-points",
        "n_points",
        type=int,
        default=None,
        help="Resampling points per trajectory (default: the shortest path).",
    )
    @click.option(
        "--z-scale",
        "z_scale",
        type=float,
        default=None,
        help="Vertical weight relative to horizontal km (0 ignores height).",
    )
    @click.option("--metric", type=click.Choice(["euclidean", "angle"]), default=None)
    @click.option("--backend", type=click.Choice(["python", "rust"]), default=None)
    @click.option(
        "--series",
        "series_path",
        type=click.Path(exists=True, path_type=Path),
        default=None,
        help="Optional target table summarised per cluster (date, value).",
    )
    @click.option("--value-col", "value_col", default=None)
    @click.option("--date-col", "date_col", default=None)
    @click.option(
        "--tolerance",
        default=None,
        help="Nearest-time match tolerance for --series (e.g. 30min, 1h).",
    )
    @click.option("--out", "out_dir", type=click.Path(path_type=Path), required=True)
    def cluster_trajectories_cmd(**opts: Any) -> None:
        """Group back-trajectories into air-mass clusters (TSV elbow, Ward or angle)."""
        from ..analysis.transport import cluster_trajectories
        from ..io.trajectory import read_trajectory_endpoints

        cfg = _merge_cli_over_yaml({}, opts)
        endpoints = read_trajectory_endpoints(
            cfg["tdumps"],
            min_hours=None if cfg.get("min_hours") is None else float(cfg["min_hours"]),
            site=cfg.get("site"),
        )
        if endpoints.empty:
            raise click.ClickException(f"no trajectories read from {cfg['tdumps']!r}")
        series = None
        if cfg.get("series_path"):
            series = _load_table(Path(cfg["series_path"]))
            date_col = cfg.get("date_col") or "date"
            if date_col in series.columns:
                series[date_col] = pd.to_datetime(series[date_col])
        res = cluster_trajectories(
            endpoints,
            n_clusters=None if cfg.get("n_clusters") is None else int(cfg["n_clusters"]),
            max_clusters=_cfg_int(cfg, "max_clusters", 8),
            n_points=None if cfg.get("n_points") is None else int(cfg["n_points"]),
            z_scale=_cfg_float(cfg, "z_scale", 0.0),
            metric=cfg.get("metric") or "euclidean",
            backend=cfg.get("backend") or "python",
            series=series,
            value_col=cfg.get("value_col"),
            date_col=cfg.get("date_col") or "date",
            tolerance=None if cfg.get("tolerance") is None else pd.Timedelta(cfg["tolerance"]),
        )
        out_dir = Path(cfg["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        _save_table(res.labels.rename_axis("date").reset_index(), out_dir / "cluster_labels.csv")
        _save_table(res.centroids, out_dir / "cluster_centroids.csv")
        _save_table(res.summary, out_dir / "cluster_summary.csv")
        _save_table(res.tsv, out_dir / "cluster_tsv.csv")
        n_traj = int(res.summary["n_trajectories"].sum())
        click.echo(
            f"[cluster-trajectories] {n_traj} trajectories in "
            f"{res.n_clusters} cluster(s); wrote {out_dir}"
        )

    # ---- footprint-matrix ----
    @cli.command("footprint-matrix")
    @click.option(
        "--tdumps",
        required=True,
        help="Glob pattern for HYSPLIT tdump files (quote it, e.g. '/data/tdump_*').",
    )
    @click.option(
        "--region-file",
        "region_file",
        type=click.Path(exists=True, path_type=Path),
        required=True,
        help="GeoJSON FeatureCollection or Shapefile of named source regions.",
    )
    @click.option(
        "--min-hours",
        "min_hours",
        type=float,
        default=None,
        help="Drop trajectories reaching back less than this many hours.",
    )
    @click.option(
        "--no-blh-coupled",
        "no_blh_coupled",
        is_flag=True,
        default=False,
        help="Weight endpoints without the boundary-layer-height coupling.",
    )
    @click.option("--blh-factor", "blh_factor", type=float, default=None)
    @click.option("--decay-hours", "decay_hours", type=float, default=None)
    @click.option("--scavenging-coeff", "scavenging_coeff", type=float, default=None)
    @click.option("--out", "out_path", type=click.Path(path_type=Path), required=True)
    @click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path))
    def footprint_matrix_cmd(**opts: Any) -> None:
        """Build the time x region footprint matrix from tdump endpoints."""
        from ..analysis.transport import build_footprint_matrix
        from ..io.trajectory import load_source_regions, read_trajectory_endpoints

        cfg = _merge_cli_over_yaml(_load_yaml(opts.pop("config_path", None)), opts)
        endpoints = read_trajectory_endpoints(
            cfg["tdumps"],
            min_hours=None if cfg.get("min_hours") is None else float(cfg["min_hours"]),
        )
        if endpoints.empty:
            raise click.ClickException(f"no trajectories read from {cfg['tdumps']!r}")
        regions = load_source_regions(Path(cfg["region_file"]))
        kwargs: dict[str, Any] = {"blh_coupled": not bool(cfg.get("no_blh_coupled"))}
        for key in ("blh_factor", "decay_hours", "scavenging_coeff"):
            if cfg.get(key) is not None:
                kwargs[key] = cfg[key]
        matrix = build_footprint_matrix(endpoints, regions, **kwargs)
        _save_table(matrix.reset_index(), Path(cfg["out_path"]))
        click.echo(
            f"[footprint-matrix] {len(matrix)} times x {len(matrix.columns)} regions -> "
            f"{cfg['out_path']}"
        )

    # ---- normalise-ox (conserved Ox-NOx deweathering) ----
    @cli.command("normalise-ox")
    @click.argument("input", type=click.Path(exists=True, path_type=Path))
    @click.option("--o3-col", "o3_col", default="O3", help="Ozone column.")
    @click.option("--no2-col", "no2_col", default="NO2", help="Nitrogen-dioxide column.")
    @click.option(
        "--no-col",
        "no_col",
        default="NO",
        help="Nitric-oxide column; pass 'none' when the table has no NO leg.",
    )
    @click.option("--covariates", help="Comma-separated meteorological/calendar covariates.")
    @click.option("--resample-vars", "resample_vars", help="Comma-separated variables to resample.")
    @click.option("--unit", type=click.Choice(["ug_m3", "ppb"]), default=None)
    @click.option(
        "--method",
        type=click.Choice(["dml", "crossfit", "standard"]),
        default=None,
        help="Deweathering engine (default dml).",
    )
    @click.option("--backend", default=None, help="Regression backend (default lightgbm).")
    @click.option(
        "--model-config",
        "model_config",
        default=None,
        help="Backend settings as a JSON object, e.g. '{\"n_trials\": 6}'.",
    )
    @click.option("--cutoff-days", "cutoff_days", type=float, default=None)
    @click.option("--n-splits", "n_splits", type=int, default=None)
    @click.option("--n-samples", "n_samples", type=int, default=None)
    @click.option("--log-transform", "log_transform", is_flag=True, default=None)
    @click.option(
        "--unpaired", is_flag=True, default=None, help="Use the level series instead of paired."
    )
    @click.option("--seed", type=int, default=None)
    @click.option("--ox-out", "ox_out", type=click.Path(path_type=Path), default=None)
    @click.option("--nox-out", "nox_out", type=click.Path(path_type=Path), default=None)
    @click.option("--out", "out_path", type=click.Path(path_type=Path), required=True)
    @click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path))
    def normalise_ox_cmd(input: Path, **opts: Any) -> None:
        """Conserved Ox-NOx photochemical deweathering (``normalise_ox_invariant``)."""
        from .. import normalise_ox_invariant

        cfg = _merge_cli_over_yaml(_load_yaml(opts.pop("config_path", None)), opts)
        df = _load_table(input)
        no_col_raw = cfg.get("no_col")
        # "none" (or an empty value) means the table has no NO leg; without
        # this the Click default "NO" was used and the run failed on a column
        # the user never had.
        no_col = None if str(no_col_raw or "").strip().lower() in ("", "none") else str(no_col_raw)
        res = normalise_ox_invariant(
            df,
            o3_col=cfg.get("o3_col") or "O3",
            no2_col=cfg.get("no2_col") or "NO2",
            no_col=no_col,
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
            seed=_cfg_int(cfg, "seed", 7_654_321),
            verbose=True,
        )
        # The species frame names its columns after the species (``O3_observed``,
        # ``O3_normalised``), whatever ``--o3-col`` was. The downstream surfaces
        # (the Mac app's result charts, ``trend``/``events`` defaults) read the
        # generic pair, so carry both names rather than make the caller rename.
        species = res.species.copy()
        if "O3_observed" in species.columns and "observed" not in species.columns:
            species["observed"] = species["O3_observed"]
        if "O3_normalised" in species.columns and "normalised" not in species.columns:
            species["normalised"] = species["O3_normalised"]
        _save_table(species.reset_index(), Path(cfg["out_path"]))
        if cfg.get("ox_out"):
            _save_table(res.ox_result.reset_index(), Path(cfg["ox_out"]))
        if cfg.get("nox_out"):
            _save_table(res.nox_result.reset_index(), Path(cfg["nox_out"]))
        click.echo(
            f"[normalise-ox] wrote {cfg['out_path']} "
            f"(max conservation error {res.conservation_max_err:.3g} mol m^-3)"
        )

    # ---- normalise-regime (precursor-conditioned deweathering) ----
    @cli.command("normalise-regime")
    @click.argument("input", type=click.Path(exists=True, path_type=Path))
    @click.option("--target", required=False, help="Secondary pollutant column.")
    @click.option("--precursors", help="Comma-separated primary tracer columns.")
    @click.option("--covariates", help="Comma-separated meteorological/calendar covariates.")
    @click.option("--resample-vars", "resample_vars", help="Comma-separated variables to resample.")
    @click.option(
        "--method",
        type=click.Choice(["dml", "crossfit", "standard"]),
        default=None,
        help="Deweathering engine (default dml).",
    )
    @click.option("--backend", default=None, help="Regression backend (default lightgbm).")
    @click.option(
        "--model-config",
        "model_config",
        default=None,
        help="Backend settings as a JSON object, e.g. '{\"n_trials\": 6}'.",
    )
    @click.option("--cutoff-days", "cutoff_days", type=float, default=None)
    @click.option("--n-splits", "n_splits", type=int, default=None)
    @click.option("--n-samples", "n_samples", type=int, default=None)
    @click.option("--log-transform", "log_transform", is_flag=True, default=None)
    @click.option("--unpaired", is_flag=True, default=None)
    @click.option("--seed", type=int, default=None)
    @click.option(
        "--precursors-out",
        "precursors_out",
        type=click.Path(path_type=Path),
        default=None,
    )
    @click.option("--out", "out_path", type=click.Path(path_type=Path), required=True)
    @click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path))
    def normalise_regime_cmd(input: Path, **opts: Any) -> None:
        """Deweather a secondary pollutant conditioned on deweathered precursors."""
        from .. import normalise_regime_conditioned

        cfg = _merge_cli_over_yaml(_load_yaml(opts.pop("config_path", None)), opts)
        target = _require_option(cfg, "target", "--target")
        precursors = _split_csv(cfg.get("precursors"))
        if not precursors:
            raise click.UsageError(
                "--precursors is required (the primary tracers defining regime)."
            )
        df = _load_table(input)
        res = normalise_regime_conditioned(
            df,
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
            seed=_cfg_int(cfg, "seed", 7_654_321),
            verbose=True,
        )
        _save_table(res.normalised.reset_index(), Path(cfg["out_path"]))
        if cfg.get("precursors_out"):
            _save_table(res.precursors.reset_index(), Path(cfg["precursors_out"]))
        click.echo(f"[normalise-regime] wrote {cfg['out_path']}")

    # ---- normalise-path (conditional path-specific deweathering, Trap 1) ----
    @cli.command("normalise-path")
    @click.argument("input", type=click.Path(exists=True, path_type=Path))
    @click.option("--target", required=False, help="Target pollutant column.")
    @click.option(
        "--dispersion-vars",
        "dispersion_vars",
        required=False,
        help="Comma-separated pure dispersion covariates to resample (e.g. ws,wd,blh).",
    )
    @click.option(
        "--thermal-vars",
        "thermal_vars",
        required=False,
        help="Comma-separated bidirectional thermal/radiative covariates held fixed (e.g. t2m,ssrd).",
    )
    @click.option(
        "--activity-vars",
        "activity_vars",
        default=None,
        help="Optional comma-separated front-door activity mediators held fixed in both estimands.",
    )
    @click.option(
        "--method",
        type=click.Choice(["standard", "crossfit", "dml"]),
        default=None,
        help="Normalisation engine (default standard).",
    )
    @click.option("--backend", default=None, help="Regression backend (default lightgbm).")
    @click.option("--model-config", "model_config", default=None)
    @click.option("--conditional-k", "conditional_k", type=int, default=None)
    @click.option("--stratify-by", "stratify_by", default=None)
    @click.option("--n-samples", "n_samples", type=int, default=None)
    @click.option("--log-transform", "log_transform", is_flag=True, default=None)
    @click.option(
        "--back-transform",
        "back_transform",
        type=click.Choice(["arithmetic", "geometric", "smearing"]),
        default=None,
    )
    @click.option("--paired", is_flag=True, default=None)
    @click.option("--no-full-reference", "no_full_reference", is_flag=True, default=None)
    @click.option(
        "--decouple-direct-thermal",
        "decouple_direct_thermal",
        is_flag=True,
        default=None,
        help=(
            "Compute Estimand C (mediated_normalised): remove the smooth direct thermal/chemical "
            "effect (T -> Y) via RKD while retaining non-smooth kinked thermal emissions (T -> E -> Y)."
        ),
    )
    @click.option(
        "--temp-col",
        "temp_col",
        default=None,
        help="Temperature column for Estimand C decoupling (inferred from --thermal-vars when omitted).",
    )
    @click.option(
        "--heating-base",
        "heating_base_c",
        type=float,
        default=None,
        help="Heating degree-day threshold in °C for Estimand C decoupling (auto-selected when omitted).",
    )
    @click.option(
        "--include-warm-kink",
        "include_warm_kink",
        is_flag=True,
        default=None,
        help="Also retain a warm-side CDD/BVOC kink in Estimand C decoupling.",
    )
    @click.option(
        "--cooling-base",
        "cooling_base_c",
        type=float,
        default=None,
        help="Warm-side cooling/BVOC threshold in °C (default 24.0).",
    )
    @click.option(
        "--smooth-degree",
        "smooth_degree",
        type=click.Choice(["1", "2"]),
        default=None,
        help="Polynomial degree for the smooth direct thermal trend in Estimand C (1 or 2; default 1).",
    )
    @click.option("--cutoff-days", "cutoff_days", type=float, default=None)
    @click.option("--n-splits", "n_splits", type=int, default=None)
    @click.option("--seed", type=int, default=None)
    @click.option("--summary-out", "summary_out", type=click.Path(path_type=Path), default=None)
    @click.option("--out", "out_path", type=click.Path(path_type=Path), required=True)
    @click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path))
    def normalise_path_cmd(input: Path, **opts: Any) -> None:
        """Path-specific conditional deweathering preserving T -> E -> Y (``normalise_path_conditional``)."""
        from .. import normalise_path_conditional

        cfg = _merge_cli_over_yaml(_load_yaml(opts.pop("config_path", None)), opts)
        target = _require_option(cfg, "target", "--target")
        disp = _split_csv(cfg.get("dispersion_vars"))
        therm = _split_csv(cfg.get("thermal_vars"))
        if not disp:
            raise click.UsageError("--dispersion-vars is required.")
        if not therm:
            raise click.UsageError("--thermal-vars is required.")
        df = _load_table(input)
        res = normalise_path_conditional(
            df,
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
            heating_base_c=(
                float(cfg["heating_base_c"]) if cfg.get("heating_base_c") is not None else None
            ),
            include_warm_kink=bool(cfg.get("include_warm_kink")),
            cooling_base_c=_cfg_float(cfg, "cooling_base_c", 24.0),
            smooth_degree=_cfg_int(cfg, "smooth_degree", 1),
            cutoff_days=_cfg_float(cfg, "cutoff_days", 30.0),
            n_splits=_cfg_int(cfg, "n_splits", 5),
            seed=_cfg_int(cfg, "seed", 7_654_321),
        )
        _save_table(res.df.reset_index(), Path(cfg["out_path"]))
        if cfg.get("summary_out"):
            Path(cfg["summary_out"]).write_text(res.summary() + "\n", encoding="utf-8")
        click.echo(f"[normalise-path] wrote {cfg['out_path']}")
        click.echo(res.summary())

    # ---- normalise-tracer (conservative co-emitted tracer ratio, Trap 1 & 3) ----
    @cli.command("normalise-tracer")
    @click.argument("input", type=click.Path(exists=True, path_type=Path))
    @click.option("--target", required=False, help="Target pollutant column.")
    @click.option(
        "--tracer",
        "tracer_col",
        required=False,
        help="Conservative tracer column (e.g. CO, Rn222).",
    )
    @click.option(
        "--target-bg",
        "target_bg",
        default=None,
        help="Numeric background or 'quantile' / 'rolling_quantile'.",
    )
    @click.option(
        "--tracer-bg",
        "tracer_bg",
        default=None,
        help="Numeric background or 'quantile' / 'rolling_quantile'.",
    )
    @click.option("--bg-quantile", "bg_quantile", type=float, default=None)
    @click.option("--bg-window-days", "bg_window_days", type=float, default=None)
    @click.option("--min-tracer-excess", "min_tracer_excess", type=float, default=None)
    @click.option(
        "--reference-excess", "reference_excess", default=None, help="Numeric, 'median', or 'mean'."
    )
    @click.option(
        "--chem-vars",
        "chem_vars",
        default=None,
        help="Optional comma-separated chemistry covariates.",
    )
    @click.option(
        "--dispersion-vars",
        "dispersion_vars",
        default=None,
        help="Optional dispersion columns to audit WRF.",
    )
    @click.option("--out", "out_path", type=click.Path(path_type=Path), required=True)
    @click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path))
    def normalise_tracer_cmd(input: Path, **opts: Any) -> None:
        """Algebraic dispersion elimination via co-emitted conservative tracer ratio."""
        from .. import normalise_tracer_ratio

        cfg = _merge_cli_over_yaml(_load_yaml(opts.pop("config_path", None)), opts)
        target = _require_option(cfg, "target", "--target")
        tracer_col = _require_option(cfg, "tracer_col", "--tracer")

        def _parse_bg(val: Any, default: str = "quantile") -> float | str:
            if val is None or str(val).strip() == "":
                return default
            s = str(val).strip()
            if s in ("quantile", "rolling_quantile"):
                return s
            return float(s)

        ref_raw = cfg.get("reference_excess")
        ref_val: float | str = "median"
        if ref_raw is not None and str(ref_raw).strip() != "":
            rs = str(ref_raw).strip()
            ref_val = rs if rs in ("median", "mean") else float(rs)

        df = _load_table(input)
        res = normalise_tracer_ratio(
            df,
            target=target,
            tracer_col=tracer_col,
            target_bg=_parse_bg(cfg.get("target_bg")),
            tracer_bg=_parse_bg(cfg.get("tracer_bg")),
            bg_quantile=_cfg_float(cfg, "bg_quantile", 0.05),
            bg_window_days=_cfg_float(cfg, "bg_window_days", 30.0),
            min_tracer_excess=(
                float(cfg["min_tracer_excess"])
                if cfg.get("min_tracer_excess") is not None
                else None
            ),
            reference_tracer_excess=ref_val,
            chem_vars=_split_csv(cfg.get("chem_vars")),
            dispersion_vars=_split_csv(cfg.get("dispersion_vars")),
        )
        _save_table(res.df.reset_index(), Path(cfg["out_path"]))
        click.echo(f"[normalise-tracer] wrote {cfg['out_path']}")
        click.echo(res.summary())

    # ---- audit-mediation (RKD / HDD / switch-date RDD audit, Trap 1) ----
    @cli.command("audit-mediation")
    @click.argument("input", type=click.Path(exists=True, path_type=Path))
    @click.option("--target", required=False, help="Target column (raw or dispersion-normalised).")
    @click.option("--temp-col", "temp_col", default=None, help="Temperature column (default t2m).")
    @click.option(
        "--dispersion-vars",
        "dispersion_vars",
        default=None,
        help="Dispersion controls (e.g. ws,blh).",
    )
    @click.option(
        "--heating-base",
        "heating_base",
        type=float,
        default=None,
        help="Heating balance point (C).",
    )
    @click.option("--include-warm-kink", "include_warm_kink", is_flag=True, default=None)
    @click.option("--cooling-base", "cooling_base", type=float, default=None)
    @click.option("--smooth-degree", "smooth_degree", type=click.Choice(["1", "2"]), default=None)
    @click.option("--log-transform", "log_transform", is_flag=True, default=None)
    @click.option(
        "--switch-dates",
        "switch_dates",
        default=None,
        help="Comma-separated YYYY-MM-DD heating switch dates.",
    )
    @click.option("--rdd-window-days", "rdd_window_days", type=float, default=None)
    @click.option("--json-out", "json_out", type=click.Path(path_type=Path), default=None)
    @click.option("--out", "out_path", type=click.Path(path_type=Path), required=True)
    @click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path))
    def audit_mediation_cmd(input: Path, **opts: Any) -> None:
        """Audit temperature-driven emission mediation (T -> E -> Y) via RKD/HDD/RDD."""
        import json

        from .. import audit_thermal_mediation

        cfg = _merge_cli_over_yaml(_load_yaml(opts.pop("config_path", None)), opts)
        target = _require_option(cfg, "target", "--target")
        df = _load_table(input)
        res = audit_thermal_mediation(
            df,
            target=target,
            temp_col=cfg.get("temp_col") or "t2m",
            dispersion_vars=_split_csv(cfg.get("dispersion_vars")),
            heating_base_c=(
                float(cfg["heating_base"]) if cfg.get("heating_base") is not None else None
            ),
            include_warm_kink=bool(cfg.get("include_warm_kink")),
            cooling_base_c=_cfg_float(cfg, "cooling_base", 24.0),
            smooth_degree=int(cfg["smooth_degree"]) if cfg.get("smooth_degree") is not None else 1,
            log_transform=bool(cfg.get("log_transform")),
            switch_dates=_split_csv(cfg.get("switch_dates")),
            rdd_window_days=_cfg_float(cfg, "rdd_window_days", 14.0),
        )
        out_p = Path(cfg["out_path"])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if out_p.suffix.lower() == ".json":
            out_p.write_text(json.dumps(res.to_dict(), indent=2) + "\n", encoding="utf-8")
        else:
            out_p.write_text(res.summary() + "\n", encoding="utf-8")
        if cfg.get("json_out"):
            jp = Path(cfg["json_out"])
            jp.parent.mkdir(parents=True, exist_ok=True)
            jp.write_text(json.dumps(res.to_dict(), indent=2) + "\n", encoding="utf-8")
        click.echo(f"[audit-mediation] → {out_p}")
        click.echo(res.summary())

    # ---- calibrate-met (external-validation Regression Calibration, Trap 3) ----
    @cli.command("calibrate-met")
    @click.argument("input", type=click.Path(exists=True, path_type=Path))
    @click.option(
        "--met-col", "met_col", default="blh", help="Noisy meteorological column to calibrate."
    )
    @click.option(
        "--reference-col", "reference_col", default=None, help="Ground-truth validation column."
    )
    @click.option(
        "--reference-file",
        "reference_file",
        type=click.Path(exists=True, path_type=Path),
        default=None,
        help="Optional separate CSV/Parquet table carrying reference measurements.",
    )
    @click.option(
        "--conditioning-cols",
        "conditioning_cols",
        default=None,
        help="Auxiliary conditioning predictors.",
    )
    @click.option(
        "--model-type", "model_type", type=click.Choice(["ridge", "lightgbm"]), default="ridge"
    )
    @click.option("--no-log-positive", "no_log_positive", is_flag=True, default=False)
    @click.option(
        "--replace", is_flag=True, default=False, help="Replace met-col in place (archiving *_raw)."
    )
    @click.option("--output-col", "output_col", default=None)
    @click.option("--summary-out", "summary_out", type=click.Path(path_type=Path), default=None)
    @click.option("--out", "out_path", type=click.Path(path_type=Path), required=True)
    def calibrate_met_cmd(
        input: Path,
        met_col: str,
        reference_col: str | None,
        reference_file: Path | None,
        conditioning_cols: str | None,
        model_type: str,
        no_log_positive: bool,
        replace: bool,
        output_col: str | None,
        summary_out: Path | None,
        out_path: Path,
    ) -> None:
        """Calibrate noisy reanalysis covariates via Regression Calibration (Classical -> Berkson)."""
        import json

        from .. import calibrate_met_errors

        df = _load_table(input)
        ref_df = _load_table(reference_file) if reference_file is not None else None
        res = calibrate_met_errors(
            df,
            met_col=met_col,
            reference_col=reference_col,
            reference_df=ref_df,
            conditioning_cols=_split_csv(conditioning_cols),
            log_positive=not no_log_positive,
            model_type=model_type,
            output_col=output_col,
            replace=replace,
        )
        _save_table(res.df, out_path)
        if summary_out is not None:
            summary_out.parent.mkdir(parents=True, exist_ok=True)
            summary_out.write_text(json.dumps(res.to_dict(), indent=2) + "\n", encoding="utf-8")
        click.echo(f"[calibrate-met] wrote {out_path}")
        click.echo(res.summary())

    # ---- fuse-blh (zero-sonde latent multi-proxy BLH RTS Kalman fusion, Trap 3) ----
    @cli.command("fuse-blh")
    @click.argument("input", type=click.Path(exists=True, path_type=Path))
    @click.option("--blh-col", "blh_col", default="blh", help="Noisy reanalysis BLH column.")
    @click.option(
        "--proxy-cols",
        "proxy_cols",
        default=None,
        help="Optional comma-separated BLH-independent stability proxy columns.",
    )
    @click.option("--ws-col", "ws_col", default="ws", help="Wind speed column (default ws).")
    @click.option("--temp-col", "temp_col", default="t2m", help="Temperature column (default t2m).")
    @click.option(
        "--model-type", "model_type", type=click.Choice(["ridge", "lightgbm"]), default="ridge"
    )
    @click.option(
        "--kalman-tau-hours",
        "kalman_tau_hours",
        type=float,
        default=4.0,
        help="AR(1) persistence timescale in hours for RTS Kalman smoothing (default 4.0).",
    )
    @click.option(
        "--day-noise-fraction",
        "day_noise_fraction",
        type=float,
        default=0.15,
        help="Baseline fraction of afternoon log-BLH innovation variance attributed to obs noise.",
    )
    @click.option(
        "--night-noise-ratio",
        "night_noise_ratio",
        type=float,
        default=None,
        help="Optional fixed night/day observation-noise variance ratio (auto-estimated when omitted).",
    )
    @click.option(
        "--replace", is_flag=True, default=False, help="Replace blh-col in place (archiving *_raw)."
    )
    @click.option("--output-col", "output_col", default=None)
    @click.option("--summary-out", "summary_out", type=click.Path(path_type=Path), default=None)
    @click.option("--out", "out_path", type=click.Path(path_type=Path), required=True)
    def fuse_blh_cmd(
        input: Path,
        blh_col: str,
        proxy_cols: str | None,
        ws_col: str,
        temp_col: str,
        model_type: str,
        kalman_tau_hours: float,
        day_noise_fraction: float,
        night_noise_ratio: float | None,
        replace: bool,
        output_col: str | None,
        summary_out: Path | None,
        out_path: Path,
    ) -> None:
        """Zero-sonde latent BLH RTS Kalman fusion using BLH-independent stability proxies."""
        import json

        from .. import fuse_latent_blh

        df = _load_table(input)
        res = fuse_latent_blh(
            df,
            blh_col=blh_col,
            proxy_cols=_split_csv(proxy_cols),
            ws_col=ws_col,
            temp_col=temp_col,
            model_type=model_type,
            kalman_tau_hours=kalman_tau_hours,
            day_noise_fraction=day_noise_fraction,
            night_noise_ratio=night_noise_ratio,
            output_col=output_col,
            replace=replace,
        )
        _save_table(res.df, out_path)
        if summary_out is not None:
            summary_out.parent.mkdir(parents=True, exist_ok=True)
            summary_out.write_text(json.dumps(res.to_dict(), indent=2) + "\n", encoding="utf-8")
        click.echo(f"[fuse-blh] wrote {out_path}")
        click.echo(res.summary())

    # ---- simex-deweather (model-agnostic SIMEX EIV debiasing, Trap 3) ----
    @cli.command("simex-deweather")
    @click.argument("input", type=click.Path(exists=True, path_type=Path))
    @click.option("--target", required=False, help="Target pollutant column.")
    @click.option("--covariates", required=False, help="Comma-separated covariates.")
    @click.option(
        "--noise-sd",
        "noise_sd",
        default=None,
        help="JSON mapping of noisy covariate to error SD, e.g. '{\"blh\": 0.35}'.",
    )
    @click.option(
        "--reanalysis-cols",
        "reanalysis_cols",
        default=None,
        help="JSON mapping of noisy covariate to replicate columns for automatic spread estimation.",
    )
    @click.option(
        "--noise-mode",
        "noise_mode",
        type=click.Choice(["multiplicative", "additive"]),
        default=None,
    )
    @click.option(
        "--diurnal-night-multiplier", "diurnal_night_multiplier", type=float, default=None
    )
    @click.option(
        "--error-autocorr",
        "error_autocorr",
        type=float,
        default=None,
        help="Lag-1 AR(1) autocorrelation rho in [0, 0.99] for correlated SIMEX pseudo-errors.",
    )
    @click.option(
        "--error-tau-hours",
        "error_tau_hours",
        type=float,
        default=None,
        help="Alternative OU/AR(1) error correlation timescale in hours (overrides --error-autocorr).",
    )
    @click.option(
        "--lambdas", default=None, help="Comma-separated SIMEX lambda grid (default 0,0.5,1,1.5,2)."
    )
    @click.option("--n-sim", "n_sim", type=int, default=None)
    @click.option(
        "--extrapolant",
        type=click.Choice(["quadratic", "rational", "linear"]),
        default=None,
    )
    @click.option(
        "--trend-estimator",
        "trend_estimator",
        type=click.Choice(["theil_sen", "ols"]),
        default=None,
    )
    @click.option("--method", type=click.Choice(["world_model", "standard", "dml"]), default=None)
    @click.option("--backend", default=None)
    @click.option("--n-samples", "n_samples", type=int, default=None)
    @click.option("--log-transform", "log_transform", is_flag=True, default=None)
    @click.option("--paired", is_flag=True, default=None)
    @click.option("--seed", type=int, default=None)
    @click.option("--curve-out", "curve_out", type=click.Path(path_type=Path), default=None)
    @click.option("--summary-out", "summary_out", type=click.Path(path_type=Path), default=None)
    @click.option("--out", "out_path", type=click.Path(path_type=Path), required=True)
    @click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path))
    def simex_deweather_cmd(input: Path, **opts: Any) -> None:
        """Model-agnostic SIMEX Errors-in-Variables debiasing for deweathering."""
        import json

        from .. import simex_deweather

        cfg = _merge_cli_over_yaml(_load_yaml(opts.pop("config_path", None)), opts)
        target = _require_option(cfg, "target", "--target")
        covs = _split_csv(_require_option(cfg, "covariates", "--covariates")) or []

        def _parse_json_obj(raw: Any, flag: str) -> dict[str, Any] | None:
            if raw is None:
                return None
            if isinstance(raw, dict):
                return raw
            text = str(raw).strip()
            if not text:
                return None
            parsed = json.loads(text)
            if not isinstance(parsed, dict):
                raise click.UsageError(f"{flag} must be a JSON object.")
            return parsed

        noise_map = _parse_json_obj(cfg.get("noise_sd"), "--noise-sd")
        rep_map = _parse_json_obj(cfg.get("reanalysis_cols"), "--reanalysis-cols")
        lam_raw = _split_csv(cfg.get("lambdas"))
        lambdas_t = tuple(float(x) for x in lam_raw) if lam_raw else (0.0, 0.5, 1.0, 1.5, 2.0)

        df = _load_table(input)
        res = simex_deweather(
            df,
            target=target,
            covariates=covs,
            noise_sd={k: float(v) for k, v in noise_map.items()} if noise_map else None,
            reanalysis_cols=rep_map,
            noise_mode=cfg.get("noise_mode") or "multiplicative",
            diurnal_night_multiplier=_cfg_float(cfg, "diurnal_night_multiplier", 1.0),
            error_autocorr=_cfg_float(cfg, "error_autocorr", 0.0),
            error_tau_hours=(
                float(cfg["error_tau_hours"]) if cfg.get("error_tau_hours") is not None else None
            ),
            lambdas=lambdas_t,
            n_sim=_cfg_int(cfg, "n_sim", 8),
            extrapolant=cfg.get("extrapolant") or "quadratic",
            trend_estimator=cfg.get("trend_estimator") or "theil_sen",
            method=cfg.get("method") or "world_model",
            backend=cfg.get("backend") or "lightgbm",
            n_samples=_cfg_int(cfg, "n_samples", 100),
            log_transform=bool(cfg.get("log_transform")),
            paired=bool(cfg.get("paired")),
            seed=_cfg_int(cfg, "seed", 7_654_321),
        )
        _save_table(res.df.reset_index(), Path(cfg["out_path"]))
        if cfg.get("curve_out"):
            _save_table(res.curve, Path(cfg["curve_out"]))
        if cfg.get("summary_out"):
            sp = Path(cfg["summary_out"])
            sp.parent.mkdir(parents=True, exist_ok=True)
            sp.write_text(json.dumps(res.to_dict(), indent=2) + "\n", encoding="utf-8")
        click.echo(f"[simex-deweather] wrote {cfg['out_path']}")
        click.echo(res.summary())

    # ---- audit-eiv (diurnal well-mixed layer EIV leakage audit, Trap 3) ----
    @cli.command("audit-eiv")
    @click.argument("input", type=click.Path(exists=True, path_type=Path))
    @click.option(
        "--met",
        "met_path",
        type=click.Path(exists=True, path_type=Path),
        default=None,
        help="Meteorological table aligned by timestamp (default: input table).",
    )
    @click.option("--normalised-col", "normalised_col", default=None)
    @click.option("--observed-col", "observed_col", default=None)
    @click.option("--stability-proxies", "stability_proxies", default=None)
    @click.option("--blh-col", "blh_col", default=None)
    @click.option("--ws-col", "ws_col", default=None)
    @click.option("--temp-col", "temp_col", default=None)
    @click.option(
        "--day-hours",
        "day_hours",
        default=None,
        help="Comma-separated afternoon hours (default 13,14,15,16).",
    )
    @click.option(
        "--night-hours",
        "night_hours",
        default=None,
        help="Comma-separated nocturnal hours (default 22,23,0,1,2,3,4,5).",
    )
    @click.option("--json-out", "json_out", type=click.Path(path_type=Path), default=None)
    @click.option("--out", "out_path", type=click.Path(path_type=Path), required=True)
    @click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path))
    def audit_eiv_cmd(input: Path, **opts: Any) -> None:
        """Audit nocturnal boundary-layer EIV leakage via daytime vs. nocturnal consistency."""
        import json

        from .. import audit_diurnal_eiv

        cfg = _merge_cli_over_yaml(_load_yaml(opts.pop("config_path", None)), opts)
        df_norm = _load_table(input)
        df_met = _load_table(Path(cfg["met_path"])) if cfg.get("met_path") else None
        day_h_raw = _split_csv(cfg.get("day_hours"))
        night_h_raw = _split_csv(cfg.get("night_hours"))
        res = audit_diurnal_eiv(
            df_norm,
            df_met,
            normalised_col=cfg.get("normalised_col") or "normalised",
            observed_col=cfg.get("observed_col") or "observed",
            stability_proxy_cols=_split_csv(cfg.get("stability_proxies")),
            blh_col=cfg.get("blh_col") or "blh",
            ws_col=cfg.get("ws_col") or "ws",
            temp_col=cfg.get("temp_col") or "t2m",
            day_hours=tuple(int(h) for h in day_h_raw) if day_h_raw else (13, 14, 15, 16),
            night_hours=(
                tuple(int(h) for h in night_h_raw) if night_h_raw else (22, 23, 0, 1, 2, 3, 4, 5)
            ),
        )
        out_p = Path(cfg["out_path"])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if out_p.suffix.lower() == ".json":
            out_p.write_text(json.dumps(res.to_dict(), indent=2) + "\n", encoding="utf-8")
        else:
            out_p.write_text(res.summary() + "\n", encoding="utf-8")
        if cfg.get("json_out"):
            jp = Path(cfg["json_out"])
            jp.parent.mkdir(parents=True, exist_ok=True)
            jp.write_text(json.dumps(res.to_dict(), indent=2) + "\n", encoding="utf-8")
        click.echo(f"[audit-eiv] → {out_p}")
        click.echo(res.summary())

    # ---- impute (Chronos gap filling) ----
    @cli.command("impute")
    @click.argument("input", type=click.Path(exists=True, path_type=Path))
    @click.option("--target", required=False, help="Target column with gaps to impute.")
    @click.option(
        "--met-vars",
        "met_vars",
        default=None,
        help="Optional comma-separated covariate columns covering the gap.",
    )
    @click.option("--date-col", "date_col", default=None, help="Timestamp column. Default: date.")
    @click.option(
        "--direction",
        type=click.Choice(["bidirectional", "forward", "backward"]),
        default=None,
        help="Rollout direction across each gap. Default: bidirectional.",
    )
    @click.option(
        "--max-gap", "max_gap", type=int, default=None, help="Maximum gap length to fill."
    )
    @click.option(
        "--quantiles",
        default=None,
        help="Comma-separated lower,median,upper levels. Default: 0.1,0.5,0.9.",
    )
    @click.option(
        "--calibrate",
        is_flag=True,
        default=None,
        help="Apply split-conformal quantile calibration before emitting intervals.",
    )
    @click.option("--device", default=None, help="torch device: cpu, cuda, mps.")
    @click.option("--context-length", "context_length", type=int, default=None)
    @click.option("--prediction-length", "prediction_length", type=int, default=None)
    @click.option(
        "--model-path",
        "model_path",
        type=click.Path(exists=True, path_type=Path),
        default=None,
        help="Path to a saved Chronos checkpoint or LoRA adapter directory.",
    )
    @click.option("--out", "out_path", type=click.Path(path_type=Path), required=True)
    @click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path))
    def impute_cmd(input: Path, **opts: Any) -> None:
        """Covariate-conditioned gap imputation with Chronos."""
        from ..foundation import calibrate_quantiles

        cfg = _merge_cli_over_yaml(_load_yaml(opts.pop("config_path", None)), opts)
        target = _require_option(cfg, "target", "--target")
        df = _load_table(input)
        met = _split_csv(cfg.get("met_vars")) or []
        date_col = cfg.get("date_col") or "date"
        df_reg = _prepare_chronos_frame(df, date_col, [target, *met], "impute")
        direction = cfg.get("direction") or "bidirectional"
        if direction not in ("bidirectional", "forward", "backward"):
            raise click.BadParameter(
                f"direction must be 'bidirectional', 'forward', or 'backward', got {direction!r}"
            )
        quantiles = (
            tuple(float(x) for x in _split_csv(cfg.get("quantiles")) or [])
            if cfg.get("quantiles")
            else (0.1, 0.5, 0.9)
        )
        max_gap = int(cfg["max_gap"]) if cfg.get("max_gap") is not None else None
        est = _load_chronos_estimator(cfg, met, "impute")
        cal = None
        if cfg.get("calibrate"):
            cal = calibrate_quantiles(
                est,
                df_reg,
                target,
                df_reg.index[-1],
                quantiles=quantiles,
                covariates=met or None,
            )
        out = est.impute(
            df_reg,
            target,
            covariates=met,
            direction=direction,
            quantiles=quantiles,
            max_gap=max_gap,
            calibration=cal,
        )
        out.index.name = "date"
        _save_table(out.reset_index(), Path(cfg["out_path"]))
        n_filled = int(out["is_imputed"].sum())
        click.echo(f"[impute] filled {n_filled:,} rows → {cfg['out_path']}")

    # ---- backtest (Chronos rolling probabilistic verification) ----
    @cli.command("backtest")
    @click.argument("input", type=click.Path(exists=True, path_type=Path))
    @click.option("--target", required=False, help="Target column to evaluate.")
    @click.option(
        "--met-vars",
        "met_vars",
        default=None,
        help="Optional comma-separated covariate columns.",
    )
    @click.option("--date-col", "date_col", default=None, help="Timestamp column. Default: date.")
    @click.option("--horizon", type=int, default=None, help="Forecast horizon per anchor.")
    @click.option("--stride", type=int, default=None, help="Step between rolling anchors.")
    @click.option(
        "--calibrate",
        is_flag=True,
        default=None,
        help="Fit split-conformal calibration on the prefix and score the holdout.",
    )
    @click.option(
        "--calibration-frac",
        "calibration_frac",
        type=float,
        default=None,
        help="Prefix fraction reserved for calibration when --calibrate is set. Default: 0.5.",
    )
    @click.option(
        "--predictions-out",
        "predictions_out",
        type=click.Path(path_type=Path),
        default=None,
        help="Optional path to also write per-timestamp rolling predictions.",
    )
    @click.option("--device", default=None, help="torch device: cpu, cuda, mps.")
    @click.option("--context-length", "context_length", type=int, default=None)
    @click.option("--prediction-length", "prediction_length", type=int, default=None)
    @click.option(
        "--model-path",
        "model_path",
        type=click.Path(exists=True, path_type=Path),
        default=None,
        help="Path to a saved Chronos checkpoint or LoRA adapter directory.",
    )
    @click.option("--out", "out_path", type=click.Path(path_type=Path), required=True)
    @click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path))
    def backtest_cmd(input: Path, **opts: Any) -> None:
        """Rolling multi-horizon probabilistic verification with Chronos."""
        cfg = _merge_cli_over_yaml(_load_yaml(opts.pop("config_path", None)), opts)
        target = _require_option(cfg, "target", "--target")
        df = _load_table(input)
        met = _split_csv(cfg.get("met_vars")) or []
        date_col = cfg.get("date_col") or "date"
        df_reg = _prepare_chronos_frame(df, date_col, [target, *met], "backtest")
        est = _load_chronos_estimator(cfg, met, "backtest")
        horizon = int(cfg["horizon"]) if cfg.get("horizon") is not None else None
        stride = int(cfg["stride"]) if cfg.get("stride") is not None else None
        cal_frac = _cfg_float(cfg, "calibration_frac", 0.5)
        res = est.backtest(
            df_reg,
            target,
            covariates=met,
            horizon=horizon,
            stride=stride,
            calibrate=bool(cfg.get("calibrate")),
            calibration_frac=cal_frac,
        )
        _save_table(res["by_lead"], Path(cfg["out_path"]))
        if cfg.get("predictions_out"):
            _save_table(res["predictions"], Path(cfg["predictions_out"]))
        s = res["summary"]
        msg = (
            f"[backtest] CRPS={s['crps']:.3f} (skill {s['crps_skill']:.3f}), "
            f"MAE={s['mae']:.3f}, PIT KS={s['pit_ks_stat']:.3f}"
        )
        if "coverage_80" in s:
            msg += f", cov80={s['coverage_80']:.2%}"
        if res.get("calibrated_summary") and "coverage_80" in res["calibrated_summary"]:
            msg += f" (calibrated cov80={res['calibrated_summary']['coverage_80']:.2%})"
        click.echo(msg)
        click.echo(f"[backtest] wrote {cfg['out_path']}")

    # ---- calibration ----
    @cli.command("calibration")
    @click.argument("input", type=click.Path(exists=True, path_type=Path))
    @click.option(
        "--observed",
        "obs_col",
        default=None,
        help="Observation column. Default: observed.",
    )
    @click.option(
        "--predicted",
        "pred_col",
        default=None,
        help="Forecast column. Default: q50 (the median of a backtest's predictions).",
    )
    @click.option("--bins", type=int, default=None, help="Quantile or uniform bins. Default: 10.")
    @click.option(
        "--strategy",
        type=click.Choice(["quantile", "uniform"]),
        default=None,
        help="quantile (equal counts) or uniform (equal width) bins.",
    )
    @click.option("--out", "out_path", type=click.Path(path_type=Path), required=True)
    @click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path))
    def calibration_cmd(input: Path, **opts: Any) -> None:
        """Binned forecast reliability of a predictions table (``nm.calibration_curve``).

        Each row is a forecast and the observation it was scored against, as
        ``normet backtest --predictions-out`` writes; the output holds one row
        per bin with the mean prediction, mean observation, bias and the
        observation's 10th-90th percentile spread.
        """
        from .. import calibration_curve

        cfg = _merge_cli_over_yaml(_load_yaml(opts.pop("config_path", None)), opts)
        df = _load_table(input)
        obs_col = cfg.get("obs_col") or "observed"
        pred_col = cfg.get("pred_col") or "q50"
        for name in (obs_col, pred_col):
            if name not in df.columns:
                raise click.UsageError(
                    f"the table has no {name!r} column (columns: {', '.join(map(str, df.columns))})"
                )
        frame = calibration_curve(
            df[pred_col],
            df[obs_col],
            n_bins=int(cfg["bins"]) if cfg.get("bins") is not None else 10,
            strategy=cfg.get("strategy") or "quantile",
        )
        _save_table(frame, Path(cfg["out_path"]))
        worst = float(frame["bias"].abs().max())
        click.echo(f"[calibration] {len(frame)} bins, max |bias|={worst:.3f}")
        click.echo(f"[calibration] wrote {cfg['out_path']}")

    # ---- events (classical + Chronos conditional episodes) ----
    @cli.command("events")
    @click.argument("input", type=click.Path(exists=True, path_type=Path))
    @click.option(
        "--value-col", "--target", "value_col", required=False, help="Series column name."
    )
    @click.option("--date-col", "date_col", default=None, help="Timestamp column. Default: date.")
    @click.option(
        "--method",
        type=click.Choice(["iqr", "isolation", "stl_residual", "chronos", "jepa"]),
        default=None,
        help="Detection method. Default: iqr.",
    )
    @click.option(
        "--covariates",
        default=None,
        help="Comma-separated covariate columns (used by --method chronos and jepa).",
    )
    @click.option(
        "--k", type=float, default=None, help="Threshold multiplier for classical methods."
    )
    @click.option("--alpha", type=float, default=None, help="Two-sided tail level for chronos.")
    @click.option("--min-length", "min_length", type=int, default=None, help="Minimum run length.")
    @click.option(
        "--direction",
        type=click.Choice(["both", "high", "low"]),
        default=None,
        help="Anomaly direction for --method chronos. Default: both.",
    )
    @click.option(
        "--adaptive",
        is_flag=True,
        default=None,
        help="Enable causal Adaptive Conformal Inference (only with --method chronos).",
    )
    @click.option("--seed", type=int, default=None)
    @click.option("--device", default=None, help="torch device for --method chronos.")
    @click.option("--context-length", "context_length", type=int, default=None)
    @click.option("--prediction-length", "prediction_length", type=int, default=None)
    @click.option(
        "--model-path",
        "model_path",
        type=click.Path(exists=True, path_type=Path),
        default=None,
        help="Saved Chronos checkpoint/LoRA path (only with --method chronos).",
    )
    @click.option("--out", "out_path", type=click.Path(path_type=Path), required=True)
    @click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path))
    def events_cmd(input: Path, **opts: Any) -> None:
        """Detect anomalous episodes (univariate classical or conditional Chronos)."""
        from .. import detect_events

        cfg = _merge_cli_over_yaml(_load_yaml(opts.pop("config_path", None)), opts)
        value_col = _require_option(cfg, "value_col", "--value-col")
        df = _load_table(input)
        if value_col == "long-term" and value_col not in df.columns:
            # The emission decomposition's separated long-term component
            # (date_unix + emi_base), as the GUI's Events box scores it.
            from .. import long_term_series

            missing = [c for c in ("date_unix", "emi_base") if c not in df.columns]
            if missing:
                raise click.UsageError(
                    "--value-col long-term needs the emission decomposition's "
                    f"{' and '.join(missing)} column(s) in {input.name}"
                )
            df = df.copy()
            df["long-term"] = long_term_series(df).to_numpy()
        date_col = cfg.get("date_col") or "date"
        method = cfg.get("method") or "iqr"
        min_length = _cfg_int(cfg, "min_length", 1)
        direction = cfg.get("direction") or "both"

        if method == "chronos":
            covs = _split_csv(cfg.get("covariates")) or []
            df_reg = _prepare_chronos_frame(df, date_col, [value_col, *covs], "events")
            est = _load_chronos_estimator(cfg, covs, "events")
            out = detect_events(
                df_reg,
                value_col=value_col,
                method="chronos",
                estimator=est,
                covariates=covs,
                alpha=_cfg_float(cfg, "alpha", 0.05),
                min_length=min_length,
                direction=direction,
                adaptive=bool(cfg.get("adaptive")),
            )
        elif method == "jepa":
            if cfg.get("model_path"):
                raise click.BadParameter("--model-path is only supported with --method chronos")
            if cfg.get("adaptive"):
                raise click.BadParameter("--adaptive is only supported with --method chronos")
            met_cols = _split_csv(cfg.get("covariates")) or []
            if not met_cols:
                raise click.BadParameter("--covariates is required with --method jepa")
            absent = [c for c in [value_col, *met_cols] if c not in df.columns]
            if absent:
                raise click.BadParameter(f"missing column(s) in {input.name}: {', '.join(absent)}")
            work = df.copy()
            if date_col in work.columns:
                work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
                work = work.loc[work[date_col].notna()].set_index(date_col).sort_index()
            elif isinstance(work.index, pd.DatetimeIndex):
                work = work.sort_index()
            else:
                raise click.UsageError(
                    f"no {date_col!r} column and the index is not datetime; pass --date-col"
                )
            # The latent model reads one row per timestamp; a gap-collapsed
            # index treats adjacent valid rows as consecutive, like Qt's branch.
            work = work[[value_col, *met_cols]].dropna()
            patch_length = 6  # LatentJEPA's default
            if len(work) < 6 * patch_length:
                raise click.UsageError(
                    "the latent model needs at least six "
                    f"{patch_length}-row patches ({6 * patch_length} rows); the record has "
                    f"{len(work):,} after dropna"
                )
            from ..world_model import LatentJEPA, detect_jepa_events

            model = LatentJEPA(seed=_cfg_int(cfg, "seed", 7_654_321))
            model.fit(work, [value_col], met_cols)
            scores = model.anomaly_scores(work)
            threshold = _cfg_float(cfg, "k", 3.0)
            out = detect_jepa_events(
                work,
                [value_col],
                met_cols,
                threshold=threshold,
                min_length=min_length,
                jepa=model,
            )
            # The strip is written beside the table from the same fit, so the
            # app draws the scores the episodes were found on instead of
            # refitting JEPA in the bridge.
            score_path = Path(cfg["out_path"]).with_name(Path(cfg["out_path"]).stem + "_scores.csv")
            _save_table(
                pd.DataFrame(
                    {
                        "date": pd.to_datetime(scores.index),
                        "score": scores.to_numpy(dtype=float),
                        "threshold": float(threshold),
                    }
                ),
                score_path,
            )
        else:
            if cfg.get("model_path"):
                raise click.BadParameter("--model-path is only supported with --method chronos")
            if cfg.get("adaptive"):
                raise click.BadParameter("--adaptive is only supported with --method chronos")
            work = df.copy()
            if date_col in work.columns:
                work = (
                    work.set_index(pd.to_datetime(work[date_col]))
                    .drop(columns=[date_col])
                    .sort_index()
                )
            elif not isinstance(work.index, pd.DatetimeIndex):
                raise click.UsageError(
                    f"no {date_col!r} column and the index is not datetime; pass --date-col"
                )
            if value_col not in work.columns:
                raise click.UsageError(f"missing required column: {value_col!r}")
            out = detect_events(
                work,
                value_col=value_col,
                method=method,
                k=_cfg_float(cfg, "k", 3.0),
                min_length=min_length,
                seed=_cfg_int(cfg, "seed", 7_654_321),
            )
        _save_table(out, Path(cfg["out_path"]))
        click.echo(f"[events] detected {len(out):,} event(s) ({method}) → {cfg['out_path']}")

    # ---- feature engineering ----
    @cli.command("met-features")
    @click.argument("input", type=click.Path(exists=True, path_type=Path))
    @click.option(
        "--include-memory",
        is_flag=True,
        help="Add causal first-order ODE residence integrals (needs a dated record).",
    )
    @click.option(
        "--include-stability",
        is_flag=True,
        help="Add nocturnal stability & degree-hour proxies (cooling rate, DTR, shear proxy, HDD/CDD).",
    )
    @click.option(
        "--upper-temp",
        "upper_temp_col",
        default=None,
        help="Upper-level temperature column for dtheta/dz and Ri_b.",
    )
    @click.option("--upper-height-m", "upper_height_m", type=float, default=100.0)
    @click.option("--upper-pressure-hpa", "upper_pressure_hpa", type=float, default=None)
    @click.option("--surface-pressure-hpa", "surface_pressure_hpa", type=float, default=1013.25)
    @click.option(
        "--net-lw", "net_lw_col", default=None, help="Surface net longwave radiation column."
    )
    @click.option(
        "--friction-velocity",
        "friction_velocity_col",
        default=None,
        help="Friction velocity u* column.",
    )
    @click.option("--heating-base", "heating_base_c", type=float, default=18.0)
    @click.option("--cooling-base", "cooling_base_c", type=float, default=24.0)
    @click.option(
        "--group-col",
        default=None,
        help="Panel unit column (e.g. site) so the memory/stability state resets per unit.",
    )
    @click.option("--residence-tau-hours", type=float, default=12.0)
    @click.option("--temp-unit", type=click.Choice(["auto", "C", "K"]), default="auto")
    @click.option("--out", "out_path", type=click.Path(path_type=Path), required=True)
    def met_features_cmd(
        input: Path,
        include_memory: bool,
        include_stability: bool,
        upper_temp_col: str | None,
        upper_height_m: float,
        upper_pressure_hpa: float | None,
        surface_pressure_hpa: float,
        net_lw_col: str | None,
        friction_velocity_col: str | None,
        heating_base_c: float,
        cooling_base_c: float,
        group_col: str | None,
        residence_tau_hours: float,
        temp_unit: str,
        out_path: Path,
    ) -> None:
        """Add meteorological physics features (ventilation, VPD, wind, ODE memory, stability proxies).

        Whichever columns the table's meteorology supports are added without
        touching the inputs; with ``--include-memory`` or ``--include-stability``
        the causal integrals are accumulated per ``--group-col`` unit when one is given.
        """
        from .. import add_met_physics_features

        df = _load_table(input)
        out = add_met_physics_features(
            df,
            upper_temp_col=upper_temp_col,
            upper_height_m=upper_height_m,
            upper_pressure_hpa=upper_pressure_hpa,
            surface_pressure_hpa=surface_pressure_hpa,
            net_lw_col=net_lw_col,
            friction_velocity_col=friction_velocity_col,
            include_memory=include_memory,
            include_stability=include_stability,
            heating_base_c=heating_base_c,
            cooling_base_c=cooling_base_c,
            group_col=group_col,
            residence_tau_hours=residence_tau_hours,
            temp_unit=temp_unit,
        )
        added = [c for c in out.columns if c not in df.columns]
        _save_table(out, out_path)
        click.echo(
            f"[met-features] added {len(added)} column(s)"
            + (f": {', '.join(added)}" if added else "")
            + f" → {out_path}"
        )

    # ---- world-model (separable latent de-weathering) ----
    @cli.command("world-model")
    @click.argument("input", type=click.Path(exists=True, path_type=Path))
    @click.option(
        "--target",
        "targets",
        required=False,
        help="Target column(s), comma-separated — the species to de-weather.",
    )
    @click.option(
        "--met",
        "met_vars",
        required=False,
        help="Meteorological column(s) the model conditions on, comma-separated.",
    )
    @click.option(
        "--met-head",
        "met_head",
        type=click.Choice(["gam", "linear", "poly", "tree"]),
        default=None,
        help="Meteorological action head (default gam: monotone quantile splines).",
    )
    @click.option(
        "--model-backend",
        "wm_backend",
        type=click.Choice(["separable", "torch"]),
        default=None,
        help="'separable' (NumPy, the default) or 'torch' (differentiable).",
    )
    @click.option("--n-samples", "n_samples", type=int, default=None)
    @click.option(
        "--method",
        "wm_method",
        type=click.Choice(["auto", "exact", "mc"]),
        default=None,
        help="Normalisation method: 'auto' (exact analytical when supported, default), 'exact', or 'mc'.",
    )
    @click.option(
        "--met-interactions",
        "met_interactions",
        is_flag=True,
        default=None,
        help="Augment meteorological features with physics interactions (u/v, ws*blh, temp*ssrd).",
    )
    @click.option(
        "--background",
        "background",
        default=None,
        help=(
            "Explicit additive background C_bg subtracted before the latent box-model warp: "
            "'auto', 'quantile', a non-negative float, or a JSON per-species mapping."
        ),
    )
    @click.option(
        "--bg-quantile",
        "bg_quantile",
        type=float,
        default=None,
        help="Lower quantile used when --background=quantile or auto (default 0.05).",
    )
    @click.option("--unpaired", is_flag=True, default=None, help="Skip the paired/ratio pairing.")
    @click.option("--seed", type=int, default=None)
    @click.option("--out", "out_path", type=click.Path(path_type=Path), required=True)
    @click.option(
        "--summary",
        "summary_path",
        type=click.Path(path_type=Path),
        default=None,
        help="Write the fit's separability certificate and settings as JSON.",
    )
    @click.option(
        "--model-out",
        "model_out",
        type=click.Path(path_type=Path),
        default=None,
        help="Save the fitted model for `world-rollout` (separable GAM/linear/poly heads only).",
    )
    @click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path))
    def world_model_cmd(input: Path, **opts: Any) -> None:
        """Fit the separable latent world model and de-weather each species.

        Unlike ``do-all`` the fit is in a latent space with an explicit
        meteorological action, and more than one target can be fitted at once
        (the model tests whether the mixing step commutes with the weather
        warp). Writes one block of ``<species>_observed`` / ``_normalised`` /
        ``_factual`` columns; the JSON summary carries ``separability_gain``,
        which can be negative — check it before reading a trend from the
        output.
        """
        from ..world_model import WorldModelConfig, fit_world_model

        cfg = _merge_cli_over_yaml(_load_yaml(opts.pop("config_path", None)), opts)
        targets = _split_csv(_require_option(cfg, "targets", "--target")) or []
        met_vars = _split_csv(_require_option(cfg, "met_vars", "--met")) or []
        if not targets:
            raise click.UsageError("--target must name at least one column")
        if not met_vars:
            raise click.UsageError("--met must name at least one column")

        df = _load_table(input)
        wm_method = str(cfg.get("wm_method") or "auto")
        met_interactions = bool(cfg.get("met_interactions"))

        def _parse_background_spec(raw: Any) -> float | str | dict[str, Any] | None:
            if raw is None:
                return None
            if isinstance(raw, dict):
                return raw
            if isinstance(raw, (int, float)):
                return float(raw)
            text = str(raw).strip()
            if not text or text.lower() in ("none", "off"):
                return None
            if text.lower() in ("auto", "quantile"):
                return text.lower()
            if text.startswith("{"):
                parsed = json.loads(text)
                if not isinstance(parsed, dict):
                    raise click.UsageError(
                        "--background JSON must be a mapping of species to float/'quantile'/'auto'."
                    )
                return parsed
            try:
                return float(text)
            except ValueError as exc:
                raise click.UsageError(
                    "--background must be 'auto', 'quantile', a number, or a JSON mapping."
                ) from exc

        bg_spec = _parse_background_spec(cfg.get("background"))
        bg_quantile = _cfg_float(cfg, "bg_quantile", 0.05)
        config = WorldModelConfig(
            met_head=str(cfg.get("met_head") or "gam"),
            backend=str(cfg.get("wm_backend") or "separable"),
            met_interactions=met_interactions,
            background=bg_spec,
            bg_quantile=bg_quantile,
            seed=_cfg_int(cfg, "seed", 7_654_321),
        )
        model = fit_world_model(df, targets, met_vars, config=config)
        res = model.normalise(
            df,
            n_samples=_cfg_int(cfg, "n_samples", 100),
            paired=not bool(cfg.get("unpaired")),
            seed=_cfg_int(cfg, "seed", 7_654_321),
            method=wm_method,
        )
        out = res.df.rename_axis("date").reset_index()
        _save_table(out, Path(cfg["out_path"]))

        model_path: str | None = None
        if cfg.get("model_out"):
            model_path = str(model.save(Path(cfg["model_out"])))

        gain = {k: float(v) for k, v in res.separability_gain.items()}
        summary: dict[str, Any] = {
            "species": list(res.species),
            "met_vars": met_vars,
            "rows": int(len(res.df)),
            "met_head": config.met_head,
            "backend": config.backend,
            "method": wm_method,
            "met_interactions": met_interactions,
            "background": config.background,
            "bg_quantile": float(config.bg_quantile),
            "n_samples": _cfg_int(cfg, "n_samples", 100),
            "paired": not bool(cfg.get("unpaired")),
            "separability_gain": gain,
        }
        bg_arr = getattr(model, "_bg_offset", None)
        if bg_arr is not None and len(bg_arr) == len(res.species):
            summary["bg_offset"] = {sp: float(b) for sp, b in zip(res.species, bg_arr, strict=True)}
        if model_path is not None:
            summary["model_path"] = model_path
        if cfg.get("summary_path"):
            path = Path(cfg["summary_path"])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        click.echo(
            f"[world-model] {len(res.species)} species × {len(res.df):,} rows → "
            f"{cfg['out_path']}"
            + f"; rho_lb_reduction {gain.get('rho_lb_reduction', float('nan')):+.3f}"
            + (f"; model -> {model_path}" if model_path is not None else "")
        )

    # ---- world-rollout (a what-if window on a saved world model) ----
    @cli.command("world-rollout")
    @click.argument("input", type=click.Path(exists=True, path_type=Path))
    @click.option(
        "--model",
        "model_path",
        required=True,
        type=click.Path(exists=True, path_type=Path),
        help="Model archive saved by `world-model --model-out`.",
    )
    @click.option("--start", required=True, help="First timestamp of the rollout window.")
    @click.option("--end", required=True, help="Last timestamp of the rollout window.")
    @click.option(
        "--scenario",
        "scenario_path",
        type=click.Path(exists=True, path_type=Path),
        default=None,
        help="CSV of counterfactual weather: a date column plus the model's met variables.",
    )
    @click.option(
        "--shift",
        "shifts",
        multiple=True,
        metavar="COL=+VAL|*VAL",
        help="Meteorological shift applied over the window; repeat for more columns.",
    )
    @click.option(
        "--disturbance-scale",
        "disturbance_scale",
        type=float,
        default=None,
        help="1 keeps the fitted disturbance (actual == counterfactual); 0 removes it.",
    )
    @click.option(
        "--species-scale",
        "species_scales",
        multiple=True,
        metavar="SPECIES=FACTOR",
        help="Multiply one species' weather-only level; repeat for more species.",
    )
    @click.option("--no-ar-carryover", "no_ar_carryover", is_flag=True, default=False)
    @click.option("--n-boot", "n_boot", type=int, default=None)
    @click.option("--block-hours", "block_hours", type=int, default=None)
    @click.option("--seed", type=int, default=None)
    @click.option("--out", "out_path", type=click.Path(path_type=Path), required=True)
    @click.option(
        "--summary",
        "summary_path",
        type=click.Path(path_type=Path),
        default=None,
        help="Write the rollout's metrics and separability certificate as JSON.",
    )
    @click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path))
    def world_rollout_cmd(input: Path, **opts: Any) -> None:
        """Roll a fitted world model over one window as a what-if counterfactual.

        The weather enters through the model's learnt action head: freeze the
        fitted disturbance (``--disturbance-scale 1``) and the counterfactual
        equals the record; remove it (``0``) and the window shows what the
        weather alone would have produced. ``--shift`` changes one
        meteorological variable over the window (``ws=*1.2`` dilutes, add
        ``temp=+2``), ``--scenario`` supplies a whole counterfactual weather
        table, and ``--species-scale`` perturbs a precursor's level without
        touching the weather. The forecast error compounds without draws, so
        read a multi-step window as a trajectory, not a forecast.
        """
        import pandas as pd

        from ..world_model.latent_wm import SeparableWorldModel

        cfg = _merge_cli_over_yaml(_load_yaml(opts.pop("config_path", None)), opts)

        def entries(key: str) -> list[str]:
            raw = cfg.get(key)
            if raw is None:
                return []
            if isinstance(raw, str):
                raw = [raw]
            return [part.strip() for item in raw for part in str(item).split(",") if part.strip()]

        def parse_shift(entry: str) -> tuple[str, float | tuple[str, float]]:
            if "=" not in entry:
                raise click.UsageError(f"--shift expects COL=+VAL or COL=*VAL, got {entry!r}")
            col, rhs = (part.strip() for part in entry.split("=", 1))
            if not col or not rhs:
                raise click.UsageError(f"--shift expects COL=+VAL or COL=*VAL, got {entry!r}")
            if rhs[0] == "*":
                return col, ("*", float(rhs[1:] if len(rhs) > 1 else "nan"))
            if rhs[0] == "+":
                return col, ("+", float(rhs[1:] if len(rhs) > 1 else "nan"))
            return col, float(rhs)

        shifts = dict(parse_shift(entry) for entry in entries("shifts"))
        species_scale: dict[str, float] = {}
        for entry in entries("species_scales"):
            if "=" not in entry:
                raise click.UsageError(f"--species-scale expects SPECIES=FACTOR, got {entry!r}")
            species, factor = (part.strip() for part in entry.split("=", 1))
            species_scale[species] = float(factor)

        df = _load_table(input)
        model = SeparableWorldModel.load(Path(cfg["model_path"]))
        scenario = None
        if cfg.get("scenario_path"):
            scenario = _load_table(Path(cfg["scenario_path"]))
            if not isinstance(scenario.index, pd.DatetimeIndex):
                date_col = "date" if "date" in scenario.columns else scenario.columns[0]
                scenario = scenario.set_index(pd.to_datetime(scenario[date_col]))
        rollout = model.counterfactual_rollout(
            df,
            start=str(cfg["start"]),
            end=str(cfg["end"]),
            weather_scenario=scenario,
            met_shifts=shifts or None,
            disturbance_scale=_cfg_float(cfg, "disturbance_scale", 1.0),
            species_scale=species_scale or None,
            ar_carryover=not bool(cfg.get("no_ar_carryover")),
            n_boot=_cfg_int(cfg, "n_boot", 0),
            block_hours=_cfg_int(cfg, "block_hours", 24),
            seed=None if cfg.get("seed") is None else int(cfg["seed"]),
        )
        wide = rollout.actual.rename(columns=lambda column: f"{column}_actual")
        for species in rollout.species:
            wide[f"{species}_counterfactual"] = rollout.counterfactual[species]
            wide[f"{species}_difference"] = rollout.difference[species]
            if rollout.counterfactual_p10 is not None and rollout.counterfactual_p90 is not None:
                wide[f"{species}_p10"] = rollout.counterfactual_p10[species]
                wide[f"{species}_p90"] = rollout.counterfactual_p90[species]
        _save_table(wide.rename_axis("date").reset_index(), Path(cfg["out_path"]))

        metrics = rollout.summary_metrics
        certificate = {
            key: (bool(value) if isinstance(value, bool) else float(value))
            for key, value in rollout.separability_certificate.items()
        }
        summary = {
            "species": list(rollout.species),
            "start": pd.Timestamp(rollout.start).isoformat(),
            "end": pd.Timestamp(rollout.end).isoformat(),
            "n_steps": int(metrics["n_steps"]),
            "disturbance_scale": _cfg_float(cfg, "disturbance_scale", 1.0),
            "met_shifts": {
                col: list(spec) if isinstance(spec, tuple) else spec for col, spec in shifts.items()
            },
            "species_scale": species_scale,
            "ar_carryover": not bool(cfg.get("no_ar_carryover")),
            "n_boot": _cfg_int(cfg, "n_boot", 0),
            "block_hours": _cfg_int(cfg, "block_hours", 24),
            "seed": None if cfg.get("seed") is None else int(cfg["seed"]),
            "summary_metrics": metrics,
            "separability_certificate": certificate,
        }
        if cfg.get("summary_path"):
            path = Path(cfg["summary_path"])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        click.echo(
            f"[world-rollout] {len(rollout.species)} species × {int(metrics['n_steps'])} steps → "
            f"{cfg['out_path']}"
            f"; {metrics['primary_species']} mean diff={metrics['mean_diff']:+.3f}"
            f" ({metrics['pct_change']:+.1f} %)"
        )

    # ---- trend ----
    @cli.command("trend")
    @click.argument("input", type=click.Path(exists=True, path_type=Path))
    @click.option("--value-col", "--target", "value_col", required=False, help="Series column.")
    @click.option("--date-col", "date_col", default=None, help="Timestamp column. Default: date.")
    @click.option("--seasonal-period", "seasonal_period", type=int, default=None)
    @click.option("--block-length", "block_length", type=int, default=None)
    @click.option("--n-bootstrap", "n_bootstrap", type=int, default=None)
    @click.option(
        "--estimator",
        type=click.Choice(["ols", "theil-sen"]),
        default=None,
        help="Replicate estimator for the bootstrap. Default: ols (Theil-Sen is slower).",
    )
    @click.option(
        "--bootstrap-scheme",
        "bootstrap_scheme",
        type=click.Choice(["moving", "residual"]),
        default=None,
        help="Resample blocks of the values (moving) or of the fitted trend's residuals.",
    )
    @click.option(
        "--aggregate",
        type=click.Choice(["none", "monthly"]),
        default=None,
        help="Aggregate the series to monthly means before testing.",
    )
    @click.option("--seed", type=int, default=None)
    @click.option("--out", "out_path", type=click.Path(path_type=Path), required=True)
    @click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path))
    def trend_cmd(input: Path, **opts: Any) -> None:
        """Trend test and honest interval for one series (``nm.trend``)."""
        from .. import trend

        cfg = _merge_cli_over_yaml(_load_yaml(opts.pop("config_path", None)), opts)
        value_col = _require_option(cfg, "value_col", "--value-col")
        df = _load_table(input)
        date_col = cfg.get("date_col") or "date"
        work = df.copy()
        if date_col in work.columns:
            work = work.set_index(pd.to_datetime(work[date_col])).drop(columns=[date_col])
        elif not isinstance(work.index, pd.DatetimeIndex):
            raise click.UsageError(
                f"no {date_col!r} column and the index is not datetime; pass --date-col"
            )
        if value_col == "long-term" and value_col not in work.columns:
            # The emission decomposition's separated long-term component
            # (date_unix + emi_base), as the GUI's Trend (long-term) box reads it.
            from .. import long_term_series

            missing = [c for c in ("date_unix", "emi_base") if c not in work.columns]
            if missing:
                raise click.UsageError(
                    "--value-col long-term needs the emission decomposition's "
                    f"{' and '.join(missing)} column(s)"
                )
            series = long_term_series(work).sort_index()
        else:
            if value_col not in work.columns:
                raise click.UsageError(f"missing required column: {value_col!r}")
            series = pd.to_numeric(work[value_col], errors="coerce").sort_index()
        if (cfg.get("aggregate") or "none") == "monthly":
            if not isinstance(series.index, pd.DatetimeIndex):
                raise click.UsageError("--aggregate monthly needs a datetime index")
            series = series.resample("ME").mean().dropna()
        kwargs: dict[str, Any] = {
            "name": value_col,
            "n_bootstrap": _cfg_int(cfg, "n_bootstrap", 1000),
            "seed": _cfg_int(cfg, "seed", 7_654_321),
            "replicate_estimator": cfg.get("estimator") or "ols",
            "bootstrap_scheme": cfg.get("bootstrap_scheme") or "moving",
        }
        if cfg.get("seasonal_period") is not None:
            kwargs["seasonal_period"] = int(cfg["seasonal_period"])
        if cfg.get("block_length") is not None:
            kwargs["block_length"] = int(cfg["block_length"])
        result = trend(series, **kwargs)
        _save_table(result.summary(), Path(cfg["out_path"]))
        click.echo(f"[trend] {result!s} → {cfg['out_path']}")

    @cli.command("trend-breaks")
    @click.argument("input", type=click.Path(exists=True, path_type=Path))
    @click.option("--value-col", "--target", "value_col", required=False, help="Series column.")
    @click.option("--date-col", "date_col", default=None, help="Timestamp column. Default: date.")
    @click.option("--max-segments", "max_segments", type=int, default=None)
    @click.option("--n-bootstrap", "n_bootstrap", type=int, default=None)
    @click.option("--alpha", type=float, default=None)
    @click.option("--seed", type=int, default=None)
    @click.option("--out", "out_path", type=click.Path(path_type=Path), required=True)
    @click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path))
    def trend_breaks_cmd(input: Path, **opts: Any) -> None:
        """Segmented (piecewise) trend: where the record changes regime, if it does."""
        from .. import detect_trend_breaks

        cfg = _merge_cli_over_yaml(_load_yaml(opts.pop("config_path", None)), opts)
        value_col = _require_option(cfg, "value_col", "--value-col")
        df = _load_table(input)
        date_col = cfg.get("date_col") or "date"
        work = df.copy()
        if date_col in work.columns:
            work = work.set_index(pd.to_datetime(work[date_col])).drop(columns=[date_col])
        elif not isinstance(work.index, pd.DatetimeIndex):
            raise click.UsageError(
                f"no {date_col!r} column and the index is not datetime; pass --date-col"
            )
        if value_col == "long-term" and value_col not in work.columns:
            # The emission decomposition's separated long-term component
            # (date_unix + emi_base), as the GUI's Trend (long-term) box reads it.
            from .. import long_term_series

            missing = [c for c in ("date_unix", "emi_base") if c not in work.columns]
            if missing:
                raise click.UsageError(
                    "--value-col long-term needs the emission decomposition's "
                    f"{' and '.join(missing)} column(s)"
                )
            series = long_term_series(work).sort_index()
        else:
            if value_col not in work.columns:
                raise click.UsageError(f"missing required column: {value_col!r}")
            series = pd.to_numeric(work[value_col], errors="coerce").sort_index()
        result = detect_trend_breaks(
            series,
            name=value_col,
            max_segments=_cfg_int(cfg, "max_segments", 2),
            n_bootstrap=_cfg_int(cfg, "n_bootstrap", 500),
            seed=_cfg_int(cfg, "seed", 7_654_321),
            alpha=_cfg_float(cfg, "alpha", 0.05),
        )
        _save_table(result.summary(), Path(cfg["out_path"]))
        click.echo(f"[trend-breaks] {result!s} → {cfg['out_path']}")

    @cli.command("diagnose")
    @click.argument("input", type=click.Path(exists=True, path_type=Path))
    @click.option(
        "--met",
        "met_path",
        type=click.Path(exists=True, path_type=Path),
        default=None,
        help="Table carrying the meteorological columns (default: the input table).",
    )
    @click.option(
        "--met-vars",
        "met_vars",
        default=None,
        help="Comma-separated meteorological columns; inferred from --met when omitted.",
    )
    @click.option("--normalised-col", "normalised_col", default=None)
    @click.option("--observed-col", "observed_col", default=None)
    @click.option(
        "--model",
        "model_path",
        type=click.Path(exists=True, path_type=Path),
        default=None,
        help="Run archive holding the fitted model, for the factual baseline.",
    )
    @click.option("--no-nonlinear", "no_nonlinear", is_flag=True, default=None)
    @click.option(
        "--no-audit-mediation",
        "no_audit_mediation",
        is_flag=True,
        default=None,
        help="Skip the integrated Trap 1 thermal mediation audit (T -> E -> Y).",
    )
    @click.option(
        "--no-audit-eiv",
        "no_audit_eiv",
        is_flag=True,
        default=None,
        help="Skip the integrated Trap 3 diurnal well-mixed layer BLH EIV audit.",
    )
    @click.option(
        "--temp-col",
        "temp_col",
        default=None,
        help="Explicit temperature column for the integrated thermal mediation audit.",
    )
    @click.option("--seed", type=int, default=None)
    @click.option(
        "--out",
        "out_path",
        type=click.Path(path_type=Path),
        required=True,
        help="Where to write the separability report (text).",
    )
    @click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path))
    def diagnose_cmd(input: Path, **opts: Any) -> None:
        """Can the normalised series' counterfactual be trusted?"""
        from .. import diagnose_normalisation, load_run
        from ..agent.readings import separability_report

        cfg = _merge_cli_over_yaml(_load_yaml(opts.pop("config_path", None)), opts)
        df_norm = _load_table(input)
        df_met = _load_table(Path(cfg["met_path"])) if cfg.get("met_path") else df_norm
        met_cols = _split_csv(cfg.get("met_vars")) or None
        model = load_run(Path(cfg["model_path"])).model if cfg.get("model_path") else None
        diag = diagnose_normalisation(
            df_norm,
            df_met,
            met_cols=met_cols,
            normalised_col=cfg.get("normalised_col") or "normalised",
            observed_col=cfg.get("observed_col") or "observed",
            model=model,
            nonlinear_wrf=not bool(cfg.get("no_nonlinear")),
            audit_mediation=not bool(cfg.get("no_audit_mediation")),
            audit_eiv=not bool(cfg.get("no_audit_eiv")),
            temp_col=cfg.get("temp_col") or None,
            seed=_cfg_int(cfg, "seed", 7_654_321),
        )
        Path(cfg["out_path"]).write_text(separability_report(diag) + "\n", encoding="utf-8")
        click.echo(f"[diagnose] → {cfg['out_path']}")

    # ---- rolling ----
    @cli.command("rolling")
    @click.argument("input", type=click.Path(exists=True, path_type=Path))
    @click.option("--target", required=False, help="Target column.")
    @click.option("--covariates", required=False, help="Comma-separated covariates.")
    @click.option("--resample-vars", "resample_vars", default=None, help="Comma-separated.")
    @click.option("--window-days", "window_days", type=int, default=None)
    @click.option("--step-days", "step_days", type=int, default=None)
    @click.option("--n-samples", "n_samples", type=int, default=None)
    @click.option("--backend", default=None)
    @click.option("--coresh", "n_cores", type=int, default=None)
    @click.option("--seed", type=int, default=None)
    @click.option("--out", "out_path", type=click.Path(path_type=Path), required=True)
    @click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path))
    def rolling_cmd(input: Path, **opts: Any) -> None:
        """Rolling-window normalisation (``nm.rolling``)."""
        from .. import rolling

        cfg = _merge_cli_over_yaml(_load_yaml(opts.pop("config_path", None)), opts)
        target = _require_option(cfg, "target", "--target")
        covariates = _split_csv(_require_option(cfg, "covariates", "--covariates")) or []
        df = _load_table(input)
        frame = rolling(
            df,
            target=target,
            covariates=covariates,
            backend=cfg.get("backend") or "lightgbm",
            variables_resample=_split_csv(cfg.get("resample_vars")),
            window_days=_cfg_int(cfg, "window_days", 14),
            rolling_every=_cfg_int(cfg, "step_days", 7),
            n_samples=_cfg_int(cfg, "n_samples", 300),
            n_cores=cfg.get("n_cores"),
            seed=_cfg_int(cfg, "seed", 7_654_321),
        )
        _save_table(frame.reset_index(), Path(cfg["out_path"]))
        click.echo(f"[rolling] wrote {cfg['out_path']}")

    # ---- pdp and uncertainty, from a run archive ----
    @cli.command("pdp")
    @click.argument("run", type=click.Path(exists=True, path_type=Path))
    @click.option("--vars", "var_list", default=None, help="Comma-separated variables.")
    @click.option(
        "--kind",
        type=click.Choice(["pdp", "ale"]),
        default=None,
        help="pdp: partial dependence; ale: accumulated local effects, which evaluate "
        "correlated covariates on-manifold instead of extrapolating.",
    )
    @click.option("--grid-points", "grid_points", type=int, default=None)
    @click.option("--bins", type=int, default=None, help="ALE quantile bins. Default: 20.")
    @click.option("--out", "out_path", type=click.Path(path_type=Path), required=True)
    def pdp_cmd(run: Path, **opts: Any) -> None:
        """Partial dependence or ALE of a run archive's model (``nm.pdp``/``nm.ale``)."""
        from .. import ale, pdp
        from ..utils.provenance import load_run

        kind = opts.get("kind") or "pdp"
        loaded = load_run(run)
        if loaded.model is None or loaded.df_prep is None:
            raise click.UsageError("this run archive holds no model and prepared table")
        variables = _split_csv(opts.get("var_list")) or []
        variables = [v for v in variables if v in loaded.df_prep.columns]
        if kind == "ale":
            frame = ale(
                loaded.df_prep,
                loaded.model,
                var_list=variables or None,
                n_bins=int(opts["bins"]) if opts.get("bins") is not None else 20,
            )
        else:
            frame = pdp(
                loaded.df_prep,
                loaded.model,
                var_list=variables or None,
                grid_points=opts.get("grid_points") or 50,
            )
        _save_table(frame, Path(opts["out_path"]))
        click.echo(f"[{kind}] wrote {opts['out_path']}")

    # ---- Chronos in-context dependence and attention ----
    @cli.command("chronos-pdp")
    @click.argument("input", type=click.Path(exists=True, path_type=Path))
    @click.option("--target", help="Target column.")
    @click.option(
        "--met-vars",
        "met_vars",
        default=None,
        help="Comma-separated known-future covariates the forecast sees.",
    )
    @click.option("--date-col", "date_col", default=None)
    @click.option(
        "--vars",
        "var_list",
        default=None,
        help="Comma-separated variables to move; empty moves every numeric covariate.",
    )
    @click.option("--grid-points", "grid_points", type=int, default=None)
    @click.option("--n-anchors", "n_anchors", type=int, default=None)
    @click.option(
        "--quantile-range",
        "quantile_range",
        default=None,
        help="LO,HI quantiles of each grid. Default: 0.01,0.99.",
    )
    @click.option("--horizon", type=int, default=None)
    @click.option(
        "--quantiles",
        default=None,
        help="LO,MID,HI quantiles of the envelope. Default: 0.1,0.5,0.9.",
    )
    @click.option(
        "--past-only",
        "past_only",
        default=None,
        help="Comma-separated covariates the forecast does not see.",
    )
    @click.option("--device", default=None)
    @click.option(
        "--model-path",
        "model_path",
        type=click.Path(exists=True, path_type=Path),
        default=None,
        help="Saved Chronos checkpoint or LoRA adapter directory.",
    )
    @click.option("--context-length", "context_length", type=int, default=None)
    @click.option("--prediction-length", "prediction_length", type=int, default=None)
    @click.option("--out", "out_path", type=click.Path(path_type=Path), required=True)
    @click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path))
    def chronos_pdp_cmd(input: Path, **opts: Any) -> None:
        """Future-only in-context partial dependence (``nm.chronos_pdp``).

        Holds the historical context fixed, intervenes on one known-future
        covariate across its grid, and averages the forecast median over
        evenly spaced origins -- the model's own response, with no fitted
        surrogate in between.
        """
        from .. import chronos_pdp

        cfg = _merge_cli_over_yaml(_load_yaml(opts.pop("config_path", None)), opts)
        target = _require_option(cfg, "target", "--target")
        met = _split_csv(cfg.get("met_vars")) or []
        df = _load_table(input)
        date_col = cfg.get("date_col") or "date"
        df_reg = _prepare_chronos_frame(df, date_col, [target, *met], "chronos-pdp")
        est = _load_chronos_estimator(cfg, met, "chronos-pdp")
        qr = _split_csv(cfg.get("quantile_range")) or ["0.01", "0.99"]
        if len(qr) != 2:
            raise click.UsageError("--quantile-range needs two values LO,HI")
        qs = _split_csv(cfg.get("quantiles")) or ["0.1", "0.5", "0.9"]
        if len(qs) != 3:
            raise click.UsageError("--quantiles needs three values LO,MID,HI")
        frame = chronos_pdp(
            est,
            df_reg,
            target,
            var_list=_split_csv(cfg.get("var_list")) or None,
            grid_points=_cfg_int(cfg, "grid_points", 25),
            quantile_range=(float(qr[0]), float(qr[1])),
            n_anchors=_cfg_int(cfg, "n_anchors", 8),
            horizon=int(cfg["horizon"]) if cfg.get("horizon") is not None else None,
            quantiles=tuple(float(value) for value in qs),
            past_only_covariates=_split_csv(cfg.get("past_only")) or None,
        )
        _save_table(frame, Path(cfg["out_path"]))
        variables = frame["variable"].nunique() if not frame.empty else 0
        click.echo(
            f"[chronos-pdp] {variables} variable(s), {len(frame)} grid points -> {cfg['out_path']}"
        )

    def _attention_layers(value: Any) -> str | int | list[int]:
        if value is None or str(value).strip().lower() in {"", "all"}:
            return "all"
        text = str(value).strip()
        if "," in text:
            return [int(part) for part in text.split(",") if part.strip()]
        return int(text)

    @cli.command("chronos-attention")
    @click.argument("input", type=click.Path(exists=True, path_type=Path))
    @click.option("--target", help="Target column.")
    @click.option(
        "--anchor",
        default=None,
        help="Forecast origin timestamp; empty takes the last horizon-th row.",
    )
    @click.option(
        "--met-vars",
        "met_vars",
        default=None,
        help="Comma-separated known-future covariates the forecast sees.",
    )
    @click.option("--date-col", "date_col", default=None)
    @click.option("--horizon", type=int, default=None)
    @click.option(
        "--past-only",
        "past_only",
        default=None,
        help="Comma-separated covariates the forecast does not see.",
    )
    @click.option(
        "--layers",
        default=None,
        help="'all', one transformer layer index, or comma-separated indices.",
    )
    @click.option("--device", default=None)
    @click.option(
        "--model-name",
        "model_name",
        default=None,
        help="Chronos checkpoint; attention needs a Chronos-2 checkpoint "
        "(default amazon/chronos-2).",
    )
    @click.option(
        "--model-path",
        "model_path",
        type=click.Path(exists=True, path_type=Path),
        default=None,
        help="Saved Chronos checkpoint or LoRA adapter directory.",
    )
    @click.option("--context-length", "context_length", type=int, default=None)
    @click.option("--prediction-length", "prediction_length", type=int, default=None)
    @click.option(
        "--out",
        "out_path",
        type=click.Path(path_type=Path, file_okay=False),
        required=True,
        help="Output folder for the group table, time table and summary.",
    )
    @click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path))
    def chronos_attention_cmd(input: Path, **opts: Any) -> None:
        """White-box group and temporal attention weights (``nm.chronos_attention_attribution``).

        One forward pass with ``output_attentions=True``: how strongly the
        target's forecast patches attend across variables (self, past-only and
        known-future covariates) and across historical context patches.
        """
        import json

        from .. import chronos_attention_attribution
        from ..foundation import FINETUNE_MODEL

        cfg = _merge_cli_over_yaml(_load_yaml(opts.pop("config_path", None)), opts)
        target = _require_option(cfg, "target", "--target")
        met = _split_csv(cfg.get("met_vars")) or []
        df = _load_table(input)
        date_col = cfg.get("date_col") or "date"
        df_reg = _prepare_chronos_frame(df, date_col, [target, *met], "chronos-attention")
        est = _load_chronos_estimator(cfg, met, "chronos-attention", default_model=FINETUNE_MODEL)
        horizon = int(cfg["horizon"]) if cfg.get("horizon") is not None else None
        anchor = cfg.get("anchor")
        if not anchor:
            h = max(1, min(int(horizon or est.prediction_length), len(df_reg) - 1))
            anchor = str(df_reg.index[-h])
        result = chronos_attention_attribution(
            est,
            df_reg,
            target,
            anchor,
            horizon=horizon,
            covariates=met or None,
            past_only_covariates=_split_csv(cfg.get("past_only")) or None,
            layers=_attention_layers(cfg.get("layers")),
        )
        out_dir = Path(cfg["out_path"])
        out_dir.mkdir(parents=True, exist_ok=True)
        group_path = out_dir / "attention_groups.csv"
        time_path = out_dir / "attention_time.csv"
        summary_path = out_dir / "attention_summary.json"
        result["group_weights"].to_csv(group_path, index=False)
        result["time_weights"].to_csv(time_path, index=False)
        target_share = float(result["target_self_share"])
        covariate_share = float(result["covariate_share"])
        n_layers = int(result["n_layers"])
        context_patches = int(result["num_context_patches"])
        output_patches = int(result["num_output_patches"])
        summary = {
            "target_self_share": target_share,
            "covariate_share": covariate_share,
            "n_layers": n_layers,
            "layers": list(result["layers"]),
            "num_context_patches": context_patches,
            "num_output_patches": output_patches,
            "anchor": str(anchor),
            "horizon": horizon,
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        click.echo(
            f"[chronos-attention] self={100 * target_share:.1f} % "
            f"covariates={100 * covariate_share:.1f} %, "
            f"{n_layers} layers, patches "
            f"{context_patches}/{output_patches} -> {out_dir}"
        )

    # ---- site embeddings and their diagnostics ----
    def _k_bounds(value: Any, default: tuple[int, int]) -> tuple[int, int]:
        """The group counts to score, from ``LO,HI`` (inclusive) or a YAML pair."""
        if value is None or (isinstance(value, str) and not value.strip()):
            return default
        if isinstance(value, (list, tuple)):
            parts = [str(part) for part in value]
        else:
            parts = _split_csv(value) or []
        if len(parts) != 2:
            raise click.UsageError("--k-range needs two values LO,HI (inclusive)")
        lo, hi = int(parts[0]), int(parts[1])
        if lo < 2 or hi < lo:
            raise click.UsageError("--k-range needs 2 <= LO <= HI")
        return lo, hi

    def _first_stamp_column(df: pd.DataFrame) -> str | None:
        """The column a long table keeps its timestamps in, by the usual names."""
        names = {"date", "time", "datetime", "timestamp"}
        return next((str(c) for c in df.columns if str(c).lower() in names), None)

    def _site_groups(df: pd.DataFrame, site_col: str, group_col: str) -> dict[str, str]:
        """One group label per site, refusing an ambiguous column.

        ``groups`` colours the diagnostic figure; a site that carries two
        labels would be drawn in the wrong place under either one, so the
        column is read strictly rather than collapsed.
        """
        for name in (site_col, group_col):
            if name not in df.columns:
                raise click.UsageError(f"no column {name!r} in the table")
        labels: dict[str, str] = {}
        for site, frame in df.groupby(site_col, dropna=False):
            values = sorted({str(value) for value in frame[group_col].dropna().unique()})
            if not values:
                raise click.UsageError(f"site {site!r} has no {group_col!r} label")
            if len(values) > 1:
                raise click.UsageError(
                    f"site {site!r} carries several {group_col!r} labels: {values}"
                )
            labels[str(site)] = values[0]
        return labels

    @cli.command("embed-sites")
    @click.argument("input", type=click.Path(exists=True, path_type=Path))
    @click.option(
        "--site-col", "site_col", default=None, help="Site identifier column. Default: ID."
    )
    @click.option("--value-col", "value_col", default=None, help="Series to embed. Default: value.")
    @click.option("--date-col", "date_col", default=None)
    @click.option(
        "--context-length",
        "context_length",
        type=int,
        default=None,
        help="Context window in points; 0 or omitted takes min(2048, the record).",
    )
    @click.option("--batch-size", "batch_size", type=int, default=None)
    @click.option(
        "--min-coverage",
        "min_coverage",
        type=float,
        default=None,
        help="Minimum observed fraction of the context. Default: 0.1.",
    )
    @click.option("--device", default=None)
    @click.option(
        "--group-col",
        "group_col",
        default=None,
        help="Optional column carrying one grouping label per site (colours the figure).",
    )
    @click.option(
        "--k-range",
        "k_range",
        default=None,
        help="LO,HI group counts to score, inclusive. Default: 2,11.",
    )
    @click.option("--metric", default=None, help="Silhouette distance. Default: euclidean.")
    @click.option(
        "--projection",
        default=None,
        help="'pca' (no extra dependency) or 'umap'. Default: pca.",
    )
    @click.option("--components", "components", type=int, default=None)
    @click.option("--seed", type=int, default=None)
    @click.option(
        "--figure",
        "figure_path",
        type=click.Path(path_type=Path),
        default=None,
        help="Optional diagnostic figure (projection and silhouette curve).",
    )
    @click.option(
        "--out",
        "out_path",
        type=click.Path(path_type=Path, file_okay=False),
        required=True,
        help="Output folder for the vectors, projection, curve and summary.",
    )
    @click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path))
    def embed_sites_cmd(input: Path, **opts: Any) -> None:
        """Embed every site's dynamics and read how separated they are.

        ``nm.embed_multisite`` gives one Chronos vector per site; the
        silhouette curve (``nm.silhouette_curve``) scores separation against
        the number of groups, and the projection (``nm.embedding_projection``)
        lays the sites out for the eye. Neither recommends a grouping: the
        curve is a reading, and the memberships are discarded before scoring.
        """
        import numpy as np

        from .. import embed_multisite, embedding_projection, silhouette_curve

        cfg = _merge_cli_over_yaml(_load_yaml(opts.pop("config_path", None)), opts)
        site_col = str(cfg.get("site_col") or "ID")
        value_col = str(cfg.get("value_col") or "value")
        df = _load_table(input)
        date_col = str(cfg.get("date_col") or "date")
        for name in (site_col, value_col):
            if name not in df.columns:
                raise click.UsageError(f"no column {name!r} in {input}")
        if date_col not in df.columns:
            date_col = _first_stamp_column(df) or ""
        if not date_col:
            raise click.UsageError(f"no timestamp column in {input}; pass --date-col")
        stamps = pd.to_datetime(df[date_col], errors="coerce").dropna()
        points = int(stamps.nunique())
        context = cfg.get("context_length")
        context_length = min(2048, points) if context in (None, 0, "0", "") else int(context)
        batch_size = _cfg_int(cfg, "batch_size", 32)
        coverage = cfg.get("min_coverage")
        min_coverage = 0.1 if coverage is None else float(coverage)
        groups: list[str] | None = None
        group_col = str(cfg.get("group_col") or "").strip()
        group_of: dict[str, str] = {}
        if group_col:
            group_of = _site_groups(df, site_col, group_col)
        vectors = embed_multisite(
            df,
            site_col,
            value_col,
            date_col=date_col,
            context_length=context_length,
            batch_size=batch_size,
            device=cfg.get("device") or None,
            min_coverage=min_coverage,
        )
        if len(vectors) < 2:
            raise click.UsageError(
                f"embedding needs at least two sites; {input} has {len(vectors)}"
            )
        sites = [str(site) for site in vectors]
        if group_of:
            groups = [group_of[site] for site in sites]
        lo, hi = _k_bounds(cfg.get("k_range"), (2, 11))
        metric = str(cfg.get("metric") or "euclidean")
        method = str(cfg.get("projection") or "pca")
        components = _cfg_int(cfg, "components", 2)
        seed = _cfg_int(cfg, "seed", 0)
        curve = silhouette_curve(vectors, k_range=range(lo, hi + 1), metric=metric, seed=seed)
        projected = np.asarray(
            embedding_projection(vectors, method=method, n_components=components, seed=seed),
            dtype=float,
        )
        matrix = np.vstack([np.asarray(vector, dtype=float) for vector in vectors.values()])
        out_dir = Path(cfg["out_path"])
        out_dir.mkdir(parents=True, exist_ok=True)
        vectors_path = out_dir / "embedding_vectors.csv"
        projection_path = out_dir / "embedding_projection.csv"
        silhouette_path = out_dir / "silhouette_curve.csv"
        summary_path = out_dir / "embedding_summary.json"
        frame = pd.DataFrame(matrix, columns=[f"dim_{i}" for i in range(matrix.shape[1])])
        frame.insert(0, "site", sites)
        if groups is not None:
            frame.insert(1, "group", groups)
        frame.to_csv(vectors_path, index=False)
        layout = pd.DataFrame(
            projected, columns=[f"component_{i + 1}" for i in range(projected.shape[1])]
        )
        layout.insert(0, "site", sites)
        if groups is not None:
            layout.insert(1, "group", groups)
        layout.to_csv(projection_path, index=False)
        curve.to_csv(silhouette_path, index=False)
        summary = {
            "sites": len(sites),
            "dims": int(matrix.shape[1]),
            "context_length": context_length,
            "batch_size": batch_size,
            "min_coverage": min_coverage,
            "k_range": [lo, hi],
            "metric": metric,
            "projection": method,
            "components": components,
            "seed": seed,
            "groups": sorted(set(groups)) if groups is not None else [],
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if cfg.get("figure_path"):
            import matplotlib
            import matplotlib.pyplot as plt

            matplotlib.use("Agg", force=True)

            from .. import plot_embedding_diagnostics

            drawn = plot_embedding_diagnostics(
                vectors,
                method=method,
                k_range=range(lo, hi + 1),
                metric=metric,
                seed=seed,
                groups=groups,
            )
            figure_out = Path(cfg["figure_path"])
            figure_out.parent.mkdir(parents=True, exist_ok=True)
            drawn.savefig(figure_out, dpi=150, bbox_inches="tight")
            plt.close(drawn)
        click.echo(
            f"[embed-sites] {len(sites)} sites x {matrix.shape[1]} dims, "
            f"context {context_length}, K {lo}-{hi} -> {out_dir}"
        )

    @cli.command("uncertainty")
    @click.argument("run", type=click.Path(exists=True, path_type=Path))
    @click.option("--covariates", default=None, help="Comma-separated; read from the run.")
    @click.option("--n-models", "n_models", type=int, default=None)
    @click.option("--n-samples", "n_samples", type=int, default=None)
    @click.option("--seed", type=int, default=None)
    @click.option("--out", "out_path", type=click.Path(path_type=Path), required=True)
    def uncertainty_cmd(run: Path, **opts: Any) -> None:
        """Weather against model-form uncertainty of a run archive (``nm.decompose_uncertainty``)."""
        from .. import decompose_uncertainty
        from ..utils.provenance import load_run

        loaded = load_run(run)
        if loaded.df_prep is None:
            raise click.UsageError("this run archive holds no prepared table")
        from ..world_model.latent_wm import SeparableWorldModel

        if isinstance(loaded.model, SeparableWorldModel):
            # The ensemble below is of tree models. Run on a world model's archive
            # it would report the spread of a model nobody had fitted.
            raise click.UsageError(
                "uncertainty trains an ensemble of tree models, and this run holds a "
                "world model; train a lightgbm or flaml model for it"
            )
        config = dict(loaded.metadata.get("config") or {})
        raw = opts.get("covariates") or config.get("covariates") or []
        covariates = [c.strip() for c in raw.split(",")] if isinstance(raw, str) else list(raw)
        if not covariates:
            raise click.UsageError("the run records no covariates; pass --covariates")
        target = "value" if "value" in loaded.df_prep.columns else "observed"
        result = decompose_uncertainty(
            loaded.df_prep,
            target,
            covariates=covariates,
            n_models=opts.get("n_models") or 10,
            n_samples=opts.get("n_samples") or 300,
            seed=opts.get("seed") or 7_654_321,
        )
        _save_table(result.summary(), Path(opts["out_path"]))
        click.echo(f"[uncertainty] wrote {opts['out_path']}")

    # ---- scm ----
    @cli.command("scm")
    @click.argument("input", type=click.Path(exists=True, path_type=Path))
    @click.option("--treated", required=False, help="Treated unit identifier.")
    @click.option("--donors", help="Comma-separated donor pool. If omitted, all non-treated units.")
    @click.option("--cutoff", required=False, help="Cutoff date (YYYY-MM-DD).")
    @click.option("--date-col", "date_col", default=None)
    @click.option("--unit-col", "unit_col", default=None)
    @click.option("--outcome-col", "outcome_col", default=None)
    @click.option(
        "--backend",
        "scm_backend",
        type=click.Choice(
            [
                "scm",
                "mlscm",
                "abadie",
                "did",
                "mcnnm",
                "robust",
                "ascm",
                "sdid",
                "deweathered",
                "transport",
                "jepa",
                "bayes",
                "chronos",
            ]
        ),
        default=None,
    )
    @click.option(
        "--covariates",
        help="Comma-separated covariates (deweathered/transport/jepa backends).",
    )
    @click.option(
        "--resample-vars",
        "resample_vars",
        help="Comma-separated meteorological variables to marginalise over "
        "(deweathered backend; defaults to covariates).",
    )
    @click.option(
        "--deweather-method",
        "deweather_method",
        type=click.Choice(["dml", "crossfit", "standard"]),
        default=None,
        help="Stage-1 deweathering engine for --backend deweathered.",
    )
    @click.option(
        "--spillover-exposure",
        "spillover_exposure",
        default=None,
        help="Column carrying the donor transport exposure F_j(t) for --backend transport.",
    )
    @click.option(
        "--model-path",
        "model_path",
        type=click.Path(exists=True, path_type=Path),
        default=None,
        help="Saved Chronos checkpoint/LoRA path (only with --backend chronos).",
    )
    @click.option(
        "--ml-backend",
        "ml_backend",
        type=click.Choice(["flaml", "lightgbm"]),
        default=None,
        help="AutoML backend for --backend mlscm (default flaml).",
    )
    @click.option(
        "--model-config",
        "model_config",
        default=None,
        help="AutoML settings as a JSON object (only with --backend mlscm).",
    )
    @click.option(
        "--draws",
        type=int,
        default=None,
        help="Posterior draws per chain for --backend bayes (default 1000).",
    )
    @click.option("--out", "out_path", type=click.Path(path_type=Path), required=True)
    @click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path))
    def scm_cmd(input: Path, **opts: Any) -> None:
        from .. import run_scm

        cfg = _merge_cli_over_yaml(_load_yaml(opts.pop("config_path", None)), opts)
        treated = _require_option(cfg, "treated", "--treated")
        cutoff = _require_option(cfg, "cutoff", "--cutoff")
        df = _load_table(input)
        scm_backend = cfg.get("scm_backend") or "scm"
        scm_kwargs: dict[str, Any] = {}
        if scm_backend == "deweathered":
            scm_kwargs["covariates"] = _split_csv(cfg.get("covariates"))
            scm_kwargs["variables_resample"] = _split_csv(cfg.get("resample_vars"))
            if cfg.get("deweather_method"):
                scm_kwargs["deweather_method"] = cfg["deweather_method"]
        elif scm_backend == "transport":
            if not cfg.get("spillover_exposure"):
                raise click.BadParameter(
                    "--spillover-exposure is required with --backend transport"
                )
            scm_kwargs["spillover_exposure"] = cfg["spillover_exposure"]
        elif scm_backend == "jepa":
            met_cols = _split_csv(cfg.get("covariates"))
            if not met_cols:
                raise click.BadParameter("--covariates is required with --backend jepa")
            # jepa_scm silently keeps only met names present in the panel, so
            # a typo would run a raw-outcome SCM without saying so.
            absent = [c for c in met_cols if c not in df.columns]
            if absent:
                raise click.BadParameter(f"--covariates not in {input.name}: {', '.join(absent)}")
            scm_kwargs["met_cols"] = met_cols
        if scm_backend == "bayes":
            if cfg.get("draws") is not None:
                scm_kwargs["draws"] = int(cfg["draws"])
        elif cfg.get("draws") is not None:
            raise click.BadParameter("--draws is only supported with --backend bayes")
        if cfg.get("model_path"):
            if scm_backend != "chronos":
                raise click.BadParameter("--model-path is only supported with --backend chronos")
            scm_kwargs["model_config"] = {"model_path": str(cfg["model_path"])}
        if scm_backend == "mlscm":
            # The AutoML dials belong to mlscm's build_model call; run_scm pops
            # ``backend`` for mlscm and forwards ``model_config`` unchanged.
            if cfg.get("ml_backend"):
                scm_kwargs["backend"] = cfg["ml_backend"]
            config = _parse_model_config(cfg.get("model_config"))
            if config is not None:
                scm_kwargs["model_config"] = config
        elif cfg.get("ml_backend") or cfg.get("model_config") is not None:
            raise click.BadParameter(
                "--ml-backend/--model-config are only supported with --backend mlscm"
            )

        out = run_scm(
            df=df,
            date_col=cfg.get("date_col") or "date",
            unit_col=cfg.get("unit_col") or "ID",
            outcome_col=cfg.get("outcome_col") or "value",
            treated_unit=treated,
            cutoff_date=cutoff,
            donors=_split_csv(cfg.get("donors")),
            scm_backend=scm_backend,
            **scm_kwargs,
        )
        diag = out.attrs.get("mcmc_diagnostics") if scm_backend == "bayes" else None
        _save_table(out.reset_index(), Path(cfg["out_path"]))
        if diag:
            # The fit's own convergence check: quote it, so a poorly mixing
            # chain is visible before its bands are believed.
            click.echo(
                "[scm] bayes: max r_hat={:.3f}, divergences={:d}, converged={}".format(
                    float(diag.get("max_r_hat", float("nan"))),
                    int(diag.get("n_divergences", 0)),
                    bool(diag.get("converged", False)),
                )
            )
        click.echo(f"[scm] wrote {cfg['out_path']}")

    # ---- select-donors ----
    @cli.command("select-donors")
    @click.argument("input", type=click.Path(exists=True, path_type=Path))
    @click.option("--treated", required=False, help="Treated unit identifier.")
    @click.option("--cutoff", required=False, help="Cutoff date (YYYY-MM-DD).")
    @click.option(
        "--method",
        "donor_method",
        type=click.Choice(["embedding", "jepa"]),
        default=None,
        help="embedding ranks by Chronos embeddings of the pre-period; "
        "jepa ranks by deweathered JEPA latent dynamics and needs --met-vars.",
    )
    @click.option(
        "--met-vars",
        "met_vars",
        default=None,
        help="Comma-separated meteorological columns for --method jepa.",
    )
    @click.option("--donors", help="Comma-separated candidate donor pool.")
    @click.option("--date-col", "date_col", default=None)
    @click.option("--unit-col", "unit_col", default=None)
    @click.option("--outcome-col", "outcome_col", default=None)
    @click.option("--device", default=None, help="Torch device for --method embedding.")
    @click.option("--out", "out_path", type=click.Path(path_type=Path), required=True)
    @click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path))
    def select_donors_cmd(input: Path, **opts: Any) -> None:
        """Rank every unit's resemblance to the treated one, before the cutoff."""
        cfg = _merge_cli_over_yaml(_load_yaml(opts.pop("config_path", None)), opts)
        treated = _require_option(cfg, "treated", "--treated")
        cutoff = _require_option(cfg, "cutoff", "--cutoff")
        method = cfg.get("donor_method") or "embedding"
        df = _load_table(input)
        date_col = cfg.get("date_col") or "date"
        unit_col = cfg.get("unit_col") or "ID"
        outcome_col = cfg.get("outcome_col") or "value"
        if method == "jepa":
            from .. import jepa_select_donors

            met_cols = _split_csv(cfg.get("met_vars"))
            if not met_cols:
                raise click.BadParameter("--met-vars is required with --method jepa")
            absent = [c for c in met_cols if c not in df.columns]
            if absent:
                raise click.BadParameter(f"--met-vars not in {input.name}: {', '.join(absent)}")
            table = jepa_select_donors(
                df,
                date_col=date_col,
                unit_col=unit_col,
                outcome_col=outcome_col,
                met_cols=met_cols,
                treated_unit=treated,
                cutoff_date=cutoff,
                donors=_split_csv(cfg.get("donors")),
            )
        else:
            from ..gui._chronos import donor_similarity

            table = donor_similarity(
                df,
                date_col,
                unit_col,
                outcome_col,
                treated,
                cutoff,
                device=cfg.get("device"),
            )
        _save_table(table, Path(cfg["out_path"]))
        click.echo(f"[select-donors] {len(table)} units ranked -> {cfg['out_path']}")

    # ---- scm-donut ----
    @cli.command("scm-donut")
    @click.argument("input", type=click.Path(exists=True, path_type=Path))
    @click.option("--treated", required=False, help="Treated unit identifier.")
    @click.option("--cutoff", required=False, help="Cutoff date (YYYY-MM-DD).")
    @click.option("--donors", help="Comma-separated donor pool. If omitted, all non-treated units.")
    @click.option("--date-col", "date_col", default=None)
    @click.option("--unit-col", "unit_col", default=None)
    @click.option("--outcome-col", "outcome_col", default=None)
    @click.option(
        "--backend",
        "scm_backend",
        type=click.Choice(["scm", "ascm", "sdid", "mlscm", "abadie", "did", "mcnnm", "robust"]),
        default=None,
        help="Estimator refitted at each radius (the classic family; default ascm).",
    )
    @click.option(
        "--radii",
        default=None,
        help="Comma-separated exclusion radii in km (default 0,25,50,100; 0 keeps the full pool).",
    )
    @click.option("--lat-col", "lat_col", default=None, help="Latitude column (default lat).")
    @click.option("--lon-col", "lon_col", default=None, help="Longitude column (default lon).")
    @click.option("--min-donors", "min_donors", type=int, default=None)
    @click.option("--out", "out_path", type=click.Path(path_type=Path), required=True)
    @click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path))
    def scm_donut_cmd(input: Path, **opts: Any) -> None:
        """Refit the estimator after excluding donors inside growing radii."""
        cfg = _merge_cli_over_yaml(_load_yaml(opts.pop("config_path", None)), opts)
        treated = _require_option(cfg, "treated", "--treated")
        cutoff = _require_option(cfg, "cutoff", "--cutoff")
        df = _load_table(input)
        radii = [float(x) for x in str(cfg.get("radii") or "").split(",") if x.strip()] or [
            0.0,
            25.0,
            50.0,
            100.0,
        ]
        from .. import donut_hole_sensitivity

        table = donut_hole_sensitivity(
            df,
            date_col=cfg.get("date_col") or "date",
            unit_col=cfg.get("unit_col") or "ID",
            outcome_col=cfg.get("outcome_col") or "value",
            treated_unit=treated,
            cutoff_date=cutoff,
            donors=_split_csv(cfg.get("donors")),
            lat_col=cfg.get("lat_col") or "lat",
            lon_col=cfg.get("lon_col") or "lon",
            radii_km=radii,
            min_donors=int(cfg.get("min_donors") or 3),
            scm_backend=cfg.get("scm_backend") or "ascm",
        )
        _save_table(table, Path(cfg["out_path"]))
        click.echo(f"[scm-donut] {len(table)} specifications -> {cfg['out_path']}")

    # ---- honest-did ----
    @cli.command("honest-did")
    @click.argument("input", type=click.Path(exists=True, path_type=Path))
    @click.option("--cutoff", required=True, help="Treatment cutoff date (YYYY-MM-DD).")
    @click.option("--date-col", "date_col", default=None)
    @click.option(
        "--method",
        type=click.Choice(["relative_magnitude", "level_magnitude", "smoothness"]),
        default=None,
        help="Restriction class on post-period trend violations (default relative_magnitude).",
    )
    @click.option("--m-grid", "m_grid", default=None, help="Comma-separated M values.")
    @click.option("--ci-level", "ci_level", type=float, default=None)
    @click.option("--se", type=float, default=None, help="Override the HAC standard error.")
    @click.option("--maxlags", type=int, default=None)
    @click.option("--horizon", type=int, default=None)
    @click.option("--out", "out_path", type=click.Path(path_type=Path), required=True)
    @click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path))
    def honest_did_cmd(input: Path, **opts: Any) -> None:
        """Rambachan-Roth sensitivity bounds on a fitted effect path.

        INPUT is the synthetic-control result ``normet scm`` writes (date,
        observed, synthetic); the output holds one row per departure
        magnitude M with the identified set and the robust interval.
        """
        import math

        from ..causal import honest_did_bounds

        cfg = _merge_cli_over_yaml(_load_yaml(opts.pop("config_path", None)), opts)
        df = _load_table(input)
        date_col = cfg.get("date_col") or "date"
        if date_col not in df.columns:
            raise click.UsageError(f"the table has no {date_col!r} column")
        df = df.assign(**{date_col: pd.to_datetime(df[date_col], errors="coerce")})
        df = df.loc[df[date_col].notna()].set_index(date_col).sort_index()
        grid = None
        if cfg.get("m_grid") is not None:
            grid = [float(x) for x in str(cfg["m_grid"]).split(",") if x.strip()]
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

        def m_text(value: float) -> str:
            return "inf" if math.isinf(value) else f"{value:.3g}"

        click.echo(
            f"[honest-did] {res.method}: ATT={res.att:+.3f}, "
            f"breakdown M (CI)={m_text(res.breakdown_m)}, "
            f"(identified set)={m_text(res.breakdown_m_id)} -> {cfg['out_path']}"
        )

    # ---- scm-staggered ----
    @cli.command("scm-staggered")
    @click.argument("input", type=click.Path(exists=True, path_type=Path))
    @click.option("--treated", required=True, help="Comma-separated treated units.")
    @click.option(
        "--cutoffs",
        required=True,
        help="Cutoffs as 'A=2020-01-01,B=2021-03-01', or dates in the units' order.",
    )
    @click.option("--donors", help="Comma-separated donor pool (default: every non-treated unit).")
    @click.option("--date-col", "date_col", default=None)
    @click.option("--unit-col", "unit_col", default=None)
    @click.option("--outcome-col", "outcome_col", default=None)
    @click.option(
        "--backend",
        "scm_backend",
        type=click.Choice(
            [
                "scm",
                "ascm",
                "sdid",
                "mlscm",
                "abadie",
                "did",
                "mcnnm",
                "robust",
                "deweathered",
                "transport",
                "jepa",
                "bayes",
                "chronos",
            ]
        ),
        default=None,
        help="Engine fitted in every slot (default scm).",
    )
    @click.option("--post-agg", "post_agg", type=click.Choice(["mean", "sum"]), default=None)
    @click.option(
        "--include-not-yet-treated",
        "include_not_yet_treated",
        is_flag=True,
        default=False,
        help="Admit later-treated units as donors while they are still untreated.",
    )
    @click.option("--horizon", type=int, default=None)
    @click.option("--max-permutations", "max_permutations", type=int, default=None)
    @click.option("--seed", type=int, default=None)
    @click.option("--cores", "n_cores", type=int, default=None)
    @click.option("--met-vars", "met_vars", default=None, help="jepa covariates.")
    @click.option("--ml-backend", "ml_backend", default=None)
    @click.option("--events-out", "events_out", type=click.Path(path_type=Path), default=None)
    @click.option("--out", "out_path", type=click.Path(path_type=Path), required=True)
    @click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path))
    def scm_staggered_cmd(input: Path, **opts: Any) -> None:
        """Fit a staggered design: treated units with their own cutoffs.

        Every treated unit gets its own synthetic-control fit; the summary
        carries the unit rows plus the pooled mean/median, and the cross-unit
        permutation event study is written with ``--events-out``.
        """
        from ..causal import run_scm_staggered

        cfg = _merge_cli_over_yaml(_load_yaml(opts.pop("config_path", None)), opts)
        treated = _split_csv(cfg.get("treated"))
        if not treated:
            raise click.UsageError("--treated names the staggered treated units")
        entries = _split_csv(cfg.get("cutoffs"))
        if not entries:
            raise click.UsageError("--cutoffs names each treated unit's cutoff")
        if all("=" in entry for entry in entries):
            cutoff_dates: list[str] | dict[str, str] = {
                entry.split("=", 1)[0].strip(): entry.split("=", 1)[1].strip() for entry in entries
            }
        else:
            cutoff_dates = entries
        backend = cfg.get("scm_backend") or "scm"
        kwargs: dict[str, Any] = {}
        if backend == "jepa":
            met_cols = _split_csv(cfg.get("met_vars"))
            if not met_cols:
                raise click.UsageError("--backend jepa needs --met-vars")
            kwargs["met_cols"] = met_cols
        if backend == "mlscm" and cfg.get("ml_backend"):
            kwargs["backend"] = cfg["ml_backend"]
        df = _load_table(input)
        summary = run_scm_staggered(
            df,
            treated_units=treated,
            cutoff_dates=cutoff_dates,
            date_col=cfg.get("date_col") or "date",
            unit_col=cfg.get("unit_col") or "ID",
            outcome_col=cfg.get("outcome_col") or "value",
            donors=_split_csv(cfg.get("donors")),
            scm_backend=backend,
            post_agg=cfg.get("post_agg") or "mean",
            include_not_yet_treated=bool(cfg.get("include_not_yet_treated")),
            horizon=None if cfg.get("horizon") is None else int(cfg["horizon"]),
            max_permutations=int(cfg.get("max_permutations") or 2000),
            random_state=(int(cfg["seed"]) if cfg.get("seed") is not None else 7_654_321),
            n_cores=None if cfg.get("n_cores") is None else int(cfg["n_cores"]),
            **kwargs,
        )
        _save_table(summary, Path(cfg["out_path"]))
        events = summary.attrs.get("event_study")
        if cfg.get("events_out") and isinstance(events, pd.DataFrame):
            if "event_time" not in events.columns:
                events = events.reset_index()
            _save_table(events, Path(cfg["events_out"]))
        pooled = summary.loc[summary["unit"] == "mean"]
        if pooled.empty:
            click.echo(f"[scm-staggered] {len(treated)} units -> {cfg['out_path']}")
            return
        effect = float(pooled["effect"].iloc[0])
        p_value = float(pooled["p_value"].iloc[0])
        click.echo(
            f"[scm-staggered] {len(treated)} units, pooled effect={effect:+.3f}, "
            f"p={p_value:.3f} -> {cfg['out_path']}"
        )

    # ---- scm-screen ----
    @cli.command("scm-screen")
    @click.argument("input", type=click.Path(exists=True, path_type=Path))
    @click.option("--treated", required=False, help="Treated unit identifier.")
    @click.option("--donors", help="Comma-separated donor pool. If omitted, all non-treated units.")
    @click.option("--date-col", "date_col", default=None)
    @click.option("--unit-col", "unit_col", default=None)
    @click.option("--outcome-col", "outcome_col", default=None)
    @click.option("--lat-col", "lat_col", default=None, help="Latitude column (default lat).")
    @click.option("--lon-col", "lon_col", default=None, help="Longitude column (default lon).")
    @click.option(
        "--min-distance-km",
        "min_distance_km",
        type=float,
        default=None,
        help="Drop donors closer than this (the donut hole).",
    )
    @click.option(
        "--max-distance-km",
        "max_distance_km",
        type=float,
        default=None,
        help="Drop donors farther than this.",
    )
    @click.option(
        "--exclude-sectors",
        "exclude_sectors",
        default=None,
        help="Comma-separated compass sectors to drop, e.g. N,NE.",
    )
    @click.option(
        "--n-sectors", "n_sectors", type=int, default=None, help="Sector count (default 8)."
    )
    @click.option("--out", "out_path", type=click.Path(path_type=Path), required=True)
    @click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path))
    def scm_screen_cmd(input: Path, **opts: Any) -> None:
        """Screen the donor pool for distance and compass-sector overlap."""
        cfg = _merge_cli_over_yaml(_load_yaml(opts.pop("config_path", None)), opts)
        treated = _require_option(cfg, "treated", "--treated")
        df = _load_table(input)
        unit_col = cfg.get("unit_col") or "ID"
        donors = _split_csv(cfg.get("donors"))
        if not donors:
            donors = [
                str(u) for u in sorted(df[unit_col].astype(str).unique()) if str(u) != treated
            ]
        from .. import screen_donors

        result = screen_donors(
            df,
            donors,
            treated,
            unit_col=unit_col,
            lat_col=cfg.get("lat_col") or "lat",
            lon_col=cfg.get("lon_col") or "lon",
            min_distance_km=cfg.get("min_distance_km"),
            max_distance_km=cfg.get("max_distance_km"),
            exclude_sectors=_split_csv(cfg.get("exclude_sectors")) or None,
            n_sectors=int(cfg.get("n_sectors") or 8),
        )
        _save_table(result["summary"].reset_index(), Path(cfg["out_path"]))
        click.echo(
            f"[scm-screen] kept {len(result['kept_donors'])}/{len(donors)} donors -> "
            f"{cfg['out_path']}"
        )
        if result["dropped_donors"]:
            click.echo(
                "[scm-screen] dropped: "
                + ", ".join(
                    f"{d} ({','.join(result['reasons'].get(d, []))})"
                    for d in result["dropped_donors"]
                )
            )

    # ---- prepare-panel ----
    @cli.command("prepare-panel")
    @click.argument("input", type=click.Path(exists=True, path_type=Path))
    @click.option("--treated", required=False, help="Treated unit identifier (always kept).")
    @click.option("--cutoff", required=False, help="Cutoff date (YYYY-MM-DD).")
    @click.option("--date-col", "date_col", default=None)
    @click.option("--unit-col", "unit_col", default=None)
    @click.option("--outcome-col", "outcome_col", default=None)
    @click.option(
        "--min-coverage",
        "min_coverage",
        type=float,
        default=None,
        help="Minimum non-missing fraction per window (default 0.65).",
    )
    @click.option(
        "--date-from", "date_from", default=None, help="Dense grid start (default data min)."
    )
    @click.option("--date-to", "date_to", default=None, help="Dense grid end (default data max).")
    @click.option("--freq", default=None, help="Dense grid frequency (default D).")
    @click.option(
        "--max-donor-ratio",
        "max_donor_ratio",
        type=float,
        default=None,
        help="Warn above donors/pre-period rows (default 0.3).",
    )
    @click.option(
        "--max-gap",
        "max_gap",
        type=int,
        default=None,
        help="Longest interpolated gap in grid steps (default all).",
    )
    @click.option(
        "--no-split-interpolation",
        "no_split_interpolation",
        is_flag=True,
        default=False,
        help="Interpolate across the cutoff instead of per segment.",
    )
    @click.option("--out", "out_path", type=click.Path(path_type=Path), required=True)
    @click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path))
    def prepare_panel_cmd(input: Path, **opts: Any) -> None:
        """Densify a ragged panel for the SCM fit."""
        cfg = _merge_cli_over_yaml(_load_yaml(opts.pop("config_path", None)), opts)
        cutoff = _require_option(cfg, "cutoff", "--cutoff")
        df = _load_table(input)
        unit_col = cfg.get("unit_col") or "ID"
        from .. import prepare_panel

        kwargs: dict[str, Any] = {
            "date_col": cfg.get("date_col") or "date",
            "unit_col": unit_col,
            "outcome_col": cfg.get("outcome_col") or "value",
            "cutoff_date": cutoff,
            "treated_unit": cfg.get("treated") or None,
            "freq": cfg.get("freq") or "D",
            "split_interpolation": not bool(cfg.get("no_split_interpolation")),
        }
        for key in ("min_coverage", "date_from", "date_to", "max_donor_ratio", "max_gap"):
            if cfg.get(key) is not None:
                kwargs[key] = cfg[key]
        panel = prepare_panel(df, **kwargs)
        _save_table(panel, Path(cfg["out_path"]))
        units = int(panel[unit_col].nunique())
        ratio = float(panel.attrs.get("donor_ratio", float("nan")))
        click.echo(
            f"[prepare-panel] {units} units, {len(panel) // max(units, 1)} rows/unit, "
            f"donor_ratio={ratio:.2f} -> {cfg['out_path']}"
        )

    # ---- cv ----
    @cli.command("cv")
    @click.argument("input", type=click.Path(exists=True, path_type=Path))
    @click.option("--target", required=False)
    @click.option("--covariates", required=False, help="Comma-separated predictor columns.")
    @click.option("--n-splits", "n_splits", type=int, default=None)
    @click.option("--gap", type=int, default=None)
    @click.option("--backend", type=backend_choice, default=None)
    @click.option(
        "--model-config",
        "model_config",
        default=None,
        help="Backend settings as a JSON object, as train takes them.",
    )
    @click.option("--seed", type=int, default=None)
    @click.option("--out", "out_path", type=click.Path(path_type=Path), required=True)
    @click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path))
    def cv_cmd(input: Path, **opts: Any) -> None:
        from .. import cv_score, prepare_data

        cfg = _merge_cli_over_yaml(_load_yaml(opts.pop("config_path", None)), opts)
        target = _require_option(cfg, "target", "--target")
        df = _load_table(input)
        feats = _split_csv(cfg.get("covariates")) or []
        df_prep = prepare_data(
            df,
            target=target,
            covariates=feats,
            split_method="ts",
            train_fraction=0.999,  # we only need date sorting + value rename here
        )
        config = _parse_model_config(cfg.get("model_config"))
        seed = cfg.get("seed")
        scores = cv_score(
            df_prep,
            target="value",
            covariates=feats,
            backend=cfg.get("backend") or "flaml",
            n_splits=cfg.get("n_splits") or 5,
            gap=cfg.get("gap") or 0,
            model_config=config,
            seed=7_654_321 if seed is None else int(seed),
            verbose=True,
        )
        _save_table(scores, Path(cfg["out_path"]))
        click.echo(f"[cv] wrote {cfg['out_path']}")

    # ---- report ----
    @cli.command("report")
    @click.argument("run_path", type=click.Path(exists=True, path_type=Path))
    @click.option(
        "--out",
        "out_path",
        type=click.Path(path_type=Path),
        required=True,
        help="Output HTML or Markdown file path (.html or .md).",
    )
    @click.option("--title", default=None, help="Custom report title.")
    @click.option(
        "--extra-image",
        "extra_images",
        multiple=True,
        type=click.Path(exists=True, path_type=Path),
        help="An image file (PNG/JPEG/SVG/GIF/WebP) to embed below the report's "
        "own plot; repeat for several. Figures laid out by `figure` can be "
        "attached this way.",
    )
    @click.option(
        "--lang",
        type=click.Choice(["en", "zh"]),
        default="en",
        show_default=True,
        help="The HTML report's language: its headings, labels and figure (zh: Chinese).",
    )
    def report_cmd(
        run_path: Path,
        out_path: Path,
        title: str | None,
        extra_images: tuple[Path, ...],
        lang: str,
    ) -> None:
        from .. import load_run
        from ..reporting.report import generate_html, report_to_markdown

        run = load_run(run_path)
        out_path = Path(out_path)
        if out_path.suffix.lower() == ".md":
            if extra_images:
                raise click.UsageError("--extra-image embeds in HTML; use an .html output")
            path = report_to_markdown(run, out_path, title=title)
        else:
            path = generate_html(
                run,
                out_path,
                title=title,
                lang=lang,
                extra_images=[str(image) for image in extra_images] or None,
            )
        click.echo(f"[report] wrote {path}")

    # ---- info ----
    @cli.command("info")
    def info_cmd() -> None:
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
                        "numpy": _v("numpy"),
                        "pandas": _v("pandas"),
                        "scipy": _v("scipy"),
                        "scikit-learn": _v("scikit-learn"),
                        "joblib": _v("joblib"),
                        "matplotlib": _v("matplotlib"),
                    },
                    "optional": {
                        "flaml": _v("flaml"),
                        "lightgbm": _v("lightgbm"),
                        "cdsapi": _v("cdsapi"),
                        "dask": _v("dask"),
                        "click": _v("click"),
                        # `normet deweather` and normet.foundation need these two.
                        "chronos-forecasting": _v("chronos-forecasting"),
                        "torch": _v("torch"),
                        "PySide6": _v("PySide6"),
                    },
                    "backends": backend_registry.available,
                },
                indent=2,
            )
        )

    return cli


def main() -> None:  # entry point
    """Run the ``normet`` console-script entry point."""
    cli = _build_cli()
    cli(standalone_mode=True)


if __name__ == "__main__":
    main()
