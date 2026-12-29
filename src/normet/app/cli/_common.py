"""Shared option declarations, configuration parsing and table output."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from ...io.tables import _load_table as _load_table
from ...utils._atomic import atomic_output
from ...utils._lazy import require
from ...utils.logging import get_logger

log = get_logger(__package__)
_CALENDAR = ("date_unix", "day_julian", "weekday", "hour")
_SEED = 7_654_321
_UNSET = object()


def _save_table(
    df: pd.DataFrame,
    path: Path,
    *,
    metadata: dict[str, Any] | None = None,
    manifest_path: Path | None = None,
) -> None:
    from ...utils.provenance import manifest_output

    s = Path(path).suffix.lower()
    if metadata is None:
        output = atomic_output(Path(path))
    else:
        # A portable sidecar must not copy private host, account or file names.
        public = {
            k: v
            for k, v in metadata.items()
            if k
            in (
                "kind",
                "timestamp",
                "dependencies",
                "source_sha256",
                "normet_version",
                "python_version",
                "seed",
                "data_hash",
                "data_shape",
                "prepared_hash",
                "result_shape",
                "normalise_integration",
                "chronos_run_spec",
            )
        }
        public["columns"] = list(df.columns)
        public["settings"] = {
            k: v
            for k, v in metadata.get("config", {}).items()
            if k
            in (
                "engine",
                "tree_backend",
                "integration",
                "climate",
                "backend",
                "method",
                "n_strata",
                "n_anchors",
                "n_samples",
                "paired",
                "cross_fit",
                "embargo",
                "cv_folds",
                "normalise_method",
                "train_fraction",
                "split_method",
                "chronos_mode",
            )
            and v is not None
        }
        public.update(
            {
                k: v
                for k, v in metadata.get("extra", {}).items()
                if k
                in (
                    "resample_rows",
                    "resample_rows_dropped",
                    "resample_hash",
                    "chronos_run_spec",
                    "chronos_backtest",
                )
            }
        )
        sidecar = (
            manifest_path if manifest_path is not None else Path(str(path) + ".provenance.json")
        )
        output = manifest_output(path, sidecar, public)
    with output as p:
        if s in {".csv", ".txt"}:
            df.to_csv(p, index=isinstance(df.index, pd.DatetimeIndex))
        elif s in {".parquet", ".pq"}:
            df.to_parquet(p)
        elif s in {".feather", ".ft"}:
            df.reset_index().to_feather(p)
        else:
            raise ValueError(f"Unsupported output format: {s}")


def _write_text(path: Path, text: str) -> None:
    with atomic_output(path) as tmp:
        tmp.write_text(text, encoding="utf-8")


def _write_json(path: Path, data: Any, *, newline: bool = False) -> None:
    with atomic_output(Path(path)) as p:
        p.write_text(
            json.dumps(data, indent=2, default=str) + ("\n" if newline else ""), encoding="utf-8"
        )


def _read_json_dict(path: Path | None) -> dict[str, Any]:
    if not path or not Path(path).exists():
        return {}
    loaded = json.loads(Path(path).read_text(encoding="utf-8"))
    return loaded if isinstance(loaded, dict) else {}


def _interaction_matrix_paths(summary_path: Path) -> tuple[Path, Path]:
    p = Path(summary_path)
    stem = p.with_suffix("") if p.suffix else p
    return stem.with_name(f"{stem.name}_std_matrix.csv"), stem.with_name(
        f"{stem.name}_mean_matrix.csv"
    )


def _date_indexed_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if isinstance(frame.index, pd.DatetimeIndex):
        drop = [c for c in frame.columns if str(c) in {"date", ""} or str(c).startswith("Unnamed")]
        return frame.drop(columns=drop) if drop else frame
    leftovers = [c for c in frame.columns if str(c).startswith("Unnamed") or str(c) == ""]
    if "date" in frame.columns:
        vals = pd.to_datetime(frame["date"], errors="coerce")
        if vals.notna().all():
            return frame.drop(columns=[*leftovers, "date"]).set_index(pd.DatetimeIndex(vals))
    for col in leftovers:
        vals = pd.to_datetime(frame[col], errors="coerce")
        if vals.notna().all():
            return frame.drop(columns=[col]).set_index(pd.DatetimeIndex(vals))
    return frame


def _write_interaction_matrices(res: Any, summary_path: Path) -> tuple[Path, Path]:
    std_p, mean_p = _interaction_matrix_paths(summary_path)
    for frame, p in ((res.std_matrix, std_p), (res.mean_matrix, mean_p)):
        with atomic_output(p) as tmp:
            frame.rename_axis("feature").to_csv(tmp)
    return std_p, mean_p


def _split_csv(s: Any) -> list[str] | None:
    if not s:
        return None
    items = s.split(",") if isinstance(s, str) else s
    return [str(x).strip() for x in items if str(x).strip()]


def _load_yaml(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    yaml, click = (
        require("yaml", hint="pip install pyyaml"),
        require("click", hint="pip install click"),
    )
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
    if not spec:
        return None
    groups: dict[str, list[str]] = {}
    for part in (p.strip() for p in str(spec).split(";") if p.strip()):
        if "=" not in part:
            raise ValueError(f"group must be name=col1,col2, got {part!r}")
        name, cols = part.split("=", 1)
        members = [c.strip() for c in cols.split(",") if c.strip()]
        if not name.strip() or not members:
            raise ValueError(f"group must name a group and at least one column, got {part!r}")
        groups[name.strip()] = members
    return groups or None


def _single_config(cfg: dict[str, Any]) -> Any:
    from dataclasses import fields

    from ...pipeline.do_all import SingleConfig

    known = {f.name for f in fields(SingleConfig)} - {
        "target",
        "covariates",
        "variables_resample",
        "resample_df",
    }
    given = {k: v for k, v in cfg.items() if k in known and v is not None}
    if cfg.get("tree_backend") is not None and "backend" not in given:
        given["backend"] = cfg["tree_backend"]
    if cfg.get("integration") is not None and "method" not in given:
        given["method"] = cfg["integration"]
    given.update(
        target=cfg.get("target") or "value",
        covariates=_split_csv(cfg.get("covariates")),
        variables_resample=_split_csv(cfg.get("resample_vars"))
        or _split_csv(cfg.get("variables_resample")),
        verbose=True,
    )
    given.setdefault("backend", "lightgbm")
    for name, kind in (("seed", int), ("n_samples", int), ("train_fraction", float)):
        if name in given:
            given[name] = kind(given[name])
    if "n_cores" in given:
        nc = int(given["n_cores"])
        given["n_cores"] = nc if nc > 0 else None
    return SingleConfig(**given)


def _load_pool(
    path: Path, variables: list[str], command: str, *, need_date: bool = False
) -> tuple[pd.DataFrame, int]:
    from ...io.tables import read_table
    from ...utils.prepare import add_date_variables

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
        dated = pool.assign(date=pd.to_datetime(pool["date"], errors="coerce")).dropna(
            subset=["date"]
        )
        cal = add_date_variables(dated)
        pool = dated.assign(**{v: cal[v] for v in derive})
    elif "date" in pool.columns:
        pool = pool.assign(date=pd.to_datetime(pool["date"], errors="coerce"))
    if missing := [v for v in variables if v not in pool.columns]:
        raise click.UsageError(
            f"{path.name} has no column for the resampled variable(s): {', '.join(missing)}"
        )
    complete = pool.dropna(subset=variables).reset_index(drop=True)
    if complete.empty:
        raise click.UsageError(f"{path.name} has no row with every resampled variable present")
    dropped = rows - len(complete)
    click.echo(
        f"[{command}] weather drawn from {path.name}: {len(complete)} rows{f', {dropped} incomplete row(s) left out' if dropped else ''}"
    )
    return complete, dropped


def _pool_record(path: Path, pool: pd.DataFrame, dropped: int) -> dict[str, Any]:
    from ...utils.cache import dataframe_hash

    return {
        "resample_data": str(path),
        "resample_rows": len(pool),
        "resample_rows_dropped": dropped,
        "resample_hash": dataframe_hash(pool),
    }


def _cfg_float(cfg: dict[str, Any], key: str, default: float) -> float:
    return default if (v := cfg.get(key)) is None else float(v)


def _cfg_int(cfg: dict[str, Any], key: str, default: int) -> int:
    return default if (v := cfg.get(key)) is None else int(v)


def _source_alpha(value: Any) -> float | str | list[float]:
    if value is None or str(value).strip().lower() in {"", "auto"}:
        return "auto"
    t = str(value)
    return [float(p) for p in t.split(",") if p.strip()] if "," in t else float(t)


def _finite_or_none(value: float) -> float | None:
    n = float(value)
    return n if math.isfinite(n) else None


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


def _merge_cli_over_yaml(yaml_cfg: Any, cli_args: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(yaml_cfg, dict):
        raise require("click", hint="pip install click").UsageError(
            "--config must hold a YAML mapping"
        )
    return {**yaml_cfg, **{k: v for k, v in cli_args.items() if v is not None}}


def _require_option(cfg: dict[str, Any], key: str, flag: str) -> Any:
    v = cfg.get(key)
    if v is None or (isinstance(v, str) and not v.strip()):
        raise require("click", hint="pip install click").UsageError(f"{flag} is required")
    return v


def _cfg_from_opts(opts: dict[str, Any]) -> dict[str, Any]:
    return _merge_cli_over_yaml(_load_yaml(opts.pop("config_path", None)), opts)


def _load_dated_series(df: pd.DataFrame, value_col: str, date_col: str, click: Any) -> pd.Series:
    work = df.copy()
    if date_col in work.columns:
        work = work.set_index(pd.to_datetime(work[date_col])).drop(columns=[date_col])
    elif not isinstance(work.index, pd.DatetimeIndex):
        raise click.UsageError(
            f"no {date_col!r} column and the index is not datetime; pass --date-col"
        )
    if value_col == "long-term" and value_col not in work.columns:
        from ... import long_term_series

        if miss := [c for c in ("date_unix", "emi_base") if c not in work.columns]:
            raise click.UsageError(
                f"--value-col long-term needs the emission decomposition's {' and '.join(miss)} column(s)"
            )
        return long_term_series(work).sort_index()
    if value_col not in work.columns:
        raise click.UsageError(f"missing required column: {value_col!r}")
    return pd.to_numeric(work[value_col], errors="coerce").sort_index()


def _write_audit_output(res: Any, cfg: dict[str, Any], tag: str, click: Any) -> None:
    out_p = Path(cfg["out_path"])
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if out_p.suffix.lower() == ".json":
        _write_json(out_p, res.to_dict(), newline=True)
    else:
        _write_text(out_p, res.summary() + "\n")
    if cfg.get("json_out"):
        _write_json(Path(cfg["json_out"]), res.to_dict(), newline=True)
    click.echo(f"[{tag}] → {out_p}\n{res.summary()}")


def _save_interaction_outputs(
    res: Any, out_path: Path, interactions_out: Any, tag: str, click: Any
) -> None:
    _save_table(res.decomposition.reset_index(), out_path)
    sp = (
        Path(interactions_out)
        if interactions_out
        else out_path.with_name(f"{out_path.stem}_interactions.csv")
    )
    _save_table(res.summary, sp)
    _write_interaction_matrices(res, sp)
    click.echo(f"[{tag}] wrote {out_path} and interactions {sp}")


OPT_OUT = "--out@out_path!:out"
OPT_OUT_DIR = "--out@out_dir!:out"
OPT_CFG = "--config@config_path~:ex"
OPT_OUT_CFG = f"{OPT_OUT} {OPT_CFG}"
OPT_CHRONOS = "--device --context-length:int --prediction-length:int --model-path:ex"


class CommandBuilder:
    """Build options for one Click group without sharing state across invocations."""

    def __init__(self, click: Any, group: Any) -> None:
        self.click = click
        self.group = group
        self.input_path = click.Path(exists=True, path_type=Path)
        self.output_path = click.Path(path_type=Path)
        self.directory = click.Path(path_type=Path, file_okay=False)
        self.types = {
            "int": int,
            "float": float,
            "ex": self.input_path,
            "out": self.output_path,
            "dir": self.directory,
        }

    def _parse_opt(self, tok: str) -> Any:
        default: Any = _UNSET
        if ":ch=" in tok:
            head, rest = tok.split(":ch=", 1)
            ch_s, default = rest.split("=", 1) if "=" in rest else (rest, None)
            tok = f"{head}:ch:{ch_s}"
        elif "=" in tok:
            tok, default = tok.rsplit("=", 1)
        kind = None
        if ":" in tok:
            tok, kind = tok.split(":", 1)
        req, unset = tok.endswith("!"), tok.endswith("~")
        if req or unset:
            tok = tok[:-1]
        name = None
        if "@" in tok:
            tok, name = tok.split("@", 1)
        flags = tok.split(",")
        args = (*flags, name) if name else tuple(flags)
        kw: dict[str, Any] = {"required": True} if req else {}
        if kind == "flag":
            kw["is_flag"] = True
            if not unset:
                kw["default"] = False if default == "0" else (True if default == "1" else None)
        elif kind == "multi":
            kw["multiple"] = True
        elif kind == "multi_ex":
            kw.update(multiple=True, type=self.input_path)
        elif kind and kind.startswith("ch:"):
            kw["type"] = self.click.Choice(kind[3:].split("|"))
            if not unset and not req:
                kw["default"] = default
        elif kind in self.types:
            kw["type"] = self.types[kind]
            if not unset and not req:
                kw["default"] = self.types[kind](default) if default not in (_UNSET, None) else None
        elif not unset and not req:
            kw["default"] = (
                (default == "1")
                if (default in ("0", "1") and "/" in flags[0])
                else (None if default is _UNSET else default)
            )
        return self.click.option(*args, **kw)

    def _expand(self, items: Any) -> list[Any]:
        out: list[Any] = []
        for it in items:
            if isinstance(it, str):
                out.extend(self._parse_opt(tok) for tok in it.split())
            elif isinstance(it, (list, tuple)):
                out.extend(self._expand(it))
            else:
                out.append(it)
        return out

    def subgroup(self, name: str, help_text: str = "") -> CommandBuilder:
        def _subgroup() -> None:
            pass

        sub = self.group.group(name=name, help=help_text)(_subgroup)
        return CommandBuilder(self.click, sub)

    def command(
        self, name: str, *specs: Any, arg: str | None = "input"
    ) -> Callable[[Callable[..., Any]], Any]:
        def _wrap(fn: Callable[..., Any]) -> Any:
            f: Any = fn
            for d in reversed(self._expand(specs)):
                f = d(f)
            if arg is not None:
                f = self.click.argument(arg, type=self.input_path)(f)
            return self.group.command(name)(f)

        return _wrap
