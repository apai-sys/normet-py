"""Parse and replay saved command-log session scripts."""

from __future__ import annotations

import ast
import os
from typing import Any

from . import _chronos

KNOWN = (
    "build_model",
    "load_estimator",
    "normalise",
    "deweather",
    "decompose",
    "rolling",
    "compute_multiscale",
    "pdp",
    "finetune",
    "trend_call",
    "trend_breaks_call",
    "events_call",
)
RESULTS = {
    "normalised": "normalise",
    "decomposition": "decompose",
    "rolled": "rolling",
    "pd_values": "pdp",
    "trend_result": "trend",
}
_TREND_SERIES = {
    "emi_total": "emission part (emi_total)",
    "long-term": "long-term trend (separated)",
    "met_total": "meteorology part (met_total)",
}
CALENDAR = ("date_unix", "day_julian", "weekday", "hour")


def _value(node: ast.AST) -> Any:
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return None


def read_calls(text: str) -> dict[str, dict[str, Any]]:
    """Extract literal arguments for each known call in *text* (last call per function wins)."""
    out: dict[str, dict[str, Any]] = {}
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Call):
            name = (
                node.func.attr
                if isinstance(node.func, ast.Attribute)
                else getattr(node.func, "id", "")
            )
            if name in KNOWN:
                out[name] = {
                    **{kw.arg: _value(kw.value) for kw in node.keywords if kw.arg},
                    "args": [_value(a) for a in node.args],
                }
    return out


def _copy_keys(
    src: dict[str, Any], dst: dict[str, Any], mapping: tuple[tuple[str, str], ...]
) -> None:
    for k_src, k_dst in mapping:
        if src.get(k_src) is not None:
            dst[k_dst] = src[k_src]


def config_from_calls(calls: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Reconstruct GUI config dictionary from parsed session script calls."""
    c: dict[str, Any] = {}
    if train := calls.get("build_model"):
        args, cfg = train.get("args") or [], train.get("model_config") or {}
        if len(args) > 1 and isinstance(args[1], str):
            c["target"] = args[1]
        c["features"], c["backend"] = (
            [v for v in (train.get("covariates") or []) if v not in CALENDAR],
            train.get("backend", "flaml"),
        )
        _copy_keys(
            train,
            c,
            (
                ("split_method", "split_method"),
                ("train_fraction", "train_fraction"),
                ("seed", "seed"),
            ),
        )
        if "max_iter" in cfg or "time_budget" in cfg:
            c["max_iter"] = cfg.get("max_iter", cfg.get("time_budget"))
        if cfg.get("estimator_list"):
            c["flaml_estimators"] = list(cfg["estimator_list"])
        _copy_keys(
            cfg,
            c,
            (
                ("n_trials", "lgb_trials"),
                ("nrounds", "lgb_rounds"),
                ("early_stopping_rounds", "lgb_early"),
                ("cv_folds", "lgb_cv_folds"),
            ),
        )
    if load := calls.get("load_estimator"):
        args = load.get("args") or []
        if len(args) > 1 and isinstance(args[1], str):
            c["target"] = args[1]
        if len(args) > 2 and isinstance(args[2], list):
            c["features"] = [v for v in args[2] if v not in CALENDAR]
        c["backend"] = _chronos.BACKEND
    if norm := calls.get("normalise"):
        if norm.get("variables_resample"):
            c["norm_vars"] = list(norm["variables_resample"])
        _copy_keys(norm, c, (("n_samples", "norm_samples"),))
        c["norm_quantiles"] = bool(norm.get("return_quantiles"))
    if dec := calls.get("decompose"):
        c["decom_method"] = dec.get("method", "emission")
        _copy_keys(dec, c, (("n_samples", "decom_samples"), ("attribution", "decom_attribution")))
        if isinstance((groups := dec.get("groups")), dict):
            c["decom_groups"] = "; ".join(f"{k}: {', '.join(v)}" for k, v in groups.items())
    if roll := calls.get("rolling"):
        _copy_keys(
            roll,
            c,
            (
                ("window_days", "roll_window"),
                ("rolling_every", "roll_step"),
                ("n_samples", "roll_samples"),
            ),
        )
    if ms := calls.get("compute_multiscale"):
        _copy_keys(
            ms,
            c,
            (
                ("fast_days", "ms_fast"),
                ("meso_days", "ms_meso"),
                ("slow_days", "ms_slow"),
                ("n_samples", "ms_samples"),
            ),
        )
    if (pdp := calls.get("pdp")) and pdp.get("grid_points") is not None:
        c["pdp_grid"] = pdp["grid_points"]
    if tre := calls.get("trend_call"):
        c["tre_segments"], args = 1, tre.get("args") or []
        if len(args) > 1 and isinstance(args[1], str):
            c["trend_series"] = _TREND_SERIES.get(args[1], "observed target")
        _copy_keys(
            tre,
            c,
            (
                ("aggregate", "tre_aggregate"),
                ("bootstrap_scheme", "tre_bootstrap"),
                ("replicate_estimator", "tre_estimator"),
                ("block_length", "tre_block"),
                ("n_bootstrap", "tre_n_bootstrap"),
            ),
        )
    if tb := calls.get("trend_breaks_call"):
        if len(args := tb.get("args") or []) > 1 and isinstance(args[1], str):
            c["trend_series"] = _TREND_SERIES.get(args[1], "observed target")
        _copy_keys(tb, c, (("max_segments", "tre_segments"), ("n_bootstrap", "tre_n_bootstrap")))
    return c


def run_script(text: str, workdir: str | None = None) -> dict[str, Any]:
    """Execute a session script in *workdir* and return its standard result variables."""
    ns: dict[str, Any] = {"__name__": "__normet_session__"}
    here = os.getcwd()
    try:
        if workdir:
            os.chdir(workdir)
        exec(compile(text, "<session script>", "exec"), ns)  # noqa: S102
    finally:
        os.chdir(here)
    return {k: ns[k] for k in ("df", "df_prep", "model", "multiscale", *RESULTS) if k in ns}
