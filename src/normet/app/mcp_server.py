"""normet as an MCP server (``normet-mcp``) over stdio or Streamable HTTP.

Works with both MCP Python SDK 1.x (FastMCP) and 2.x (MCPServer). Files are read
and written under ``$NORMET_MCP_ROOTS`` (home folder by default); jobs live in
``$NORMET_MCP_HOME`` (``~/.normet/mcp`` by default).
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import hmac
import inspect
import os
import sys
from collections.abc import Callable
from typing import Any, get_type_hints

INSTRUCTIONS = """\
normet removes weather effects from air-quality time series (meteorological
normalisation / de-weathering) and estimates intervention effects with synthetic control.

Work in order: inspect data (normet_inspect_data, with target), propose target and
meteorological covariates and wait for confirmation, run normet_start_do_all and poll
normet_job_status, evaluate testing R2/RMSE/FAC2 and normalised series, then decompose
(normet_start_decompose), test trends (normet_trend — quote block-bootstrap corrected p),
audit causal physics (normet_audit_mediation / normet_audit_eiv), or run SCM
(normet_start_scm). Quote numbers strictly as normet tools return them.
"""

WORKFLOW = """\
De-weathering {what} with normet:
1. normet_inspect_data with target; propose covariates with reasons and confirm.
2. normet_start_do_all with confirmed target/covariates; poll normet_job_status.
3. Review testing R2/RMSE/FAC2 and normalised means; draw with normet_figure.
4. Decompose (normet_start_decompose), audit mediation/EIV if needed, test trend (normet_trend).
5. Write report (normet_write_report). Quote numbers only as tools return them.
"""

ASKED_WRONG = (ValueError, LookupError, OSError)

CORE_TOOLS = frozenset(
    {
        "normet_list_examples",
        "normet_inspect_data",
        "normet_start_do_all",
        "normet_start_decompose",
        "normet_start_scm",
        "normet_start_cv",
        "normet_job_status",
        "normet_cancel_job",
        "normet_list_jobs",
        "normet_read_run",
        "normet_read_result",
        "normet_trend",
        "normet_figure",
        "normet_write_report",
    }
)

# Table-driven mapping from Tools method name -> concise MCP description.
_MCP_METHODS: tuple[tuple[str, str], ...] = (
    ("list_examples", "List bundled example tables; pass example=<name> to other tools."),
    (
        "inspect_data",
        "Inspect rows, span, step, missingness, variable roles, and correlations with target.",
    ),
    (
        "start_do_all",
        "Start a job to train a model on covariates and normalise meteorology (standard/dml; "
        "auto/fast/exact/mc). Writes normalised.csv and run.joblib; poll normet_job_status.",
    ),
    (
        "start_decompose",
        "Start a decomposition job ('emission' time scales or 'meteorology' per variable).",
    ),
    (
        "start_deweather",
        "Start a zero-shot Chronos de-weathering job ('icn' or legacy 'deweather').",
    ),
    ("start_scm", "Start a Synthetic Control causal intervention job on a panel dataset."),
    ("start_normalise_ox", "Start photochemical Ox = O3 + NO2 de-weathering."),
    ("start_normalise_regime", "Start precursor-stratified regime de-weathering."),
    (
        "start_normalise_path",
        "Start path-specific thermal mediation normalisation (Estimand A/B/C with "
        "decouple_direct_thermal for T->E->Y heating/BVOC separation).",
    ),
    ("start_normalise_tracer", "Start tracer-ratio (CO/BC) ventilation-cancelling normalisation."),
    (
        "start_simex_deweather",
        "Start SIMEX attenuation-corrected de-weathering with optional AR(1)/OU correlated error.",
    ),
    (
        "audit_mediation",
        "Audit thermal bidirectional causality (T->E->Y HDD/CDD mediation) and recommend Estimand A vs C.",
    ),
    (
        "audit_eiv",
        "Audit diurnal reanalysis BLH errors-in-variables (nocturnal proxy leakage).",
    ),
    ("calibrate_met", "Calibrate noisy reanalysis meteorology against ground/sonde observations."),
    (
        "fuse_blh",
        "Fuse reanalysis BLH with diurnal/stability proxies via zero-sonde RTS Kalman smoother.",
    ),
    (
        "start_world_model",
        "Start physical multiplicative world-model job (with optional background floor C_bg).",
    ),
    ("start_icn_decompose", "Start zero-shot Chronos ICN meteorological decomposition."),
    (
        "start_shapley_interactions",
        "Start exact Shapley main + pairwise interaction decomposition.",
    ),
    ("make_benchmark", "Generate a synthetic ground-truth de-weathering benchmark dataset."),
    (
        "make_met_features",
        "Build physical meteorological features (stability, memory, ventilation).",
    ),
    ("invert_multisite", "Run multi-site spatial-temporal emission inversion."),
    ("start_cv", "Start blocked cross-validation job for model generalisation."),
    ("start_impute", "Start Chronos gap-imputation job."),
    ("start_backtest", "Start rolling origin Chronos backtest job."),
    ("start_events", "Start structural break / anomaly event detection job."),
    ("job_status", "Read status, elapsed time, files, and finished summary of a job."),
    ("cancel_job", "Cancel a queued or running job."),
    ("list_jobs", "List recent jobs in the store."),
    ("read_run", "Read testing metrics and summary of a saved run.joblib archive."),
    ("read_result", "Read summary of a result CSV (normalised, decomposition, cv, scm, ...)."),
    ("trend", "Run Mann-Kendall, Theil-Sen, and block-bootstrap trend test on a column."),
    ("trend_breaks", "Detect segmented trend breakpoints with block-bootstrap p-value."),
    ("write_report", "Write an HTML report with provenance for a saved run."),
)


def _sdk() -> tuple[Any, Any, Any]:
    """Resolve MCP SDK 2.x (MCPServer) or 1.x (FastMCP) server, Image, and ToolError."""
    from importlib import import_module

    for server, name, image, error in (
        (
            "mcp.server.mcpserver",
            "MCPServer",
            "mcp.server.mcpserver.utilities.types",
            "mcp.server.mcpserver.exceptions",
        ),
        ("mcp.server.fastmcp", "FastMCP", "mcp.server.fastmcp", "mcp.server.fastmcp.exceptions"),
    ):
        try:
            return (
                getattr(import_module(server), name),
                import_module(image).Image,
                import_module(error).ToolError,
            )
        except ImportError:
            continue
    raise SystemExit(
        'normet-mcp needs the MCP Python SDK: pip install "normet[mcp]" (or pip install mcp)'
    )


def _quiet(fn: Callable[..., Any], tool_error: Any) -> Callable[..., Any]:
    """Redirect stdout to stderr and convert user-facing errors to MCP ToolError."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with contextlib.redirect_stdout(sys.stderr):
            try:
                return fn(*args, **kwargs)
            except ASKED_WRONG as exc:
                raise tool_error(str(exc) or type(exc).__name__) from exc

    return wrapper


def _bind_tool(tools_cls: type, target: Any, method_name: str) -> Callable[..., Any]:
    """Build a lazily-bound wrapper with *tools_cls.<method_name>*'s exact MCP signature."""
    orig = getattr(tools_cls, method_name)
    sig = inspect.signature(orig)
    params = list(sig.parameters.values())[1:]

    def _call(*args: Any, **kwargs: Any) -> Any:
        return getattr(target, method_name)(*args, **kwargs)

    _call.__name__ = f"normet_{method_name}"
    _call.__doc__ = orig.__doc__
    _call.__signature__ = sig.replace(parameters=params)  # type: ignore[attr-defined]
    try:
        hints = get_type_hints(orig)
    except Exception:
        hints = dict(getattr(orig, "__annotations__", {}))
    _call.__annotations__ = {k: v for k, v in hints.items() if k != "self"}
    return _call


def build_server(tools: Any = None, toolset: str = "all") -> Any:
    """Build the MCP server over *tools* ('all' = 34 tools, 'core' = 14 tools)."""
    if toolset not in ("all", "core"):
        raise ValueError(f"Unknown toolset {toolset!r}; expected 'all' or 'core'.")
    from ..agent.tools import FIGURES, Tools

    Server, Image, ToolError = _sdk()
    t = tools or Tools()
    mcp = Server("normet", instructions=INSTRUCTIONS)

    def _register(name: str, fn: Callable[..., Any], description: str) -> None:
        if toolset != "all" and name not in CORE_TOOLS:
            return
        mcp.tool(name=name, description=description)(_quiet(fn, ToolError))

    def normet_start_do_all(
        path: str | None = None,
        example: str | None = None,
        target: str = "value",
        covariates: list[str] | None = None,
        backend: str = "flaml",
        normalise_method: str = "standard",
        method: str | None = None,
        n_strata: int | None = None,
        n_samples: int = 300,
        resample_vars: list[str] | None = None,
        resample_data: str | None = None,
        time_budget: float | None = None,
        seed: int = 7_654_321,
        train_fraction: float | None = None,
        split_method: str | None = None,
        log_transform: bool = False,
        out_dir: str | None = None,
    ) -> str:
        return t.start_do_all(
            path=path,
            example=example,
            target=target,
            covariates=covariates,
            backend=backend,
            normalise_method=normalise_method,
            method=method,
            n_strata=n_strata,
            n_samples=n_samples,
            resample_vars=resample_vars,
            resample_data=resample_data,
            time_budget=time_budget,
            seed=seed,
            train_fraction=train_fraction,
            split_method=split_method,
            log_transform=log_transform,
            out_dir=out_dir,
        )

    for method_name, desc in _MCP_METHODS:
        if method_name == "start_do_all":
            _register("normet_start_do_all", normet_start_do_all, desc)
        else:
            fn = _bind_tool(Tools, t, method_name)
            _register(f"normet_{method_name}", fn, desc or (fn.__doc__ or ""))

    def normet_figure(source: str, kind: str, cutoff: str | None = None, dpi: int = 100) -> Any:
        caption, png = t.figure(source, kind, cutoff=cutoff, dpi=dpi)
        return [caption, Image(data=png, format="png")]

    fig_desc = (
        "One of normet's figures, as an image, of a run (run.joblib) or result table. kind: "
        + "; ".join(f"{k} ({v})" for k, v in FIGURES.items())
        + "."
    )
    _register("normet_figure", normet_figure, fig_desc)

    @mcp.resource("normet://examples", name="examples", description="normet's example tables")
    def examples_resource() -> str:
        return t.list_examples()

    @mcp.resource(
        "normet://jobs/{job_id}/command",
        name="job-command",
        description="A job's normet command, which runs again as it is from its folder",
    )
    def job_command(job_id: str) -> str:
        return str(t.store.status(job_id)["command"])

    @mcp.prompt(
        name="deweather_workflow",
        description="De-weathering a pollutant's series, with the user choosing predictors",
    )
    def deweather_workflow(data: str = "the table given") -> str:
        return WORKFLOW.format(what=data)

    return mcp


class _BearerAuthMiddleware:
    """ASGI middleware enforcing ``Authorization: Bearer <token>`` on HTTP requests."""

    def __init__(self, app: Any, token: str) -> None:
        self.app = app
        self._expected = token.encode("utf-8")

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        headers = {k.lower(): v for k, v in (scope.get("headers") or ())}
        auth = headers.get(b"authorization", b"")
        provided = auth[7:] if auth.lower().startswith(b"bearer ") else b""
        if not hmac.compare_digest(provided, self._expected):
            body = b'{"error":"Unauthorized"}'
            await send(
                {
                    "type": "http.response.start",
                    "status": 401,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"content-length", str(len(body)).encode("ascii")),
                        (b"www-authenticate", b"Bearer"),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": body})
            return
        await self.app(scope, receive, send)


def create_http_app(
    mcp: Any,
    *,
    path: str = "/mcp",
    auth_token: str | None = None,
    stateless: bool = False,
    host: str = "127.0.0.1",
) -> Any:
    """Build a Streamable HTTP ASGI application for *mcp*, with optional Bearer auth."""
    fn = getattr(mcp, "streamable_http_app", None)
    if fn is None:
        raise RuntimeError("Installed MCP SDK does not support streamable_http_app; upgrade mcp.")
    params = inspect.signature(fn).parameters
    kw: dict[str, Any] = {}
    if "streamable_http_path" in params:
        kw["streamable_http_path"] = path
    elif "path" in params:
        kw["path"] = path
    if "stateless_http" in params:
        kw["stateless_http"] = stateless
    if "host" in params:
        kw["host"] = host
    app = fn(**kw)
    return _BearerAuthMiddleware(app, auth_token) if auth_token else app


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="normet-mcp",
        description="normet as an MCP server (stdio or Streamable HTTP).",
    )
    p.add_argument("--toolset", choices=("all", "core"), default="all")
    p.add_argument("--transport", choices=("stdio", "streamable-http"), default="stdio")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--path", default="/mcp")
    p.add_argument("--auth-token", default=None)
    p.add_argument("--stateless", action="store_true")
    args = p.parse_args(argv)
    from ..agent.tools import Tools

    tools = Tools()
    tools.store.start_pumping()
    server = build_server(tools, toolset=args.toolset)
    if args.transport == "stdio":
        server.run()
        return 0
    token = args.auth_token or os.environ.get("NORMET_MCP_AUTH_TOKEN") or None
    if args.host not in ("127.0.0.1", "localhost", "::1") and not token:
        print(
            "WARNING: exposing Streamable HTTP on non-loopback host without --auth-token.",
            file=sys.stderr,
        )
    import uvicorn

    app = create_http_app(
        server, path=args.path, auth_token=token, stateless=args.stateless, host=args.host
    )
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
