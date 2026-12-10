"""normet as an MCP server: ``normet-mcp``, for Claude Desktop, Claude Code and
any other MCP client, over stdio on this machine.

Install and register it::

    pip install "normet[mcp]"
    claude mcp add normet -- normet-mcp                 # Claude Code
    # Claude Desktop, claude_desktop_config.json:
    #   {"mcpServers": {"normet": {"command": "normet-mcp"}}}

The tools are :mod:`normet.agent`'s: the examples and a table's readings;
do-all, decompose, SCM and cross-validation started as jobs (each a ``normet``
command run in a child process, its folder under ``$NORMET_MCP_HOME``,
``~/.normet/mcp`` by default) and watched, cancelled, read; a run's figures and
report.

The models are trained here and the tables stay here: a tool gives the model
normet's readings, small tables and figures -- never the data. Files are read
and written under ``$NORMET_MCP_ROOTS`` (folders separated as PATH separates
them; the home folder where unset).

Works with the MCP Python SDK 1.x (FastMCP) and 2.x (MCPServer).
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
from typing import Any

INSTRUCTIONS = """\
normet removes the effect of weather from air-quality time series (meteorological
normalisation, or de-weathering) and estimates the effect of interventions with
synthetic control.

Work as an analyst's assistant, in this order: look at the data (normet_inspect_data,
with the target), train a model and normalise (normet_start_do_all), read how well the
model predicts the held-out rows and what the normalised series shows (normet_job_status
once the job is done, or normet_read_run), then decompose (normet_start_decompose) or,
for a panel of sites and an intervention date, run a synthetic control (normet_start_scm).

Jobs return an id at once; ask normet_job_status until the job has ended. A job's
command line runs again as it is.

Where you help most is choosing what to model and judging the result. Recommend, with
your reasons and how sure you are; the user decides.
- The predictors: propose the target and the meteorological covariates from the table's
  readings (roles, missing values, correlation with the target), say what you left out
  and why, and ask the user to confirm before starting a job.
- The model: judge it on the 'testing' rows (R2, RMSE, FAC2); say plainly where it is
  weak, and what would test it further (normet_start_cv).
- The result: describe what the normalised series and its meteorological part show,
  by year or month as the reading gives them; do not claim a trend or a cause the
  numbers do not show. A trend is what normet_trend says (Mann-Kendall, Theil-Sen
  slope, the block-bootstrap-corrected p where the record is autocorrelated):
  quote the corrected p it names, not the classical one.
- A synthetic control: propose the treated unit, the cutoff and the donor pool; judge
  the pre-period fit before reading the effect.
Quote normet's numbers as the tools give them; do not compute or invent others.
"""

WORKFLOW = """\
De-weathering {what} with normet:

1. normet_inspect_data with the target: the table's span and step, gaps, each column's
   role, missing values and correlation with the target. PROPOSE the covariates
   (meteorological columns) with your reasons; ask the user to confirm.
2. normet_start_do_all with the confirmed target and covariates. Watch it with
   normet_job_status.
3. Read the model's fit on the 'testing' rows and the normalised series' means by year or
   month. Say what they show and where the model is weak. normet_figure draws them.
4. If the user wants the change split by time scale or by meteorological variable,
   normet_start_decompose (method 'emission' or 'meteorology').
5. If the user asks whether the tested series is increasing or decreasing and how fast,
   normet_trend on the result table (its emi_total or met_total).
6. normet_write_report for the run.

Quote numbers only as the tools give them.
"""


def _sdk() -> tuple[Any, Any, Any]:
    """The SDK's server class, image and tool-error types: 2.x's MCPServer or
    1.x's FastMCP. Loaded by name: each major lacks the other's modules, so a
    static import of either is an error to a type checker under the other."""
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


#: What normet raises at what it was asked -- a wrong name, a path outside the
#: folders, a missing column -- and says why. Its words reach the model, which
#: can then ask again; anything else is a fault, kept on the server's side.
ASKED_WRONG = (ValueError, LookupError, OSError)


def _quiet(fn: Callable[..., Any], tool_error: Any) -> Callable[..., Any]:
    """A tool whose prints go to stderr -- stdout is the protocol's channel -- and
    whose answer to a wrong request reaches the model in normet's own words."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with contextlib.redirect_stdout(sys.stderr):
            try:
                return fn(*args, **kwargs)
            except ASKED_WRONG as exc:
                raise tool_error(str(exc) or type(exc).__name__) from exc

    return wrapper


#: The standard de-weathering workflow, for a small context (``--toolset core``):
#: inspect a table, train and normalise, watch the job, read the fit and the
#: results, decompose or run a synthetic control, test a trend, draw a figure
#: and write the report.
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


def build_server(tools: Any = None, toolset: str = "all") -> Any:
    """The MCP server over *tools* (a :class:`normet.agent.Tools`; one over the
    default job store and folders otherwise). ``toolset`` selects 'all' (27
    tools) or 'core' (the 14 of the standard de-weathering workflow)."""
    if toolset not in ("all", "core"):
        raise ValueError(f"Unknown toolset {toolset!r}; expected 'all' or 'core'.")
    from ..agent.tools import FIGURES, Tools

    Server, Image, ToolError = _sdk()
    t = tools or Tools()
    mcp = Server("normet", instructions=INSTRUCTIONS)

    def tool(fn: Callable[..., Any]) -> Callable[..., Any]:
        if toolset != "all" and fn.__name__ not in CORE_TOOLS:
            return fn
        mcp.tool(name=fn.__name__, description=fn.__doc__)(_quiet(fn, ToolError))
        return fn

    @tool
    def normet_list_examples() -> str:
        """The example tables normet ships, with what each is for. Give a tool
        example=<name> to use one."""
        return t.list_examples()

    @tool
    def normet_inspect_data(
        example: str | None = None, data: str | None = None, target: str | None = None
    ) -> str:
        """A table before anything is fitted: rows and columns, the dates' span, usual
        step and missing timestamps, whether it is a panel of units, and each numeric
        column's role (pollutant, met, other -- read from its name), missing values,
        range and, with target=<column>, its correlation with the target. Give
        example=<name> or data=<path of a CSV/Parquet/Feather table with a 'date'
        column>."""
        return t.inspect_data(data=data, example=example, target=target)

    @tool
    def normet_start_do_all(
        target: str,
        covariates: list[str],
        example: str | None = None,
        data: str | None = None,
        resample_vars: list[str] | None = None,
        backend: str | None = None,
        n_samples: int | None = None,
        split_method: str | None = None,
        train_fraction: float | None = None,
        normalise_method: str | None = None,
        method: str | None = None,
        n_strata: int | None = None,
        control_variates: bool = False,
        block_mode: str | None = None,
        block_hours: int | None = None,
        dml_cutoff_days: float | None = None,
        seed: int | None = None,
        label: str = "",
    ) -> str:
        """Start a job: train a model of `target` on `covariates` (the user's choice;
        normet adds the time features itself) and normalise it by resampling the
        meteorology (`resample_vars`, all covariates by default) n_samples times
        (normet's default 300). backend: 'flaml' (AutoML, the default) or 'lightgbm'
        (faster); split_method: 'random', 'ts', 'month_ts', 'season_ts';
        train_fraction: share of rows trained on (0.75). normalise_method: 'standard'
        (Monte-Carlo resampling) or 'dml' (orthogonal Double-ML with blocked
        out-of-fold prediction); method: the integration method *inside* that
        engine -- 'auto' (fast deterministic track by default, MC only for options
        it cannot express), 'fast'/'quantized' (response-guided strata),
        'exact' (world-model analytical) or 'mc' (Monte Carlo); n_strata: strata
        count for the fast track (default 160); control_variates: reduce
        Monte-Carlo variance; block_mode: 'independent' or 'markov' block
        resampling (needs block_hours). Writes normalised.csv and the run
        (run.joblib); poll normet_job_status."""
        return t.start_do_all(
            target,
            covariates,
            data=data,
            example=example,
            resample_vars=resample_vars,
            backend=backend,
            n_samples=n_samples,
            split_method=split_method,
            train_fraction=train_fraction,
            normalise_method=normalise_method,
            method=method,
            n_strata=n_strata,
            control_variates=control_variates,
            block_mode=block_mode,
            block_hours=block_hours,
            dml_cutoff_days=dml_cutoff_days,
            seed=seed,
            label=label,
        )

    @tool
    def normet_start_decompose(
        target: str,
        covariates: list[str],
        method: str = "emission",
        example: str | None = None,
        data: str | None = None,
        backend: str | None = None,
        n_samples: int | None = None,
        seed: int | None = None,
        label: str = "",
    ) -> str:
        """Start a job: decompose `target`. method 'emission' splits the normalised
        series into time scales (trend, seasonal, weekly, diurnal); 'meteorology'
        splits observed − normalised into each meteorological variable's part. Trains
        its own model on `covariates`. Writes decomposition.csv; poll
        normet_job_status."""
        return t.start_decompose(
            target,
            covariates,
            method=method,
            data=data,
            example=example,
            backend=backend,
            n_samples=n_samples,
            seed=seed,
            label=label,
        )

    @tool
    def normet_start_deweather(
        target: str,
        met_vars: list[str],
        example: str | None = None,
        data: str | None = None,
        method: str = "icn",
        estimate: str = "level",
        n_samples: int | None = None,
        context_length: int | None = None,
        prediction_length: int | None = None,
        log_transform: bool = False,
        surprise_tau: float | None = None,
        save_bank: bool = False,
        bank_path: str | None = None,
        seed: int | None = None,
        model_path: str | None = None,
        label: str = "",
    ) -> str:
        """Start a zero-shot Chronos de-weathering job (default future-only 'icn'
        or legacy 'deweather') conditioning on `met_vars`. surprise_tau gates
        anchor draws by exp(-(err/tau)^2); save_bank writes the raw ICN draw
        bank (bank.joblib) for offline re-aggregation, and bank_path re-aggregates
        a saved bank instead of running the model. Writes normalised.csv;
        poll normet_job_status."""
        return t.start_deweather(
            target,
            met_vars,
            data=data,
            example=example,
            method=method,
            estimate=estimate,
            n_samples=n_samples,
            context_length=context_length,
            prediction_length=prediction_length,
            log_transform=log_transform,
            surprise_tau=surprise_tau,
            save_bank=save_bank,
            bank_path=bank_path,
            seed=seed,
            model_path=model_path,
            label=label,
        )

    @tool
    def normet_start_scm(
        treated: str,
        cutoff: str,
        example: str | None = None,
        data: str | None = None,
        donors: list[str] | None = None,
        date_col: str | None = None,
        unit_col: str | None = None,
        outcome_col: str | None = None,
        backend: str | None = None,
        covariates: list[str] | None = None,
        resample_vars: list[str] | None = None,
        deweather_method: str | None = None,
        spillover_exposure: str | None = None,
        model_path: str | None = None,
        label: str = "",
    ) -> str:
        """Start a job: a synthetic control of the `treated` unit from the donor pool
        (`donors`, every other unit by default) in a panel (one row per unit and date:
        date_col 'date', unit_col 'ID', outcome_col 'value' by default; the scm example
        uses unit_col='code', outcome_col='NO2_dw'), and its effect after `cutoff`
        (YYYY-MM-DD). backend: 'scm', 'mlscm', 'abadie', 'did', 'mcnnm', 'robust',
        'ascm', 'sdid', 'deweathered', 'transport', 'chronos'. deweathered needs
        covariates (and optional resample_vars/deweather_method); transport needs
        spillover_exposure, a column carrying donor exposure F_j(t). Writes scm.csv;
        poll normet_job_status, which reads the pre-period fit and the effect."""
        return t.start_scm(
            treated,
            cutoff,
            data=data,
            example=example,
            donors=donors,
            date_col=date_col,
            unit_col=unit_col,
            outcome_col=outcome_col,
            backend=backend,
            covariates=covariates,
            resample_vars=resample_vars,
            deweather_method=deweather_method,
            spillover_exposure=spillover_exposure,
            model_path=model_path,
            label=label,
        )

    @tool
    def normet_start_normalise_ox(
        o3_col: str,
        no2_col: str,
        covariates: list[str],
        example: str | None = None,
        data: str | None = None,
        no_col: str | None = "NO",
        resample_vars: list[str] | None = None,
        unit: str | None = None,
        method: str | None = None,
        backend: str | None = None,
        n_samples: int | None = None,
        cutoff_days: float | None = None,
        seed: int | None = None,
        label: str = "",
    ) -> str:
        """Start a job: conserved Ox-NOx de-weathering. Deweathers Ox = O3 + NO2 and
        NOx = NO + NO2 in molar coordinates, then repartitions Ox with the
        meteorology-marginalised NO2 fraction, so titration is not double-counted.
        Pass ``no_col=None`` when the table has no NO leg. Writes ox_species.csv
        (observed/normalised per species); poll normet_job_status."""
        return t.start_normalise_ox(
            o3_col,
            no2_col,
            covariates,
            data=data,
            example=example,
            no_col=no_col,
            resample_vars=resample_vars,
            unit=unit,
            method=method,
            backend=backend,
            n_samples=n_samples,
            cutoff_days=cutoff_days,
            seed=seed,
            label=label,
        )

    @tool
    def normet_start_normalise_regime(
        target: str,
        precursors: list[str],
        covariates: list[str],
        example: str | None = None,
        data: str | None = None,
        resample_vars: list[str] | None = None,
        method: str | None = None,
        backend: str | None = None,
        n_samples: int | None = None,
        cutoff_days: float | None = None,
        seed: int | None = None,
        label: str = "",
    ) -> str:
        """Start a job: de-weather a secondary pollutant (e.g. O3) conditioned on the
        de-weathered trajectories of primary precursors (e.g. NOx, CO), holding the
        emission-driven regime fixed. Writes regime_normalised.csv; poll
        normet_job_status."""
        return t.start_normalise_regime(
            target,
            precursors,
            covariates,
            data=data,
            example=example,
            resample_vars=resample_vars,
            method=method,
            backend=backend,
            n_samples=n_samples,
            cutoff_days=cutoff_days,
            seed=seed,
            label=label,
        )

    @tool
    def normet_start_normalise_path(
        target: str,
        dispersion_vars: list[str],
        thermal_vars: list[str],
        example: str | None = None,
        data: str | None = None,
        activity_vars: list[str] | None = None,
        method: str | None = None,
        backend: str | None = None,
        conditional_k: int | None = None,
        stratify_by: list[str] | None = None,
        n_samples: int | None = None,
        log_transform: bool = False,
        paired: bool = False,
        compute_full_reference: bool = True,
        decouple_direct_thermal: bool = False,
        temp_col: str | None = None,
        heating_base_c: float | None = None,
        include_warm_kink: bool = False,
        cooling_base_c: float | None = None,
        smooth_degree: int | None = None,
        seed: int | None = None,
        label: str = "",
    ) -> str:
        """Start a job: conditional path-specific deweathering P(M_disp | M_dual) that
        fits all covariates but resamples only pure dispersion variables conditionally on
        thermal/radiative variables, preserving T -> E -> Y emissions (Estimand A) while
        also reporting structural Estimand B. Set decouple_direct_thermal=True to also
        compute Estimand C (mediated_normalised), which removes smooth direct thermal/chemical
        effects while keeping non-smooth kinked heating/BVOC emissions. Writes path_normalised.csv;
        poll normet_job_status."""
        return t.start_normalise_path(
            target,
            dispersion_vars,
            thermal_vars,
            data=data,
            example=example,
            activity_vars=activity_vars,
            method=method,
            backend=backend,
            conditional_k=conditional_k,
            stratify_by=stratify_by,
            n_samples=n_samples,
            log_transform=log_transform,
            paired=paired,
            compute_full_reference=compute_full_reference,
            decouple_direct_thermal=decouple_direct_thermal,
            temp_col=temp_col,
            heating_base_c=heating_base_c,
            include_warm_kink=include_warm_kink,
            cooling_base_c=cooling_base_c,
            smooth_degree=smooth_degree,
            seed=seed,
            label=label,
        )

    @tool
    def normet_start_normalise_tracer(
        target: str,
        tracer_col: str,
        example: str | None = None,
        data: str | None = None,
        target_bg: str | float | None = None,
        tracer_bg: str | float | None = None,
        bg_quantile: float | None = None,
        min_tracer_excess: float | None = None,
        reference_excess: str | float | None = None,
        chem_vars: list[str] | None = None,
        dispersion_vars: list[str] | None = None,
        label: str = "",
    ) -> str:
        """Start a job: algebraic dispersion elimination using a co-emitted conservative
        tracer ratio (CO, traffic NOx, or Rn-222), cancelling physical dilution and BLH
        measurement errors without fitting a dispersion model. Writes tracer_normalised.csv."""
        return t.start_normalise_tracer(
            target,
            tracer_col,
            data=data,
            example=example,
            target_bg=target_bg,
            tracer_bg=tracer_bg,
            bg_quantile=bg_quantile,
            min_tracer_excess=min_tracer_excess,
            reference_excess=reference_excess,
            chem_vars=chem_vars,
            dispersion_vars=dispersion_vars,
            label=label,
        )

    @tool
    def normet_start_simex_deweather(
        target: str,
        covariates: list[str],
        noise_sd: dict[str, float] | None = None,
        reanalysis_cols: dict[str, list[str]] | None = None,
        example: str | None = None,
        data: str | None = None,
        noise_mode: str | None = None,
        diurnal_night_multiplier: float | None = None,
        error_autocorr: float | None = None,
        error_tau_hours: float | None = None,
        lambdas: list[float] | None = None,
        n_sim: int | None = None,
        extrapolant: str | None = None,
        trend_estimator: str | None = None,
        method: str | None = None,
        backend: str | None = None,
        n_samples: int | None = None,
        log_transform: bool = False,
        paired: bool = False,
        seed: int | None = None,
        label: str = "",
    ) -> str:
        """Start a job: model-agnostic SIMEX Errors-in-Variables debiasing for noisy
        reanalysis covariates (e.g. ERA5 nocturnal BLH). Accepts explicit noise_sd or
        multi-reanalysis replicate columns, plus optional AR(1)/OU temporal correlation
        (error_autocorr or error_tau_hours) for persistent synoptic errors. Writes
        simex_normalised.csv and simex_curve.csv."""
        return t.start_simex_deweather(
            target,
            covariates,
            noise_sd=noise_sd,
            reanalysis_cols=reanalysis_cols,
            data=data,
            example=example,
            noise_mode=noise_mode,
            diurnal_night_multiplier=diurnal_night_multiplier,
            error_autocorr=error_autocorr,
            error_tau_hours=error_tau_hours,
            lambdas=lambdas,
            n_sim=n_sim,
            extrapolant=extrapolant,
            trend_estimator=trend_estimator,
            method=method,
            backend=backend,
            n_samples=n_samples,
            log_transform=log_transform,
            paired=paired,
            seed=seed,
            label=label,
        )

    @tool
    def normet_audit_mediation(
        target: str,
        example: str | None = None,
        data: str | None = None,
        temp_col: str = "t2m",
        dispersion_vars: list[str] | None = None,
        heating_base_c: float | None = None,
        include_warm_kink: bool = False,
        cooling_base_c: float = 24.0,
        smooth_degree: int = 1,
        log_transform: bool = False,
        switch_dates: list[str] | None = None,
        rdd_window_days: float = 14.0,
    ) -> str:
        """Test for temperature-driven emissions (T -> E -> Y) via Regression Kink Design
        (HDD/CDD slope kink) and optional heating switch-date RDD with HAC standard errors.
        Synchronous diagnostic (not a background job)."""
        return t.audit_mediation(
            target,
            data=data,
            example=example,
            temp_col=temp_col,
            dispersion_vars=dispersion_vars,
            heating_base_c=heating_base_c,
            include_warm_kink=include_warm_kink,
            cooling_base_c=cooling_base_c,
            smooth_degree=smooth_degree,
            log_transform=log_transform,
            switch_dates=switch_dates,
            rdd_window_days=rdd_window_days,
        )

    @tool
    def normet_audit_eiv(
        path: str,
        met_path: str | None = None,
        normalised_col: str = "normalised",
        observed_col: str = "observed",
        stability_proxy_cols: list[str] | None = None,
        blh_col: str = "blh",
        ws_col: str = "ws",
        temp_col: str = "t2m",
        day_hours: list[int] | None = None,
        night_hours: list[int] | None = None,
    ) -> str:
        """Audit nocturnal boundary-layer EIV leakage without external soundings by
        comparing afternoon convective-boundary-layer anchor trends against nocturnal
        trends and stability-proxy residual leakage. Synchronous diagnostic."""
        return t.audit_eiv(
            path,
            met_path=met_path,
            normalised_col=normalised_col,
            observed_col=observed_col,
            stability_proxy_cols=stability_proxy_cols,
            blh_col=blh_col,
            ws_col=ws_col,
            temp_col=temp_col,
            day_hours=day_hours,
            night_hours=night_hours,
        )

    @tool
    def normet_calibrate_met(
        input_path: str,
        met_col: str = "blh",
        reference_col: str | None = None,
        reference_path: str | None = None,
        conditioning_cols: list[str] | None = None,
        model_type: str = "ridge",
        log_positive: bool = True,
        replace: bool = False,
        out_path: str | None = None,
    ) -> str:
        """Calibrate noisy reanalysis covariates via external-validation Regression
        Calibration (converting Classical EIV into Berkson error) and report daytime vs.
        nocturnal reliability ratios and out-of-fold RMSE. Synchronous tool."""
        return t.calibrate_met(
            input_path,
            met_col=met_col,
            reference_col=reference_col,
            reference_path=reference_path,
            conditioning_cols=conditioning_cols,
            model_type=model_type,
            log_positive=log_positive,
            replace=replace,
            out_path=out_path,
        )

    @tool
    def normet_fuse_blh(
        input_path: str,
        blh_col: str = "blh",
        proxy_cols: list[str] | None = None,
        ws_col: str = "ws",
        temp_col: str = "t2m",
        model_type: str = "ridge",
        kalman_tau_hours: float = 4.0,
        day_noise_fraction: float = 0.15,
        night_noise_ratio: float | None = None,
        replace: bool = False,
        output_col: str | None = None,
        out_path: str | None = None,
    ) -> str:
        """Zero-sonde latent BLH RTS Kalman fusion using BLH-independent stability proxies
        (nocturnal cooling rate, diurnal temp range, wind speed, shear/Richardson proxies)
        to shrink nocturnal classical EIV without external soundings. Synchronous tool."""
        return t.fuse_blh(
            input_path,
            blh_col=blh_col,
            proxy_cols=proxy_cols,
            ws_col=ws_col,
            temp_col=temp_col,
            model_type=model_type,
            kalman_tau_hours=kalman_tau_hours,
            day_noise_fraction=day_noise_fraction,
            night_noise_ratio=night_noise_ratio,
            replace=replace,
            output_col=output_col,
            out_path=out_path,
        )

    @tool
    def normet_start_world_model(
        targets: list[str],
        met_vars: list[str],
        example: str | None = None,
        data: str | None = None,
        met_head: str | None = None,
        model_backend: str | None = None,
        background: float | str | dict[str, float | str] | None = None,
        bg_quantile: float | None = None,
        n_samples: int | None = None,
        paired: bool = True,
        seed: int | None = None,
        label: str = "",
    ) -> str:
        """Start a job: the separable latent world model, then de-weather each
        target in its latent space. Unlike normet_start_do_all it fits several
        species at once (and tests whether their mixing commutes with the weather
        warp), and its meteorological action is a monotone quantile-spline GAM by
        default (met_head: 'gam', 'linear', 'poly' or 'tree'). Set background
        ('auto', 'quantile', float, or per-species dict) to subtract additive
        background C_bg before the log-separable warp. Writes world_model.csv with
        <species>_observed/_normalised/_factual and world_model_summary.json, whose
        separability_gain can be negative; poll normet_job_status."""
        return t.start_world_model(
            targets,
            met_vars,
            data=data,
            example=example,
            met_head=met_head,
            model_backend=model_backend,
            background=background,
            bg_quantile=bg_quantile,
            n_samples=n_samples,
            paired=paired,
            seed=seed,
            label=label,
        )

    @tool
    def normet_start_icn_decompose(
        target: str,
        met_vars: list[str],
        example: str | None = None,
        data: str | None = None,
        estimate: str = "level",
        groups: dict[str, list[str]] | None = None,
        attribution: str | None = None,
        n_permutations: int | None = None,
        interactions: bool = False,
        context_length: int | None = None,
        prediction_length: int | None = None,
        seed: int | None = None,
        model_path: str | None = None,
        label: str = "",
    ) -> str:
        """Start a job: in-context group-Shapley decomposition of observed minus
        counterfactual with Chronos, batched over common-random-number weather
        draws. groups maps a physical group name to its columns; interactions=True
        also writes pairwise Grabisch-Roubens indices. Writes icn_decomposition.csv
        (and icn_interactions.csv); poll normet_job_status."""
        return t.start_icn_decompose(
            target,
            met_vars,
            data=data,
            example=example,
            estimate=estimate,
            groups=groups,
            attribution=attribution,
            n_permutations=n_permutations,
            interactions=interactions,
            context_length=context_length,
            prediction_length=prediction_length,
            seed=seed,
            model_path=model_path,
            label=label,
        )

    @tool
    def normet_start_shapley_interactions(
        target: str,
        covariates: list[str],
        example: str | None = None,
        data: str | None = None,
        backend: str | None = None,
        n_samples: int | None = None,
        groups: dict[str, list[str]] | None = None,
        seed: int | None = None,
        label: str = "",
    ) -> str:
        """Start a job: exact second-order Shapley interaction indices for a trained
        AutoML model. Writes interactions.csv (main effects plus pairwise terms) and
        interactions_decomp.csv; poll normet_job_status."""
        return t.start_shapley_interactions(
            target,
            covariates,
            data=data,
            example=example,
            backend=backend,
            n_samples=n_samples,
            groups=groups,
            seed=seed,
            label=label,
        )

    @tool
    def normet_make_benchmark(
        family: str = "F1_additive",
        n_days: int | None = None,
        seed: int | None = None,
        evaluate: str | None = None,
        col: str | None = None,
        label: str = "",
    ) -> str:
        """Start a job: generate a synthetic benchmark (families F1-F5) with exact
        ground truth in benchmark/ (benchmark.csv, truth.csv, metadata.json); with
        evaluate=<normalised table> also scores it and writes benchmark/scores.json.
        Poll normet_job_status."""
        return t.make_benchmark(
            family=family, n_days=n_days, seed=seed, evaluate=evaluate, col=col, label=label
        )

    @tool
    def normet_make_met_features(
        input_path: str,
        include_memory: bool = False,
        group_col: str | None = None,
        residence_tau_hours: float | None = None,
        temp_unit: str | None = None,
        label: str = "",
    ) -> str:
        """Start a job: add meteorological physics features (wind components,
        ventilation, VPD; with include_memory the causal ODE residence integrals)
        to a table, writing met_features.csv. Set group_col (e.g. site) so the
        memory state resets per panel unit. Poll normet_job_status."""
        return t.make_met_features(
            input_path,
            include_memory=include_memory,
            group_col=group_col,
            residence_tau_hours=residence_tau_hours,
            temp_unit=temp_unit,
            label=label,
        )

    @tool
    def normet_invert_multisite(
        footprints: dict[str, str],
        series: str,
        date_col: str | None = None,
        unit_col: str | None = None,
        value_col: str | None = None,
        region_cols: list[str] | None = None,
        spatial_alpha: float | None = None,
        spatial_scale_km: float | None = None,
        n_bootstrap: int | None = None,
        seed: int | None = None,
        label: str = "",
    ) -> str:
        """Start a job: joint inversion of source footprints at several receptors.
        footprints maps site -> footprint CSV; series is a long table (with unit_col)
        or a wide table with one column per site. Writes inversion/ (regions.csv,
        site_metrics.csv, contributions.csv, summary.json); poll normet_job_status."""
        return t.invert_multisite(
            footprints,
            series,
            date_col=date_col,
            unit_col=unit_col,
            value_col=value_col,
            region_cols=region_cols,
            spatial_alpha=spatial_alpha,
            spatial_scale_km=spatial_scale_km,
            n_bootstrap=n_bootstrap,
            seed=seed,
            label=label,
        )

    @tool
    def normet_start_cv(
        target: str,
        covariates: list[str],
        example: str | None = None,
        data: str | None = None,
        n_splits: int | None = None,
        gap: int | None = None,
        backend: str | None = None,
        label: str = "",
    ) -> str:
        """Start a job: time-series cross-validation of a model of `target` on
        `covariates` -- trained on the past, scored on the next block, n_splits times
        (5), `gap` rows between them. Writes cv.csv; poll normet_job_status."""
        return t.start_cv(
            target,
            covariates,
            data=data,
            example=example,
            n_splits=n_splits,
            gap=gap,
            backend=backend,
            label=label,
        )

    @tool
    def normet_start_impute(
        target: str,
        met_vars: list[str] | None = None,
        example: str | None = None,
        data: str | None = None,
        direction: str = "bidirectional",
        max_gap: int | None = None,
        calibrate: bool = False,
        context_length: int | None = None,
        prediction_length: int | None = None,
        model_path: str | None = None,
        label: str = "",
    ) -> str:
        """Start a Chronos covariate-conditioned gap imputation job. Writes
        imputed.csv; poll normet_job_status."""
        return t.start_impute(
            target,
            met_vars=met_vars,
            data=data,
            example=example,
            direction=direction,
            max_gap=max_gap,
            calibrate=calibrate,
            context_length=context_length,
            prediction_length=prediction_length,
            model_path=model_path,
            label=label,
        )

    @tool
    def normet_start_backtest(
        target: str,
        met_vars: list[str] | None = None,
        example: str | None = None,
        data: str | None = None,
        horizon: int | None = None,
        stride: int | None = None,
        calibrate: bool = False,
        calibration_frac: float | None = None,
        context_length: int | None = None,
        prediction_length: int | None = None,
        model_path: str | None = None,
        label: str = "",
    ) -> str:
        """Start a Chronos rolling probabilistic backtest job (CRPS, pinball,
        PIT, empirical coverage by lead). Writes backtest.csv; poll
        normet_job_status."""
        return t.start_backtest(
            target,
            met_vars=met_vars,
            data=data,
            example=example,
            horizon=horizon,
            stride=stride,
            calibrate=calibrate,
            calibration_frac=calibration_frac,
            context_length=context_length,
            prediction_length=prediction_length,
            model_path=model_path,
            label=label,
        )

    @tool
    def normet_start_events(
        value_col: str,
        method: str = "iqr",
        covariates: list[str] | None = None,
        example: str | None = None,
        data: str | None = None,
        alpha: float | None = None,
        k: float | None = None,
        min_length: int | None = None,
        direction: str | None = None,
        adaptive: bool = False,
        context_length: int | None = None,
        prediction_length: int | None = None,
        model_path: str | None = None,
        label: str = "",
    ) -> str:
        """Start an anomaly/event detection job (method 'iqr', 'isolation',
        'stl_residual', or conditional Chronos 'chronos' with optional ACI
        `adaptive=True`). Writes events.csv; poll normet_job_status."""
        return t.start_events(
            value_col,
            method=method,
            covariates=covariates,
            data=data,
            example=example,
            alpha=alpha,
            k=k,
            min_length=min_length,
            direction=direction,
            adaptive=adaptive,
            context_length=context_length,
            prediction_length=prediction_length,
            model_path=model_path,
            label=label,
        )

    @tool
    def normet_job_status(job_id: str) -> str:
        """Where a job is (queued, running, done, failed, cancelled). Once done: the
        files it wrote and normet's readings of them -- for do-all, the model's fit on
        the training and held-out rows, its feature importance and the normalised
        series' means by year or month. Jobs run one at a time, in the order started."""
        return t.job_status(job_id)

    @tool
    def normet_cancel_job(job_id: str) -> str:
        """Stop a job: one waiting never starts, one running is stopped."""
        return t.cancel_job(job_id)

    @tool
    def normet_list_jobs(limit: int = 20) -> str:
        """The latest jobs, newest first: id, kind, state, label or command."""
        return t.list_jobs(limit)

    @tool
    def normet_read_run(run: str) -> str:
        """A saved do-all run (its run.joblib): what it was asked, the model's fit
        (normet.modStats on the training, held-out and all rows), its feature
        importance and the normalised series against the observed."""
        return t.read_run(run)

    @tool
    def normet_read_result(path: str, kind: str, cutoff: str | None = None) -> str:
        """A result table read as `kind` says: 'normalised' (observed and normalised
        columns), 'decomposition', 'scm' (with the `cutoff` it was run with),
        'cv', 'impute', 'backtest', or 'events'."""
        return t.read_result(path, kind, cutoff=cutoff)

    @tool
    def normet_trend(
        path: str,
        column: str | None = None,
        seasonal: int | None = None,
        n_bootstrap: int = 1000,
        seed: int = 7654321,
        name: str | None = None,
    ) -> str:
        """The trend analysis of one column of a table (a decomposition's emi_total or
        met_total, a normalised table's normalised, a raw table's target --
        `column` names it where it has to): Mann-Kendall, Theil-Sen slope with its
        interval, and the block-bootstrap-corrected interval and p where the record
        is autocorrelated. `seasonal` is the repeating calendar period in steps of
        the record (24 hourly, 7 daily, 12 monthly), else leave it out. Run once a
        table is made; it is not a job."""
        return t.trend(
            path,
            column=column,
            seasonal=seasonal,
            n_bootstrap=n_bootstrap,
            seed=seed,
            name=name,
        )

    @tool
    def normet_trend_breaks(
        path: str,
        column: str | None = None,
        segments: int = 2,
        n_bootstrap: int = 500,
        seed: int = 7654321,
        name: str | None = None,
    ) -> str:
        """Whether a column's trend breaks (normet.detect_trend_breaks): where, each
        segment's Theil-Sen slope with its interval, and the block-bootstrap p of
        the search over every candidate position -- the one to quote. `column`
        names the column; 'long-term' (the default) is the emission
        decomposition's separated long-term component (cycles already taken
        out, the cleaner input), 'emission' its emi_total. `segments` 2 to 4.
        Run once a table is made; it is not a job."""
        return t.trend_breaks(
            path,
            column=column,
            segments=segments,
            n_bootstrap=n_bootstrap,
            seed=seed,
            name=name,
        )

    def normet_figure(source: str, kind: str, cutoff: str | None = None, dpi: int = 100) -> Any:
        caption, png = t.figure(source, kind, cutoff=cutoff, dpi=dpi)
        return [caption, Image(data=png, format="png")]

    # Its kinds are FIGURES', which a literal docstring would copy.
    normet_figure.__doc__ = (
        "One of normet's figures, as an image, of a run (run.joblib) or a result table. "
        "kind: " + "; ".join(f"{k} ({v})" for k, v in FIGURES.items()) + "."
    )
    tool(normet_figure)

    @tool
    def normet_write_report(run: str, out: str | None = None) -> str:
        """The HTML report of a saved do-all run, with its provenance: written beside
        the run, or to `out`."""
        return t.write_report(run, out)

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
        description="De-weathering a pollutant's series, with the user choosing the "
        "predictors and judging the model",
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
    """Build a Streamable HTTP ASGI application for *mcp*, with optional Bearer auth.

    The SDK's own app is asked for by name and its parameters by signature, so
    both 1.x and 2.x serve: they spell the endpoint ``path`` or
    ``streamable_http_path`` and some lack ``stateless_http`` or ``host``.
    """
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
    if auth_token:
        return _BearerAuthMiddleware(app, auth_token)
    return app


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="normet-mcp",
        description="normet as an MCP server (stdio or Streamable HTTP), for Claude "
        "Desktop, Claude Code and any other MCP client. Jobs are kept in "
        "$NORMET_MCP_HOME (~/.normet/mcp); files are read and written under "
        "$NORMET_MCP_ROOTS (the home folder where unset).",
    )
    p.add_argument(
        "--toolset",
        choices=("all", "core"),
        default="all",
        help="Tools to expose: 'all' (33) or 'core' (14, the standard de-weathering workflow).",
    )
    p.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default="stdio",
        help="MCP transport protocol (default: stdio).",
    )
    p.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host for --transport streamable-http (default: 127.0.0.1).",
    )
    p.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Bind port for --transport streamable-http (default: 8765).",
    )
    p.add_argument(
        "--path",
        default="/mcp",
        help="HTTP endpoint path for --transport streamable-http (default: /mcp).",
    )
    p.add_argument(
        "--auth-token",
        default=None,
        help="Optional Bearer token for --transport streamable-http "
        "(or set NORMET_MCP_AUTH_TOKEN).",
    )
    p.add_argument(
        "--stateless",
        action="store_true",
        help="Run Streamable HTTP transport in stateless mode.",
    )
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
        server,
        path=args.path,
        auth_token=token,
        stateless=args.stateless,
        host=args.host,
    )
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
