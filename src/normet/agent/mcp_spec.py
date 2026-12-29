"""Shared tool metadata for the MCP server and plugin."""

from __future__ import annotations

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

_L5_METHODS = (
    (
        "start_lab_study",
        "Start an offline preregistered study with independent review and a capsule.",
    ),
    ("memory_priors", "Retrieve advisory scientific precedents for a dataset fingerprint."),
    ("monitor_check", "Evaluate a new batch for support drift and weather-adjusted anomalies."),
)

_L4_METHODS = (
    ("epistemic_audit", "Evaluate scientific diagnostic signals and return findings and verdict."),
    ("start_autopilot", "Start an audited de-weathering, SCM or scenario job with capsule output."),
    ("export_capsule", "Export a checksummed scientific capsule under an allowed folder."),
    ("verify_capsule", "Verify capsule structure, manifest and every member without extraction."),
)

# Table-driven mapping from Tools method name -> concise MCP description.
_MCP_METHODS: tuple[tuple[str, str], ...] = (
    *_L4_METHODS,
    *_L5_METHODS,
    ("list_examples", "List bundled example tables; pass example=<name> to other tools."),
    (
        "inspect_data",
        "Inspect rows, span, step, missingness, variable roles, and correlations with target.",
    ),
    (
        "start_do_all",
        "Start a unified normalisation job (engine: tree|crossfit|dml|world_model|chronos|shock_ssm|iv; "
        "integration: auto|exact|fast|mc; climate: record|static|shifting|dual_penalty). Poll normet_job_status.",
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
    (
        "audit_feedback",
        "Audit Trap 3 aerosol-BLH feedback via control-function HAC test and Hansen J overidentification.",
    ),
    (
        "start_normalise_iv",
        "Start exogenous-synoptic IV normalisation with overidentification exclusion refusal.",
    ),
    (
        "start_climate_penalty",
        "Start dual static vs trailing-window climate-penalty decomposition job.",
    ),
    (
        "tail_extremes",
        "Standardise distributional tails (P50-P99) and WHO 2021 exceedance days from a run or draw table.",
    ),
    (
        "start_shock_ssm",
        "Start sparse emission-shock state-space inversion (gam or tree met_head, gap-tolerant).",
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
