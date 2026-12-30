"""Offline-first scientific lab. Only structured evidence crosses the reviewer boundary."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, get_args

import numpy as np
import pandas as pd

from ..core.epistemic import (
    ClaimAuditResult,
    ClaimLedger,
    DiagnosticSignals,
    EpistemicAudit,
    EpistemicFinding,
    FactRecord,
    FactStore,
    export_scientific_capsule,
    verify_scientific_capsule,
)
from ..core.exceptions import ConfigError, DataError, NormetError
from ..core.research_graph import AutonomyBudget, HypothesisNode, ResearchGraph
from ..pipeline.autopilot import AutopilotConfig, AutopilotResult, run_autopilot
from ..utils._atomic import atomic_output
from .memory import DatasetFingerprint, EpisodicMemoryStore, MemoryPrior, fingerprint_dataframe
from .readings import role

LabRole = Literal["architect", "acquisition", "executor", "skeptic", "publisher"]
StudyType = Literal[
    "deweather_trend",
    "event_attribution",
    "counterfactual_scenario",
    "policy_scm",
    "multisite_policy",
]
_SOURCES = {
    "openmeteo": "fetch_openmeteo_timeseries",
    "era5": "fetch_era5_timeseries",
    "openaq": "fetch_openaq_measurements",
    "ukaq": "fetch_ukaq_measurements",
    "eea": "fetch_eea_data",
    "trajectory": "build_trajectory_features",
}
ROLE_TOOL_ALLOWLISTS: dict[LabRole, frozenset[str]] = {
    "architect": frozenset({"profile", "recommend_priors", "freeze", "amend"}),
    "acquisition": frozenset({"inspect_gaps", "fetch", *_SOURCES}),
    "executor": frozenset({"run_autopilot", "make_met_features"}),
    "skeptic": frozenset(
        {
            "shuffle_control",
            "coordinate_stress",
            "support_stress",
            "pool_sensitivity",
            "challenger_consistency",
            "pre_holdout",
            "placebo_in_space",
            "placebo_in_time",
            "loo_donors",
            "scenario_certificate",
            "fit_check",
        }
    ),
    "publisher": frozenset({"audit_claims", "export_scientific_capsule"}),
}


def _enforce_role_tool(role: LabRole, tool_name: str) -> None:
    if tool_name not in ROLE_TOOL_ALLOWLISTS.get(role, frozenset()):
        raise PermissionError(f"{role} cannot use {tool_name}")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _locked(*args: Any, **kwargs: Any) -> Any:
    raise TypeError("Frozen pre-registration")


class _List(list[Any]):
    """Immutable JSON array that retains the public list and asdict contracts."""

    __setitem__ = __delitem__ = __iadd__ = __imul__ = _locked
    append = clear = extend = insert = pop = remove = reverse = sort = _locked


class _Dict(dict[str, Any]):
    __setitem__ = __delitem__ = __ior__ = clear = pop = popitem = setdefault = update = _locked


def _immutable(value: Any) -> Any:
    if isinstance(value, dict):
        return _Dict({k: _immutable(v) for k, v in value.items()})
    if isinstance(value, list):
        return _List(_immutable(v) for v in value)
    return value


@dataclass(frozen=True)
class AmendmentRecord:
    reason: str
    triggered_by_issue_id: str
    changes: dict[str, Any]
    timestamp: str = field(default_factory=_now)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "changes", _immutable(json.loads(json.dumps(self.changes, allow_nan=False)))
        )


@dataclass(frozen=True)
class PreRegistrationSpec:
    question: str
    study_type: StudyType
    target: str
    primary_estimand: str
    secondary_estimands: list[str] = field(default_factory=list)
    required_falsifications: list[str] = field(default_factory=list)
    acceptance_thresholds: dict[str, float] = field(default_factory=dict)
    max_revisions: int = 2
    seed: int = 42
    created_utc: str = field(default_factory=_now)
    spec_sha256: str = ""
    amendments: list[AmendmentRecord] = field(default_factory=list)
    design: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (
            self.study_type not in get_args(StudyType)
            or type(self.max_revisions) is not int
            or self.max_revisions < 0
        ):
            raise ConfigError("Invalid study type or revision limit")
        if self.spec_sha256:
            self._lock()

    def _lock(self) -> None:
        for f in fields(self):
            object.__setattr__(self, f.name, _immutable(getattr(self, f.name)))

    def _digest(self) -> str:
        data = {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if f.name not in ("spec_sha256", "amendments")
        }
        raw = json.dumps(
            data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        )
        return hashlib.sha256(raw.encode()).hexdigest()

    def freeze(self) -> PreRegistrationSpec:
        if self.spec_sha256:
            self.require_integrity()
        else:
            if self.amendments:
                raise ValueError("Cannot register with pre-existing amendments")
            self._lock()
            object.__setattr__(self, "spec_sha256", self._digest())
        return self

    def verify_integrity(self) -> bool:
        try:
            return bool(self.spec_sha256) and self.spec_sha256 == self._digest()
        except (ValueError, TypeError):
            return False

    def require_integrity(self) -> None:
        if not self.verify_integrity():
            raise DataError("Invalid pre-registration digest")

    def amend(
        self, reason: str, triggered_by_issue_id: str, changes: dict[str, Any]
    ) -> AmendmentRecord:
        self.require_integrity()
        if (
            not reason.strip()
            or not triggered_by_issue_id.strip()
            or not changes
            or len(self.amendments) >= self.max_revisions
        ):
            raise ValueError("Amendment requires a reason, issue, changes and revision budget")
        entry = AmendmentRecord(reason, triggered_by_issue_id, changes)
        object.__setattr__(self, "amendments", _List([*self.amendments, entry]))
        return entry


@dataclass
class AcquisitionReport:
    gaps_detected: list[str] = field(default_factory=list)
    actions_taken: list[str] = field(default_factory=list)
    acquired_sources: list[str] = field(default_factory=list)
    offline_blocked: list[str] = field(default_factory=list)
    acquired_columns: list[str] = field(default_factory=list)


class AcquisitionRegistry:
    """Only adapters explicitly marked local may run without network permission."""

    def __init__(self) -> None:
        self._adapters: dict[str, tuple[Callable[..., pd.DataFrame], bool, dict[str, Any]]] = {}
        for name, fn in _SOURCES.items():
            self.register(name, self._lazy(fn))

    @staticmethod
    def _lazy(fn: str) -> Callable[..., pd.DataFrame]:
        def fetch(**options: Any) -> pd.DataFrame:
            from .. import io

            return getattr(io, fn)(**options)

        return fetch

    def register(
        self,
        name: str,
        adapter: Callable[..., pd.DataFrame],
        *,
        requires_network: bool = True,
        **options: Any,
    ) -> None:
        _enforce_role_tool("acquisition", name)
        if name not in _SOURCES or type(requires_network) is not bool:
            raise ConfigError("Unknown acquisition source or invalid network flag")
        self._adapters[name] = (adapter, requires_network, options)

    def configure(self, name: str, **options: Any) -> None:
        fn, external, _ = self._adapters[name]
        self.register(name, fn, requires_network=external, **options)

    def fetch(self, name: str, *, allow_network: bool = False) -> pd.DataFrame:
        _enforce_role_tool("acquisition", name)
        fn, external, options = self._adapters[name]
        if external is not False and allow_network is not True:
            raise PermissionError("Offline acquisition")
        return fn(**options)


@dataclass
class LabConfig:
    backend: str = "lightgbm"
    autonomy_budget: AutonomyBudget = field(default_factory=AutonomyBudget)
    max_revisions: int = 2
    allow_network: bool = False
    seed: int = 42
    n_cores: int = 1
    output_dir: str | Path | None = None
    memory_store: EpisodicMemoryStore | None = None
    acquisition_registry: AcquisitionRegistry | None = None
    unit_col: str | None = None
    treated_unit: str | None = None
    cutoff: str | pd.Timestamp | None = None
    site_col: str | None = None
    counterfactual_met_shifts: dict[str, float] | None = None
    model_config: dict[str, Any] = field(default_factory=dict)
    normalise_config: dict[str, Any] = field(default_factory=dict)
    allow_log_correction: bool = True
    allow_dml_challenger: bool = True
    allow_world_model_challenger: bool = True
    study_type: StudyType | None = None


@dataclass
class BlockingIssue:
    issue_id: str
    code: str
    domain: str
    message: str
    metric_name: str = ""
    metric_value: Any = None
    threshold: float | None = None
    suggested_action: str = ""


@dataclass
class RedTeamReport:
    passed: bool = True
    blocking_issues: list[BlockingIssue] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    falsification_metrics: dict[str, Any] = field(default_factory=dict)
    checked_falsifications: list[str] = field(default_factory=list)

    def block(
        self,
        code: str,
        domain: str,
        message: str,
        key: str = "",
        value: Any = None,
        limit: float | None = None,
        action: str = "",
    ) -> None:
        self.passed = False
        self.blocking_issues.append(
            BlockingIssue(
                f"{code}-{len(self.blocking_issues) + 1}",
                code,
                domain,
                message,
                key,
                value,
                limit,
                action,
            )
        )


_TREND_CHECKS = [
    "shuffle_control",
    "coordinate_stress",
    "support_stress",
    "pool_sensitivity",
    "challenger_consistency",
    "fit_check",
]


class ResearchArchitect:
    def plan(
        self, df: pd.DataFrame, question: str, target: str, met: list[str], cfg: LabConfig
    ) -> tuple[PreRegistrationSpec, ResearchGraph, DatasetFingerprint, list[MemoryPrior]]:
        _enforce_role_tool("architect", "profile")
        fp = fingerprint_dataframe(df, target, met, unit_col=cfg.unit_col or cfg.site_col)
        priors = []
        if cfg.memory_store:
            _enforce_role_tool("architect", "recommend_priors")
            priors = cfg.memory_store.recommend_priors(fp)
        kind: StudyType
        if any(x is not None for x in (cfg.unit_col, cfg.cutoff, cfg.treated_unit)):
            if (
                cfg.unit_col is None
                or cfg.cutoff is None
                or cfg.treated_unit is None
                or cfg.counterfactual_met_shifts
            ):
                raise ConfigError("SCM requires unit, treatment and cutoff without shifts")
            kind = "policy_scm"
        elif cfg.counterfactual_met_shifts:
            kind = "counterfactual_scenario"
        elif cfg.site_col and (fp.is_panel or cfg.study_type == "multisite_policy"):
            kind = "multisite_policy"
        elif cfg.study_type == "event_attribution" or (
            not cfg.study_type and re.search(r"\b(event|shock|episode)\b", question, re.I)
        ):
            kind = "event_attribution"
        else:
            kind = "deweather_trend"
        if cfg.study_type and cfg.study_type != kind:
            raise ConfigError("Study type conflicts with supplied design")
        estimands = {
            "deweather_trend": "daily normalised Theil-Sen slope",
            "policy_scm": "post-intervention ATT",
            "counterfactual_scenario": "mean counterfactual difference",
            "multisite_policy": "site-specific normalised slopes",
            "event_attribution": "paired weather-adjusted series",
        }
        checks = _TREND_CHECKS
        if kind == "policy_scm":
            checks = [
                "pre_holdout",
                "placebo_in_space",
                "placebo_in_time",
                "loo_donors",
                "challenger_consistency",
            ]
        elif kind == "counterfactual_scenario":
            checks = ["support_stress", "scenario_certificate"]
        _enforce_role_tool("architect", "freeze")
        spec = PreRegistrationSpec(
            question,
            kind,
            target,
            estimands[kind],
            required_falsifications=checks,
            acceptance_thresholds={
                "interaction_rho_lb_raw": 0.15,
                "extrapolation_rate": 0.25,
                "scm_pre_r2": 0.30,
                "placebo_ratio": 0.5,
                "min_r2": 0.4,
                "residual_weather": 0.25,
                "loo_limit": 12,
            },
            max_revisions=cfg.max_revisions,
            seed=cfg.seed,
            design=dict(
                backend=cfg.backend,
                unit_col=cfg.unit_col,
                treated_unit=cfg.treated_unit,
                site_col=cfg.site_col,
                cutoff=str(cfg.cutoff) if cfg.cutoff is not None else None,
                met=met,
                shifts=cfg.counterfactual_met_shifts,
                allow_log_correction=cfg.allow_log_correction,
                allow_dml_challenger=cfg.allow_dml_challenger,
                allow_world_model_challenger=cfg.allow_world_model_challenger,
            ),
        ).freeze()
        graph = ResearchGraph(
            [
                HypothesisNode(
                    "study-0",
                    kind,
                    spec.primary_estimand,
                    "run_autopilot",
                    pass_criteria=", ".join(checks),
                )
            ]
        )
        return spec, graph, fp, priors

    def revise(self, spec: PreRegistrationSpec, graph: ResearchGraph, issue: BlockingIssue) -> None:
        _enforce_role_tool("architect", "amend")
        idx = len(spec.amendments)
        spec.amend(issue.message, issue.issue_id, {issue.suggested_action: True})
        graph.branch_on_refutation(
            f"study-{idx}",
            [
                HypothesisNode(
                    f"study-{idx + 1}",
                    issue.suggested_action,
                    spec.primary_estimand,
                    "run_autopilot",
                    created_reason=issue.issue_id,
                )
            ],
        )


class DataAcquisitionAgent:
    def __init__(
        self, registry: AcquisitionRegistry | None = None, *, allow_network: bool = False
    ) -> None:
        self.registry = registry or AcquisitionRegistry()
        self.allow_network = allow_network

    def acquire(
        self, df: pd.DataFrame, spec: PreRegistrationSpec, *, budget: AutonomyBudget | None = None
    ) -> tuple[pd.DataFrame, AcquisitionReport]:
        _enforce_role_tool("acquisition", "inspect_gaps")
        spec.require_integrity()
        report = AcquisitionReport()
        panel = spec.design["unit_col"]
        met = spec.design["met"]
        gaps: dict[str, list[str]] = {}
        if panel:
            if df[panel].nunique() < 3:
                gaps["small_donor_pool"] = ["openaq", "ukaq", "eea"]
        else:
            if not met or any(c not in df or df[c].isna().any() for c in met):
                gaps["missing_meteorology"] = ["openmeteo", "era5"]
            if not {"sonde", "blh_sonde", "sonde_blh"} & set(df) and (
                re.search(r"diurnal|eiv|night", spec.question, re.I)
                or "blh" not in df
                and df.date.dt.hour.nunique() > 1
            ):
                gaps["missing_blh_or_sonde"] = ["era5"]
            if not any(str(c).startswith("traj") for c in df):
                gaps["missing_trajectories"] = ["trajectory"]
        report.gaps_detected = list(gaps)
        frame = df.copy()
        for gap, sources in gaps.items():
            blocked = False
            for source in sources:
                try:
                    _enforce_role_tool("acquisition", "fetch")
                    if budget is not None and (
                        not budget.check_available() or not budget.check_available(source)
                    ):
                        report.actions_taken.append(f"{source} excluded by autonomy budget")
                        continue
                    extra = self.registry.fetch(source, allow_network=self.allow_network)
                    if budget is not None:
                        budget.consumed_jobs += 1
                    if not isinstance(extra, pd.DataFrame) or extra.empty:
                        raise DataError("No acquired rows")
                    if isinstance(extra.index, pd.DatetimeIndex) and "date" not in extra:
                        extra = extra.rename_axis("date").reset_index()
                    extra = extra.copy()
                    extra["date"] = pd.to_datetime(extra["date"])
                    if panel:
                        new = extra.loc[~extra[panel].astype(str).isin(frame[panel].astype(str))]
                        if new.empty or spec.target not in new:
                            raise DataError("No additional donors")
                        frame = pd.concat([frame, new], ignore_index=True)
                    else:
                        keys = ["date"] + (
                            [spec.design["site_col"]] if spec.design["site_col"] else []
                        )
                        cols = [
                            c
                            for c in extra
                            if c not in (*keys, spec.target)
                            and (
                                c in met
                                or role(str(c)) == "met"
                                or str(c).startswith(("traj", "sonde"))
                            )
                        ]
                        incoming = extra.set_index(keys)[cols].reindex(frame.set_index(keys).index)
                        if not incoming.notna().any().any():
                            raise DataError("No aligned predictors")
                        for c in cols:
                            values = incoming[c].to_numpy()
                            frame[c] = (
                                frame[c].where(frame[c].notna(), values) if c in frame else values
                            )
                            col_name = str(c)
                            if col_name not in report.acquired_columns:
                                report.acquired_columns.append(col_name)
                    report.actions_taken.append(f"{gap}: joined {source}")
                    report.acquired_sources.append(source)
                    break
                except PermissionError:
                    blocked = True
                except (
                    NormetError,
                    ValueError,
                    TypeError,
                    KeyError,
                    ImportError,
                    OSError,
                    RuntimeError,
                ) as exc:
                    report.actions_taken.append(f"{source} unavailable ({type(exc).__name__})")
            else:
                if blocked:
                    report.offline_blocked.append(gap)
        return frame, report


@dataclass
class ExecutionBundle:
    autopilot_result: AutopilotResult | None
    site_results: dict[str, AutopilotResult]
    signals: DiagnosticSignals
    facts: FactStore
    research_graph: ResearchGraph
    narrative_summary: str
    artifact_paths: list[str] = field(default_factory=list)
    site_failures: dict[str, str] = field(default_factory=dict)
    met_cols: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class SkepticBrief:
    spec: PreRegistrationSpec
    signals: DiagnosticSignals
    facts: FactStore
    df: pd.DataFrame
    execution_metrics: dict[str, Any]
    result_frames: dict[str, pd.DataFrame]


_FAILURES = (
    ValueError,
    TypeError,
    KeyError,
    ArithmeticError,
    NormetError,
    RuntimeError,
    ImportError,
    np.linalg.LinAlgError,
)


class ComputeExecutor:
    def execute(
        self,
        df: pd.DataFrame,
        spec: PreRegistrationSpec,
        graph: ResearchGraph,
        cfg: LabConfig,
        *,
        extra_met: Sequence[str] = (),
    ) -> ExecutionBundle:
        spec.require_integrity()
        design = spec.design
        updates = {k: v for a in spec.amendments for k, v in a.changes.items()}
        met = [c for c in design["met"] if c in df and df[c].notna().any()]
        if not design["met"]:
            met = [
                str(c)
                for c in df
                if c not in (spec.target, design["site_col"], design["unit_col"])
                and role(str(c)) == "met"
                and df[c].notna().any()
            ]
        for col in extra_met:
            if (
                col not in met
                and col in df
                and col not in (spec.target, "date", design["site_col"], design["unit_col"])
                and df[col].notna().any()
            ):
                met.append(col)
        if set(design["met"]) - set(met):
            raise DataError("A registered predictor is missing or entirely empty")
        if updates.get("make_met_features"):
            from ..utils.featureeng import add_met_physics_features

            _enforce_role_tool("executor", "make_met_features")
            augmented = add_met_physics_features(df[["date", *met]].copy())
            for name in augmented:
                if name not in df and augmented[name].notna().any():
                    df[name] = augmented[name]
                    met.append(name)
        if (
            design["backend"] == "chronos"
            and not cfg.allow_network
            and not any(cfg.model_config.get(k) is not None for k in ("pipeline", "estimator"))
        ):
            raise ConfigError("Offline Chronos requires an injected runtime")
        ap = AutopilotConfig(
            backend=design["backend"],
            seed=spec.seed,
            n_cores=cfg.n_cores,
            unit_col=design["unit_col"],
            treated_unit=design["treated_unit"],
            cutoff=design["cutoff"],
            counterfactual_met_shifts=design["shifts"],
            model_config=cfg.model_config,
            normalise_config=cfg.normalise_config,
            allow_log_correction=updates.get(
                "allow_log_correction", design["allow_log_correction"]
            ),
            allow_dml_challenger=design["allow_dml_challenger"],
            allow_world_model_challenger=design["allow_world_model_challenger"],
        )

        def run(frame: pd.DataFrame) -> AutopilotResult:
            _enforce_role_tool("executor", "run_autopilot")
            if not cfg.autonomy_budget.check_available("run_autopilot"):
                raise ConfigError("Autonomy budget exhausted")
            cfg.autonomy_budget.consumed_jobs += 1
            return run_autopilot(frame, spec.target, covariates=met, config=ap)

        if spec.study_type != "multisite_policy":
            result = run(df)
            facts = FactStore(result.facts.query())
            if result.world_model_rollout is not None:
                diff = float(result.world_model_rollout.difference[spec.target].mean())
                if math.isfinite(diff):
                    facts.add(
                        FactRecord(
                            "scenario_difference",
                            "scenario_difference",
                            diff,
                            source_tool="world_model",
                        )
                    )
            if spec.study_type == "event_attribution" and result.normalised is not None:
                facts.add(
                    FactRecord(
                        "paired_mean",
                        "paired_mean",
                        float(result.normalised["paired"].mean()),
                        series_kind="paired",
                        source_tool=result.selected_route,
                    )
                )
            return ExecutionBundle(
                result, {}, result.signals, facts, graph, result.summary(), met_cols=met
            )
        sites: dict[str, AutopilotResult] = {}
        errors = {}
        facts = FactStore()
        for site, frame in df.groupby(design["site_col"], sort=True, dropna=False, observed=True):
            key = str(site)
            try:
                if bool(pd.isna(site)):
                    raise DataError("Missing site identifier")
                # One string in one site can give the entire stacked column
                # object dtype. Validate numeric data within each site only.
                frame = frame.copy()
                for name in (spec.target, *met):
                    frame[name] = pd.to_numeric(frame[name], errors="raise")
                r = run(frame)
                if r.normalised is None:
                    raise DataError("No site estimate")
                sites[key] = r
                for f in r.facts.query():
                    facts.add(replace(f, fact_id=f"{key}/{f.fact_id}"))
            except _FAILURES as exc:
                errors[key] = f"{type(exc).__name__}: {exc}"
        signals = DiagnosticSignals(n_units=len(sites) + len(errors), n_rows=len(df), is_panel=True)
        return ExecutionBundle(
            None,
            sites,
            signals,
            facts,
            graph,
            f"{len(sites)} completed, {len(errors)} failed",
            site_failures=errors,
            met_cols=met,
        )


def _brief(
    spec: PreRegistrationSpec, frame: pd.DataFrame, result: AutopilotResult, met: list[str]
) -> SkepticBrief:
    # Explicit projections only. Never serialize the result, branch notes, or graph here.
    frames: dict[str, pd.DataFrame] = {}
    metrics: dict[str, Any] = {"met_cols": list(met)}
    if result.normalised is not None:
        frames["normalised"] = result.normalised
    if result.scm_result:
        frames.update(result.scm_result["estimators"])
    if result.world_model_rollout is not None:
        cert = result.world_model_rollout.separability_certificate
        metrics.update(
            {k: cert.get(k) for k in ("model_separable", "scenario_in_support", "reliable")}
        )
    return SkepticBrief(spec, result.signals, result.facts, frame, metrics, frames)


class SkepticReviewer:
    """Independent placebo fits and evidence checks. No executor prose or model objects."""

    def review(self, brief: SkepticBrief) -> RedTeamReport:
        brief.spec.require_integrity()
        report = RedTeamReport()
        for check in brief.spec.required_falsifications:
            _enforce_role_tool("skeptic", check)
            report.checked_falsifications.append(check)
            try:
                if check in ("pre_holdout", "placebo_in_space", "placebo_in_time", "loo_donors"):
                    self._panel(brief, check, report)
                elif check == "shuffle_control":
                    self._shuffle(brief, report)
                else:
                    self._signals(brief, check, report)
            except _FAILURES as exc:
                report.block("CHECK_FAILED", check, f"{check} unavailable ({type(exc).__name__})")
        return report

    @staticmethod
    def _signals(b: SkepticBrief, check: str, r: RedTeamReport) -> None:
        s = b.signals
        limits = b.spec.acceptance_thresholds
        m = r.falsification_metrics
        if check == "coordinate_stress":
            key = "interaction_rho_lb_raw"
            value = m[key] = s.interaction_rho_lb_raw
            threshold = limits.get(key, 0.15)
            m["log_transform"] = s.log_transform
            if (
                s.recommended_coordinate == "log1p"
                and value is not None
                and value > threshold
                and not s.log_transform
            ):
                r.block(
                    "COORDINATE_MISMATCH",
                    check,
                    "Multiplicative heterogeneity remains unresolved.",
                    key,
                    value,
                    threshold,
                    "allow_log_correction",
                )
        elif check == "challenger_consistency":
            m["challenger_sign_consistent"] = s.challenger_sign_consistent
            if s.challenger_sign_consistent is False:
                r.block(
                    "CHALLENGER_DISAGREEMENT",
                    check,
                    "Estimates disagree in sign.",
                    "challenger_sign_consistent",
                    False,
                )
            elif s.challenger_sign_consistent is None:
                r.warnings.append("No independent sign comparison available.")
        elif check == "fit_check":
            skill = s.test_r2 if s.test_r2 is not None else s.cv_r2
            m["held_out_r2"] = skill
            minimum = limits.get("min_r2", 0.4)
            if skill is not None and skill < minimum:
                r.block(
                    "WEAK_FIT",
                    check,
                    "Weak predictive fit.",
                    "held_out_r2",
                    skill,
                    minimum,
                    "make_met_features",
                )
        elif check == "support_stress":
            rate = max(
                (v for v in (s.scenario_extrapolation_rate, s.extrapolation_rate) if v is not None),
                default=None,
            )
            m["extrapolation_rate"] = rate
            limit = limits.get("extrapolation_rate", 0.25)
            if s.scenario_in_support is False or (rate is not None and rate > limit):
                r.block(
                    "OUT_OF_SUPPORT",
                    check,
                    "Extrapolation or unsupported scenario.",
                    "extrapolation_rate",
                    rate,
                    limit,
                )
        elif check == "pool_sensitivity":
            from ..analysis.diagnostics import support_audit

            # A different reference period can remove support even when the
            # full resampling pool looks adequate. Check both time directions.
            cols = b.execution_metrics["met_cols"]
            pool = b.df.sort_values("date")[cols]
            early, late = pool.iloc[: len(pool) // 2], pool.iloc[len(pool) // 2 :]
            for name, left, right in (
                ("early_in_late", early, late),
                ("late_in_early", late, early),
            ):
                rate = float(support_audit(left, right, cols)["extrapolation_rate"])
                m[name] = rate if math.isfinite(rate) else None
                if not math.isfinite(rate) or rate > limits.get("extrapolation_rate", 0.25):
                    r.warnings.append("Cross-period weather support is limited or unavailable.")
        elif check == "scenario_certificate":
            from ..analysis.diagnostics import support_audit

            cols = b.execution_metrics["met_cols"]
            shifted = b.df[cols].copy()
            for col, shift in b.spec.design["shifts"].items():
                shifted[col] = shifted[col] + shift
            audit = support_audit(shifted, b.df, cols)
            m["scenario_min_range_support"] = min(audit["per_col"].values(), default=0.0)
            if m["scenario_min_range_support"] < 1 or s.scenario_out_of_range_cols:
                r.block("SCENARIO_RANGE", check, "Shift violates measured meteorological ranges.")
            for key in ("scenario_in_support", "model_separable", "world_model_reliable"):
                cert = b.execution_metrics.get("reliable" if key == "world_model_reliable" else key)
                m[key] = getattr(s, key) is True and bool(cert)
                if not m[key]:
                    r.block(
                        "SCENARIO_UNVERIFIED",
                        check,
                        f"Missing or negative evidence for {key}.",
                        key,
                        False,
                    )

    @staticmethod
    def _shuffle(b: SkepticBrief, r: RedTeamReport) -> None:
        # An adjusted series may legitimately retain emissions correlated with
        # weather. Probe predictable factual errors on held-out time blocks.
        cols = b.execution_metrics["met_cols"]
        frame = b.result_frames["normalised"]
        y = frame["observed"] - frame["factual"]
        data = (
            b.df.set_index("date")[cols]
            .reindex(y.index)
            .assign(_response=y)
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )
        if len(data) < max(10, 2 * len(cols) + 2) or not cols:
            r.block("NO_CONTROL", "shuffle_control", "Too few complete rows for permutation.")
            return
        x = data[cols].to_numpy(dtype=float, copy=True)
        z = data["_response"].to_numpy(dtype=float, copy=True)
        rng = np.random.default_rng(b.spec.seed)
        blocks = np.array_split(np.arange(len(z)), 3)

        def score(matrix: np.ndarray) -> float:
            predicted = np.zeros_like(z)
            for test in blocks:
                train = np.ones(len(z), dtype=bool)
                train[test] = False
                centered = matrix - matrix[train].mean(axis=0)
                z_mean = float(z[train].mean())
                coef = np.linalg.lstsq(centered[train], z[train] - z_mean, rcond=None)[0]
                predicted[test] = z_mean + centered[test] @ coef
            ss_tot = float(np.sum((z - float(z.mean())) ** 2))
            return (
                max(0.0, 1.0 - float(np.sum((z - predicted) ** 2)) / ss_tot)
                if ss_tot > 1e-12
                else 0.0
            )

        shuffled = float(np.median([score(rng.permutation(x)) for _ in range(9)]))
        observed = score(x)
        limit = b.spec.acceptance_thresholds.get("residual_weather", 0.25)
        r.falsification_metrics.update(shuffle_control=shuffled, residual_weather_r2=observed)
        if observed - shuffled > limit:
            r.block(
                "WEATHER_LEAKAGE",
                "shuffle_control",
                "Residual weather dependence exceeds shuffled control.",
                "excess_r2",
                observed - shuffled,
                limit,
                "make_met_features",
            )

    @staticmethod
    def _panel(b: SkepticBrief, check: str, r: RedTeamReport) -> None:
        from ..causal import run_scm, select_donors
        from ..causal.donors import _MIN_DEWEATHER_ROWS
        from ..world_model._common import _align_timestamp

        s = b.signals
        limits = b.spec.acceptance_thresholds
        design = b.spec.design
        unit = design["unit_col"]
        cutoff = _align_timestamp(design["cutoff"], pd.DatetimeIndex(b.df["date"]))
        metrics = r.falsification_metrics
        if check == "pre_holdout":
            threshold = limits.get("scm_pre_r2", 0.30)
            metrics.update(scm_pre_holdout_used=s.scm_pre_holdout_used, scm_pre_r2=s.scm_pre_r2)
            if (s.scm_n_donors or 0) < 2:
                r.block(
                    "INSUFFICIENT_DONORS",
                    check,
                    "Too few usable donors.",
                    "scm_n_donors",
                    s.scm_n_donors,
                    2,
                )
            # Recompute on paired, finite held-out errors only. Never substitute
            # the in-sample effect column if the holdout is absent.
            held = b.result_frames.get("mcnnm")
            score = None
            if held is not None and "effect_holdout" in held:
                valid = (
                    held.loc[held.index < cutoff, ["observed", "effect_holdout"]]
                    .replace([np.inf, -np.inf], np.nan)
                    .dropna()
                )
                ss = float(((valid.observed - valid.observed.mean()) ** 2).sum())
                if ss > 0:
                    score = 1.0 - float((valid.effect_holdout**2).sum()) / ss
            metrics["held_out_score"] = score
            if (
                s.scm_pre_holdout_used is not True
                or s.scm_pre_r2 is None
                or score is None
                or not math.isclose(score, s.scm_pre_r2, abs_tol=1e-9)
                or score < threshold
            ):
                r.block(
                    "PRE_HOLDOUT",
                    check,
                    "Held-out pre-period fit is inadequate.",
                    "scm_pre_r2",
                    s.scm_pre_r2,
                    threshold,
                )
            return
        if check == "placebo_in_space":
            metrics["placebo_in_space"] = s.scm_placebo_p_value
            if s.scm_placebo_p_value is None:
                r.block("NO_SPATIAL_PLACEBO", check, "Missing in-space placebo evidence.")
            return
        att = b.facts.get("ascm_att")
        if att is None:
            r.block("NO_ATT", check, "Primary estimate unavailable.")
            return
        df = b.df.copy()
        df[unit] = df[unit].astype(str)
        args: dict[str, Any] = dict(
            date_col="date",
            unit_col=unit,
            treated_unit=str(design["treated_unit"]),
            outcome_col=b.spec.target,
        )
        if check == "placebo_in_time":
            df = df.loc[df.date < cutoff]
            dates = df.loc[df[unit] == args["treated_unit"], "date"].sort_values()
            minimum = _MIN_DEWEATHER_ROWS if b.execution_metrics["met_cols"] else 9
            if len(dates) < minimum + 3:
                r.block("SHORT_PRE_PERIOD", check, "Too few dates to backdate intervention.")
                return
            cutoff = pd.Timestamp(dates.iloc[max(minimum, 2 * len(dates) // 3)])
        args["cutoff_date"] = str(cutoff)
        # Repeat donor screening at the pseudo-cutoff to avoid looking ahead.
        selected = select_donors(df, met_cols=b.execution_metrics["met_cols"] or None, **args)
        donors = selected.loc[selected.selected, "unit"].tolist()
        if len(donors) < 2:
            r.block("INSUFFICIENT_DONORS", check, "Insufficient donors for sensitivity analysis.")
            return

        def estimate(pool: list[str]) -> float:
            fit = run_scm(df=df, scm_backend="ascm", donors=pool, **args)
            value = float(fit.loc[fit.index >= cutoff, "effect"].mean())
            if not math.isfinite(value):
                raise DataError("Non-finite placebo estimate")
            return value

        if check == "placebo_in_time":
            pseudo = estimate(donors)
            metrics["placebo_in_time"] = pseudo
            limit = abs(att.value) * limits.get("placebo_ratio", 0.5)
            if abs(pseudo) > limit:
                r.block(
                    "SPURIOUS_PRE_EFFECT",
                    check,
                    "Backdated intervention produced a large estimate.",
                    "placebo_in_time",
                    pseudo,
                    limit,
                )
        else:
            cap = int(limits.get("loo_limit", 12))
            if len(donors) > cap:
                r.warnings.append("Leave-one-out analysis limited to the highest ranked donors.")
            effects = [estimate([d for d in donors if d != omit]) for omit in donors[:cap]]
            metrics["loo_donors"] = len(effects)
            metrics["loo_min"] = min(effects)
            metrics["loo_max"] = max(effects)
            if any(np.sign(v) != np.sign(att.value) for v in effects):
                r.block("UNSTABLE_ATT", check, "Leave-one-out estimates change sign.")


def _review_study(
    spec: PreRegistrationSpec, frame: pd.DataFrame, bundle: ExecutionBundle
) -> tuple[RedTeamReport, EpistemicAudit]:
    reviewer = SkepticReviewer()
    if bundle.autopilot_result:
        result = bundle.autopilot_result
        report = reviewer.review(_brief(spec, frame, result, bundle.met_cols))
        source = result.epistemic_audit
        return report, replace(source, findings=list(source.findings))
    report = RedTeamReport()
    audit = EpistemicAudit("CERTIFIED", True)
    if bundle.site_failures or not bundle.site_results:
        report.block(
            "INCOMPLETE_STUDY",
            "execution",
            "One or more estimates are unavailable.",
            "failed_runs",
            len(bundle.site_failures),
        )
    for i, (key, site) in enumerate(bundle.site_results.items()):
        subset = frame[frame[spec.design["site_col"]].astype(str) == key]
        review = reviewer.review(_brief(spec, subset, site, bundle.met_cols))
        for issue in review.blocking_issues:
            report.block(
                issue.code,
                issue.domain,
                issue.message,
                issue.metric_name,
                issue.metric_value,
                issue.threshold,
                issue.suggested_action,
            )
        report.warnings.extend(review.warnings)
        report.falsification_metrics.update(
            {f"site_{i}_{k}": v for k, v in review.falsification_metrics.items()}
        )
        report.checked_falsifications = review.checked_falsifications
        audit.findings.extend(site.epistemic_audit.findings)
        if site.epistemic_audit.verdict == "REFUSED":
            report.block("SITE_REFUSED", "execution", "A site failed its epistemic audit.")
        elif site.epistemic_audit.verdict == "CAVEATED":
            audit.verdict, audit.reliable = "CAVEATED", False
    return report, audit


class SynthesisPublisher:
    def publish(
        self,
        spec: PreRegistrationSpec,
        facts: FactStore,
        audit: EpistemicAudit,
        redteam: RedTeamReport,
        graph: ResearchGraph,
    ) -> tuple[str, ClaimAuditResult]:
        spec.require_integrity()
        if (
            not graph.is_complete()
            or (not redteam.passed or redteam.blocking_issues)
            and audit.verdict != "REFUSED"
        ):
            raise DataError("Incomplete review or inconsistent verdict")
        lines = [
            "# Scientific study",
            "",
            f"**{audit.verdict}**",
            "",
            f"Target — {spec.target}",
            f"Estimand — {spec.primary_estimand}",
            f"Registration `{spec.spec_sha256}`",
            "",
        ]
        if audit.verdict == "REFUSED":
            lines.append(
                "The evidence does not support the requested conclusion. Estimates are withheld."
            )
        else:
            if audit.verdict == "CAVEATED":
                lines.append("Interpret these estimates with the limitations below.")
            lines.extend(["", "## Estimates", ""])
            for f in facts.query():
                if f.metric not in ("slope", "att", "scenario_difference", "paired_mean"):
                    continue
                if spec.study_type == "event_attribution" and f.series_kind != "paired":
                    continue
                label = "Normalised " if f.metric == "slope" else ""
                if spec.study_type == "multisite_policy":
                    label = f"Site {f.fact_id.rsplit('/', 1)[0]} — {label}"
                text = f"- {label}{f.metric} = {f.value:.8g} {f.unit}".rstrip()
                if f.p_value is not None:
                    text += f", p = {f.p_value:.8g}"
                lines.append(text)
        lines.extend(
            [
                "",
                "## Independent checks",
                "",
                ", ".join(redteam.checked_falsifications) or "Execution unavailable.",
            ]
        )
        for key, value in redteam.falsification_metrics.items():
            if type(value) in (float, int):
                name = "review_" + key
                lines.append(f"- {name} = {value:.8g}")
            else:
                lines.append(f"- {key} — {value if value is not None else 'unavailable'}")
        lines.extend(["", "## Limitations and review history", ""])
        lines.extend(f"- {f.code} — {f.message}" for f in audit.findings)
        lines.extend(f"- {a.triggered_by_issue_id} — {a.reason}" for a in spec.amendments)
        markdown = "\n".join(lines) + "\n"
        _enforce_role_tool("publisher", "audit_claims")
        claims = ClaimLedger(facts, audit).audit(markdown)
        if not claims.ok or claims.blocking_violation:
            raise DataError(f"Report failed claim audit: {claims.violations}")
        return markdown, claims


def _archive(
    directory: Path,
    *,
    spec: PreRegistrationSpec,
    signals: DiagnosticSignals,
    facts: FactStore,
    audit: EpistemicAudit,
    history: list[RedTeamReport],
    graph: ResearchGraph,
    markdown: str,
) -> tuple[str, list[str]]:
    """Package the checked report without giving the publisher the executor bundle."""
    _enforce_role_tool("publisher", "export_scientific_capsule")
    spec.require_integrity()
    if not ClaimLedger(facts, audit).audit(markdown).ok:
        raise DataError("Report changed after verification")
    files = {
        "report.md": markdown,
        "preregistration.json": json.dumps(asdict(spec), indent=2, allow_nan=False),
        "redteam_report.json": json.dumps(asdict(history[-1]), indent=2, allow_nan=False),
        "redteam_history.json": json.dumps([asdict(r) for r in history], indent=2, allow_nan=False),
    }
    artifacts = []
    for name, text in files.items():
        path = directory / name
        with atomic_output(path) as tmp:
            tmp.write_text(text, encoding="utf-8")
        artifacts.append(path)
    path = export_scientific_capsule(
        directory / "capsule.zip",
        signals=signals,
        epistemic_audit=audit,
        facts=facts,
        research_graph=graph,
        commands=[
            {
                "function": "ScientificLabOrchestrator.run",
                "spec_sha256": spec.spec_sha256,
            }
        ],
        artifacts=artifacts,
    )
    if not verify_scientific_capsule(path).ok:
        raise DataError("Lab capsule failed verification")
    return str(path), list(map(str, artifacts))


@dataclass
class LabStudyResult:
    spec: PreRegistrationSpec
    acquisition: AcquisitionReport
    execution: ExecutionBundle
    redteam_history: list[RedTeamReport]
    final_audit: EpistemicAudit
    claim_audit: ClaimAuditResult
    facts: FactStore
    research_graph: ResearchGraph
    report_markdown: str
    capsule_path: str | None
    memory_priors_used: list[MemoryPrior]
    revision_count: int

    def to_dict(self) -> dict[str, Any]:
        b = self.execution
        return dict(
            spec=asdict(self.spec),
            acquisition=asdict(self.acquisition),
            execution=dict(
                autopilot_result=b.autopilot_result.to_dict() if b.autopilot_result else None,
                site_results={k: v.to_dict() for k, v in b.site_results.items()},
                site_failures=b.site_failures,
                signals=b.signals.to_dict(),
                artifact_paths=b.artifact_paths,
                narrative_summary=b.narrative_summary,
            ),
            redteam_history=[asdict(r) for r in self.redteam_history],
            final_audit=self.final_audit.to_dict(),
            claim_audit=self.claim_audit.to_dict(),
            facts=self.facts.to_dict(),
            research_graph=self.research_graph.to_dict(),
            report_markdown=self.report_markdown,
            capsule_path=self.capsule_path,
            memory_priors_used=[asdict(p) for p in self.memory_priors_used],
            revision_count=self.revision_count,
        )

    def summary(self) -> str:
        return f"{self.spec.study_type} — {self.final_audit.verdict}, revisions {self.revision_count}, failed runs {len(self.execution.site_failures)}"


class ScientificLabOrchestrator:
    def __init__(self, config: LabConfig | None = None) -> None:
        self.config = config or LabConfig()

    def run(
        self,
        df: pd.DataFrame,
        question: str,
        target: str | None = None,
        *,
        met_cols: Sequence[str] | None = None,
        covariates: Sequence[str] | None = None,
        date_col: str | None = None,
        config: LabConfig | None = None,
    ) -> LabStudyResult:
        cfg = config or self.config
        budget = cfg.autonomy_budget
        frame = df.copy()
        date = date_col or next(
            (c for c in ("date", "datetime", "timestamp", "time") if c in frame), None
        )
        if date:
            frame = frame.rename(columns={date: "date"})
        elif isinstance(frame.index, pd.DatetimeIndex):
            frame["date"] = frame.index
        if "date" not in frame or not frame.columns.is_unique:
            raise DataError("Unique columns and timestamps required")
        frame = frame.reset_index(drop=True)
        frame["date"] = pd.to_datetime(frame.date, errors="coerce")
        if cfg.site_col:
            frame[cfg.site_col] = frame[cfg.site_col].astype("string")
        if target is None:
            pollutants = [str(c) for c in frame if role(str(c)) == "pollutant"]
            target = (
                "value" if "value" in frame else pollutants[0] if len(pollutants) == 1 else None
            )
        if target is None or target not in frame:
            raise DataError("Provide a target")
        predictors = met_cols if met_cols is not None else covariates
        met = list(
            dict.fromkeys(
                c
                for c in (
                    predictors
                    if predictors is not None
                    else [str(k) for k in frame if role(str(k)) == "met"]
                )
                if c not in (target, "date", cfg.site_col, cfg.unit_col)
            )
        )
        architect = ResearchArchitect()
        spec, graph, fp, priors = architect.plan(frame, question, target, met, cfg)
        frame, acquisition = DataAcquisitionAgent(
            cfg.acquisition_registry, allow_network=cfg.allow_network
        ).acquire(frame, spec, budget=budget)
        history = []
        for revision in range(spec.max_revisions + 1):
            node = f"study-{revision}"
            graph.mark_running(node)
            working = frame.copy()
            try:
                if not budget.check_available() or not budget.check_available("run_autopilot"):
                    raise ConfigError("Autonomy budget exhausted")
                budget.consumed_rounds += 1
                exec_kw = (
                    {"extra_met": acquisition.acquired_columns}
                    if acquisition.acquired_columns
                    else {}
                )
                bundle = ComputeExecutor().execute(working, spec, graph, cfg, **exec_kw)
            except _FAILURES as exc:
                bundle = ExecutionBundle(
                    None,
                    {},
                    DiagnosticSignals(),
                    FactStore(),
                    graph,
                    "Execution failed",
                    site_failures={"study": str(exc)},
                )
            review, audit = _review_study(spec, working, bundle)
            if budget.elapsed_seconds >= budget.max_wall_seconds:
                review.block("TIME_LIMIT", "budget", "Wall time exceeded.")
            history.append(review)
            if review.passed and not review.blocking_issues:
                if audit.verdict == "REFUSED":
                    graph.mark_refuted(node, audit.verdict)
                else:
                    graph.mark_supported(node, audit.verdict)
                break
            graph.mark_refuted(node, ", ".join(i.code for i in review.blocking_issues))
            attempted = {key for a in spec.amendments for key in a.changes}
            if cfg.allow_log_correction:
                attempted.add("allow_log_correction")
            issue = next(
                (
                    i
                    for action in ("allow_log_correction", "make_met_features")
                    for i in review.blocking_issues
                    if i.suggested_action == action and action not in attempted
                ),
                None,
            )
            if (
                issue is None
                or revision >= spec.max_revisions
                or not budget.check_available(correction=True)
                or not budget.check_available("run_autopilot")
                or spec.study_type in ("policy_scm", "counterfactual_scenario")
            ):
                break
            architect.revise(spec, graph, issue)
            budget.consumed_corrections += 1
        if not review.passed or review.blocking_issues:
            audit.verdict, audit.reliable = "REFUSED", False
            audit.findings.extend(
                EpistemicFinding(
                    i.code,
                    "blocking",
                    i.domain,
                    i.message,
                    i.metric_name,
                    i.metric_value,
                    i.threshold,
                    i.suggested_action,
                )
                for i in review.blocking_issues
            )
        if review.warnings:
            audit.findings.extend(
                EpistemicFinding("W_REVIEW", "warning", "review", w)
                for w in dict.fromkeys(review.warnings)
            )
            if audit.verdict == "CERTIFIED":
                audit.verdict, audit.reliable = "CAVEATED", False
        for key, value in review.falsification_metrics.items():
            if type(value) in (float, int):
                name = "review_" + key
                bundle.facts.add(
                    FactRecord(name, name, value, series_kind="diagnostic", source_tool="skeptic")
                )
        publisher = SynthesisPublisher()
        markdown, claims = publisher.publish(spec, bundle.facts, audit, review, graph)
        result = LabStudyResult(
            spec,
            acquisition,
            bundle,
            history,
            audit,
            claims,
            bundle.facts,
            graph,
            markdown,
            None,
            priors,
            len(spec.amendments),
        )
        if cfg.output_dir is not None:
            result.capsule_path, bundle.artifact_paths = _archive(
                Path(cfg.output_dir),
                spec=spec,
                signals=bundle.signals,
                facts=bundle.facts,
                audit=audit,
                history=history,
                graph=graph,
                markdown=markdown,
            )
        if cfg.memory_store:
            route = (
                bundle.autopilot_result.selected_route
                if bundle.autopilot_result
                else "multisite"
                if bundle.site_results
                else "unavailable"
            )
            cfg.memory_store.record_episode(
                fp,
                traps_detected=[f.code for f in audit.findings],
                winning_route=route,
                verdict=audit.verdict,
                metrics={**bundle.signals.to_dict(), "revision_count": result.revision_count},
                redteam_issues=[i.code for report in history for i in report.blocking_issues],
                spec_sha256=spec.spec_sha256,
            )
        return result
