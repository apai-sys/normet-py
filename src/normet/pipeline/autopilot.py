"""Deterministic, diagnostic-driven routing for single-site, scenario and panel data."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..analysis.diagnostics import diagnose_normalisation
from ..analysis.trend import theil_sen, trend
from ..core.engine import resolve_engine
from ..core.epistemic import (
    ClaimKind,
    DiagnosticSignals,
    EpistemicAudit,
    EpistemicFinding,
    FactRecord,
    FactStore,
    evaluate_epistemic_audit,
    export_scientific_capsule,
    extract_diagnostic_signals,
)
from ..core.exceptions import ConfigError, DataError, NormetError
from ..core.research_graph import HypothesisNode, ResearchGraph
from ..core.specs import CausalMetSchema
from ..utils._atomic import atomic_output
from ..utils.cv import cv_score
from ..utils.metrics import modStats
from ..utils.prepare import add_date_variables
from ..utils.profile import panel_units, role
from ..world_model.latent_wm import SeparableWorldModel, WorldModelConfig
from .do_all import do_all

_CALENDAR = ("date_unix", "day_julian", "weekday", "hour")
_TEMPS = {"temperature", "temp", "t2m", "temperature_2m", "air_temp", "air_temperature"}
_BLH = {"blh", "pblh", "boundary_layer_height", "mixdepth"}
_WINDS = {"ws", "wind_speed", "ws10", "windspeed", "wspd"}
_BRANCH_ERRORS = (NormetError, ValueError, ImportError, ArithmeticError, np.linalg.LinAlgError)


@dataclass
class AutopilotConfig:
    backend: str = "lightgbm"
    allow_log_correction: bool = True
    allow_mediation_branch: bool = True
    allow_eiv_branch: bool = True
    allow_ox_branch: bool = True
    allow_world_model_challenger: bool = True
    allow_dml_challenger: bool = True
    max_correction_rounds: int = 2
    min_r2_accept: float = 0.40
    seed: int = 42
    n_cores: int | None = None
    model_config: dict[str, Any] = field(default_factory=dict)
    normalise_config: dict[str, Any] = field(default_factory=dict)
    output_dir: str | Path | None = None
    cutoff: str | pd.Timestamp | None = None
    unit_col: str | None = None
    treated_unit: str | None = None
    counterfactual_met_shifts: dict[str, float] | None = None
    allow_iv_challenger: bool = True
    feedback_schema: CausalMetSchema | None = None


@dataclass
class AutopilotBranchRecord:
    branch_id: str
    stage: str
    reason: str
    route: str
    metrics: dict[str, Any]
    accepted: bool
    duration_s: float
    notes: str = ""


@dataclass
class AutopilotResult:
    selected_route: str
    normalised: pd.DataFrame | None
    scm_result: dict[str, Any] | None
    world_model_rollout: Any | None
    signals: DiagnosticSignals
    epistemic_audit: EpistemicAudit
    facts: FactStore
    branches: list[AutopilotBranchRecord]
    arbitration: dict[str, Any]
    capsule_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON summary. Large series stay in their CSVs and in-memory results."""
        return {
            "selected_route": self.selected_route,
            "signals": self.signals.to_dict(),
            "epistemic_audit": self.epistemic_audit.to_dict(),
            "facts": self.facts.to_dict(),
            "branches": [asdict(b) for b in self.branches],
            "arbitration": self.arbitration,
            "capsule_path": self.capsule_path,
        }

    def summary(self) -> str:
        audit = self.epistemic_audit
        text = f"{self.selected_route} — {audit.verdict}"
        if audit.verdict == "REFUSED":
            text += " — evidence does not support this claim."
        return "\n".join([text, *(f"{f.code} {f.message}" for f in audit.findings)])


@dataclass
class _Study:
    frame: pd.DataFrame
    target: str
    met: list[str]
    cfg: AutopilotConfig
    profile: dict[str, Any]
    branches: list[AutopilotBranchRecord] = field(default_factory=list)
    facts: FactStore = field(default_factory=FactStore)

    @property
    def samples(self) -> int:
        return int(self.cfg.normalise_config.get("n_samples", 100))

    @property
    def covariates(self) -> list[str]:
        return [*self.met, *_CALENDAR]

    def column(self, names: set[str]) -> str | None:
        return next((c for c in self.met if c.lower() in names), None)

    def record(
        self,
        stage: str,
        route: str,
        reason: str,
        started: float,
        metrics: dict[str, Any] | None = None,
        *,
        accepted: bool = True,
        notes: str = "",
    ) -> None:
        self.branches.append(
            AutopilotBranchRecord(
                f"b{len(self.branches) + 1}",
                stage,
                reason,
                route,
                metrics or {},
                accepted,
                time.monotonic() - started,
                notes,
            )
        )


def _profile(
    df: pd.DataFrame,
    target: str | None,
    covariates: Sequence[str] | None,
    cfg: AutopilotConfig,
    date_col: str | None,
) -> _Study:
    if df.empty or not df.columns.is_unique:
        raise DataError("Provide a non-empty table with unique columns")
    frame = df.copy()
    if any(not isinstance(c, str) for c in frame):
        raise DataError("Autopilot requires string column names")
    cols = {str(c).lower(): str(c) for c in frame}
    stamp = date_col or next(
        (cols[c] for c in ("date", "datetime", "timestamp", "time") if c in cols), None
    )
    if stamp is None and isinstance(df.index, pd.DatetimeIndex):
        frame["date"] = df.index
    elif stamp is not None and stamp in frame:
        if stamp != "date" and "date" in frame:
            raise DataError("Multiple date columns")
        frame = frame.rename(columns={stamp: "date"})
    else:
        raise DataError("A date column or DatetimeIndex is required")
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    if frame["date"].isna().any():
        raise DataError("Dates contain missing or invalid timestamps")
    frame = frame.reset_index(drop=True).sort_values("date", kind="stable").reset_index(drop=True)
    candidates = [
        str(c)
        for c in frame
        if c not in ("date", cfg.unit_col, *_CALENDAR)
        and pd.api.types.is_numeric_dtype(frame[c])
        and frame[c].notna().any()
    ]
    if target is None:
        pollutants = [c for c in candidates if role(c) == "pollutant"]
        other = [c for c in candidates if role(c) == "other"]
        target = (
            "value"
            if "value" in candidates
            else pollutants[0]
            if len(pollutants) == 1
            else (other[0] if not pollutants and len(other) == 1 else None)
        )
    if target is None or target not in candidates:
        raise DataError("Specify one non-empty numeric target")
    if covariates is not None and (missing := set(covariates) - set(frame) - set(_CALENDAR)):
        raise DataError(f"Missing covariates {sorted(missing)}")
    met = [
        c
        for c in candidates
        if c != target and (role(c) == "met" if covariates is None else c in covariates)
    ]
    if cfg.feedback_schema is not None and covariates is None:
        met.extend(
            c
            for c in cfg.feedback_schema.feedback_prone
            if c in candidates and c not in met and c != target
        )
    panel = panel_units(frame)
    if cfg.unit_col and cfg.unit_col not in frame:
        raise DataError("Unknown panel unit column")
    if cfg.unit_col:
        if frame[cfg.unit_col].isna().any():
            raise DataError("Panel unit identifiers cannot be missing")
        frame[cfg.unit_col] = frame[cfg.unit_col].astype(str)
        if frame.duplicated(["date", cfg.unit_col]).any():
            raise DataError("Panel unit and timestamp pairs must be unique")
    units = int(frame[cfg.unit_col].nunique()) if cfg.unit_col else panel[1] if panel else 1
    dates = frame.date.drop_duplicates()
    if len(dates) < 2:
        raise DataError("At least two distinct dates are required")
    if not cfg.unit_col and frame.date.duplicated().any():
        raise DataError("Repeated timestamps require a panel design")
    if not cfg.unit_col and not met:
        raise DataError("No usable meteorological covariates")
    profile = dict(
        n_rows=len(frame),
        span_days=(dates.iloc[-1] - dates.iloc[0]).total_seconds() / 86400,
        step_hours=float(
            np.median(np.diff(pd.DatetimeIndex(dates).as_unit("ns").astype("int64"))) / 3.6e12
        ),
        missing_fraction=float(frame[[target, *met]].isna().to_numpy().mean()),
        has_photochemical_triplet={"o3", "no2"} <= cols.keys(),
        is_panel=units > 1,
        n_units=units,
        has_cutoff=cfg.cutoff is not None,
    )
    return _Study(frame, target, met, cfg, profile)


def _finite(value: Any) -> float | None:
    return float(value) if value is not None and math.isfinite(value) else None


def _compare(
    points: dict[str, float], daily: dict[str, pd.Series], signals: DiagnosticSignals
) -> dict[str, Any]:
    if not points:
        return {}
    primary = next(iter(points))
    others = list(points)[1:]
    correlations: dict[str, float | None] = {}
    if others:
        signals.challenger_routes = others
        signals.challenger_sign_consistent = len({np.sign(v) for v in points.values()}) == 1
        for route in others:
            if primary in daily and route in daily:
                both = pd.concat([daily[primary], daily[route]], axis=1).dropna()
                correlations[route] = (
                    _finite(both.iloc[:, 0].corr(both.iloc[:, 1]))
                    if len(both) > 1 and (both.std() > 0).all()
                    else None
                )
        values = list(points.values())
        scale = max(map(abs, values))
        signals.challenger_agreement = (
            1 - (max(values) - min(values)) / (2 * scale) if scale else 1.0
        )
    return {
        "estimates": points,
        "envelope": [min(points.values()), max(points.values())],
        "differences": {k: points[k] - points[primary] for k in others},
        "sign_consistent": signals.challenger_sign_consistent,
        "daily_correlations": correlations,
    }


def _fit(
    study: _Study, backend: str, logged: bool = False
) -> tuple[pd.DataFrame, DiagnosticSignals, dict[str, str]]:
    cfg = study.cfg
    tree = backend in ("lightgbm", "flaml")
    options = dict(cfg.normalise_config)
    options.setdefault("n_samples", study.samples)
    folds = int(options.pop("cv_folds", 3))
    model_cfg = dict(cfg.model_config)
    if backend == "chronos":
        if study.profile["span_days"] < 45:
            model_cfg["debias"] = False
        options["chronos_mode"] = "icn"
    else:
        options["split_method"] = "blocked"
    if tree:
        options.setdefault("impute", "train_median")
    common: dict[str, Any] = dict(
        target=study.target,
        backend=backend,
        covariates=study.covariates if tree else study.met,
        model_config=model_cfg,
        seed=cfg.seed,
        n_cores=cfg.n_cores,
        log_transform=logged,
    )
    out, model, prep = do_all(
        study.frame, **common, variables_resample=study.met, paired=True, **options
    )
    stats = None
    cv: dict[str, Any] = {}
    train = None
    if "set" in prep and backend != "chronos":
        train = prep.loc[prep["set"] == "training"]
        if not (prep["set"] == "testing").any():
            stats = None
        elif isinstance(model, SeparableWorldModel):
            stats = modStats(
                prep.assign(value=prep[study.target]),
                model,
                subset="testing",
                predictor=lambda _, rows: model._factual(rows)[:, 0],
            )
        else:
            stats = modStats(
                prep,
                model,
                subset="testing",
                log_transform=logged,
                back_transform=options.get("back_transform", "geometric"),
            )
    if tree:
        scores = cv_score(
            add_date_variables(study.frame),
            **common,
            strategy="blocked",
            n_splits=folds,
            impute=options["impute"],
            include_pooled=True,
            embargo=options.get("embargo", 0),
            back_transform=options.get("back_transform", "geometric"),
            statistic=["R2", "RMSE"],
        )
        pooled = scores.loc[scores["fold"] == "pooled"]
        if not pooled.empty:
            cv.update(cv_r2=pooled.iloc[0]["R2"], cv_rmse=pooled.iloc[0]["RMSE"])
    temp = study.column(_TEMPS)
    aligned = prep.loc[:, [c for c in ["date", "set", *study.met] if c in prep]]
    diag = diagnose_normalisation(
        out,
        aligned,
        met_cols=study.met,
        train_df=train,
        log_transform=logged,
        audit_mediation=temp is not None,
        temp_col=temp,
        audit_eiv=study.profile["step_hours"] <= 1
        and study.column(_TEMPS | _BLH | _WINDS) is not None,
        # Screen once on the raw record after selecting the primary fit.
        audit_feedback=False,
        seed=cfg.seed,
    )
    signals = extract_diagnostic_signals(
        diag,
        stats=stats,
        backend=backend,
        split_method=options.get("split_method"),
        normalised_series_kind="both" if "paired" in out else "normalised",
        log_transform=logged,
        **study.profile,
        **cv,
    )
    if diag.train_support:
        signals.extrapolation_rate = _finite(diag.train_support.get("target_extrapolation_rate"))
        signals.support_fraction = _finite(diag.train_support.get("target_support_fraction"))
    status = dict(diag.audit_status)
    if diag.counterfactual_diagnostics:
        status["coordinate"] = str(diag.counterfactual_diagnostics.get("recommended_coordinate"))
    if backend == "chronos":
        status["debias"] = str(model_cfg.get("debias", False))
    return out, signals, status


def _improves(old: DiagnosticSignals, new: DiagnosticSignals, minimum: float) -> bool:
    """Require a strict Pareto improvement in residual diagnostics and preserve predictive skill."""
    if new.test_r2 is None or new.test_r2 < minimum:
        return False
    for key, sign in (
        ("test_r2", 1),
        ("cv_r2", 1),
        ("test_rmse", -1),
        ("cv_rmse", -1),
        ("rc_score_nonlinear", -1),
    ):
        before, after = getattr(old, key), getattr(new, key)
        if before is not None and (after is None or sign * after < sign * before):
            return False
    comparisons = [
        (old.rc_score_linear, new.rc_score_linear),
        (old.interaction_rho_lb_raw, new.interaction_rho_lb_log),
    ]
    improvements = []
    for before, after in comparisons:
        if before is None or after is None or after > before:
            return False
        improvements.append(after < before)
    return any(improvements)


def _sensitivities(study: _Study, signals: DiagnosticSignals) -> None:
    """Auxiliary contrasts never replace the primary estimand."""
    from ..analysis._eiv_latent_blh import fuse_latent_blh
    from ..analysis.chemistry import normalise_ox_invariant
    from ..analysis.mediation import normalise_path_conditional

    cfg = study.cfg
    cols = {str(c).lower(): str(c) for c in study.frame}
    temp, blh = study.column(_TEMPS), study.column(_BLH)
    backend = signals.backend if signals.backend in ("lightgbm", "flaml") else "lightgbm"
    common: dict[str, Any] = dict(
        backend=backend,
        model_config=cfg.model_config if backend == signals.backend else _lightgbm_config({}),
        seed=cfg.seed,
        n_cores=cfg.n_cores,
        n_samples=study.samples,
        log_transform=bool(signals.log_transform),
    )
    checks = [
        (
            "mediation",
            cfg.allow_mediation_branch,
            signals.thermal_mediation_detected,
            "Thermal mediation",
        ),
        (
            "eiv",
            cfg.allow_eiv_branch,
            signals.eiv_severity in ("moderate", "high")
            and not signals.eiv_scale_artifact_suspected,
            "Scale artifact" if signals.eiv_scale_artifact_suspected else "Diurnal EIV",
        ),
        (
            "ox",
            cfg.allow_ox_branch,
            signals.has_photochemical_triplet and study.target.lower() in ("o3", "no2"),
            "Ox conservation",
        ),
    ]
    for route, enabled, trigger, reason in checks:
        start = time.monotonic()
        if not trigger or not enabled or cfg.max_correction_rounds == 0:
            study.record(
                "sensitivity",
                route,
                reason,
                start,
                accepted=False,
                notes="Not triggered" if not trigger else "Disabled or no correction budget",
            )
            continue
        try:
            metrics: dict[str, Any] = {}
            if route == "mediation":
                if not temp or len(study.met) < 2:
                    raise DataError("Temperature and a distinct dispersion variable are required")
                paths = normalise_path_conditional(
                    study.frame,
                    study.target,
                    dispersion_vars=[c for c in study.met if c != temp],
                    thermal_vars=[temp],
                    decouple_direct_thermal=True,
                    temp_col=temp,
                    **common,
                )
                for name, value in (
                    ("A", paths.trend_dispersion_per_year),
                    ("B", paths.trend_full_per_year),
                    ("C", paths.trend_mediated_per_year),
                ):
                    metrics[name] = _finite(value)
                    if metrics[name] is not None:
                        study.facts.add(
                            FactRecord(
                                "estimand_" + name,
                                "trend_" + name,
                                metrics[name],
                                unit="per year",
                                series_kind="diagnostic",
                                source_tool="normalise_path_conditional",
                            )
                        )
            elif route == "eiv":
                if not blh:
                    raise DataError("BLH missing. Retain the EIV caveat.")
                fusion = fuse_latent_blh(
                    study.frame[["date", *study.met]],
                    blh_col=blh,
                    ws_col=study.column(_WINDS) or "ws",
                    temp_col=temp or "t2m",
                    seed=cfg.seed,
                )
                change = fusion.df[fusion.output_col] - fusion.df[blh]
                metrics = {
                    "proxy_r2_oof": _finite(fusion.proxy_r2_oof),
                    "mean_absolute_blh_change": _finite(change.abs().mean()),
                }
            else:
                ox = normalise_ox_invariant(
                    study.frame,
                    cols["o3"],
                    cols["no2"],
                    no_col=cols.get("no"),
                    covariates=study.covariates,
                    variables_resample=study.met,
                    method="standard",
                    **common,
                )
                metrics = {"conservation_max_err": _finite(ox.conservation_max_err)}
            study.record(
                "sensitivity",
                route,
                reason,
                start,
                metrics,
                accepted=all(v is not None for v in metrics.values()),
                notes="Sensitivity only. Primary series unchanged.",
            )
        except _BRANCH_ERRORS as exc:
            study.record("sensitivity", route, reason, start, accepted=False, notes=str(exc))


def _feedback_challenger(study: _Study, signals: DiagnosticSignals) -> pd.DataFrame | None:
    """Screen raw data, including unused upper-air columns, without changing the primary fit."""
    cfg = study.cfg
    schema = cfg.feedback_schema
    if schema is None:
        inferred = CausalMetSchema.infer_from_columns(
            c
            for c in study.frame
            if isinstance(c, str) and c and c == c.strip() and c not in ("date", study.target)
        )
        synoptic = inferred.exogenous_synoptic
        surface = tuple(c for c in inferred.feedback_prone if c in study.met)
        if not synoptic or not surface:
            return None
        schema = CausalMetSchema(exogenous_synoptic=synoptic, feedback_prone=surface, inferred=True)
    start = time.monotonic()
    route = "exogenous_iv"
    try:
        if set(schema.feedback_prone) - set(study.met):
            raise ConfigError("The IV challenger needs feedback variables used by the primary fit.")
        engine = resolve_engine(route)
        fit = engine.fit(
            study.frame,
            study.target,
            covariates=schema.exogenous_synoptic + schema.feedback_prone,
            schema=schema,
            embargo=cfg.normalise_config.get("embargo", 0),
        )
        audit = fit.model
        signals.feedback_collider_severity = audit.collider_severity
        signals.feedback_first_stage_f = audit.first_stage_f
        signals.feedback_first_stage_r2_oof = audit.first_stage_r2_oof
        signals.feedback_corrected = False
        metrics = audit.to_dict()
        study.record(
            "diagnostic", "aerosol_feedback", "Screen for aerosol feedback", start, metrics
        )
        start = time.monotonic()
        if audit.weak_iv_warning:
            reason = "Weak instruments. Point identification refused."
        elif audit.severity == "low":
            reason = "No significant residual association"
        elif not cfg.allow_iv_challenger:
            reason = "Disabled by configuration"
        else:
            result = engine.intervene(fit, mode="2sls")
            if result.metadata["status"] == "completed":
                signals.feedback_share = result.metadata["feedback_share"]
                return result.df
            reason = result.metadata["reason"]
        study.record("challenger", route, reason, start, metrics, accepted=False)
    except (*_BRANCH_ERRORS, TypeError) as exc:
        study.record(
            "challenger",
            route,
            "Feedback analysis unavailable",
            start,
            {"status": "unavailable", "reason": str(exc)},
            accepted=False,
            notes=str(exc),
        )
    return None


def _arbitrate(study: _Study, out: pd.DataFrame, signals: DiagnosticSignals) -> dict[str, Any]:
    cfg = study.cfg
    points: dict[str, float] = {}
    daily: dict[str, pd.Series] = {}
    primary = str(signals.backend)
    iv = _feedback_challenger(study, signals)
    comparison: dict[str, pd.Series] = {}
    routes = [
        (primary, True),
        ("world_model", cfg.allow_world_model_challenger and primary != "world_model"),
        ("dml", cfg.allow_dml_challenger),
    ]
    if iv is not None:
        routes.append(("exogenous_iv", True))
    for route, enabled in routes:
        start = time.monotonic()
        if not enabled:
            if route != primary:
                study.record(
                    "challenger", route, "Disabled by configuration", start, accepted=False
                )
            continue
        try:
            if route == primary:
                series = out
            elif route == "exogenous_iv" and iv is not None:
                series = iv
            elif route == "world_model":
                series, _, _ = do_all(
                    study.frame,
                    study.target,
                    backend=route,
                    covariates=study.met,
                    model_config={"met_head": "linear", "met_interactions": False},
                    split_method="blocked",
                    n_samples=study.samples,
                    paired=True,
                    seed=cfg.seed,
                    n_cores=cfg.n_cores,
                )
            else:
                engine = resolve_engine("dml")
                fit = engine.fit(
                    study.frame,
                    study.target,
                    covariates=study.covariates,
                    variables_resample=study.met,
                    backend="lightgbm",
                    n_splits=3,
                    model_config=cfg.model_config
                    if primary == "lightgbm"
                    else _lightgbm_config({}),
                    n_samples=study.samples,
                    log_transform=bool(signals.log_transform),
                    seed=cfg.seed,
                    n_cores=cfg.n_cores,
                )
                series = engine.intervene(fit).df
            values = series["normalised"].resample("D").mean().dropna()
            if len(values) < 3:
                raise DataError("Trend needs at least three daily means")
            p_val = None
            if route == primary and len(values) >= 15:
                tr = trend(values, n_bootstrap=200, seed=cfg.seed)
                estimate = tr.slope
                p_val = _finite(
                    tr.p_wald_boot
                    if tr.ar_autocorrelated and tr.p_wald_boot is not None
                    else tr.test.p
                )
                ci_low = _finite(tr.boot_ci_low if tr.boot_ci_low is not None else estimate.ci_low)
                ci_high = _finite(
                    tr.boot_ci_high if tr.boot_ci_high is not None else estimate.ci_high
                )
            else:
                estimate = theil_sen(values)
                ci_low, ci_high = _finite(estimate.ci_low), _finite(estimate.ci_high)
            if not math.isfinite(estimate.slope):
                raise DataError("Non-finite trend")
            daily[route] = values
            points[route] = float(estimate.slope)
            if iv is not None:
                comparison[route] = series["normalised"]
            study.record(
                "trend" if route == primary else "challenger",
                route,
                "Daily Theil-Sen slope",
                start,
                {
                    "slope_per_day": points[route],
                    **({"p_value": p_val} if route == primary else {}),
                    **(
                        {"feedback_share": signals.feedback_share}
                        if route == "exogenous_iv"
                        else {}
                    ),
                },
            )
            if route == primary:
                study.facts.add(
                    FactRecord(
                        "trend",
                        "slope",
                        points[route],
                        unit="per day",
                        series_kind="normalised",
                        ci_low=ci_low,
                        ci_high=ci_high,
                        p_value=p_val,
                        source_tool=route,
                    )
                )
        except _BRANCH_ERRORS as exc:
            study.record(
                "trend" if route == primary else "challenger",
                route,
                "Trend unavailable",
                start,
                accepted=False,
                notes=str(exc),
            )
            if route == primary:
                return {}
    if "exogenous_iv" in comparison:
        # The IV warm-up shortens its support. Match timestamps before taking
        # daily means and leave the full-record primary trend fact unchanged.
        common = pd.concat(comparison, axis=1, join="inner").dropna()
        matched = common.resample("D").mean().dropna()
        if len(matched) >= 3:
            aligned = {name: matched[name] for name in comparison}
            estimates = {name: float(theil_sen(values).slope) for name, values in aligned.items()}
            return {
                **_compare(estimates, aligned, signals),
                "common_days": len(matched),
                "full_record_estimates": points,
            }
        points.pop("exogenous_iv")
        daily.pop("exogenous_iv")
        return {
            **_compare(points, daily, signals),
            "iv_comparison": {"status": "unavailable", "reason": "Fewer than three common days."},
        }
    return _compare(points, daily, signals)


def _lightgbm_config(options: dict[str, Any]) -> dict[str, Any]:
    return {
        "n_trials": 5,
        "cv_folds": 5,
        "n_estimators": 100,
        "cv_strategy": "blocked",
        "deterministic": True,
        **options,
    }


def _single(study: _Study) -> tuple[pd.DataFrame, DiagnosticSignals, dict[str, Any]]:
    cfg = study.cfg
    backend = cfg.backend
    reason = "Requested backend"
    if backend == "auto":
        local = any(
            cfg.model_config.get(k) is not None for k in ("estimator", "pipeline", "model_path")
        ) or bool(
            cfg.model_config.get("model_name") and Path(cfg.model_config["model_name"]).is_dir()
        )
        backend = "chronos" if study.profile["span_days"] < 60 and local else "lightgbm"
        reason = (
            "Short record with local ICN runtime"
            if backend == "chronos"
            else "Blocked tree validation (no automatic downloads)"
        )
    if backend == "lightgbm":
        study.cfg = cfg = replace(cfg, model_config=_lightgbm_config(cfg.model_config))
    start = time.monotonic()
    out, signals, status = _fit(study, backend)
    study.record("primary", backend, reason, start, signals.to_dict(), notes=str(status))
    start = time.monotonic()
    if (
        backend in ("lightgbm", "flaml")
        and cfg.allow_log_correction
        and cfg.max_correction_rounds > 0
        and signals.recommended_coordinate == "log1p"
        and study.frame[study.target].min() >= 0
    ):
        try:
            updated, candidate, checks = _fit(study, backend, True)
            accepted = _improves(signals, candidate, cfg.min_r2_accept)
            study.record(
                "correction",
                "log1p",
                "Compare log1p with raw on the same split",
                start,
                candidate.to_dict(),
                accepted=accepted,
                notes=f"Require residual improvement and no loss of skill. {checks}",
            )
            if accepted:
                out, signals = updated, candidate
        except _BRANCH_ERRORS as exc:
            study.record(
                "correction", "log1p", "Retain original fit", start, accepted=False, notes=str(exc)
            )
    else:
        study.record(
            "decision",
            "log1p",
            "No eligible coordinate correction",
            start,
            {
                "recommendation": signals.recommended_coordinate,
                "budget": cfg.max_correction_rounds,
                "enabled": cfg.allow_log_correction,
                "nonnegative": bool(study.frame[study.target].min() >= 0),
            },
            accepted=False,
        )
    _sensitivities(study, signals)
    return out, signals, _arbitrate(study, out, signals)


def _scenario(study: _Study) -> tuple[Any, DiagnosticSignals]:
    cfg = study.cfg
    shifts = cfg.counterfactual_met_shifts or {}
    if set(shifts) - set(study.met) or not all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
        for v in shifts.values()
    ):
        raise ConfigError("Shifts require finite values for selected meteorology")
    start = time.monotonic()
    options = cfg.model_config
    model = SeparableWorldModel(WorldModelConfig(**{**options, "seed": cfg.seed})).fit(
        study.frame, study.target, study.met
    )
    study.record("primary", "world_model", "Requested weather scenario", start)
    start = time.monotonic()
    rollout = model.counterfactual_rollout(
        study.frame,
        start=study.frame.date.min(),
        end=study.frame.date.max(),
        met_shifts=shifts,
        seed=cfg.seed,
    )
    signals = extract_diagnostic_signals(rollout=rollout, backend="world_model", **study.profile)
    study.record(
        "scenario",
        "counterfactual",
        "Assess support and model separability",
        start,
        signals.to_dict(),
        accepted=signals.world_model_reliable is True,
    )
    return rollout, signals


def _panel(study: _Study) -> tuple[dict[str, Any], DiagnosticSignals, dict[str, Any]]:
    from ..causal import placebo_in_space, run_scm, scm_diagnostics, select_donors

    cfg = study.cfg
    cutoff = str(cfg.cutoff)
    design: dict[str, Any] = dict(
        date_col="date",
        unit_col=cfg.unit_col,
        outcome_col=study.target,
        treated_unit=str(cfg.treated_unit),
        cutoff_date=cutoff,
    )
    result: dict[str, Any] = {"estimators": {}, "cutoff_date": cutoff}
    signals = DiagnosticSignals(**study.profile, backend="ascm", scm_backend="ascm")
    start = time.monotonic()
    try:
        selected = select_donors(study.frame, met_cols=study.met or None, **design)
        donors = selected.loc[selected.selected, "unit"].tolist()
    except _BRANCH_ERRORS as exc:
        study.record(
            "selection",
            "select_donors",
            "Donor screening failed",
            start,
            accepted=False,
            notes=str(exc),
        )
        return result, signals, {}
    signals.scm_n_donors = len(donors)
    result["n_donors"] = len(donors)
    study.record(
        "selection",
        "select_donors",
        "Pre-intervention donor screening",
        start,
        {"n_donors": len(donors), "met_cols": study.met},
        accepted=len(donors) >= 2,
    )
    if len(donors) < 2:
        return result, signals, {}
    design["donors"] = donors
    points: dict[str, float] = {}
    details: dict[str, Any] = {}
    for route in ("ascm", "sdid", "mcnnm"):
        start = time.monotonic()
        stage = "primary" if route == "ascm" else "challenger"
        extra: dict[str, Any] = (
            {"pre_holdout": True, "random_state": cfg.seed, "max_iter": 1500}
            if route == "mcnnm"
            else {}
        )
        try:
            frame = run_scm(df=study.frame, scm_backend=route, **design, **extra)
            diagnostics = scm_diagnostics(frame, cutoff)
            evidence = extract_diagnostic_signals(
                scm_result={"synthetic": frame, **extra},
                scm_backend=route,
                cutoff=cutoff,
                scm_n_donors=len(donors),
                backend="ascm",
                **study.profile,
            )
            att = _finite(diagnostics["att"])
            details[route] = {
                "post_att": att,
                "pre_rmse": evidence.scm_pre_rmse,
                "pre_r2": evidence.scm_pre_r2,
                "rmspe_ratio": evidence.scm_rmspe_ratio,
                "pre_holdout_used": evidence.scm_pre_holdout_used,
            }
            result["estimators"][route] = frame
            if route == "ascm":
                result.update(synthetic=frame, diagnostics=diagnostics)
                signals = evidence
            if att is None:
                raise DataError("No finite post-intervention effect")
            if route == "mcnnm" and evidence.scm_pre_holdout_used is True:
                signals = evidence
            points[route] = att
            study.record(
                stage,
                route,
                "Post-intervention ATT and pre-period diagnostics",
                start,
                details[route],
            )
        except _BRANCH_ERRORS as exc:
            study.record(
                stage, route, "Estimator unavailable", start, accepted=False, notes=str(exc)
            )
            if route == "ascm":
                return result, signals, {}
    start = time.monotonic()
    try:
        placebo = placebo_in_space(study.frame, scm_backend="ascm", n_cores=cfg.n_cores, **design)
        result["placebo"] = placebo
        signals.scm_placebo_p_value = _finite(placebo["p_value"])
        study.record(
            "placebo",
            "ascm",
            "In-space placebo test",
            start,
            {"p_value": signals.scm_placebo_p_value},
            accepted=signals.scm_placebo_p_value is not None,
        )
    except _BRANCH_ERRORS as exc:
        study.record(
            "placebo", "ascm", "Placebo unavailable", start, accepted=False, notes=str(exc)
        )
    study.facts.add(
        FactRecord(
            "ascm_att",
            "att",
            points["ascm"],
            series_kind="scm_effect",
            p_value=signals.scm_placebo_p_value,
            source_tool="ascm",
        )
    )
    return result, signals, {**_compare(points, {}, signals), "estimators": details}


def _save(study: _Study, result: AutopilotResult, directory: Path) -> None:
    from ..utils.cache import dataframe_hash

    result.capsule_path = str(directory / "capsule.zip")
    artifacts: list[Path] = []
    frames = {}
    if result.normalised is not None:
        frames["normalised"] = result.normalised
    if result.scm_result:
        frames.update(result.scm_result["estimators"])
    if result.world_model_rollout is not None:
        for key in ("actual", "counterfactual", "difference"):
            frames[key] = getattr(result.world_model_rollout, key)
    for name, frame in frames.items():
        path = directory / f"{name}.csv"
        with atomic_output(path) as tmp:
            frame.to_csv(tmp, index_label="date")
        artifacts.append(path)
    summary = directory / "autopilot_summary.json"
    with atomic_output(summary) as tmp:
        tmp.write_text(json.dumps(result.to_dict(), indent=2, allow_nan=False), encoding="utf-8")
    graph = ResearchGraph()
    parent: list[str] = []
    evidence: list[str] = []
    for b in result.branches:
        dependencies = evidence.copy() if b.stage == "audit" else parent.copy()
        graph.add_node(
            HypothesisNode(
                b.branch_id,
                b.stage,
                b.reason,
                b.route,
                dependencies,
                status="supported"
                if b.accepted
                else "refuted"
                if b.stage in ("scenario", "correction", "audit")
                else "skipped",
                evidence_summary=b.notes,
            )
        )
        if b.stage in ("profile", "selection", "primary", "correction"):
            parent = [b.branch_id]
        evidence.append(b.branch_id)
    cfg = study.cfg
    # Only portable calculation settings belong here. Estimator objects, paths
    # and credentials are not part of the portable command record.
    model_keys = {
        "n_trials",
        "cv_folds",
        "cv_strategy",
        "cv_embargo",
        "n_estimators",
        "nrounds",
        "deterministic",
        "met_head",
        "met_interactions",
        "met_season",
        "n_knots",
        "n_harmonics",
        "coordinate_order",
        "fixed_gamma",
        "ar_persistence",
        "met_degree",
        "debias",
        "max_depth",
        "learning_rate_min",
        "learning_rate_max",
        "num_leaves_min",
        "num_leaves_max",
        "early_stopping_rounds",
        "objective",
        "metric",
        "time_budget",
    }
    normalise_keys = {
        "n_samples",
        "method",
        "train_fraction",
        "impute",
        "embargo",
        "cv_folds",
        "n_strata",
        "n_anchors",
        "sampling",
        "back_transform",
    }
    command = {
        "function": "run_autopilot",
        "target": study.target,
        "met": study.met,
        "seed": cfg.seed,
        "backend": cfg.backend,
        "data_hash": dataframe_hash(study.frame),
        "cutoff": str(cfg.cutoff) if cfg.cutoff is not None else None,
        "unit_col": cfg.unit_col,
        "treated_unit": cfg.treated_unit,
        "shifts": cfg.counterfactual_met_shifts,
        "n_samples": study.samples,
        "max_correction_rounds": cfg.max_correction_rounds,
        "model_config": {k: v for k, v in cfg.model_config.items() if k in model_keys},
        "normalise_config": {k: v for k, v in cfg.normalise_config.items() if k in normalise_keys},
        "min_r2_accept": cfg.min_r2_accept,
        "branches": {k: v for k, v in vars(cfg).items() if k.startswith("allow_")},
    }
    if cfg.feedback_schema is not None:
        command["feedback_schema"] = cfg.feedback_schema.to_dict()
    export_scientific_capsule(
        result.capsule_path,
        signals=result.signals,
        epistemic_audit=result.epistemic_audit,
        facts=result.facts,
        commands=[command],
        research_graph=graph,
        artifacts=[summary, *artifacts],
    )


def run_autopilot(
    df: pd.DataFrame,
    target: str | None = None,
    *,
    covariates: Sequence[str] | None = None,
    config: AutopilotConfig | None = None,
    date_col: str | None = None,
) -> AutopilotResult:
    """Profile a table and run one design. A refused run still retains its evidence."""
    cfg = config or AutopilotConfig()
    if cfg.backend not in ("auto", "lightgbm", "flaml", "world_model", "chronos", "ascm"):
        raise ConfigError(f"Unsupported backend {cfg.backend!r}")
    if (
        type(cfg.max_correction_rounds) is not int
        or cfg.max_correction_rounds < 0
        or not 0 <= cfg.min_r2_accept <= 1
    ):
        raise ConfigError("Invalid correction budget or acceptance threshold")
    panel = (cfg.unit_col is not None, cfg.treated_unit is not None, cfg.cutoff is not None)
    if cfg.feedback_schema is not None and (
        any(panel)
        or cfg.counterfactual_met_shifts
        or not isinstance(cfg.feedback_schema, CausalMetSchema)
    ):
        raise ConfigError(
            "feedback_schema requires a single-site normalisation and CausalMetSchema."
        )
    if (any(panel) or cfg.backend == "ascm") and (not all(panel) or cfg.counterfactual_met_shifts):
        raise ConfigError(
            "Panel SCM requires unit_col, treated_unit and cutoff without weather shifts"
        )
    reserved = {
        "target",
        "covariates",
        "backend",
        "paired",
        "seed",
        "variables_resample",
        "model_config",
        "log_transform",
        "cross_fit",
        "normalise_method",
        "n_cores",
        "split_method",
        "config",
    }
    if conflicts := reserved.intersection(cfg.normalise_config):
        raise ConfigError(f"Autopilot controls {sorted(conflicts)}")
    start = time.monotonic()
    study = _profile(df, target, covariates, cfg, date_col)
    study.record(
        "profile",
        "data",
        "Identify target, dates and meteorology",
        start,
        {**study.profile, "target": study.target, "met": study.met},
    )
    kind: ClaimKind
    out = scm = rollout = None
    arbitration: dict[str, Any] = {}
    if all(panel):
        kind, route = "policy_scm", "ascm"
        scm, signals, arbitration = _panel(study)
    elif cfg.counterfactual_met_shifts:
        kind, route = "counterfactual", "world_model"
        rollout, signals = _scenario(study)
    elif study.frame[study.target].nunique() < 2 or study.frame.date.dt.normalize().nunique() < 3:
        kind, route = "trend", cfg.backend
        signals = DiagnosticSignals(**study.profile)
        study.record(
            "primary",
            route,
            "Insufficient variation or days for a trend",
            time.monotonic(),
            accepted=False,
        )
    else:
        kind = "trend"
        out, signals, arbitration = _single(study)
        route = str(signals.backend) + ("_log1p" if signals.log_transform else "")
    start = time.monotonic()
    if kind != "counterfactual":
        study.record(
            "arbitration",
            route,
            "Compare available point estimates",
            start,
            arbitration,
            accepted=signals.challenger_sign_consistent is True,
            notes="No comparison available" if signals.challenger_sign_consistent is None else "",
        )
    audit = evaluate_epistemic_audit(signals, claim_kind=kind)
    primary_r2 = arbitration.get("estimators", {}).get("ascm", {}).get("pre_r2")
    if kind == "policy_scm" and (
        not signals.scm_pre_holdout_used
        or signals.scm_pre_r2 is None
        or primary_r2 is None
        or primary_r2 < 0.30
        or "ascm" not in arbitration.get("estimates", {})
    ):
        if not any(f.code == "E_SCM_UNIDENTIFIED" for f in audit.findings):
            audit.findings.append(
                EpistemicFinding(
                    "E_SCM_UNIDENTIFIED",
                    "blocking",
                    "scm",
                    "Insufficient primary fit, effect or pre-period holdout evidence.",
                    "ascm_pre_r2",
                    primary_r2,
                    0.30,
                )
            )
        audit.verdict, audit.reliable = "REFUSED", False
    if kind == "policy_scm" and signals.scm_placebo_p_value is None:
        audit.findings.append(
            EpistemicFinding(
                "W_MISSING_PLACEBO", "warning", "scm", "No valid in-space placebo test."
            )
        )
        if audit.verdict == "CERTIFIED":
            audit.verdict, audit.reliable = "CAVEATED", False
    if kind == "trend" and not arbitration.get("estimates"):
        audit.findings.append(
            EpistemicFinding("E_UNIDENTIFIED_TREND", "blocking", "trend", "Trend unavailable.")
        )
        audit.verdict, audit.reliable = "REFUSED", False
    for name, value in signals.to_dict().items():
        if type(value) in (float, int):
            study.facts.add(
                FactRecord(name, name, value, series_kind="diagnostic", source_tool="autopilot")
            )
    study.record(
        "audit",
        route,
        audit.verdict,
        start,
        {"codes": [f.code for f in audit.findings]},
        accepted=audit.verdict != "REFUSED",
    )
    result = AutopilotResult(
        route, out, scm, rollout, signals, audit, study.facts, study.branches, arbitration
    )
    if cfg.output_dir is not None:
        _save(study, result, Path(cfg.output_dir))
    return result
