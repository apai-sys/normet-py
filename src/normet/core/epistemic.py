"""Machine-readable evidence, conservative scientific claims and portable result archives."""

from __future__ import annotations

import hashlib
import json
import math
import re
import stat
import zipfile
import zlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import KW_ONLY, asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from typing import Any, BinaryIO, Literal, cast, get_args, get_type_hints

import numpy as np
import pandas as pd

from . import _hooks
from ._atomic import atomic_output, sha256_stream
from .exceptions import ConfigError, DataError
from .research_graph import ResearchGraph
from .time_align import _align_timestamp

# Kept in sync with the standalone stdlib assistant kernel by the architecture test.
_NUM = r"([+-]?[0-9][0-9,]*(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)"
_EQ = r"\s*(?:=|≈|:|is|of|为|约)\s*"
_CLAIM_METRIC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (name, re.compile(pat, re.IGNORECASE))
    for name, pat in (
        ("R2", rf"(?<![A-Za-z0-9_])(?<!leakage\s)(?:R2|R\^2|R²|R_2){_EQ}{_NUM}"),
        ("RMSE", rf"(?<![A-Za-z0-9_])RMSE{_EQ}{_NUM}"),
        ("MAE", rf"(?<![A-Za-z0-9_])MAE{_EQ}{_NUM}"),
        ("FAC2", rf"(?<![A-Za-z0-9_])FAC2{_EQ}{_NUM}\s*%?"),
        ("MRF", rf"(?<![A-Za-z0-9_])MRF{_EQ}{_NUM}\s*%?"),
        ("NMB", rf"(?<![A-Za-z0-9_])NMB{_EQ}{_NUM}\s*%?"),
        ("slope", rf"(?<![A-Za-z0-9_])(?:Theil[- ]Sen\s+)?slope{_EQ}{_NUM}"),
        ("p_value", rf"(?<![A-Za-z0-9_])p(?:[-_\s]?value)?\s*(?:=|≈|:|为)\s*{_NUM}"),
        (
            "hdd_share",
            rf"(?<![A-Za-z0-9_])(?:hdd_variance_share|HDD\s+(?:variance\s+)?share){_EQ}{_NUM}\s*%?",
        ),
        (
            "night_leakage",
            rf"(?<![A-Za-z0-9_])(?:night_proxy_leakage_r2|nocturnal\s+leakage\s+R2?){_EQ}{_NUM}",
        ),
    )
)

ClaimKind = Literal["trend", "event", "counterfactual", "policy_scm", "general"]
EpistemicVerdict = Literal["CERTIFIED", "CAVEATED", "REFUSED"]
Severity = Literal["blocking", "warning", "info"]
SeriesKind = Literal["normalised", "paired", "observed", "scm_effect", "diagnostic", "other"]


def _finite(value: Any) -> float | None:
    if value is None or value is pd.NA:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


@dataclass
class DiagnosticSignals:
    n_rows: int | None = None
    span_days: float | None = None
    step_hours: float | None = None
    missing_fraction: float | None = None
    has_photochemical_triplet: bool | None = None
    is_panel: bool | None = None
    n_units: int | None = None
    has_cutoff: bool | None = None
    backend: str | None = None
    split_method: str | None = None
    test_r2: float | None = None
    test_rmse: float | None = None
    test_fac2: float | None = None
    cv_r2: float | None = None
    cv_rmse: float | None = None
    normalised_series_kind: Literal["normalised", "paired", "both"] | None = None
    log_transform: bool | None = None
    recommended_coordinate: Literal["raw", "log1p"] | None = None
    rc_score_linear: float | None = None
    rc_score_nonlinear: float | None = None
    interaction_rho_lb_raw: float | None = None
    interaction_rho_lb_log: float | None = None
    wrf_linear: float | None = None
    wrf_nonlinear: float | None = None
    thermal_mediation_detected: bool | None = None
    hdd_variance_share: float | None = None
    recommended_estimand: Literal["A", "B", "C"] | None = None
    eiv_severity: Literal["low", "moderate", "high"] | None = None
    eiv_scale_artifact_suspected: bool | None = None
    eiv_log_ratio_p_value: float | None = None
    eiv_stagnation_p_value: float | None = None
    support_fraction: float | None = None
    extrapolation_rate: float | None = None
    scenario_in_support: bool | None = None
    scenario_extrapolation_rate: float | None = None
    scenario_out_of_range_cols: list[str] = field(default_factory=list)
    model_separable: bool | None = None
    world_model_reliable: bool | None = None
    scm_backend: str | None = None
    scm_pre_holdout_used: bool | None = None
    scm_pre_rmse: float | None = None
    scm_pre_r2: float | None = None
    scm_rmspe_ratio: float | None = None
    scm_placebo_p_value: float | None = None
    scm_honest_did_breakdown_m: float | None = None
    scm_n_donors: int | None = None
    challenger_agreement: float | None = None
    challenger_sign_consistent: bool | None = None
    challenger_routes: list[str] = field(default_factory=list)
    # PR-06
    feedback_collider_severity: Literal["low", "moderate", "high", "weak_iv"] | None = None
    feedback_first_stage_f: float | None = None
    feedback_first_stage_r2_oof: float | None = None
    feedback_share: float | None = None
    feedback_corrected: bool | None = None
    feedback_exclusion_status: (
        Literal["passed", "rejected", "untestable_just_identified", "unavailable"] | None
    ) = None
    # PR-07
    climate_offset_ratio: float | None = None
    climate_penalty_dominant: bool | None = None
    tail_mean_divergence: bool | None = None

    def __post_init__(self) -> None:
        for name, annotation in _SIGNAL_TYPES.items():
            value = getattr(self, name)
            if annotation == list[str]:
                if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                    raise DataError(f"{name} requires a list of names")
                setattr(self, name, list(value))
                continue
            if value is None:
                continue
            if annotation == float | None:
                if isinstance(value, (bool, np.bool_)):
                    raise DataError(f"{name} requires a number")
                number = _finite(value)
                if (
                    number is not None
                    and name.endswith(("_p_value", "_fraction", "extrapolation_rate"))
                    and not 0 <= number <= 1
                ):
                    raise DataError(f"{name} must be in [0, 1]")
                setattr(self, name, number)
            elif annotation == bool | None:
                if not isinstance(value, (bool, np.bool_)):
                    raise DataError(f"{name} requires a boolean")
                setattr(self, name, bool(value))
            elif annotation == int | None:
                if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < 0:
                    raise DataError(f"{name} requires a non-negative integer")
                setattr(self, name, int(value))
            elif not isinstance(value, str) or (
                annotation != str | None and value not in get_args(get_args(annotation)[0])
            ):
                raise DataError(f"Invalid {name}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DiagnosticSignals:
        return cls(**data)


_SIGNAL_TYPES = get_type_hints(DiagnosticSignals)


def _mapping(obj: Any) -> Mapping[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, Mapping):
        return obj
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    return vars(obj)


def _scm_metrics(
    result: Any, cutoff: str | pd.Timestamp | None, backend: str | None
) -> dict[str, Any]:
    """Keep the holdout flag unknown for comparison tables without provenance."""

    if isinstance(result, pd.DataFrame) and "effect" not in result:
        rows = result.set_index("backend") if "backend" in result else result
        if backend is None and len(rows) == 1:
            backend = str(rows.index[0])
        if backend is None or backend not in rows.index or not rows.index.is_unique:
            raise ConfigError("Select a unique scm_backend from the comparison table")
        row_out: dict[str, Any] = {str(k): v for k, v in rows.loc[backend].to_dict().items()}
        row_out["backend"] = backend
        if "post_att" in rows.columns and len(rows) > 1:
            p_att = _finite(row_out.get("post_att"))
            if p_att is not None:
                others: list[tuple[str, float]] = []
                for idx_k, r_k in rows.iterrows():
                    name_k = str(idx_k)
                    if name_k == backend:
                        continue
                    v_k = _finite(r_k.get("post_att"))
                    if v_k is not None:
                        others.append((name_k, v_k))
                sc_others = [(k, v) for k, v in others if k != "did"]
                peers = sc_others if sc_others else others
                if peers:
                    same = [
                        (abs(p_att) <= 1e-12 and abs(v) <= 1e-12) or (p_att * v > 0.0)
                        for _, v in peers
                    ]
                    row_out["challenger_routes"] = [k for k, _ in peers]
                    row_out["challenger_sign_consistent"] = all(same)
                    row_out["challenger_agreement"] = float(sum(same) / len(same))
        return row_out
    obj: dict[str, Any] = (
        {"synthetic": result} if isinstance(result, pd.DataFrame) else dict(_mapping(result))
    )
    out = {**obj, **_mapping(obj.get("diagnostics"))}
    syn = obj.get("synthetic")
    if isinstance(syn, pd.DataFrame) and isinstance(syn.attrs.get("scm_design"), Mapping):
        d_meta = syn.attrs["scm_design"]
        if "n_donors" not in out and isinstance(d_meta.get("donors"), list):
            out["n_donors"] = len(d_meta["donors"])
        if backend is None and isinstance(d_meta.get("backend"), str):
            out["backend"] = d_meta["backend"]
    estimators = obj.get("estimators", {})
    if backend is None and "mcnnm" in estimators:
        backend = "mcnnm"
    if estimators and backend is not None and backend not in estimators:
        raise ConfigError(f"SCM backend {backend!r} is absent from the estimator results.")
    if backend in estimators:
        syn = estimators[backend]
        out["backend"] = backend
    if "n_donors" not in out and isinstance(obj.get("weights"), pd.Series):
        out["n_donors"] = len(obj["weights"])
    when = cutoff if cutoff is not None else obj.get("cutoff_date")
    if isinstance(syn, pd.DataFrame) and when is not None:
        ts = _align_timestamp(when, pd.DatetimeIndex(syn.index))
        held = syn.loc[pd.DatetimeIndex(syn.index) < ts]
        used = "effect_holdout" in held and bool(
            (np.isfinite(held.effect_holdout) & np.isfinite(held.observed)).any()
        )
        out.update(_hooks.scm_fit(syn, ts))
        out["pre_holdout_used"] = used
        if not used and ("effect_holdout" in syn or obj.get("pre_holdout")):
            out.update(pre_rmse=None, pre_r2=None, rmspe_ratio=None)
    return out


def extract_diagnostic_signals(
    diagnostics: Any = None,
    *,
    mediation: Any = None,
    eiv: Any = None,
    rollout: Any = None,
    support: Mapping[str, Any] | None = None,
    scm_result: Any = None,
    scm_backend: str | None = None,
    cutoff: str | pd.Timestamp | None = None,
    run: Any = None,
    stats: Any = None,
    # PR-06
    feedback: Any = None,
    # PR-07
    climate_penalty: Any = None,
    distributional_tails: Any = None,
    **profile: Any,
) -> DiagnosticSignals:
    """Collect named evidence. Never interpret training metrics as test scores."""
    if run is None and hasattr(diagnostics, "metadata") and hasattr(diagnostics, "result"):
        run, diagnostics = diagnostics, None
    elif hasattr(diagnostics, "separability_certificate"):
        rollout, diagnostics = diagnostics, None
    elif hasattr(diagnostics, "scale_artifact_suspected"):
        eiv, diagnostics = diagnostics, None
    elif hasattr(diagnostics, "over_adjustment_risk"):
        mediation, diagnostics = diagnostics, None
    # PR-07. Climate pipeline frames carry structured evidence in attrs.
    elif isinstance(diagnostics, pd.DataFrame) and (
        "reference_climate" in diagnostics.attrs or "distributional_tails" in diagnostics.attrs
    ):
        diagnostics = diagnostics.attrs
    elif isinstance(diagnostics, pd.DataFrame):
        scm_result, diagnostics = diagnostics, None
    elif isinstance(diagnostics, Mapping):
        if "separability_certificate" in diagnostics or "scenario_in_support" in diagnostics:
            rollout, diagnostics = diagnostics, None
        elif "synthetic" in diagnostics or "pre_rmse" in diagnostics:
            scm_result, diagnostics = diagnostics, None
        elif "scale_artifact_suspected" in diagnostics:
            eiv, diagnostics = diagnostics, None
        elif "over_adjustment_risk" in diagnostics:
            mediation, diagnostics = diagnostics, None
    data: dict[str, Any] = {}
    if run is not None:
        cfg = run.metadata.get("config") or {}
        data.update(
            {key: cfg[key] for key in ("backend", "split_method", "log_transform") if key in cfg}
        )
        frame = run.result
        if isinstance(frame, pd.DataFrame):
            data["n_rows"] = len(frame)
            kinds = [k for k in ("normalised", "paired") if k in frame]
            if kinds:
                data["normalised_series_kind"] = "both" if len(kinds) == 2 else kinds[0]
        if stats is None:
            stats = run.metadata.get("extra", {}).get("stats")
        if (
            stats is None
            and run.model is not None
            and run.df_prep is not None
            and "set" in run.df_prep
            and "value" in run.df_prep
            and cfg.get("backend") not in ("world_model", "chronos", "shock_ssm", "iv")
            and cfg.get("engine")
            not in ("world_model", "chronos", "shock_ssm", "iv", "crossfit", "dml")
            and not cfg.get("cross_fit")
            and cfg.get("normalise_method") != "dml"
            and (run.df_prep["set"] == "testing").any()
        ):
            stats = _hooks.run_stats(
                run.df_prep,
                run.model,
                subset="testing",
                log_transform=bool(cfg.get("log_transform")),
                back_transform=cfg.get("back_transform", "geometric"),
            )
    if isinstance(stats, list):
        stats = pd.DataFrame(stats)
    if isinstance(stats, pd.DataFrame):
        rows = stats.loc[stats["set"] == "testing"] if "set" in stats else stats
        stats = rows.iloc[0] if len(rows) == 1 else None
    scores = _mapping(stats)
    if scores.get("set", "testing") == "testing":
        for name in ("R2", "RMSE", "FAC2"):
            if name in scores:
                data["test_" + name.lower()] = scores[name]
    diag = _mapping(diagnostics)
    cf = _mapping(diag.get("counterfactual_diagnostics", diag))
    for key in (
        "rc_score_linear",
        "rc_score_nonlinear",
        "interaction_rho_lb_raw",
        "interaction_rho_lb_log",
    ):
        data[key] = cf.get(key)
    if cf.get("recommended_coordinate") in ("raw", "log1p"):
        data["recommended_coordinate"] = cf["recommended_coordinate"]
    for suffix in ("linear", "nonlinear"):
        data["wrf_" + suffix] = diag.get("wrf_" + suffix, diag.get("mrf_" + suffix))
    sup = support if support is not None else diag
    for key in ("support_fraction", "extrapolation_rate"):
        data[key] = sup.get(key)
    med = _mapping(mediation if mediation is not None else diag.get("thermal_mediation"))
    risk = med.get("over_adjustment_risk")
    detected = med.get("thermal_mediation_detected", risk in ("moderate", "high") if risk else None)
    data.update(
        thermal_mediation_detected=detected,
        hdd_variance_share=med.get("hdd_variance_share"),
        recommended_estimand=med.get(
            "recommended_estimand", "C" if detected else "A" if risk == "low" else None
        ),
    )
    night = _mapping(eiv if eiv is not None else diag.get("diurnal_eiv"))
    data.update(
        eiv_severity=night.get("severity"),
        eiv_scale_artifact_suspected=night.get("scale_artifact_suspected"),
        eiv_log_ratio_p_value=night.get("log_ratio_p_value"),
        eiv_stagnation_p_value=night.get("stagnation_divergence_p_value"),
    )
    if rollout is not None:
        cert = _mapping(getattr(rollout, "separability_certificate", rollout))
        cert = cert.get("separability_certificate", cert)
        for key in (
            "scenario_in_support",
            "scenario_extrapolation_rate",
            "scenario_out_of_range_cols",
            "model_separable",
        ):
            if key in cert:
                data[key] = cert[key]
        data["world_model_reliable"] = cert.get("reliable")
        if support is None and "scenario_support_fraction" in cert:
            data["support_fraction"] = cert["scenario_support_fraction"]
    if scm_result is not None:
        metrics = _scm_metrics(scm_result, cutoff, scm_backend)
        for key in (
            "pre_rmse",
            "pre_r2",
            "rmspe_ratio",
            "pre_holdout_used",
            "n_donors",
            "honest_did_breakdown_m",
            "placebo_p_value",
        ):
            data["scm_" + key] = metrics.get(key)
        for c_key in ("challenger_routes", "challenger_sign_consistent", "challenger_agreement"):
            if c_key in metrics:
                data[c_key] = metrics[c_key]
        if "placebo" in metrics:
            data["scm_placebo_p_value"] = metrics["placebo"].get("p_value")
        scm_backend = scm_backend or metrics.get("backend") or metrics.get("scm_backend")
    data["scm_backend"] = scm_backend
    # PR-06. Accept an audit, a corrected result or the nested diagnostic summary.
    fb = _mapping(feedback if feedback is not None else diag.get("aerosol_feedback", diag))
    if "first_stage_f" in fb:
        data.update(
            feedback_collider_severity=fb.get("collider_severity", fb.get("severity")),
            feedback_first_stage_f=fb.get("first_stage_f"),
            feedback_first_stage_r2_oof=fb.get("first_stage_r2_oof"),
            feedback_share=fb.get("feedback_share"),
            feedback_corrected=fb.get("point_identified"),
            feedback_exclusion_status=fb.get("exclusion_status"),
        )

    # PR-07. Read result fields without importing the analysis domain.
    def evidence(source: Any, key: str) -> Mapping[str, Any]:
        if source is None:
            source = diag.get(key, diag)
            run_frame = getattr(run, "result", None)
            if isinstance(run_frame, pd.DataFrame) and key not in diag:
                source = run_frame.attrs.get(key, source)
        if isinstance(source, pd.DataFrame):
            source = source.attrs.get(key)
        return _mapping(source)

    climate = evidence(climate_penalty, "climate_penalty")
    tails = evidence(distributional_tails, "distributional_tails")
    data.update(
        climate_offset_ratio=climate.get("climate_offset_ratio"),
        climate_penalty_dominant=climate.get("climate_penalty_dominant"),
        tail_mean_divergence=tails.get("tail_mean_divergence"),
    )
    return DiagnosticSignals(**{**data, **profile})


@dataclass(frozen=True)
class EpistemicFinding:
    code: str
    severity: Severity
    domain: str
    message: str
    metric_name: str = ""
    metric_value: Any = None
    threshold: float | None = None
    remediation: str = ""


@dataclass
class EpistemicAudit:
    verdict: EpistemicVerdict
    reliable: bool
    findings: list[EpistemicFinding] = field(default_factory=list)
    claim_kind: ClaimKind = "general"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_epistemic_audit(
    signals: DiagnosticSignals, *, claim_kind: ClaimKind = "general", alpha: float = 0.05
) -> EpistemicAudit:
    if claim_kind not in get_args(ClaimKind) or not 0 < alpha < 1:
        raise ConfigError("Unknown claim kind or invalid significance level")
    s = signals
    findings: list[EpistemicFinding] = []

    def add(
        code: str,
        domain: str,
        message: str,
        key: str = "",
        threshold: float | None = None,
        remedy: str = "",
    ) -> None:
        severity: Severity = (
            "blocking" if code.startswith("E_") else "warning" if code.startswith("W_") else "info"
        )
        findings.append(
            EpistemicFinding(
                code, severity, domain, message, key, getattr(s, key, None), threshold, remedy
            )
        )

    rkey = "test_r2" if _finite(s.test_r2) is not None else "cv_r2"
    r2 = _finite(getattr(s, rkey))
    if claim_kind == "counterfactual":
        for key in (
            "scenario_in_support",
            "model_separable",
            "world_model_reliable",
            "scenario_out_of_range_cols",
        ):
            if getattr(s, key) is False or (
                key == "scenario_out_of_range_cols" and s.scenario_out_of_range_cols
            ):
                add(
                    "E_OOD_SCENARIO",
                    "support",
                    "Scenario outside support or model unreliable.",
                    key,
                    None,
                    "Restrict shifts and check separability.",
                )
                break
    if claim_kind == "policy_scm":
        if s.scm_n_donors is not None and s.scm_n_donors < 2:
            add(
                "E_SCM_UNIDENTIFIED",
                "scm",
                "Too few donors.",
                "scm_n_donors",
                2,
                "Expand the donor pool.",
            )
        if s.scm_pre_r2 is not None and s.scm_pre_r2 < 0.30:
            add(
                "E_SCM_UNIDENTIFIED",
                "scm",
                "Inadequate pre-period fit.",
                "scm_pre_r2",
                0.30,
                "Revisit donor selection.",
            )
        if s.scm_placebo_p_value is not None and s.scm_placebo_p_value >= alpha:
            add(
                "W_SCM_INSIGNIFICANT",
                "scm",
                "Placebos do not establish significance.",
                "scm_placebo_p_value",
                alpha,
            )
    elif r2 is not None:
        if r2 < 0.4:
            add(
                "E_POOR_FIT",
                "fit",
                "Inadequate predictive fit.",
                rkey,
                0.4,
                "Review predictors and validation split.",
            )
        elif r2 < 0.65:
            add("W_MODERATE_FIT", "fit", "Moderate predictive fit.", rkey, 0.65)
    if s.extrapolation_rate is not None and s.extrapolation_rate > 0.35:
        add(
            "E_EXTREME_EXTRAP",
            "support",
            "Excessive extrapolation.",
            "extrapolation_rate",
            0.35,
            "Restrict the reference pool.",
        )
    for key, limit in (("rc_score_linear", 0.25), ("rc_score_nonlinear", 0.30)):
        value = getattr(s, key)
        if value is not None and value > limit:
            add(
                "E_HIGH_RESIDUAL_WEATHER",
                "separability",
                "Residuals depend on weather.",
                key,
                limit,
                "Review coordinate and meteorological features.",
            )
    if s.recommended_coordinate == "log1p" and not s.log_transform:
        add(
            "W_SCALE_MISMATCH",
            "separability",
            "Consider log1p modelling.",
            "recommended_coordinate",
        )
    if s.thermal_mediation_detected and s.recommended_estimand == "C":
        add(
            "W_THERMAL_MEDIATION",
            "mediation",
            "Compare direct and mediated thermal effects.",
            "hdd_variance_share",
        )
    if s.eiv_scale_artifact_suspected:
        add(
            "I_EIV_SCALE_ARTIFACT",
            "eiv",
            "Proportional trends suggest a scale artifact.",
            "eiv_log_ratio_p_value",
        )
    elif s.eiv_severity in ("moderate", "high"):
        add("W_DIURNAL_EIV", "eiv", "Investigate nocturnal proxy leakage.", "eiv_severity")
    # PR-06. A successful challenger does not change the primary series.
    weak_iv = (
        s.feedback_collider_severity == "weak_iv"
        or (s.feedback_first_stage_f is not None and s.feedback_first_stage_f < 10)
        or (s.feedback_first_stage_r2_oof is not None and s.feedback_first_stage_r2_oof < 0.15)
    )
    if weak_iv:
        add(
            "W_WEAK_EXOGENOUS_IV",
            "feedback",
            "Weak synoptic instruments preclude point identification. Report sensitivity bounds.",
            "feedback_first_stage_f"
            if s.feedback_first_stage_f is not None and s.feedback_first_stage_f < 10
            else "feedback_first_stage_r2_oof",
        )
    if s.feedback_exclusion_status == "rejected":
        add(
            "W_IV_EXCLUSION_VIOLATED",
            "feedback",
            "Overidentification test rejected instrument exclusion restriction. Report partial identification bounds.",
            "feedback_exclusion_status",
        )
    elif s.feedback_exclusion_status == "untestable_just_identified" and s.feedback_corrected:
        add(
            "I_IV_EXCLUSION_UNTESTABLE",
            "feedback",
            "Just-identified IV cannot test instrument exclusion (synoptic winds may directly advect pollutants).",
            "feedback_exclusion_status",
        )
    if s.feedback_collider_severity in ("moderate", "high"):
        add(
            "W_TRAP3_COLLIDER_RISK",
            "feedback",
            "Control-function test detected endogeneity or exclusion violation. Check feedback and advection assumptions.",
            "feedback_collider_severity",
        )
        if s.feedback_collider_severity == "high" and (
            weak_iv
            or s.feedback_exclusion_status == "rejected"
            or not s.feedback_corrected
            or s.feedback_first_stage_f is None
            or s.feedback_first_stage_r2_oof is None
        ):
            add(
                "E_SEVERE_COLLIDER_UNCORRECTED",
                "feedback",
                "The reported series remains exposed to severe feedback bias.",
                "feedback_collider_severity",
            )
    if s.challenger_sign_consistent is False:
        add(
            "W_CHALLENGER_DISAGREE",
            "arbitration",
            "Methods disagree in sign.",
            "challenger_sign_consistent",
        )
    if s.span_days is not None and s.span_days < 45:
        add(
            "W_SHORT_RECORD_DEBIAS",
            "coverage",
            "Record too short for reliable debiasing.",
            "span_days",
            45,
        )
    # PR-07
    if s.climate_penalty_dominant or (
        s.climate_offset_ratio is not None and s.climate_offset_ratio >= 1
    ):
        add(
            "W_CLIMATE_PENALTY_DOMINANT",
            "climate",
            "The positive climate penalty matches or exceeds the static trend magnitude.",
            "climate_offset_ratio"
            if s.climate_offset_ratio is not None
            else "climate_penalty_dominant",
            1.0 if s.climate_offset_ratio is not None else None,
            "Report both reference climates and the uncertainty of their difference.",
        )
    if s.tail_mean_divergence:
        add(
            "W_TAIL_MEAN_DIVERGENCE",
            "extremes",
            "The mean and P98 move in opposite directions.",
            "tail_mean_divergence",
            remedy="Report tail quantiles and exceedance days alongside the mean.",
        )
    evidence: tuple[float | None, ...] = (
        r2,
        s.test_rmse,
        s.cv_rmse,
        s.test_fac2,
        s.rc_score_linear,
        s.rc_score_nonlinear,
        s.support_fraction,
        s.extrapolation_rate,
        s.wrf_linear,
        s.wrf_nonlinear,
        s.interaction_rho_lb_raw,
        s.interaction_rho_lb_log,
    )
    if claim_kind == "policy_scm":
        evidence = (s.scm_pre_r2, s.scm_pre_rmse)
    elif claim_kind == "counterfactual":
        evidence = (
            (s.scenario_extrapolation_rate, s.support_fraction, s.rc_score_linear)
            if s.scenario_in_support is not None and s.world_model_reliable is not None
            else ()
        )
    if not any(_finite(x) is not None for x in evidence):
        add("W_INSUFFICIENT_EVIDENCE", "evidence", "Core quantitative evidence is missing.")
    levels = {f.severity for f in findings}
    verdict: EpistemicVerdict = (
        "REFUSED" if "blocking" in levels else "CAVEATED" if "warning" in levels else "CERTIFIED"
    )
    return EpistemicAudit(verdict, verdict == "CERTIFIED", findings, claim_kind)


@dataclass(frozen=True)
class FactRecord:
    fact_id: str
    metric: str
    value: float
    _: KW_ONLY
    unit: str = ""
    series_kind: SeriesKind = "other"
    p_value: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    direction: Literal["positive", "negative", "neutral"] | None = None
    source_tool: str = ""
    source_job_id: str = ""
    artifact_sha256: str = ""

    def __post_init__(self) -> None:
        if not self.fact_id or not self.metric or _finite(self.value) is None:
            raise DataError("A fact requires an identifier, metric and finite value")
        if self.series_kind not in get_args(SeriesKind) or self.direction not in (
            None,
            "positive",
            "negative",
            "neutral",
        ):
            raise DataError("Unknown series kind or direction")
        for name in ("value", "p_value", "ci_low", "ci_high"):
            number = getattr(self, name)
            if number is not None:
                if isinstance(number, (bool, np.bool_)) or _finite(number) is None:
                    raise DataError(f"Invalid fact {name}")
                object.__setattr__(self, name, float(number))
        if self.p_value is not None and not 0 <= self.p_value <= 1:
            raise DataError("Invalid p-value")


class FactStore:
    def __init__(self, records: Iterable[FactRecord] = ()) -> None:
        self.records: dict[str, FactRecord] = {}
        for record in records:
            self.add(record)

    def add(self, record: FactRecord) -> None:
        if self.records.get(record.fact_id, record) != record:
            raise DataError(f"Conflicting fact {record.fact_id}")
        self.records[record.fact_id] = record

    def get(self, fact_id: str) -> FactRecord | None:
        return self.records.get(fact_id)

    def query(
        self, metric: str | None = None, *, series_kind: SeriesKind | None = None
    ) -> list[FactRecord]:
        return [
            f
            for f in self.records.values()
            if (metric is None or f.metric == metric)
            and (series_kind is None or f.series_kind == series_kind)
        ]

    def merge(self, other: FactStore) -> FactStore:
        combined = FactStore([*self.records.values(), *other.records.values()])
        self.records = combined.records
        return self

    def to_dict(self) -> dict[str, Any]:
        return {key: asdict(f) for key, f in self.records.items()}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FactStore:
        if any(key != value.get("fact_id") for key, value in data.items()):
            raise DataError("Fact key and identifier differ")
        return cls(FactRecord(**value) for value in data.values())


@dataclass(frozen=True)
class ClaimViolation:
    code: str
    message: str
    fact_id: str = ""
    blocking: bool = False


@dataclass
class ClaimAuditResult:
    violations: list[ClaimViolation]
    checked: int = 0

    @property
    def ok(self) -> bool:
        return not self.violations

    @property
    def blocking_violation(self) -> bool:
        return any(v.blocking for v in self.violations)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "ok": self.ok, "blocking_violation": self.blocking_violation}


@dataclass
class ClaimLedger:
    fact_store: FactStore
    epistemic_audit: EpistemicAudit | None = None
    entries: list[ClaimAuditResult] = field(default_factory=list)

    def audit(self, text: str, *, alpha: float = 0.05) -> ClaimAuditResult:
        result = audit_claims(text, self.fact_store, self.epistemic_audit, alpha=alpha)
        self.entries.append(result)
        return result


_TREND = re.compile(r"trend|slope|long[- ]term|趋势|斜率|长期")
_EVENT = re.compile(r"\bevents?\b|shock|short[- ]term|episode|突发|事件|冲击|短期")
_EFFECT = re.compile(r"effect|\batt\b|impact|效应|影响")
_UP = re.compile(
    r"\b(?:increase[sd]?|increasing|ris(?:e[sn]?|ing)|rose|grew|positive|upward)\b|上升|增加|增长"
)
_DOWN = re.compile(
    r"\b(?:decrease[sd]?|declin(?:e[sd]?|ing)|drop(?:s|ped)?|fell|falling|negative|downward|reduc(?:ed|tion))\b|下降|减少|降低"
)
_STRONG = re.compile(
    r"reliably shows|confirm(?:s|ed)? (?:a |the )?(?:causal|counterfactual)|\bproves?\b|\bcaused\b|demonstrates causality|definitive|"
    r"(?:counterfactual|scenario).{0,50}(?:reliable|certain|would have|would reduce|would increase)|"
    r"causal effect (?:is|was)|可靠证明|确认因果|证实|确定导致|反事实.{0,15}(?:可靠|确定)"
)
_REFUSAL = re.compile(
    r"refus|unreliable|not reliable|cannot|can't|does not|不可靠|拒答|拒绝|不能|无法"
)
_NUMBER = r"([+-]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)(?:e[+-]?\d+)?)"
_P_BOUND = re.compile(r"\bp(?:[-_ ]?value)?\s*(<=|>=|<|>|≤|≥)\s*" + _NUMBER)
_DIAGNOSTIC_CHANGE = re.compile(
    r"\b((?:(?:test|cv)[ _])?(?:rmse|r2|r²|mae|fac2))\s+(?:significantly\s+)?"
    r"(?:increased|decreased|rose|fell|dropped)\s+to\s+" + _NUMBER
)
_CHANGE = re.compile(
    r"(?:" + _UP.pattern + "|" + _DOWN.pattern + r")\s*(?:(?:by|of)\s+)?" + _NUMBER
)
_EXTRA = re.compile(
    r"(?:\b(att|effect|trend|pre_rmse|pre_r2|test_r2|test_rmse|rmspe_ratio|slope|p(?:[-_ ]?value)?)\b|(斜率|效应))\s*(?:=|:|≈|为|is|of)\s*"
    + _NUMBER,
    re.I,
)


def _metric(name: str) -> str:
    name = name.lower().replace("²", "2").replace("^", "").replace(" ", "_")
    if name in ("p", "p-value", "p_value", "pvalue"):
        return "p_value"
    if "slope" in name or name in ("trend", "斜率"):
        return "slope"
    if name in ("att", "post_att", "effect", "scm_effect", "效应"):
        return "effect"
    return {"hdd_variance_share": "hdd_share", "night_proxy_leakage_r2": "night_leakage"}.get(
        name, name
    )


def audit_claims(
    text: str,
    fact_store: FactStore,
    epistemic_audit: EpistemicAudit | None = None,
    *,
    alpha: float = 0.05,
) -> ClaimAuditResult:
    """Check each sentence against matching metrics and the relevant estimand."""
    if not 0 < alpha < 1:
        raise ConfigError("alpha must be between zero and one")
    result = ClaimAuditResult([])
    flag = result.violations.append
    facts = fact_store.query()
    both = {"normalised", "paired"} <= {f.series_kind for f in facts}
    for line in re.split(r"(?<!\d)\.(?!\d)|\.(?=\s|$)|[。；;\n!?]|,\s*but\s+", text.lower()):
        if not line.strip():
            continue
        if (
            epistemic_audit
            and epistemic_audit.verdict == "REFUSED"
            and _STRONG.search(line)
            and not _REFUSAL.search(line)
        ):
            flag(
                ClaimViolation(
                    "CERTIFICATE_REFUSED", "A refused audit blocks this conclusion.", blocking=True
                )
            )
        paired = bool(re.search(r"\bpaired\b|配对", line))
        normal = bool(re.search(r"normali[sz]ed|归一化", line))
        trend, event = bool(_TREND.search(line)), bool(_EVENT.search(line))
        kind = "paired" if event else "normalised" if trend else None
        if (trend and paired and not normal) or (event and not paired and (normal or both)):
            flag(
                ClaimViolation(
                    "SERIES_KIND_MISMATCH", "Use normalised for trends and paired for events."
                )
            )
        if kind is None and paired != normal:
            kind = "paired" if paired else "normalised"
        relevant = [
            f
            for f in facts
            if f.series_kind in ("normalised", "paired", "scm_effect")
            or (
                f.series_kind != "diagnostic"
                and (_TREND.search(f.metric) or _EFFECT.search(f.metric))
            )
            or f.direction is not None
        ]
        if kind:
            relevant = [f for f in relevant if f.series_kind in (kind, "other")]
        elif _EFFECT.search(line):
            relevant = [
                f for f in relevant if f.series_kind == "scm_effect" or _EFFECT.search(f.metric)
            ]
        for bound in _P_BOUND.finditer(line):
            result.checked += 1
            operator, raw_bound = bound.groups()
            threshold = float(raw_bound.replace(",", ""))
            p_values = [f.p_value for f in relevant if f.p_value is not None]
            if not any(
                p < threshold
                if operator == "<"
                else p > threshold
                if operator == ">"
                else p <= threshold
                if operator in ("<=", "≤")
                else p >= threshold
                for p in p_values
            ):
                flag(
                    ClaimViolation(
                        "UNGROUNDED_NUMBER", f"No matching evidence for {bound.group()}."
                    )
                )
        matches = {
            m.start(1): (name, m.group(1))
            for name, pat in _CLAIM_METRIC_PATTERNS
            for m in pat.finditer(line)
        }
        for m in _EXTRA.finditer(line):
            matches[m.start(3)] = (m[1] or m[2], m[3])
        for m in _DIAGNOSTIC_CHANGE.finditer(line):
            matches[m.start(2)] = (m[1], m[2])
        for m in _CHANGE.finditer(line):
            signed = m[1]
            if _DOWN.search(m[0]) and not signed.startswith("-"):
                signed = "-" + signed.lstrip("+")
            matches[m.start(1)] = ("slope" if trend else "effect", signed)
        for f in facts:
            if not f.metric:
                continue
            for m in re.finditer(
                r"(?<!\w)" + re.escape(f.metric.lower()) + r"\s*(?:=|≈|:|为|is|of)\s*" + _NUMBER,
                line,
            ):
                matches[m.start(1)] = (f.metric, m[1])
        line_facts: list[FactRecord] = []
        for pos, (name, raw) in matches.items():
            result.checked += 1
            metric = _metric(name)
            value = float(raw.replace(",", ""))
            pct = bool(re.match(_NUMBER + r"\s*%", line[pos:]))
            grounded = []
            for fact in facts:
                key = _metric(fact.metric)
                if metric == "p_value" and key != metric:
                    if fact not in relevant:
                        continue
                    actual = fact.p_value
                elif key == metric or key.endswith("_" + metric):
                    actual = fact.value
                else:
                    continue
                if actual is None:
                    continue
                expected = actual * 100 if pct and fact.unit != "%" else actual
                if math.isclose(
                    value, expected, rel_tol=0.025, abs_tol=0.0001 if metric == "p_value" else 0.005
                ):
                    grounded.append(fact)
            line_facts.extend(grounded)
            if not grounded:
                flag(ClaimViolation("UNGROUNDED_NUMBER", f"No matching fact for {name}={raw}."))
            elif kind and all(
                f.series_kind in ("normalised", "paired") and f.series_kind != kind
                for f in grounded
            ):
                flag(ClaimViolation("SERIES_KIND_MISMATCH", f"{name} comes from the wrong series."))
            elif narrowed := [f for f in grounded if f in relevant]:
                relevant = narrowed
        if (
            line_facts
            and all(f.series_kind == "diagnostic" for f in line_facts)
            and not (trend or event or _EFFECT.search(line))
            and not any(
                f.series_kind != "diagnostic"
                and f.metric
                and re.search(r"(?<!\w)" + re.escape(f.metric.lower()) + r"(?!\w)", line)
                for f in facts
            )
        ):
            continue
        significant = bool(
            re.search(r"\bsignificant(?:ly)?\b|显著|明确(?:下降|上升)", line)
        ) and not re.search(
            r"not (?:statistically )?significant|non[- ]?significant|no significant|不显著|未达显著",
            line,
        )
        up, down = bool(_UP.search(line)), bool(_DOWN.search(line))
        for fact in relevant:
            if significant and (fact.p_value is None or fact.p_value >= alpha):
                flag(
                    ClaimViolation(
                        "SIGNIFICANCE_MISMATCH",
                        "No p-value supports significance."
                        if fact.p_value is None
                        else "The p-value does not support significance.",
                        fact.fact_id,
                    )
                )
            direction = fact.direction or (
                "positive" if fact.value > 0 else "negative" if fact.value < 0 else "neutral"
            )
            if up != down and direction != ("positive" if up else "negative"):
                flag(
                    ClaimViolation(
                        "DIRECTION_MISMATCH", "Direction contradicts the fact.", fact.fact_id
                    )
                )
    return result


_MEMBERS = {
    "signals.json",
    "epistemic_audit.json",
    "facts.json",
    "research_graph.json",
    "commands.json",
}


def _canonical(data: Any) -> bytes:
    return json.dumps(
        data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()


def _safe_member(name: str) -> bool:
    return not (
        PureWindowsPath(name).drive
        or "\\" in name
        or "\x00" in name
        or any(part in ("", ".", "..") for part in name.split("/"))
    )


@dataclass
class CapsuleVerification:
    ok: bool
    errors: list[str]
    checked_files: int
    manifest: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def export_scientific_capsule(
    capsule_path: str | Path,
    *,
    signals: DiagnosticSignals,
    epistemic_audit: EpistemicAudit,
    facts: FactStore,
    research_graph: ResearchGraph | None = None,
    commands: Sequence[Any] = (),
    artifacts: Iterable[str | Path] = (),
) -> Path:
    """Stream each artifact once. The digest covers the bytes actually archived."""
    from normet import __version__

    destination = Path(capsule_path)
    documents = {
        "signals.json": signals.to_dict(),
        "epistemic_audit.json": epistemic_audit.to_dict(),
        "facts.json": facts.to_dict(),
        "research_graph.json": (research_graph or ResearchGraph()).to_dict(),
        "commands.json": list(commands),
    }
    files: dict[str, Any] = {}
    with (
        atomic_output(destination) as tmp,
        zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as archive,
    ):
        for name, data in documents.items():
            raw = _canonical(data)
            archive.writestr(name, raw)
            files[name] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        for artifact in artifacts:
            path = Path(artifact)
            if path.exists() and not path.is_file():
                raise DataError(f"Artifact is not a regular file: {path}")
            name = "artifacts/" + path.name
            if not _safe_member(name) or name in files or path.resolve() == destination.resolve():
                raise DataError(f"Invalid or duplicate artifact {name}")
            digest = hashlib.sha256()
            size = 0
            with path.open("rb") as source, archive.open(name, "w", force_zip64=True) as output:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    output.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
            files[name] = {"bytes": size, "sha256": digest.hexdigest()}
        manifest = {
            "capsule_schema": 1,
            "normet_version": __version__,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "files": files,
        }
        manifest["manifest_sha256"] = hashlib.sha256(_canonical(manifest)).hexdigest()
        archive.writestr("manifest.json", _canonical(manifest))
    return destination


def verify_scientific_capsule(capsule_path: str | Path) -> CapsuleVerification:
    """Verify without extracting files or deserializing executable objects."""
    errors: list[str] = []
    manifest: dict[str, Any] = {}
    checked = 0
    try:
        with zipfile.ZipFile(capsule_path) as archive:
            names: set[str] = set()
            for info in archive.infolist():
                name = info.orig_filename
                if not _safe_member(name) or stat.S_ISLNK(info.external_attr >> 16):
                    raise ValueError(f"Unsafe ZIP path {name!r}")
                if name in names:
                    raise ValueError(f"Duplicate ZIP member {name}")
                names.add(name)
            raw = archive.read("manifest.json")
            parsed = json.loads(raw)
            if (
                not isinstance(parsed, dict)
                or type(parsed.get("capsule_schema")) is not int
                or parsed["capsule_schema"] != 1
                or not isinstance(parsed.get("normet_version"), str)
                or not isinstance(parsed.get("created_utc"), str)
            ):
                raise ValueError("Invalid manifest.json schema")
            manifest = parsed
            unsigned = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
            if raw != _canonical(manifest) or hashlib.sha256(
                _canonical(unsigned)
            ).hexdigest() != manifest.get("manifest_sha256"):
                errors.append("manifest.json canonical representation or manifest_sha256 mismatch")
            files = manifest["files"]
            if (
                not isinstance(files, dict)
                or not files.keys() >= _MEMBERS
                or names != set(files) | {"manifest.json"}
                or any(
                    not _safe_member(n) or (n not in _MEMBERS and not n.startswith("artifacts/"))
                    for n in files
                )
            ):
                raise ValueError("Invalid manifest.json member list")
            for name, expected in files.items():
                with archive.open(name) as stream:
                    actual = sha256_stream(cast(BinaryIO, stream))
                if expected != {"sha256": actual, "bytes": archive.getinfo(name).file_size}:
                    errors.append(f"Digest or size mismatch for {name}")
                checked += 1
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        EOFError,
        zlib.error,
        zipfile.BadZipFile,
    ) as exc:
        errors.append(f"Invalid capsule: {exc}")
    return CapsuleVerification(not errors, errors, checked, manifest)
