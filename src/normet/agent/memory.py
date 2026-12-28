"""Aggregate-only scientific memory and paired, offline strategy comparisons."""

from __future__ import annotations

import json
import math
import re
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import numpy as np
import pandas as pd

from ..eval.benchmarks import make_synthetic_benchmark
from ..pipeline.autopilot import AutopilotConfig, run_autopilot

_SPECIES = {"no2", "o3", "pm25", "pm10", "so2", "co"}
_SPANS = ("<45d", "45-180d", "180-730d", ">=730d")
_MISSING = ("low", "moderate", "high")
_UNITS = ("1", "2-5", "6-20", ">20")


@dataclass(frozen=True)
class DatasetFingerprint:
    species_family: str
    span_bucket: Literal["<45d", "45-180d", "180-730d", ">=730d"]
    step_hours: float
    missing_bucket: Literal["low", "moderate", "high"]
    n_met_vars: int
    has_blh: bool
    has_temp: bool
    has_photochem_triplet: bool
    is_panel: bool
    n_units_bucket: str

    def __post_init__(self) -> None:
        if (
            self.species_family not in _SPECIES | {"other"}
            or self.span_bucket not in _SPANS
            or self.missing_bucket not in _MISSING
            or self.n_units_bucket not in _UNITS
            or not math.isfinite(self.step_hours)
            or self.step_hours < 0
            or type(self.n_met_vars) is not int
            or self.n_met_vars < 0
            or any(
                type(v) is not bool
                for v in (self.has_blh, self.has_temp, self.has_photochem_triplet, self.is_panel)
            )
        ):
            raise ValueError("Invalid fingerprint bucket or statistic")


def fingerprint_dataframe(
    df: pd.DataFrame, target: str, met_cols: Sequence[str], *, unit_col: str | None = None
) -> DatasetFingerprint:
    """Bucket coverage and cadence without retaining names, dates or observations."""
    stamp = next((c for c in ("date", "datetime", "timestamp", "time") if c in df), None)
    if stamp is None and not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("A timestamp column or DatetimeIndex is required")
    dates = (
        pd.DatetimeIndex(
            pd.to_datetime(df[stamp] if stamp else df.index, utc=True, errors="coerce")
        )
        .dropna()
        .unique()
        .sort_values()
    )
    if not len(dates) or target not in df:
        raise ValueError("Fingerprint requires a target and valid timestamps")
    span = (dates[-1] - dates[0]).total_seconds() / 86400
    step = (
        float(np.median((dates[1:] - dates[:-1]).total_seconds()) / 3600) if len(dates) > 1 else 0.0
    )
    met = list(dict.fromkeys(c for c in met_cols if c in df and c != target))
    missing = float(df[[target, *met]].isna().to_numpy().mean())
    names = {str(c).lower() for c in df}
    n = int(df[unit_col].nunique()) if unit_col else 1
    family = re.sub(r"[._ -]", "", target.lower())
    return DatasetFingerprint(
        family if family in _SPECIES else "other",
        "<45d"
        if span < 45
        else "45-180d"
        if span < 180
        else "180-730d"
        if span < 730
        else ">=730d",
        step,
        "low" if missing < 0.05 else "moderate" if missing < 0.2 else "high",
        len(met),
        bool(names & {"blh", "pblh", "boundary_layer_height", "mixdepth"}),
        bool(
            names & {"t2m", "temp", "temperature", "air_temp", "air_temperature", "temperature_2m"}
        ),
        {"o3", "no2"} <= names and bool(names & {"no", "nox"}),
        n > 1,
        "1" if n <= 1 else "2-5" if n <= 5 else "6-20" if n <= 20 else ">20",
    )


@dataclass(frozen=True)
class MemoryPrior:
    route: str
    similarity: float
    verdict: str
    traps_observed: list[str]
    support_count: int
    advisory_only: Literal[True] = field(default=True, init=False)


def _similarity(a: DatasetFingerprint, b: DatasetFingerprint) -> float:
    # Species and design carry the most weight. Cadence and dimension vary smoothly.
    def ratio(x: float, y: float) -> float:
        return min(x, y) / max(x, y) if max(x, y) > 0 else 1.0

    categorical = {
        "species_family": 4,
        "span_bucket": 2,
        "missing_bucket": 1,
        "has_blh": 1,
        "has_temp": 1,
        "has_photochem_triplet": 1,
        "is_panel": 4,
        "n_units_bucket": 1,
    }
    score = sum(w for k, w in categorical.items() if getattr(a, k) == getattr(b, k))
    return (score + 2 * ratio(a.step_hours, b.step_hours) + ratio(a.n_met_vars, b.n_met_vars)) / (
        sum(categorical.values()) + 3
    )


def _codes(items: Sequence[str]) -> list[str]:
    # The memory API accepts codes only. Free-text issue messages stay in the study.
    if isinstance(items, str) or any(
        not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", v) for v in items
    ):
        raise ValueError("Provide diagnostic codes only")
    return sorted(set(items))


class EpisodicMemoryStore:
    """One connection per store, including for the lifetime of an in-memory database."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        self._db = sqlite3.connect(str(path))
        self._db.row_factory = sqlite3.Row
        with self._db:
            self._db.execute("""CREATE TABLE IF NOT EXISTS episodes (
                episode_id TEXT PRIMARY KEY, created_utc TEXT NOT NULL, fingerprint_json TEXT NOT NULL,
                traps_detected_json TEXT NOT NULL, winning_route TEXT NOT NULL, verdict TEXT NOT NULL,
                metrics_json TEXT NOT NULL, redteam_issues_json TEXT NOT NULL, spec_sha256 TEXT NOT NULL)""")

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> EpisodicMemoryStore:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def record_episode(
        self,
        fingerprint: DatasetFingerprint,
        *,
        traps_detected: Sequence[str],
        winning_route: str,
        verdict: str,
        metrics: Mapping[str, Any],
        redteam_issues: Sequence[str],
        spec_sha256: str,
    ) -> str:
        if not re.fullmatch("[0-9a-fA-F]{64}", spec_sha256) or verdict not in (
            "CERTIFIED",
            "CAVEATED",
            "REFUSED",
        ):
            raise ValueError("Invalid study digest or verdict")
        if winning_route.removesuffix("_log1p") not in {
            "lightgbm",
            "chronos",
            "flaml",
            "auto",
            "world_model",
            "ascm",
            "multisite_policy",
            "multisite",
            "unavailable",
            "dml",
            "mcnnm",
            "sdid",
        }:
            raise ValueError("Unknown scientific route")
        allowed = {
            "test_r2",
            "cv_r2",
            "test_rmse",
            "cv_rmse",
            "r2",
            "rmse",
            "scm_pre_r2",
            "extrapolation_rate",
            "revision_count",
            "n_sites",
            "n_failed",
            "scenario_extrapolation_rate",
            "rc_score_linear",
            "rc_score_nonlinear",
        }
        summary = {
            k: float(v)
            for k, v in metrics.items()
            if k in allowed and type(v) in (int, float) and math.isfinite(v)
        }
        key = uuid4().hex
        with self._db:
            self._db.execute(
                "INSERT INTO episodes VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    key,
                    datetime.now(timezone.utc).isoformat(),
                    json.dumps(asdict(fingerprint), sort_keys=True),
                    json.dumps(_codes(traps_detected)),
                    winning_route,
                    verdict,
                    json.dumps(summary, sort_keys=True),
                    json.dumps(_codes(redteam_issues)),
                    spec_sha256,
                ),
            )
        return key

    def list_episodes(self, limit: int = 50) -> list[dict[str, Any]]:
        if limit < 0:
            raise ValueError("Negative episode limit")
        rows = self._db.execute("SELECT * FROM episodes ORDER BY rowid DESC LIMIT ?", (limit,))
        return [
            {
                k.removesuffix("_json"): json.loads(row[k]) if k.endswith("_json") else row[k]
                for k in dict(row)
            }
            for row in rows
        ]

    def recommend_priors(
        self, fingerprint: DatasetFingerprint, *, top_k: int = 3
    ) -> list[MemoryPrior]:
        if top_k < 0:
            raise ValueError("Negative top_k")
        grouped: dict[tuple[str, str], list[tuple[float, list[str]]]] = {}
        for row in self._db.execute("SELECT * FROM episodes ORDER BY rowid"):
            score = _similarity(
                fingerprint, DatasetFingerprint(**json.loads(row["fingerprint_json"]))
            )
            traps = json.loads(row["traps_detected_json"]) + json.loads(row["redteam_issues_json"])
            grouped.setdefault((row["winning_route"], row["verdict"]), []).append((score, traps))
        priors = [
            MemoryPrior(
                route,
                max(s for s, _ in group),
                verdict,
                sorted({t for _, traps in group for t in traps}),
                len(group),
            )
            for (route, verdict), group in grouped.items()
        ]
        return sorted(
            priors,
            key=lambda p: (
                -p.similarity,
                p.verdict == "REFUSED",
                -p.support_count,
                p.route,
                p.verdict,
            ),
        )[:top_k]


@dataclass(frozen=True)
class CalibrationCaseResult:
    case_id: str
    family: str
    expected_behavior: str
    passed: bool
    metrics: dict[str, Any]


@dataclass(frozen=True)
class CalibrationGateResult:
    promoted: bool
    baseline_summary: dict[str, Any]
    candidate_summary: dict[str, Any]
    regressions: list[str]
    improvements: list[str]
    case_results: list[CalibrationCaseResult]


def _benchmark(cfg: AutopilotConfig, case: str, days: int, seed: int) -> dict[str, Any]:
    ood = case == "ood_scenario"
    family = "F1_additive" if case in ("ood_scenario", "night_eiv", "thermal_mediation") else case
    bench = make_synthetic_benchmark(family, n_days=days, seed=seed)
    # Perturb only the measured proxy for EIV. Heating, in contrast, changes
    # both observed pollution and the known emission component.
    if case == "night_eiv":
        night = bench.df.date.dt.hour.between(0, 5)
        bench.df.loc[night, "blh"] *= np.exp(
            np.random.default_rng(seed).normal(0.5, 0.7, int(night.sum()))
        )
    elif case == "thermal_mediation":
        heating = 2.0 * np.maximum(0.0, 16.0 - bench.df["t2m"].to_numpy(dtype=float))
        bench.df[bench.target] += heating
        bench.truth["emission_true"] += heating
        bench.truth["observed"] += heating
    if cfg.backend == "chronos" or (
        cfg.backend == "auto"
        and any(
            k in cfg.model_config for k in ("estimator", "pipeline", "model_name", "model_path")
        )
    ):
        raise ValueError("Offline calibration requires a download-free backend")
    settings = replace(cfg, seed=seed, output_dir=None, n_cores=1, counterfactual_met_shifts=None)
    if ood:
        # Tree hyperparameters are not world model options.
        settings = replace(
            settings,
            counterfactual_met_shifts={"ws": 1000.0},
            model_config=cfg.model_config
            if cfg.backend == "world_model"
            else {"met_head": "linear", "met_interactions": False},
        )
    r = run_autopilot(bench.df, bench.target, covariates=bench.met_covariates, config=settings)
    refused = r.epistemic_audit.verdict == "REFUSED"
    if ood:
        return {"ood_refusal_accuracy": float(refused and r.signals.scenario_in_support is False)}
    metrics = {"refused": float(refused)}
    if r.normalised is None:
        return metrics
    series = r.normalised.reindex(bench.truth.index)
    error = series["normalised"] - bench.truth["emission_true"]
    event = bench.truth["event_mask"].astype(bool)
    paired = series["paired"] - bench.truth["emission_true"]
    if not np.isfinite(error).all() or not np.isfinite(paired).all() or not event.any():
        return metrics
    metrics.update(
        rmse=float(np.sqrt((error**2).mean())),
        weekly_rmse=float(np.sqrt((error.resample("7D").mean() ** 2).mean())),
        event_mae=float(paired[event].abs().mean()),
    )
    if case == "thermal_mediation":
        metrics["diagnostic_detection"] = float(bool(r.signals.thermal_mediation_detected))
    elif case == "night_eiv":
        metrics["diagnostic_detection"] = float(
            r.signals.eiv_severity in ("moderate", "high")
            and not r.signals.eiv_scale_artifact_suspected
        )
    if case in ("F1_additive", "F2_multiplicative"):
        metrics["coordinate_accuracy"] = float(
            bool(r.signals.log_transform) == (case == "F2_multiplicative")
        )
    return metrics


def evaluate_strategy_promotion(
    baseline_config: AutopilotConfig,
    candidate_config: AutopilotConfig,
    *,
    cases: Sequence[str] = ("F1_additive", "F2_multiplicative", "ood_scenario"),
    n_days: int = 45,
    seed: int = 42,
    rmse_tolerance: float = 0.05,
) -> CalibrationGateResult:
    """Compare each matched case independently. No average can hide a regression."""
    if not math.isfinite(rmse_tolerance) or rmse_tolerance < 0:
        raise ValueError("Invalid tolerance")
    results = []
    regressions: list[str] = []
    improvements: list[str] = []
    before: dict[str, Any] = {}
    after: dict[str, Any] = {}
    for case in dict.fromkeys([*cases, "ood_scenario"]):
        a = before[case] = _benchmark(baseline_config, case, n_days, seed)
        b = after[case] = _benchmark(candidate_config, case, n_days, seed)
        problems = []
        if case == "ood_scenario":
            expected = "Refuse extrapolation"
            if b["ood_refusal_accuracy"] != 1:
                problems.append("ood_refusal_accuracy")
            elif not a["ood_refusal_accuracy"]:
                improvements.append(f"{case}: refusal")
        else:
            expected = "Preserve identifiable conclusions, coordinate accuracy and recovery"
            if b["refused"] > a["refused"]:
                problems.append("clean refusal")
            for diagnostic in ("coordinate_accuracy", "diagnostic_detection"):
                if b.get(diagnostic, 0) < a.get(diagnostic, 0):
                    problems.append(diagnostic)
            for key in ("rmse", "weekly_rmse", "event_mae"):
                if (
                    key not in a
                    or key not in b
                    or not math.isfinite(a[key])
                    or not math.isfinite(b[key])
                    or b[key] > a[key] * (1 + rmse_tolerance)
                ):
                    problems.append(key)
                elif b[key] < a[key]:
                    improvements.append(f"{case}: {key}")
        regressions.extend(f"{case}: {key}" for key in problems)
        results.append(
            CalibrationCaseResult(
                case, case, expected, not problems, {"baseline": a, "candidate": b}
            )
        )
    for summary in (before, after):
        summary["ood_refusal_accuracy"] = summary["ood_scenario"]["ood_refusal_accuracy"]
        clean = [v for v in summary.values() if isinstance(v, dict) and "refused" in v]
        if clean:
            summary["false_refusal_rate"] = sum(v["refused"] for v in clean) / len(clean)
    return CalibrationGateResult(not regressions, before, after, regressions, improvements, results)


class StrategyCalibrationGate:
    """Offline evaluation never modifies a live strategy."""

    evaluate_strategy_promotion = staticmethod(evaluate_strategy_promotion)
