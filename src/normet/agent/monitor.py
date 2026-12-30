"""Incremental, weather-adjusted monitoring. Watermarks advance after successful work."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from ..analysis.diagnostics import support_audit
from ..core.epistemic import verify_scientific_capsule
from ..core.exceptions import ConfigError, DataError
from ..pipeline.autopilot import AutopilotConfig, AutopilotResult, run_autopilot
from ..utils._atomic import atomic_output


@dataclass
class MonitorConfig:
    extrapolation_threshold: float = 0.20
    rmse_ratio_threshold: float = 1.35
    anomaly_z_threshold: float = 3.0
    min_anomaly_points: int = 3
    auto_investigate: bool = False
    autopilot_config: AutopilotConfig | None = None
    output_dir: str | Path | None = None
    seed: int = 42

    def __post_init__(self) -> None:
        if (
            not 0 <= self.extrapolation_threshold <= 1
            or type(self.min_anomaly_points) is not int
            or self.min_anomaly_points < 1
            or not all(
                math.isfinite(v) and v > 0
                for v in (self.rmse_ratio_threshold, self.anomaly_z_threshold)
            )
        ):
            raise ConfigError("Invalid monitoring thresholds")


@dataclass
class MonitorState:
    baseline_rmse: float | None = None
    last_processed_utc: str | None = None
    batches_evaluated: int = 0
    alert_history: list[dict[str, Any]] = field(default_factory=list)
    baseline_met_ranges: dict[str, list[float]] = field(default_factory=dict)
    consecutive_anomalies: int = 0

    def save(self, path: str | Path) -> None:
        with atomic_output(Path(path)) as tmp:
            tmp.write_text(json.dumps(asdict(self), indent=2, allow_nan=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> MonitorState:
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class DriftAlert:
    alert_id: str
    kind: Literal["met_ood_drift", "model_error_drift", "emission_anomaly"]
    severity: Literal["warning", "critical"]
    message: str
    metric_name: str
    metric_value: float
    threshold: float
    detected_utc: str


@dataclass
class MonitorReport:
    alerts: list[DriftAlert]
    drift_metrics: dict[str, Any]
    new_rows_evaluated: int
    triggered_investigation: AutopilotResult | None
    capsule_path: str | None
    state: MonitorState

    def to_dict(self) -> dict[str, Any]:
        return dict(
            alerts=[asdict(a) for a in self.alerts],
            drift_metrics=self.drift_metrics,
            new_rows_evaluated=self.new_rows_evaluated,
            triggered_investigation=self.triggered_investigation.to_dict()
            if self.triggered_investigation
            else None,
            capsule_path=self.capsule_path,
            state=asdict(self.state),
        )


def _dated(df: pd.DataFrame, date_col: str) -> pd.DataFrame:
    data = df.copy()
    if date_col not in data and not isinstance(df.index, pd.DatetimeIndex):
        raise DataError("Provide a timestamp column or DatetimeIndex")
    data[date_col] = pd.to_datetime(data.get(date_col, data.index), utc=True, errors="coerce")
    if data[date_col].isna().any():
        raise DataError("Invalid timestamp")
    return (
        data.reset_index(drop=True)
        .sort_values(date_col, kind="stable")
        .drop_duplicates(date_col, keep="last")
    )


def _residuals(
    base: pd.DataFrame, new: pd.DataFrame, target: str, cols: list[str], model: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict finite rows only. OLS uses predictive leverage to discount far extrapolation."""
    if not cols or target in cols:
        raise DataError("Expected predictors excluding the target")
    both = pd.concat([base, new], ignore_index=True)
    x = both[cols].to_numpy(dtype=float, na_value=np.nan)
    y = both[target].to_numpy(dtype=float, na_value=np.nan)
    valid = np.isfinite(x).all(axis=1) & np.isfinite(y)
    train = valid.copy()
    train[len(base) :] = False
    if not train.any() or not valid[len(base) :].any():
        raise DataError("No finite baseline or new observations")
    pred = np.full(len(y), np.nan)
    uncertainty = np.ones(len(new))
    if model is not None:
        for mask in (train, valid & ~train):
            prediction = np.asarray(model.predict(both.loc[mask, cols]), dtype=float).reshape(-1)
            if len(prediction) != int(mask.sum()):
                raise DataError("Expected one model prediction per finite row")
            pred[mask] = prediction
    else:
        design = np.column_stack([np.ones(len(x)), x - x[train].mean(axis=0)])
        if train.sum() <= design.shape[1]:
            raise DataError("Insufficient baseline for weather adjustment")
        weights = np.linalg.pinv(design[train])
        pred[valid] = design[valid] @ (weights @ y[train])
        covariance = weights @ weights.T
        tail = design[len(base) :]
        uncertainty = np.sqrt(1 + np.maximum(0, np.sum((tail @ covariance) * tail, axis=1)))
    residual = y - pred
    residual[~np.isfinite(residual)] = np.nan
    history = residual[: len(base)]
    current = residual[len(base) :]
    if not np.isfinite(history).any() or not np.isfinite(current).any():
        raise DataError("No finite model residuals")
    return history[np.isfinite(history)], current, uncertainty


class ContinuousMonitor:
    def __init__(
        self, config: MonitorConfig | None = None, state: MonitorState | None = None
    ) -> None:
        self.config = config or MonitorConfig()
        self.state = state or MonitorState()

    def evaluate_batch(
        self,
        df_baseline: pd.DataFrame,
        df_new: pd.DataFrame,
        target: str,
        met_cols: Sequence[str],
        *,
        model: Any = None,
        covariates: Sequence[str] | None = None,
        date_col: str = "date",
    ) -> MonitorReport:
        cfg, state = self.config, self.state
        base, new = _dated(df_baseline, date_col), _dated(df_new, date_col)
        if state.last_processed_utc:
            new = new.loc[new[date_col] > pd.to_datetime(state.last_processed_utc, utc=True)]
        if new.empty:
            return MonitorReport([], {}, 0, None, None, state)
        met = list(dict.fromkeys(met_cols))
        if not met or target in met or any(c not in new or c not in base for c in met):
            raise DataError("Both frames need meteorological columns distinct from target")
        stamp = new[date_col].iloc[-1].isoformat()
        alerts: list[DriftAlert] = []

        def alert(
            kind: Literal["met_ood_drift", "model_error_drift", "emission_anomaly"],
            message: str,
            key: str,
            value: float,
            limit: float,
            critical: bool,
        ) -> None:
            identity = hashlib.sha256(f"{kind}/{stamp}/{target}".encode()).hexdigest()[:20]
            alerts.append(
                DriftAlert(
                    identity,
                    kind,
                    "critical" if critical else "warning",
                    message,
                    key,
                    value,
                    limit,
                    stamp,
                )
            )

        support = support_audit(new[met], base[met], met)
        rate = float(support["extrapolation_rate"])
        marginal = min(
            (v if math.isfinite(v) else 0.0 for v in support["per_col"].values()), default=0.0
        )
        metrics: dict[str, Any] = {
            "support_status": support["status"],
            "per_col": support["per_col"],
            "extrapolation_rate": rate if math.isfinite(rate) else None,
        }
        if not math.isfinite(rate) or rate > cfg.extrapolation_threshold:
            alert(
                "met_ood_drift",
                "Meteorology exceeds joint baseline support.",
                "extrapolation_rate",
                rate if math.isfinite(rate) else 1.0,
                cfg.extrapolation_threshold,
                (not math.isfinite(rate)) or rate > 0.5,
            )
        elif marginal < 0.8:
            alert(
                "met_ood_drift",
                "A weather variable exceeds baseline range.",
                "min_column_support",
                marginal,
                0.8,
                marginal < 0.5,
            )

        cols = list(covariates) if model is not None and covariates is not None else met
        history, current, inflation = _residuals(base, new, target, cols, model)
        baseline = float(np.sqrt(np.mean(history**2)))
        floor = max(1.0, float(np.nanmedian(np.abs(base[target].to_numpy(dtype=float))))) * 1e-10
        if model is not None:
            rmse = float(np.sqrt(np.nanmean(current**2)))
            ratio = rmse / max(baseline, floor)
            metrics.update(baseline_rmse=baseline, new_rmse=rmse, rmse_ratio=ratio)
            if ratio > cfg.rmse_ratio_threshold:
                alert(
                    "model_error_drift",
                    "Prediction error exceeds baseline.",
                    "rmse_ratio",
                    ratio,
                    cfg.rmse_ratio_threshold,
                    ratio >= 2,
                )
        center = float(np.median(history))
        scale = max(floor, 1.4826 * float(np.median(np.abs(history - center))))
        z = (current - center) / (scale * inflation)
        # Count consecutive same-direction excursions, including across batch boundaries.
        streak = state.consecutive_anomalies
        longest = 0
        cadence = pd.Timedelta(pd.Series(pd.DatetimeIndex(base[date_col])).diff().median())
        previous = (
            pd.to_datetime(state.last_processed_utc, utc=True) if state.last_processed_utc else None
        )
        for when, score in zip(new[date_col], z, strict=True):
            if previous is not None and when - previous > 2 * cadence:
                streak = 0
            previous = when
            if score > cfg.anomaly_z_threshold:
                streak = max(0, streak) + 1
            elif score < -cfg.anomaly_z_threshold:
                streak = min(0, streak) - 1
            else:
                streak = 0
            longest = max(longest, abs(streak))
        peak = float(np.nanmax(np.abs(z)))
        metrics.update(max_abs_z=peak, consecutive_anomalies=longest)
        if longest >= cfg.min_anomaly_points:
            alert(
                "emission_anomaly",
                "Sustained weather-adjusted departure. Check emissions and sensor quality.",
                "max_abs_z",
                peak,
                cfg.anomaly_z_threshold,
                True,
            )

        investigation = None
        if cfg.auto_investigate and any(a.severity == "critical" for a in alerts):
            settings = cfg.autopilot_config or AutopilotConfig(n_cores=1)
            if settings.backend == "chronos" and not any(
                settings.model_config.get(k) is not None for k in ("estimator", "pipeline")
            ):
                raise ConfigError("Monitoring requires a local Chronos runtime")
            bounded = replace(
                settings,
                seed=cfg.seed,
                output_dir=cfg.output_dir or settings.output_dir,
                max_correction_rounds=min(1, settings.max_correction_rounds),
            )
            combined = pd.concat([base, new], ignore_index=True).drop_duplicates(
                date_col, keep="last"
            )
            investigation = run_autopilot(
                combined, target, covariates=met, config=bounded, date_col=date_col
            )
            if (
                investigation.capsule_path
                and not verify_scientific_capsule(investigation.capsule_path).ok
            ):
                raise DataError("Investigation capsule failed verification")
        state.baseline_met_ranges = {}
        for col in met:
            values = base[col].to_numpy(dtype=float, na_value=np.nan)
            finite = values[np.isfinite(values)]
            if finite.size:
                state.baseline_met_ranges[col] = [float(finite.min()), float(finite.max())]
        state.baseline_rmse = baseline
        state.last_processed_utc = stamp
        state.batches_evaluated += 1
        state.consecutive_anomalies = streak
        state.alert_history.extend(asdict(a) for a in alerts)
        return MonitorReport(
            alerts,
            metrics,
            len(new),
            investigation,
            investigation.capsule_path if investigation else None,
            state,
        )
