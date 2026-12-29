"""Forward-only aerosol feedback screening and linear structural interventions."""

from __future__ import annotations

import itertools
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from ..core.engine import (
    CounterfactualResult,
    EngineCapabilities,
    EngineFit,
    check_options,
    resolve_engine,
)
from ..core.exceptions import ConfigError, DataError
from ..core.hac import _bartlett_meat
from ..core.specs import CausalMetSchema
from ..core.time_align import _align_by_date
from ..utils.columns import is_met, is_pollutant
from ..utils.cv import time_series_cv

__all__ = [
    "AerosolFeedbackAudit",
    "ExogenousIVResult",
    "PartialIdBoundsResult",
    "audit_aerosol_feedback",
    "normalise_exogenous_iv",
    "partial_identification_bounds",
]

_Mode = Literal["2sls", "control_function"]
_Risk = Literal["low", "moderate", "high", "weak_iv"]
_RADIATION = {"ssrd", "ssr", "srad", "solar", "shortwave_radiation", "radiation"}
_HEIGHT = {"blh", "pblh", "boundary_layer_height", "mixdepth"}


@dataclass(frozen=True)
class AerosolFeedbackAudit:
    """OOF weather, residuals and HAC association tests. Strength is conservative across responses."""

    severity: _Risk
    collider_severity: Literal["low", "moderate", "high"]
    first_stage_f: float
    first_stage_r2_oof: float
    weak_iv_warning: bool
    schema: CausalMetSchema
    projected: pd.DataFrame
    residuals: pd.DataFrame
    folds: pd.DataFrame
    tests: pd.DataFrame

    def to_dict(self) -> dict[str, Any]:
        """Return portable evidence without the time series."""
        return {
            "severity": self.severity,
            "collider_severity": self.collider_severity,
            "first_stage_f": self.first_stage_f,
            "first_stage_r2_oof": self.first_stage_r2_oof,
            "weak_iv_warning": self.weak_iv_warning,
            "schema": self.schema.to_dict(),
            "tests": self.tests.to_dict("records"),
        }


@dataclass(frozen=True)
class ExogenousIVResult:
    """Paired concentration interventions, with missing IV estimates on refusal."""

    df: pd.DataFrame
    audit: AerosolFeedbackAudit
    mode: _Mode
    point_identified: bool
    feedback_share: float | None
    reason: str | None

    @property
    def weak_iv_warning(self) -> bool:
        return self.audit.weak_iv_warning

    @property
    def delta_feedback(self) -> pd.Series:
        return self.df["delta_feedback"]

    def to_dict(self) -> dict[str, Any]:
        """Report conditional identification and the mean absolute contrast relative to observations."""
        return {
            **self.audit.to_dict(),
            "mode": self.mode,
            "point_identified": self.point_identified,
            "feedback_share": self.feedback_share,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class PartialIdBoundsResult:
    """Pointwise envelope and sharp annual OLS slope range for constant sensitivities."""

    df: pd.DataFrame
    slope_lower: float
    slope_upper: float
    gamma_med: tuple[float, float]
    gamma_fb: tuple[float, float]


def _roles(df: pd.DataFrame, target: str, schema: CausalMetSchema | None) -> CausalMetSchema:
    if not isinstance(target, str) or not target:
        raise ConfigError("Expected one non-empty pollutant target name.")
    if not df.columns.is_unique or not all(isinstance(c, str) for c in df):
        raise DataError("Feedback analysis requires unique string column names.")
    if schema is None:
        schema = CausalMetSchema.infer_from_columns(str(c) for c in df if c not in (target, "date"))
    if not isinstance(schema, CausalMetSchema):
        raise ConfigError("Expected a CausalMetSchema.")
    z, m = schema.exogenous_synoptic, schema.feedback_prone
    if not z or not m:
        raise ConfigError("Both exogenous_synoptic and feedback_prone columns are required.")
    if target in z + m or "date" in (target, *z, *m):
        raise ConfigError("The target, timestamp and meteorological columns must be distinct.")
    # A custom synoptic name is an explicit physical assumption. Reject
    # recognisable pollutant and surface aliases even in a hand-written schema.
    for col in z + m:
        key = col.lower().removesuffix("_era5")
        tokens = set(re.split(r"[^a-z0-9.]+", key))
        tokens.add(key)
        pollutant = any(is_pollutant(t) for t in tokens) or tokens.intersection(
            {
                "value",
                "observed",
                "normalised",
                "paired",
                "aod",
                "pm",
                "pm1",
                "pm2p5",
                "rn222",
                "no3",
                "hno3",
                "nh4",
                "so4",
                target.lower(),
            }
        )
        if pollutant:
            raise ConfigError(f"Unsafe pollutant column {col!r} in a weather role.")
        if col in z and (
            is_met(col)
            or tokens.intersection(_HEIGHT | _RADIATION | {"t2m", "temp", "temperature"})
            or "boundary_layer_height" in key
            or CausalMetSchema.infer_from_columns([col]).calendar
        ):
            raise ConfigError(f"Unsafe exogenous_synoptic instrument {col!r}.")
    if missing := set((target, *z, *m)) - set(df):
        raise DataError(f"Missing feedback analysis columns {sorted(missing)}.")
    return schema


def _geometry(index: pd.DatetimeIndex) -> np.ndarray:
    hour = index.hour.to_numpy() + index.minute.to_numpy() / 60
    phase = 2 * np.pi * hour / 24
    # At daily resolution the two harmonics are constants.
    return np.column_stack([np.ones(len(index)), np.sin(phase), np.cos(phase)])


def _project(
    controls: np.ndarray, z: np.ndarray, m: np.ndarray, train: np.ndarray, test: np.ndarray
) -> tuple[np.ndarray, float]:
    """Partial F for the weakest linear combination, conditional on clock geometry."""
    # All location and scale estimates are local to the training prefix.
    scale = z[train].std(axis=0)
    mean = z[train].mean(axis=0)
    scale = np.where(scale > 0, scale, 1)
    g = controls[train]
    full = np.column_stack((g, (z[train] - mean) / scale))
    b, _, rank, _ = np.linalg.lstsq(full, m[train], rcond=None)
    pred = np.column_stack((controls[test], (z[test] - mean) / scale)) @ b
    base, _, restricted_rank, _ = np.linalg.lstsq(g, m[train], rcond=None)
    q = rank - restricted_rank
    dof = len(train) - rank
    if dof <= 0:
        raise DataError("Too few training rows for the first-stage F test.")
    if q < m.shape[1]:
        return pred, 0.0
    restricted = m[train] - g @ base
    rss0 = np.linalg.norm(restricted, axis=0)
    if np.any(rss0 <= 1e-12 * np.linalg.norm(m[train], axis=0)):
        return pred, 0.0
    # For one response this is (RSS0 - RSS1) / q divided by RSS1 / dof.
    # In several dimensions, maximise RSS1/RSS0 over response contrasts.
    u, s, _ = np.linalg.svd(restricted / rss0, full_matrices=False)
    if s[-1] < 1e-10 * s[0]:
        return pred, 0.0
    err = u - full @ np.linalg.lstsq(full, u, rcond=None)[0]
    ratio = float(np.linalg.norm(err, ord=2) ** 2)
    return pred, max(0.0, 1 - ratio) * dof / (q * max(ratio, np.finfo(float).eps))


def _association(y: np.ndarray, m: np.ndarray, v: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    """Newey-West slope test, leaving zero scores in excluded clock windows."""
    ok = mask & np.isfinite(v) & np.isfinite(y)
    n = int(ok.sum())
    result: dict[str, Any] = {
        "n": n,
        "slope": None,
        "hac_t": None,
        "status": "unavailable",
        "reason": None,
    }
    if n < 8:
        return {**result, "reason": "Fewer than eight paired observations."}
    x = y[ok] - y[ok].mean()
    ss = float(x @ x)
    if ss == 0:
        return {**result, "reason": "Constant concentration."}
    centered = v[ok] - v[ok].mean()
    # A perfect projection can leave machine-scale, correlated roundoff.
    # There is then no residual variation on which to estimate a HAC t.
    if np.linalg.norm(centered) <= 1e-12 * np.linalg.norm(m[ok]):
        return {**result, "slope": 0.0, "status": "no residual variation"}
    slope = float(x @ centered / ss)
    scores = np.zeros(len(y))
    scores[ok] = x * (centered - slope * x)
    meat, _ = _bartlett_meat(scores, None, "newey_west")
    se = np.sqrt(meat * n / (n - 2)) / ss
    if se <= 0 or not np.isfinite(slope / se):
        return {**result, "reason": "Degenerate HAC standard error."}
    return {**result, "slope": slope, "hac_t": float(slope / se), "status": "completed"}


def audit_aerosol_feedback(
    df: pd.DataFrame,
    target: str = "value",
    *,
    schema: CausalMetSchema | None = None,
    n_splits: int = 5,
    embargo: int = 0,
) -> AerosolFeedbackAudit:
    """Screen residual weather for concentration dependence on forward holdouts.

    Only named synoptic instruments and clock harmonics enter the projection.
    The gap counts timestamps. Positive clear-sky radiation defines daytime
    when available, otherwise supply timestamps in local time (06:00–18:00).
    HAC associations screen for risk and cannot establish causal direction.
    """
    schema = _roles(df, target, schema)
    if type(n_splits) is not int or n_splits < 2 or type(embargo) is not int or embargo < 0:
        raise ConfigError("Use integer n_splits >= 2 and embargo >= 0.")
    work = _align_by_date(df)
    index = pd.DatetimeIndex(work.index)
    if len(work) != len(df) or index.hasnans or not index.is_unique:
        raise DataError("Feedback analysis requires valid, unique timestamps.")
    names = schema.feedback_prone
    z = work[list(schema.exogenous_synoptic)].to_numpy(dtype=float, na_value=np.nan)
    m = work[list(names)].to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(z).all() or not np.isfinite(m).all():
        raise DataError("Feedback weather and instruments must be finite.")
    g = _geometry(index)
    projected = np.full_like(m, np.nan)
    folds = []
    held = np.zeros(len(work), dtype=bool)
    for train, test in time_series_cv(work, n_splits=n_splits, gap=embargo):
        held[test] = True
        projected[test], strength = _project(g, z, m, train, test)
        folds.append(
            dict(
                train_end=index[train[-1]],
                test_start=index[test[0]],
                test_end=index[test[-1]],
                first_stage_f=strength,
            )
        )
    predictions = pd.DataFrame(projected, index=index, columns=list(names))
    residuals = pd.DataFrame(m - projected, index=index, columns=list(names))
    if not held.any() or not np.isfinite(projected[held]).all():
        raise DataError("No valid first-stage holdouts.")
    total = np.sum((m[held] - m[held].mean(axis=0)) ** 2, axis=0)
    errors = np.sum((m[held] - projected[held]) ** 2, axis=0)
    r2 = float(np.min(1 - np.divide(errors, total, out=np.ones_like(total), where=total > 0)))
    f_stat = float(min(f["first_stage_f"] for f in folds))
    if not np.isfinite([r2, f_stat]).all():
        raise DataError("Non-finite first-stage statistics.")
    weak = f_stat < 10 or r2 < 0.15
    y = work[target].to_numpy(dtype=float, na_value=np.nan)
    daylight = (index.hour >= 6) & (index.hour < 18)
    for j, col in enumerate(schema.exogenous_synoptic):
        if col.lower().removesuffix("_era5") == "ssrdc":
            daylight = z[:, j] > 0
    rows = []
    for j, name in enumerate(names):
        key = name.lower().removesuffix("_era5")
        windows = {"all": held}
        if key in _RADIATION:
            windows = {"day": daylight & (m[:, j] > 0)}
        elif key in _HEIGHT:
            windows = {"day": daylight, "night": ~daylight}
        for window, mask in windows.items():
            test_result = _association(y, m[:, j], m[:, j] - projected[:, j], mask)
            rows.append(dict(variable=name, window=window, **test_result))
    if all(row["status"] == "unavailable" for row in rows):
        raise DataError("No usable concentration and weather window for feedback screening.")
    peak = max(abs(row["hac_t"] or 0.0) for row in rows)
    risk: Literal["low", "moderate", "high"] = (
        "high" if peak >= 3 else "moderate" if peak >= 1.96 else "low"
    )
    return AerosolFeedbackAudit(
        "weak_iv" if weak else risk,
        risk,
        f_stat,
        r2,
        weak,
        schema,
        predictions,
        residuals,
        pd.DataFrame(folds),
        pd.DataFrame(rows, dtype=object),
    )


def _slopes(
    weather: np.ndarray, forecasts: np.ndarray, y: np.ndarray, clock: np.ndarray, mode: _Mode | None
) -> tuple[np.ndarray, np.ndarray | None]:
    """Fit both weather responses on the same earlier OOF rows."""
    p = weather.shape[1]
    data = np.column_stack((weather, forecasts, y))
    data -= clock @ np.linalg.lstsq(clock, data, rcond=None)[0]
    x, z, outcome = data[:, :p], data[:, p : 2 * p], data[:, -1]
    scale = np.linalg.norm(x, axis=0)
    constant = scale <= 1e-12 * np.linalg.norm(weather, axis=0)
    x[:, constant] = 0
    scale[constant] = 1
    x, z = x / scale, z / scale
    standard = np.linalg.lstsq(x, outcome, rcond=None)[0] / scale
    if mode is None or constant.any():
        return standard, None
    if mode == "2sls":
        # The past out-of-fold forecasts are excluded instruments. Project
        # observed weather onto their span before fitting concentration.
        design = z @ np.linalg.lstsq(z, x, rcond=1e-10)[0]
    else:
        # Keep the residual fixed during intervention. Drop only redundant
        # controls, including the zero residual of an exact first stage.
        u, s, _ = np.linalg.svd(x - z, full_matrices=False)
        design = np.column_stack((x, u[:, s > 1e-10]))
    coef, _, rank, _ = np.linalg.lstsq(design, outcome, rcond=1e-10)
    if rank < design.shape[1] or not np.isfinite(coef).all():
        return standard, None
    return standard, coef[:p] / scale


class _ExogenousIVEngine:
    """Linear paired interventions with a fixed pre-holdout reference climate."""

    name = "exogenous_iv"

    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            supports_exogenous_iv=True, supports_paired=True, supports_exact_integration=True
        )

    def fit(
        self,
        df: pd.DataFrame,
        target: str | Sequence[str],
        *,
        covariates: Sequence[str],
        **options: Any,
    ) -> EngineFit:
        check_options(self.name, options, ("schema", "n_splits", "embargo"))
        if not isinstance(target, str):
            raise ConfigError("exogenous_iv requires a single pollutant target.")
        audit = audit_aerosol_feedback(df, target, **options)
        schema = audit.schema
        if tuple(covariates) != schema.exogenous_synoptic + schema.feedback_prone:
            raise ConfigError("Expected synoptic instruments followed by feedback-prone weather.")
        if schema.variables_resample is not None and set(schema.variables_resample) != set(
            schema.feedback_prone
        ):
            raise ConfigError("exogenous_iv intervenes on all and only feedback_prone variables.")
        return EngineFit(
            _align_by_date(df), audit, (target,), {"embargo": options.get("embargo", 0)}
        )

    def intervene(self, fit: EngineFit, **options: Any) -> CounterfactualResult:
        check_options(self.name, options, ("mode",))
        mode = options.get("mode", "2sls")
        if mode not in ("2sls", "control_function"):
            raise ConfigError("mode must be '2sls' or 'control_function'.")
        audit: AerosolFeedbackAudit = fit.model
        index = pd.DatetimeIndex(fit.df.index)
        y = fit.df[fit.species[0]].to_numpy(dtype=float, na_value=np.nan)
        m = fit.df[list(audit.schema.feedback_prone)].to_numpy(dtype=float)
        projected = audit.projected.to_numpy(dtype=float)
        clock = _geometry(index)
        reference = m[index <= audit.folds.train_end.iloc[0]].mean(axis=0)
        std = np.full(len(y), np.nan)
        iv = std.copy()
        reason = (
            "Weak instruments. Point identification refused." if audit.weak_iv_warning else None
        )
        # The first holdout supplies Stage 2 training data only. Both paths
        # use identical forward dates, controls and a frozen weather reference.
        for fold in audit.folds.iloc[1:].to_dict("records"):
            train = (index <= fold["train_end"]) & np.isfinite(projected[:, 0]) & np.isfinite(y)
            test = (index >= fold["test_start"]) & (index <= fold["test_end"]) & np.isfinite(y)
            if train.sum() <= 2 * m.shape[1] + clock.shape[1]:
                raise DataError("Insufficient earlier OOF rows for the second stage.")
            naive, structural = _slopes(
                m[train], projected[train], y[train], clock[train], mode if reason is None else None
            )
            contrast = m[test] - reference
            std[test] = y[test] - contrast @ naive
            if structural is None:
                reason = reason or "Rank-deficient second stage. Point identification refused."
            else:
                iv[test] = y[test] - contrast @ structural
        if np.isinf(std).any() or np.isinf(iv).any():
            raise DataError("Non-finite adjustment. Check the input scales.")
        if not np.isfinite(std).any():
            reason = reason or "No evaluable concentration after warm-up."
        if reason:
            iv[:] = np.nan
        df = pd.DataFrame(
            {"observed": y, "standard": std, "normalised": iv, "delta_feedback": iv - std},
            index=index,
        )
        ok = np.isfinite(iv)
        share = None
        if ok.any() and np.abs(y[ok]).sum() > 0:
            share = float(np.abs(iv[ok] - std[ok]).sum() / np.abs(y[ok]).sum())
        if reason is None:
            df.attrs["normet_exogenous_iv"] = {
                "schema": audit.schema.to_dict(),
                "mode": mode,
                "n_splits": len(audit.folds),
                "embargo": fit.options["embargo"],
            }
        return CounterfactualResult(
            df,
            fit.species,
            metadata={
                "audit": audit,
                "mode": mode,
                "feedback_share": share,
                "reason": reason,
                "status": "unavailable" if reason else "completed",
            },
        )


def normalise_exogenous_iv(
    df: pd.DataFrame,
    target: str = "value",
    *,
    schema: CausalMetSchema | None = None,
    mode: _Mode = "2sls",
    n_splits: int = 5,
    embargo: int = 0,
) -> ExogenousIVResult:
    """Compare ordinary and IV paired weather adjustments with a fixed historical mean.

    Both remove the fitted response to observed feedback-prone weather relative
    to the first training prefix. The structural response uses earlier OOF
    predictions as instruments (2SLS) or includes their residuals as controls.
    The first holdout is reserved for training. Identification is conditional
    on exogeneity, exclusion and a stable linear response.
    """
    schema = _roles(df, target, schema)
    engine = resolve_engine("exogenous_iv")
    fit = engine.fit(
        df,
        target,
        covariates=schema.exogenous_synoptic + schema.feedback_prone,
        schema=schema,
        n_splits=n_splits,
        embargo=embargo,
    )
    result = engine.intervene(fit, mode=mode)
    meta = result.metadata
    return ExogenousIVResult(
        result.df,
        meta["audit"],
        mode,
        meta["status"] == "completed",
        meta["feedback_share"],
        meta["reason"],
    )


def partial_identification_bounds(
    baseline: pd.Series,
    delta_med: pd.Series,
    delta_feedback: pd.Series,
    *,
    gamma_med: tuple[float, float] = (0.0, 1.0),
    gamma_fb: tuple[float, float] = (0.0, 1.0),
) -> PartialIdBoundsResult:
    """Bound baseline + Γ_med × delta_med + Γ_fb × delta_feedback.

    Supply dated, aligned concentration contrasts. Each parameter is constant
    over time and varies independently over a closed interval. Every linear
    functional, including the annual OLS slope, attains extrema at corners.
    """
    idx = baseline.index
    if (
        not isinstance(idx, pd.DatetimeIndex)
        or idx.hasnans
        or not idx.is_unique
        or not idx.is_monotonic_increasing
        or len(idx) < 2
        or not idx.equals(delta_med.index)
        or not idx.equals(delta_feedback.index)
    ):
        raise DataError("Supply three aligned series on a strictly increasing DatetimeIndex.")
    for interval in (gamma_med, gamma_fb):
        if (
            not isinstance(interval, tuple)
            or len(interval) != 2
            or not all(
                isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v)
                for v in interval
            )
            or interval[0] > interval[1]
        ):
            raise ConfigError("Gamma ranges must be ordered pairs of finite numbers.")
    series = np.column_stack(
        [s.to_numpy(dtype=float, na_value=np.nan) for s in (baseline, delta_med, delta_feedback)]
    )
    if not np.isfinite(series).all():
        raise DataError("Sensitivity analysis requires finite baseline and contrasts.")
    corners = np.array([(1, a, b) for a, b in itertools.product(gamma_med, gamma_fb)])
    values = series @ corners.T
    years = np.asarray((idx - idx[0]) / pd.Timedelta(days=365.25), dtype=float)
    t = years - years.mean()
    slopes = t @ (values - values.mean(axis=0)) / (t @ t)
    if not np.isfinite(values).all() or not np.isfinite(slopes).all():
        raise DataError("Non-finite sensitivity bounds. Check the input scales.")
    bounds = pd.DataFrame({"lower": values.min(axis=1), "upper": values.max(axis=1)}, index=idx)
    return PartialIdBoundsResult(
        bounds, float(slopes.min()), float(slopes.max()), gamma_med, gamma_fb
    )
