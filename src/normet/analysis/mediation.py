# src/normet/analysis/mediation.py
"""Causal mediation and dispersion-elimination methods for bidirectional meteorology.

Standard meteorological normalisation resamples every meteorological predictor
jointly. While wind speed, wind direction, and boundary-layer height act almost
exclusively through physical dispersion (:math:`M_{\\text{disp}} \\to Y`),
temperature and solar radiation act along two distinct causal pathways:

1. **Direct physical/chemical path** (:math:`T \\to Y`): thermal stability,
   Arrhenius kinetics, and gas-particle partitioning.
2. **Mediated emission path** (:math:`T \\to E \\to Y`): winter space heating
   below a base temperature (heating degree hours), summer cooling load, and
   biogenic/volatilisation fluxes (BVOC, :math:`\\mathrm{NH_3}`).

Resampling all meteorological variables indiscriminately removes both paths,
biasing estimates of *total* actual emissions (over-adjustment). This module
provides three first-principles solutions:

- :func:`normalise_path_conditional`: fits the full model on all covariates
  (never omitting :math:`M_{\\text{dual}}`), then resamples *only* the pure
  dispersion variables :math:`M_{\\text{disp}}` from their on-manifold
  conditional distribution :math:`P(M_{\\text{disp}} \\mid M_{\\text{dual}, t})`,
  and reports both Estimand A (dispersion-normalised, preserving
  :math:`T \\to E \\to Y`) and Estimand B (full-normalised structural trend).
- :func:`audit_thermal_mediation`: Regression Kink Design (RKD) and optional
  heating-season Regression Discontinuity (RDD) with Andrews/Newey–West HAC
  inference to separate non-smooth temperature-driven emissions (e.g.
  :math:`\\max(0, T_{\\text{base}} - T)`) from smooth physical/chemical
  temperature responses.
- :func:`normalise_tracer_ratio`: algebraic dispersion elimination using a
  co-emitted conservative primary tracer (:math:`\\mathrm{CO}`, traffic
  :math:`\\mathrm{NO_x}`, or :math:`^{222}\\mathrm{Rn}`), cancelling the shared
  dilution operator :math:`1 / V(M_{\\text{disp}}^*)`—including boundary-layer
  measurement error—without estimating a dispersion model at all.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..core.exceptions import ConfigError, DataError
from ..core.hac import _andrews_bartlett_lags, _default_hac_lags
from ..utils._config import DEFAULT_SEED
from ..utils.prepare import add_date_variables, process_date
from .normalise import (
    _CROSSFIT_DEFAULT_EMBARGO,
    _is_time_feature,
    crossfit_normalise,
    dml_normalise,
    normalise,
)
from .trend import theil_sen

__all__ = [
    "PathConditionalResult",
    "ThermalMediationAudit",
    "TracerRatioResult",
    "normalise_path_conditional",
    "audit_thermal_mediation",
    "normalise_tracer_ratio",
]

_DEFAULT_TIME_COLS: tuple[str, ...] = ("date_unix", "day_julian", "weekday", "hour")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _ensure_dated_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy sorted by a clean ``date`` column."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise DataError("Input DataFrame must be non-empty.")
    work = df.copy()
    if "date" not in work.columns:
        if isinstance(work.index, pd.DatetimeIndex):
            work = work.reset_index().rename(columns={work.index.name or "index": "date"})
        else:
            raise DataError("Input DataFrame must contain a 'date' column or DatetimeIndex.")
    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    work = work.loc[work["date"].notna()].sort_values("date").reset_index(drop=True)
    if work.empty:
        raise DataError("Input DataFrame contains no valid timestamps.")
    return work


def _temp_to_celsius(values: np.ndarray, temp_unit: str = "auto") -> tuple[np.ndarray, str]:
    """Convert temperature array to Celsius, auto-detecting Kelvin when median > 150."""
    arr = np.asarray(values, dtype=np.float64)
    if temp_unit not in ("auto", "C", "K"):
        raise ConfigError(f"`temp_unit` must be 'auto', 'C', or 'K', got {temp_unit!r}.")
    fin = arr[np.isfinite(arr)]
    if temp_unit == "K" or (temp_unit == "auto" and fin.size > 0 and float(np.median(fin)) > 150.0):
        return arr - 273.15, "K"
    return arr.copy(), "C"


def _safe_theil_sen_per_year(series: pd.Series) -> float:
    """Return annual Theil-Sen slope for a datetime-indexed series, or NaN if too short."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if len(clean) < 10:
        return float("nan")
    try:
        res = theil_sen(clean)
        if res.slope_per_year is not None and np.isfinite(res.slope_per_year):
            return float(res.slope_per_year)
        return float(res.slope)
    except Exception:
        return float("nan")


def _conditional_support_metrics(
    df: pd.DataFrame,
    pool: pd.DataFrame,
    cond_cols: Sequence[str],
    k: int,
) -> dict[str, float | bool | int]:
    """Audit standardised kNN distance in the conditioning manifold ``M_dual``."""
    cols = [
        c
        for c in cond_cols
        if c in df.columns
        and c in pool.columns
        and pd.api.types.is_numeric_dtype(df[c])
        and pd.api.types.is_numeric_dtype(pool[c])
    ]
    n_pool = len(pool)
    if not cols or n_pool == 0 or len(df) == 0:
        return {
            "n_cond_cols": len(cols),
            "k": int(k),
            "n_pool": int(n_pool),
            "effective_pool_fraction": 0.0,
            "mean_knn_distance": float("nan"),
            "p95_knn_distance": float("nan"),
            "support_ok": False,
        }

    p_mat = pool[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    t_mat = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    p_mean = np.nanmean(p_mat, axis=0)
    p_std = np.nanstd(p_mat, axis=0)
    p_std = np.where(np.isfinite(p_std) & (p_std > 1e-12), p_std, 1.0)
    p_z = np.where(np.isfinite(p_mat), (p_mat - p_mean) / p_std, 0.0)
    t_z = np.where(np.isfinite(t_mat), (t_mat - p_mean) / p_std, 0.0)

    k_eff = max(1, min(int(k), n_pool))
    # Cap audit rows to keep diagnostics millisecond-fast on multi-year hourly data.
    max_eval = 2000
    if len(t_z) > max_eval:
        idx = np.linspace(0, len(t_z) - 1, max_eval, dtype=int)
        t_eval = t_z[idx]
    else:
        t_eval = t_z

    p_sq = np.sum(p_z * p_z, axis=1)
    kth_dists = np.empty(len(t_eval), dtype=np.float64)
    chunk = 256
    for start in range(0, len(t_eval), chunk):
        stop = min(len(t_eval), start + chunk)
        blk = t_eval[start:stop]
        b_sq = np.sum(blk * blk, axis=1, keepdims=True)
        d2 = np.maximum(0.0, b_sq + p_sq[None, :] - 2.0 * (blk @ p_z.T))
        part = np.partition(d2, k_eff - 1, axis=1)[:, k_eff - 1]
        kth_dists[start:stop] = np.sqrt(part)

    # Normalise by sqrt(d) so threshold is dimension-invariant.
    dim_scale = float(np.sqrt(len(cols)))
    norm_dists = kth_dists / dim_scale
    mean_d = float(np.mean(norm_dists))
    p95_d = float(np.percentile(norm_dists, 95.0))
    return {
        "n_cond_cols": len(cols),
        "k": int(k_eff),
        "n_pool": int(n_pool),
        "effective_pool_fraction": float(k_eff / max(1, n_pool)),
        "mean_knn_distance": mean_d,
        "p95_knn_distance": p95_d,
        "support_ok": bool(p95_d <= 1.25 and k_eff >= 15),
    }


def _ols_hac_inference(
    X: np.ndarray,
    y: np.ndarray,
    *,
    ridge_mask: np.ndarray | None = None,
    ridge_alpha: float = 1e-8,
    bandwidth: str = "andrews",
    maxlags: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Fit OLS/weakly-regularised linear model and compute Bartlett HAC SEs.

    Parameters
    ----------
    X : ndarray of shape (n, p)
        Design matrix (first column typically intercept).
    y : ndarray of shape (n,)
        Response vector.
    ridge_mask : ndarray of bool of shape (p,), optional
        Columns where tiny numerical ridge ``ridge_alpha`` may be applied.
        Target kink/discontinuity parameters should have ``False`` so they are
        never shrunk.
    ridge_alpha : float, default 1e-8
        Small stabilisation ridge for nuisance columns.
    bandwidth : {"andrews", "newey_west"}, default "andrews"
        Automatic Bartlett lag truncation rule.
    maxlags : int, optional
        Explicit lag truncation override.

    Returns
    -------
    beta, se, resid, lags
    """
    n, p = X.shape
    if n <= p + 2:
        raise DataError(f"Insufficient observations ({n}) for {p} design columns.")

    xtx = X.T @ X
    if ridge_mask is not None and ridge_alpha > 0.0:
        pen = np.where(ridge_mask, float(ridge_alpha), 0.0)
        xtx = xtx + np.diag(pen)

    try:
        inv_xtx = np.linalg.inv(xtx)
    except np.linalg.LinAlgError:
        inv_xtx = np.linalg.pinv(xtx)

    beta = inv_xtx @ (X.T @ y)
    resid = y - X @ beta
    scores = X * resid[:, None]  # (n, p)

    if maxlags is not None:
        lags = max(0, min(int(maxlags), n - 2))
    elif bandwidth == "andrews":
        lags = _andrews_bartlett_lags(resid)
    elif bandwidth == "newey_west":
        lags = _default_hac_lags(n)
    else:
        raise ConfigError(
            f"Unknown HAC bandwidth {bandwidth!r}; expected 'andrews' or 'newey_west'."
        )

    meat = scores.T @ scores
    for lag in range(1, lags + 1):
        w = 1.0 - float(lag) / float(lags + 1)
        gamma_l = scores[lag:].T @ scores[:-lag]
        meat = meat + w * (gamma_l + gamma_l.T)

    dof_corr = float(n) / float(max(1, n - p))
    cov = dof_corr * (inv_xtx @ meat @ inv_xtx)
    diag = np.maximum(np.diag(cov), 0.0)
    se = np.sqrt(diag)
    return beta, se, resid, int(lags)


def _oof_linear_r2(X: np.ndarray, y: np.ndarray, n_splits: int = 3) -> float:
    """Blocked out-of-fold linear R^2 for fast dispersion-cancellation auditing."""
    n = len(y)
    if n < 15 or X.shape[1] == 0:
        return float("nan")
    k_splits = min(n_splits, max(2, n // 5))
    edges = np.linspace(0, n, k_splits + 1, dtype=int)
    preds = np.full(n, np.nan, dtype=np.float64)
    all_idx = np.arange(n)
    for s_i, e_i in zip(edges[:-1], edges[1:], strict=True):
        te = np.arange(s_i, e_i)
        tr = np.concatenate([all_idx[:s_i], all_idx[e_i:]])
        if tr.size < X.shape[1] + 2 or te.size == 0:
            continue
        mu = np.mean(X[tr], axis=0)
        sd = np.std(X[tr], axis=0)
        sd = np.where(sd > 1e-12, sd, 1.0)
        X_tr = np.column_stack([np.ones(tr.size), (X[tr] - mu) / sd])
        X_te = np.column_stack([np.ones(te.size), (X[te] - mu) / sd])
        xtx = X_tr.T @ X_tr
        xtx[1:, 1:] += 1.0 * np.eye(X.shape[1])
        coef = np.linalg.pinv(xtx) @ (X_tr.T @ y[tr])
        preds[te] = X_te @ coef
    ok = np.isfinite(preds) & np.isfinite(y)
    if int(ok.sum()) < 5:
        return float("nan")
    ss_res = float(np.sum((y[ok] - preds[ok]) ** 2))
    ss_tot = float(np.sum((y[ok] - float(np.mean(y[ok]))) ** 2))
    if ss_tot <= 1e-12:
        return float("nan")
    return float(max(0.0, 1.0 - ss_res / ss_tot))


# ---------------------------------------------------------------------------
# 1. Conditional path-specific normalisation: P(M_disp | M_dual)
# ---------------------------------------------------------------------------


@dataclass
class PathConditionalResult:
    """Output of :func:`normalise_path_conditional`.

    Carries both Estimand A (``dispersion_normalised``, also aliased to
    ``normalised``—removing pure dispersion while preserving :math:`T \\to E \\to Y`)
    and, when requested, Estimand B (``full_normalised``—structural emission with
    both dispersion and thermal/radiative predictors normalised), together with
    their divergence :math:`\\Delta_{\\text{thermal}}(t)`.
    """

    df: pd.DataFrame
    dispersion_vars: list[str]
    thermal_vars: list[str]
    activity_vars: list[str]
    conditional_k: int
    method: str
    trend_observed_per_year: float
    trend_dispersion_per_year: float
    trend_full_per_year: float | None
    trend_divergence_per_year: float | None
    thermal_variance_share: float | None
    conditional_support: dict[str, float | bool | int]
    warnings: list[str] = field(default_factory=list)
    model: Any = None
    trend_mediated_per_year: float | None = None
    mediation_audit: ThermalMediationAudit | None = None

    def to_normet_frame(self, estimand: str = "dispersion") -> pd.DataFrame:
        """Return a standard ``observed/normalised`` frame for downstream tools.

        Parameters
        ----------
        estimand : {"dispersion", "full", "mediated"}, default "dispersion"
            - ``"dispersion"`` (Estimand A): preserves temperature-driven
              emissions (:math:`T \\to E \\to Y`) together with direct thermal
              responses (:math:`T \\to Y`), removing only pure physical
              dispersion via conditional resampling :math:`P(M_{\\text{disp}} \\mid M_{\\text{dual}})`.
            - ``"full"`` (Estimand B): structural emissions with both dispersion
              and thermal covariates normalised.
            - ``"mediated"`` (Estimand C, requires ``decouple_direct_thermal=True``):
              removes both physical dispersion and the smooth direct
              physical/chemical temperature response (:math:`T \\to Y`), while
              preserving non-smooth threshold-mediated emissions
              (:math:`T \\to E_{\\text{kink}} \\to Y`).
        """
        if estimand not in ("dispersion", "full", "mediated"):
            raise ConfigError(
                f"`estimand` must be 'dispersion', 'full', or 'mediated', got {estimand!r}."
            )
        col_map = {
            "dispersion": "dispersion_normalised",
            "full": "full_normalised",
            "mediated": "mediated_normalised",
        }
        col = col_map[estimand]
        if col not in self.df.columns:
            raise ConfigError(
                f"Estimand {estimand!r} is unavailable (column {col!r} was not computed)."
            )
        out = pd.DataFrame(
            {
                "observed": self.df["observed"].to_numpy(dtype=float),
                "normalised": self.df[col].to_numpy(dtype=float),
            },
            index=self.df.index,
        )
        for extra in (
            "factual",
            "paired",
            "thermal_divergence",
            "direct_thermal_effect",
            "thermal_kink_effect",
        ):
            if extra in self.df.columns:
                out[extra] = self.df[extra].to_numpy(dtype=float)
        return out

    def summary(self) -> str:
        """Return a concise scientific summary of both causal estimands."""
        lines = [
            f"Path-Conditional Deweathering ({self.method}, k={self.conditional_k})",
            f"  Dispersion vars resampled : {', '.join(self.dispersion_vars)}",
            f"  Thermal vars conditioned  : {', '.join(self.thermal_vars)}",
        ]
        if self.activity_vars:
            lines.append(f"  Front-door mediators fixed: {', '.join(self.activity_vars)}")
        lines.append(
            f"  Annual trends (Theil-Sen) : observed={self.trend_observed_per_year:+.4g}/yr, "
            f"Estimand A (disp-only)={self.trend_dispersion_per_year:+.4g}/yr"
            + (
                f", Estimand C (mediated)={self.trend_mediated_per_year:+.4g}/yr"
                if self.trend_mediated_per_year is not None
                and np.isfinite(self.trend_mediated_per_year)
                else ""
            )
            + (
                f", Estimand B (full)={self.trend_full_per_year:+.4g}/yr "
                f"(Δ={self.trend_divergence_per_year:+.4g}/yr)"
                if self.trend_full_per_year is not None
                and self.trend_divergence_per_year is not None
                else ""
            )
        )
        if self.thermal_variance_share is not None and np.isfinite(self.thermal_variance_share):
            lines.append(
                f"  Thermal-path divergence   : {100.0 * self.thermal_variance_share:.1f}% "
                "of observed variance (Estimand A − Estimand B)"
            )
        p95_d = self.conditional_support.get("p95_knn_distance", float("nan"))
        eff_f = self.conditional_support.get("effective_pool_fraction", float("nan"))
        lines.append(
            f"  Conditional A2 support    : k={self.conditional_support.get('k')}, "
            f"pool_frac={float(eff_f):.3f}, p95_std_dist={float(p95_d):.2f}"
        )
        if self.warnings:
            lines.append("  Warnings: " + "; ".join(self.warnings))
        return "\n".join(lines)


def normalise_path_conditional(
    df: pd.DataFrame,
    target: str = "value",
    *,
    dispersion_vars: Sequence[str],
    thermal_vars: Sequence[str],
    activity_vars: Sequence[str] | None = None,
    time_vars: Sequence[str] | None = None,
    model: Any | None = None,
    method: str = "standard",
    backend: str = "lightgbm",
    model_config: dict[str, Any] | None = None,
    conditional_k: int | None = None,
    stratify_by: str | Sequence[str] | None = None,
    resample_df: pd.DataFrame | None = None,
    n_samples: int = 200,
    log_transform: bool = False,
    back_transform: str = "arithmetic",
    paired: bool | str = False,
    compute_full_reference: bool = True,
    decouple_direct_thermal: bool = False,
    temp_col: str | None = None,
    heating_base_c: float | None = None,
    include_warm_kink: bool = False,
    cooling_base_c: float = 24.0,
    smooth_degree: int = 1,
    temp_unit: str = "auto",
    cutoff_days: float = 30.0,
    n_splits: int = 5,
    embargo: int = _CROSSFIT_DEFAULT_EMBARGO,
    seed: int = DEFAULT_SEED,
    n_cores: int | None = None,
    verbose: bool = False,
) -> PathConditionalResult:
    """Path-specific meteorological normalisation avoiding temperature over-adjustment.

    Fits the complete model on ``time_vars + dispersion_vars + thermal_vars +
    activity_vars`` (never omitting bidirectional thermal variables, which would
    introduce direct physical/chemical confounding), then integrates out *only*
    ``dispersion_vars`` from the on-manifold conditional distribution
    :math:`P(M_{\\text{disp}} \\mid M_{\\text{dual}, t})` via standardised kNN
    resampling in ``thermal_vars`` space:

    .. math::
        \\hat{Y}_{\\text{disp}}(t) =
        \\mathbb{E}_{M_{\\text{disp}} \\sim P(M_{\\text{disp}} \\mid M_{\\text{dual}, t})}
        \\bigl[\\hat{f}(\\text{time}_t, M_{\\text{disp}}, M_{\\text{dual}, t}, A_t)\\bigr].

    This targets **Estimand A** (total actual emissions, preserving
    :math:`T \\to E \\to Y` such as heating or BVOC/NH3 volatilisation) while
    respecting the physical joint support of weather (A2). When
    ``compute_full_reference=True``, also computes **Estimand B** (structural
    emissions with both ``dispersion_vars`` and ``thermal_vars`` resampled,
    holding only ``time_vars`` and ``activity_vars`` fixed) and reports their
    gap ``thermal_divergence = dispersion_normalised - full_normalised``.

    Parameters
    ----------
    df : pandas.DataFrame
        Input frame containing a ``date`` column (or DatetimeIndex), ``target``,
        ``dispersion_vars``, and ``thermal_vars``.
    target : str, default "value"
        Pollutant concentration column to normalise.
    dispersion_vars : sequence of str
        Pure physical dispersion/transport covariates (:math:`M_{\\text{disp}}`),
        e.g. ``["ws", "wd", "blh", "tp"]``.
    thermal_vars : sequence of str
        Bidirectional thermodynamic/radiative covariates (:math:`M_{\\text{dual}}`),
        e.g. ``["t2m", "ssrd", "rh"]``. Held fixed at observed values for
        Estimand A and used to condition the kNN resampling pool.
    activity_vars : sequence of str, optional
        Explicit front-door emission activity mediators (:math:`A_t`, e.g. gas
        consumption, power load, traffic count). Held fixed in both Estimand A
        and Estimand B.
    time_vars : sequence of str, optional
        Calendar/time covariates. Defaults to ``("date_unix", "day_julian",
        "weekday", "hour")``, derived automatically from ``date`` when absent.
    model : object, optional
        Pre-fitted model trained on all covariates (used when
        ``method="standard"``). When ``None``, trained internally.
    method : {"standard", "crossfit", "dml"}, default "standard"
        Normalisation engine.
    backend : str, default "lightgbm"
        ML backend passed to :func:`normalise` / :func:`crossfit_normalise` /
        :func:`dml_normalise`.
    model_config : dict, optional
        Optional backend configuration dictionary.
    conditional_k : int, optional
        Number of nearest neighbours in standardised ``thermal_vars`` space for
        on-manifold sampling of ``dispersion_vars``. Defaults to 10 % of the
        pool size clamped to ``[25, 250]``.
    stratify_by : str or sequence of str, optional
        Optional calendar stratification (e.g. ``"month"`` or ``"hour"``)
        combined with kNN conditioning.
    resample_df : pandas.DataFrame, optional
        External meteorological pool; defaults to ``df``.
    n_samples : int, default 200
        Monte Carlo conditional draws per timestamp.
    log_transform : bool, default False
        Model on the ``log1p`` scale (recommended for multiplicative dispersion).
    back_transform : {"arithmetic", "geometric", "smearing"}, default "arithmetic"
        Retransformation mode when ``log_transform=True``.
    paired : bool or str, default False
        Paired residual reuse mode passed to the underlying normaliser.
    compute_full_reference : bool, default True
        Also compute Estimand B (full normalisation of ``dispersion_vars +
        thermal_vars``) to report the Estimand A vs. B divergence.
    cutoff_days : float, default 30.0
        DML slow-basis cutoff (used only when ``method="dml"``).
    n_splits : int, default 5
        Cross-fitting fold count (used when ``method`` is ``"crossfit"`` or ``"dml"``).
    embargo : int, default 24
        Purge width between cross-fit folds.
    seed : int, default ``DEFAULT_SEED``
        Random seed.
    n_cores : int, optional
        Worker count.
    verbose : bool, default False
        Enable verbose backend logging.

    Returns
    -------
    PathConditionalResult
    """
    if method not in ("standard", "crossfit", "dml"):
        raise ConfigError(f"`method` must be 'standard', 'crossfit', or 'dml', got {method!r}.")

    work = _ensure_dated_frame(df)
    if target not in work.columns:
        raise DataError(f"Target column {target!r} not found in DataFrame.")

    disp_list = list(dict.fromkeys(str(c) for c in dispersion_vars))
    therm_list = list(dict.fromkeys(str(c) for c in thermal_vars))
    act_list = list(dict.fromkeys(str(c) for c in (activity_vars or ())))
    if not disp_list:
        raise ConfigError("`dispersion_vars` must contain at least one dispersion covariate.")
    if not therm_list:
        raise ConfigError("`thermal_vars` must contain at least one thermal/radiative covariate.")

    overlap = set(disp_list) & set(therm_list)
    if overlap:
        raise ConfigError(
            f"Variables cannot appear in both `dispersion_vars` and `thermal_vars`: {sorted(overlap)}."
        )
    if set(act_list) & (set(disp_list) | set(therm_list)):
        bad_act = sorted(set(act_list) & (set(disp_list) | set(therm_list)))
        raise ConfigError(
            f"`activity_vars` must be disjoint from meteorological variables: {bad_act}."
        )

    missing_cols = [c for c in (*disp_list, *therm_list, *act_list) if c not in work.columns]
    if missing_cols:
        raise DataError(f"Missing columns in DataFrame: {missing_cols}.")

    if time_vars is None:
        need_dates = [c for c in _DEFAULT_TIME_COLS if c not in work.columns]
        if need_dates:
            work = add_date_variables(work)
        t_list = [c for c in _DEFAULT_TIME_COLS if c in work.columns]
    else:
        t_list = list(dict.fromkeys(str(c) for c in time_vars))
        missing_t = [c for c in t_list if c not in work.columns]
        if missing_t:
            work = add_date_variables(work)
            still_missing = [c for c in t_list if c not in work.columns]
            if still_missing:
                raise DataError(f"Time variables not found: {still_missing}.")

    all_covariates = list(dict.fromkeys([*t_list, *disp_list, *therm_list, *act_list]))

    pool = _ensure_dated_frame(resample_df) if resample_df is not None else work
    n_pool = len(pool)
    if conditional_k is None:
        k_eff = min(max(25, int(round(0.10 * n_pool))), 250, max(1, n_pool))
    else:
        if int(conditional_k) < 1:
            raise ConfigError(f"`conditional_k` must be >= 1, got {conditional_k!r}.")
        k_eff = min(int(conditional_k), max(1, n_pool))

    # Condition kNN on thermal_vars (and activity_vars if present, automatically matched by
    # normalise's fixed non-time covariate logic). Audit support specifically on thermal_vars.
    sup = _conditional_support_metrics(work, pool, therm_list, k_eff)

    need_full = bool(compute_full_reference or decouple_direct_thermal)
    fitted_model = model
    if method == "standard":
        if fitted_model is None:
            from ..model.train import build_model

            _, fitted_model = build_model(
                work,
                target=target,
                backend=backend,
                covariates=all_covariates,
                model_config=model_config,
                seed=seed,
                n_cores=n_cores,
                verbose=verbose,
                log_transform=log_transform,
            )
        work_for_norm = process_date(work.copy())
        raw_y = pd.to_numeric(work_for_norm[target], errors="coerce")
        work_for_norm["value"] = np.log1p(np.maximum(raw_y, 0.0)) if log_transform else raw_y
        pool_for_norm = process_date(pool.copy())
        if target in pool_for_norm.columns and "value" not in pool_for_norm.columns:
            raw_py = pd.to_numeric(pool_for_norm[target], errors="coerce")
            pool_for_norm["value"] = np.log1p(np.maximum(raw_py, 0.0)) if log_transform else raw_py

        res_disp = normalise(
            work_for_norm,
            model=fitted_model,
            covariates=all_covariates,
            variables_resample=disp_list,
            resample_df=pool_for_norm,
            n_samples=n_samples,
            conditional_k=k_eff,
            stratify_by=stratify_by,
            log_transform=log_transform,
            back_transform=back_transform,
            paired=paired,
            method="mc",
            seed=seed,
            n_cores=n_cores,
            verbose=verbose,
        )
        res_full: pd.DataFrame | None = None
        if need_full:
            # When explicit front-door activity_vars are held fixed, condition Estimand B
            # resampling on P(M_disp, M_dual | A_t) to preserve A2 joint manifold support.
            full_kw: dict[str, Any] = (
                {"conditional_k": k_eff, "method": "mc"} if act_list else {"method": "auto"}
            )
            res_full = normalise(
                work_for_norm,
                model=fitted_model,
                covariates=all_covariates,
                variables_resample=[*disp_list, *therm_list],
                resample_df=pool_for_norm,
                n_samples=n_samples,
                stratify_by=stratify_by,
                log_transform=log_transform,
                back_transform=back_transform,
                paired=paired,
                seed=seed,
                n_cores=n_cores,
                verbose=verbose,
                **full_kw,
            )
    elif method == "crossfit":
        cf_disp = crossfit_normalise(
            work,
            target=target,
            covariates=all_covariates,
            variables_resample=disp_list,
            backend=backend,
            model_config=model_config,
            n_splits=n_splits,
            embargo=embargo,
            paired=paired if paired else False,
            n_samples=n_samples,
            log_transform=log_transform,
            back_transform=back_transform,
            stratify_by=stratify_by,
            conditional_k=k_eff,
            resample_df=pool,
            method="mc",
            seed=seed,
            n_cores=n_cores,
            verbose=verbose,
        )
        res_disp = cf_disp.normalised
        res_full = None
        if need_full:
            full_kw = {"conditional_k": k_eff, "method": "mc"} if act_list else {"method": "auto"}
            cf_full = crossfit_normalise(
                work,
                target=target,
                covariates=all_covariates,
                variables_resample=[*disp_list, *therm_list],
                backend=backend,
                model_config=model_config,
                n_splits=n_splits,
                embargo=embargo,
                paired=paired if paired else False,
                n_samples=n_samples,
                log_transform=log_transform,
                back_transform=back_transform,
                stratify_by=stratify_by,
                resample_df=pool,
                seed=seed,
                n_cores=n_cores,
                verbose=verbose,
                **full_kw,
            )
            res_full = cf_full.normalised
    else:  # method == "dml"
        dml_disp = dml_normalise(
            work,
            target=target,
            covariates=all_covariates,
            variables_resample=disp_list,
            backend=backend,
            model_config=model_config,
            cutoff_days=cutoff_days,
            n_splits=n_splits,
            embargo=embargo,
            paired=paired if paired else False,
            n_samples=n_samples,
            log_transform=log_transform,
            back_transform=back_transform,
            stratify_by=stratify_by,
            conditional_k=k_eff,
            resample_df=pool,
            method="mc",
            seed=seed,
            n_cores=n_cores,
            verbose=verbose,
        )
        res_disp = dml_disp.normalised
        res_full = None
        if need_full:
            full_kw = {"conditional_k": k_eff, "method": "mc"} if act_list else {"method": "auto"}
            dml_full = dml_normalise(
                work,
                target=target,
                covariates=all_covariates,
                variables_resample=[*disp_list, *therm_list],
                backend=backend,
                model_config=model_config,
                cutoff_days=cutoff_days,
                n_splits=n_splits,
                embargo=embargo,
                paired=paired if paired else False,
                n_samples=n_samples,
                log_transform=log_transform,
                back_transform=back_transform,
                stratify_by=stratify_by,
                resample_df=pool,
                seed=seed,
                n_cores=n_cores,
                verbose=verbose,
                **full_kw,
            )
            res_full = dml_full.normalised

    # Assemble unified datetime-indexed frame.
    use_col = "paired" if (paired and "paired" in res_disp.columns) else "normalised"
    out_df = pd.DataFrame(index=pd.DatetimeIndex(res_disp.index, name="date"))
    out_df["observed"] = pd.to_numeric(res_disp["observed"], errors="coerce").to_numpy(dtype=float)
    disp_vals = pd.to_numeric(res_disp[use_col], errors="coerce").to_numpy(dtype=float)
    out_df["normalised"] = disp_vals
    out_df["dispersion_normalised"] = disp_vals
    for passthrough in ("factual", "paired"):
        if passthrough in res_disp.columns:
            out_df[passthrough] = pd.to_numeric(res_disp[passthrough], errors="coerce").to_numpy(
                dtype=float
            )

    trend_obs = _safe_theil_sen_per_year(out_df["observed"])
    trend_disp = _safe_theil_sen_per_year(out_df["dispersion_normalised"])
    trend_full: float | None = None
    trend_div: float | None = None
    therm_var_share: float | None = None

    full_vals_arr: np.ndarray | None = None
    if res_full is not None:
        full_col = "paired" if (paired and "paired" in res_full.columns) else "normalised"
        full_aligned = pd.to_numeric(res_full[full_col], errors="coerce").reindex(out_df.index)
        full_vals_arr = full_aligned.to_numpy(dtype=float)
        if compute_full_reference:
            out_df["full_normalised"] = full_vals_arr
            out_df["thermal_divergence"] = (
                out_df["dispersion_normalised"] - out_df["full_normalised"]
            )
            trend_full = _safe_theil_sen_per_year(out_df["full_normalised"])
            trend_div = (
                float(trend_disp - trend_full)
                if (np.isfinite(trend_disp) and np.isfinite(trend_full))
                else float("nan")
            )
            obs_var = float(np.nanvar(out_df["observed"].to_numpy(dtype=float)))
            div_var = float(np.nanvar(out_df["thermal_divergence"].to_numpy(dtype=float)))
            therm_var_share = float(div_var / obs_var) if obs_var > 1e-12 else float("nan")

    trend_mediated: float | None = None
    med_audit_res: ThermalMediationAudit | None = None
    if decouple_direct_thermal:
        # Resolve temperature column within thermal_vars (explicit or common name).
        if temp_col is not None:
            if temp_col not in work.columns:
                raise DataError(f"`temp_col` {temp_col!r} not found in DataFrame.")
            t_col_use = str(temp_col)
        else:
            temp_aliases = {"t2m", "temp", "temperature", "air_temp", "tas", "t_2m"}
            t_matches = [c for c in therm_list if c.lower() in temp_aliases]
            t_col_use = t_matches[0] if t_matches else therm_list[0]

        other_therm = [c for c in therm_list if c != t_col_use]
        work_idx = work.set_index("date")
        if not work_idx.index.is_unique:
            work_idx = work_idx.groupby(level=0).mean(numeric_only=True)
        aligned_meta = work_idx.reindex(out_df.index)

        # Decompose the thermal-path contrast Delta_g(t) = g(psi_A) - g(psi_B).
        # Because both Estimand A and Estimand B share the exact same structural
        # calendar baseline E_struct(tau_t), differencing cancels calendar emission
        # seasonality cleanly so RKD identifies the exact smooth direct physical
        # response without collinear doy-harmonic absorption!
        assert full_vals_arr is not None
        g_disp = np.log1p(np.maximum(disp_vals, 0.0)) if log_transform else disp_vals
        g_full = np.log1p(np.maximum(full_vals_arr, 0.0)) if log_transform else full_vals_arr
        delta_g = g_disp - g_full

        audit_in = pd.DataFrame(
            {"date": out_df.index, "__delta__": delta_g},
        )
        for c in (t_col_use, *other_therm):
            if c in aligned_meta.columns:
                audit_in[c] = pd.to_numeric(aligned_meta[c], errors="coerce").to_numpy(dtype=float)

        med_audit_res = audit_thermal_mediation(
            audit_in,
            target="__delta__",
            temp_col=t_col_use,
            dispersion_vars=other_therm or None,
            heating_base_c=heating_base_c,
            include_warm_kink=include_warm_kink,
            cooling_base_c=cooling_base_c,
            smooth_degree=smooth_degree,
            n_harmonics=0,
            include_trend=False,
            log_transform=False,
            temp_unit=temp_unit,
        )

        t_vals_all, _ = _temp_to_celsius(
            audit_in[t_col_use].to_numpy(dtype=np.float64), temp_unit=temp_unit
        )
        ok_dec = np.isfinite(delta_g) & np.isfinite(g_disp) & np.isfinite(t_vals_all)
        med_vals = np.full(len(out_df), np.nan, dtype=np.float64)
        direct_phys = np.full(len(out_df), np.nan, dtype=np.float64)
        kink_phys = np.full(len(out_df), np.nan, dtype=np.float64)
        if int(ok_dec.sum()) >= 30:
            y_delta = delta_g[ok_dec]
            t_sub = t_vals_all[ok_dec]
            t0 = float(med_audit_res.heating_base_c)
            dt = t_sub - t0
            hdd_sub = np.maximum(0.0, t0 - t_sub)
            d_parts: list[np.ndarray] = [np.ones(len(t_sub), dtype=np.float64), dt]
            smooth_idxs = [1]
            if smooth_degree == 2:
                d_parts.append(dt * dt)
                smooth_idxs.append(2)
            hdd_col_idx = len(d_parts)
            d_parts.append(hdd_sub)
            # One-sided cold curvature (zero for T >= T0) absorbs multiplicative E_hdd / V(T)
            # convexity so the smooth direct slope beta_1 on the non-heating side is never
            # levered by cold-tail curvature.
            hdd_sq_idx: int | None = None
            if float(np.std(hdd_sub)) > 1e-9:
                hdd_sq_idx = len(d_parts)
                d_parts.append(hdd_sub * hdd_sub)
            cdd_col_idx: int | None = None
            cdd_sq_idx: int | None = None
            if include_warm_kink:
                cdd_sub = np.maximum(0.0, t_sub - float(cooling_base_c))
                if float(np.std(cdd_sub)) > 1e-9:
                    cdd_col_idx = len(d_parts)
                    d_parts.append(cdd_sub)
                    cdd_sq_idx = len(d_parts)
                    d_parts.append(cdd_sub * cdd_sub)
            n_core_d = len(d_parts)

            other_start = n_core_d
            Z_other = np.empty((len(t_sub), 0), dtype=np.float64)
            if other_therm:
                Z_other, _ = _build_mediation_nuisance(
                    out_df.index[ok_dec],
                    audit_in.loc[ok_dec].reset_index(drop=True),
                    other_therm,
                    n_harmonics=0,
                    include_trend=False,
                )
                if Z_other.shape[1] > 0:
                    d_parts.append(Z_other)

            X_dec = np.column_stack(d_parts)
            rmask_dec = np.zeros(X_dec.shape[1], dtype=bool)
            rmask_dec[n_core_d:] = True
            xtx_d = X_dec.T @ X_dec + np.diag(np.where(rmask_dec, 1e-6, 0.0))
            coef_d = np.linalg.pinv(xtx_d) @ (X_dec.T @ y_delta)

            # Smooth direct physical/chemical temperature response + non-temp thermal covariates.
            direct_t = X_dec[:, smooth_idxs] @ coef_d[smooth_idxs]
            direct_other = (
                X_dec[:, other_start:] @ coef_d[other_start:]
                if Z_other.shape[1] > 0
                else np.zeros_like(direct_t)
            )
            direct_total = (direct_t - float(np.mean(direct_t))) + (
                direct_other - float(np.mean(direct_other))
            )
            y_med_scale = g_disp[ok_dec] - direct_total
            kink_scale = coef_d[hdd_col_idx] * hdd_sub
            if hdd_sq_idx is not None:
                kink_scale = kink_scale + coef_d[hdd_sq_idx] * X_dec[:, hdd_sq_idx]
            if cdd_col_idx is not None:
                kink_scale = kink_scale + coef_d[cdd_col_idx] * X_dec[:, cdd_col_idx]
            if cdd_sq_idx is not None:
                kink_scale = kink_scale + coef_d[cdd_sq_idx] * X_dec[:, cdd_sq_idx]
            if log_transform:
                med_sub = np.maximum(0.0, np.expm1(y_med_scale))
                kink_sub = med_sub - np.maximum(0.0, np.expm1(y_med_scale - kink_scale))
            else:
                med_sub = y_med_scale
                kink_sub = kink_scale

            med_vals[ok_dec] = med_sub
            direct_phys[ok_dec] = disp_vals[ok_dec] - med_sub
            kink_phys[ok_dec] = kink_sub

        out_df["mediated_normalised"] = med_vals
        out_df["direct_thermal_effect"] = direct_phys
        out_df["thermal_kink_effect"] = kink_phys
        trend_mediated = _safe_theil_sen_per_year(out_df["mediated_normalised"])

    warn_list: list[str] = []
    if not bool(sup["support_ok"]):
        warn_list.append(
            f"Thin conditional support in thermal_vars (k={sup['k']}, "
            f"p95_std_dist={float(sup['p95_knn_distance']):.2f}); consider increasing "
            "pool span or adjusting conditional_k."
        )
    if therm_var_share is not None and np.isfinite(therm_var_share) and therm_var_share > 0.15:
        warn_list.append(
            f"Large Estimand A vs. B divergence ({100.0 * therm_var_share:.1f}% of observed "
            "variance): full deweathering removes substantial thermal-linked variability "
            "(potential T -> E -> Y over-adjustment; run audit_thermal_mediation to test for "
            "a heating/volatilisation kink)."
        )

    return PathConditionalResult(
        df=out_df,
        dispersion_vars=disp_list,
        thermal_vars=therm_list,
        activity_vars=act_list,
        conditional_k=k_eff,
        method=method,
        trend_observed_per_year=trend_obs,
        trend_dispersion_per_year=trend_disp,
        trend_full_per_year=trend_full,
        trend_divergence_per_year=trend_div,
        thermal_variance_share=therm_var_share,
        conditional_support=sup,
        warnings=warn_list,
        model=fitted_model,
        trend_mediated_per_year=trend_mediated,
        mediation_audit=med_audit_res,
    )


# ---------------------------------------------------------------------------
# 2. Regression Kink Design (RKD) + Heating Switch RDD mediation audit
# ---------------------------------------------------------------------------


@dataclass
class ThermalMediationAudit:
    """Output of :func:`audit_thermal_mediation`.

    Quantifies whether temperature drives emissions through a non-smooth
    threshold mechanism (heating degree hours below ``heating_base_c`` and/or
    warm-season excess above ``cooling_base_c``), separately from smooth direct
    physical/chemical temperature dependence.
    """

    n_obs: int
    target_col: str
    temp_col: str
    temp_unit_detected: str
    heating_base_c: float
    heating_kink_slope: float
    heating_kink_se: float
    heating_kink_z: float
    heating_kink_p_value: float
    smooth_temp_slope: float
    smooth_temp_se: float
    warm_base_c: float | None
    warm_kink_slope: float | None
    warm_kink_se: float | None
    warm_kink_p_value: float | None
    hdd_variance_share: float
    thermal_signal_r2: float
    hac_lags: int
    rdd_jump: float | None
    rdd_se: float | None
    rdd_p_value: float | None
    over_adjustment_risk: str
    hdd_contribution: pd.Series
    profile_curve: pd.DataFrame
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable scalar summary dictionary."""
        return {
            "n_obs": int(self.n_obs),
            "target_col": self.target_col,
            "temp_col": self.temp_col,
            "temp_unit_detected": self.temp_unit_detected,
            "heating_base_c": float(self.heating_base_c),
            "heating_kink_slope": float(self.heating_kink_slope),
            "heating_kink_se": float(self.heating_kink_se),
            "heating_kink_z": float(self.heating_kink_z),
            "heating_kink_p_value": float(self.heating_kink_p_value),
            "smooth_temp_slope": float(self.smooth_temp_slope),
            "smooth_temp_se": float(self.smooth_temp_se),
            "warm_base_c": None if self.warm_base_c is None else float(self.warm_base_c),
            "warm_kink_slope": (
                None if self.warm_kink_slope is None else float(self.warm_kink_slope)
            ),
            "warm_kink_se": None if self.warm_kink_se is None else float(self.warm_kink_se),
            "warm_kink_p_value": (
                None if self.warm_kink_p_value is None else float(self.warm_kink_p_value)
            ),
            "hdd_variance_share": float(self.hdd_variance_share),
            "thermal_signal_r2": float(self.thermal_signal_r2),
            "hac_lags": int(self.hac_lags),
            "rdd_jump": None if self.rdd_jump is None else float(self.rdd_jump),
            "rdd_se": None if self.rdd_se is None else float(self.rdd_se),
            "rdd_p_value": None if self.rdd_p_value is None else float(self.rdd_p_value),
            "over_adjustment_risk": self.over_adjustment_risk,
            "warnings": list(self.warnings),
        }

    def summary(self) -> str:
        """Human-readable report of the RKD/RDD thermal mediation audit."""
        lines = [
            f"Thermal Mediation Audit (RKD/HDD, n={self.n_obs}, HAC lags={self.hac_lags})",
            f"  Target={self.target_col}, Temp={self.temp_col} (detected {self.temp_unit_detected})",
            f"  Heating kink (T < {self.heating_base_c:.1f} C): "
            f"slope={self.heating_kink_slope:+.4g} ± {self.heating_kink_se:.4g} "
            f"(z={self.heating_kink_z:+.2f}, p={self.heating_kink_p_value:.4g})",
            f"  Smooth direct T slope   : {self.smooth_temp_slope:+.4g} ± {self.smooth_temp_se:.4g} /C",
            f"  HDD share of thermal var: {100.0 * self.hdd_variance_share:.1f}% "
            f"(thermal R²={self.thermal_signal_r2:.3f})",
        ]
        if self.warm_base_c is not None and self.warm_kink_slope is not None:
            lines.append(
                f"  Warm kink (T > {self.warm_base_c:.1f} C)   : "
                f"slope={self.warm_kink_slope:+.4g} ± {self.warm_kink_se or 0.0:.4g} "
                f"(p={self.warm_kink_p_value or float('nan'):.4g})"
            )
        if self.rdd_jump is not None:
            lines.append(
                f"  Heating-switch RDD jump : {self.rdd_jump:+.4g} ± {self.rdd_se or 0.0:.4g} "
                f"(p={self.rdd_p_value or float('nan'):.4g})"
            )
        lines.append(f"  Over-adjustment risk    : {self.over_adjustment_risk.upper()}")
        if self.warnings:
            lines.append("  Warnings: " + "; ".join(self.warnings))
        return "\n".join(lines)


def _build_mediation_nuisance(
    dates: pd.DatetimeIndex,
    df: pd.DataFrame,
    dispersion_vars: Sequence[str] | None,
    n_harmonics: int,
    include_trend: bool,
) -> tuple[np.ndarray, list[str]]:
    """Build smooth calendar + dispersion control matrix (excluding intercept and T)."""
    n = len(dates)
    cols: list[np.ndarray] = []
    names: list[str] = []

    doy = dates.dayofyear.to_numpy(dtype=np.float64)
    hour = dates.hour.to_numpy(dtype=np.float64)
    # Include annual harmonics and, if sub-daily, diurnal harmonics.
    has_subdaily = len(np.unique(hour)) > 1
    for k in range(1, max(0, int(n_harmonics)) + 1):
        ang_y = 2.0 * np.pi * k * doy / 365.25
        cols.append(np.sin(ang_y))
        cols.append(np.cos(ang_y))
        names.extend([f"doy_sin_{k}", f"doy_cos_{k}"])
        if has_subdaily and k <= 2:
            ang_h = 2.0 * np.pi * k * hour / 24.0
            cols.append(np.sin(ang_h))
            cols.append(np.cos(ang_h))
            names.extend([f"hour_sin_{k}", f"hour_cos_{k}"])

    if include_trend:
        t_days = (dates - dates[0]).total_seconds().to_numpy(dtype=np.float64) / 86400.0
        t_span = float(np.max(t_days) - np.min(t_days))
        if t_span > 1e-6:
            cols.append((t_days - float(np.mean(t_days))) / t_span)
            names.append("time_trend")

    pos_inv_terms: list[tuple[str, np.ndarray]] = []
    for c in dispersion_vars or ():
        if c not in df.columns or _is_time_feature(c):
            continue
        vals = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64)
        fin = np.isfinite(vals)
        if int(fin.sum()) < max(10, n // 4):
            continue
        mu = float(np.nanmean(vals))
        sd = float(np.nanstd(vals))
        if sd <= 1e-12:
            continue
        z = np.where(fin, (vals - mu) / sd, 0.0)
        cols.append(z)
        names.append(f"disp_{c}")
        z2 = z * z
        sd2 = float(np.std(z2))
        if sd2 > 1e-12:
            cols.append((z2 - float(np.mean(z2))) / sd2)
            names.append(f"disp_{c}_sq")

        # Physical dilution enters hyperbolically (1 / (ws * blh)); linear-only
        # dispersion controls leave convex 1/V residuals at cold temperatures
        # that otherwise masquerade as a false heating kink.
        fin_vals = vals[fin]
        if float(np.min(fin_vals)) > 0.0:
            floor_c = max(1e-6, float(np.percentile(fin_vals, 2.0)))
            safe_v = np.where(fin, np.maximum(vals, floor_c), float(np.median(fin_vals)))
            log_v = np.log(safe_v)
            sd_l = float(np.std(log_v))
            if sd_l > 1e-12:
                cols.append((log_v - float(np.mean(log_v))) / sd_l)
                names.append(f"disp_{c}_log")
            inv_v = 1.0 / safe_v
            sd_i = float(np.std(inv_v))
            if sd_i > 1e-12:
                inv_std = (inv_v - float(np.mean(inv_v))) / sd_i
                cols.append(inv_std)
                names.append(f"disp_{c}_inv")
                pos_inv_terms.append((c, inv_v))

    # Pairwise inverse-ventilation cross terms (e.g. 1 / (ws * blh)) for up to 5 positive vars.
    if 2 <= len(pos_inv_terms) <= 5:
        for i in range(len(pos_inv_terms)):
            for j in range(i + 1, len(pos_inv_terms)):
                prod_inv = pos_inv_terms[i][1] * pos_inv_terms[j][1]
                sd_p = float(np.std(prod_inv))
                if sd_p > 1e-12:
                    cols.append((prod_inv - float(np.mean(prod_inv))) / sd_p)
                    names.append(f"disp_inv_{pos_inv_terms[i][0]}_x_{pos_inv_terms[j][0]}")

    if not cols:
        return np.empty((n, 0), dtype=np.float64), []
    return np.column_stack(cols), names


def _evaluate_switch_rdd(
    dates: pd.DatetimeIndex,
    y: np.ndarray,
    t_c: np.ndarray,
    Z_nuis: np.ndarray,
    switch_dates: Sequence[str | pd.Timestamp],
    window_days: float,
    hac_bandwidth: str,
) -> tuple[float | None, float | None, float | None]:
    """Local linear RDD across policy heating start/stop dates."""
    if not switch_dates:
        return None, None, None
    t_sec = dates.to_numpy(dtype="datetime64[ns]").astype(np.int64).astype(np.float64) / 1e9
    w_sec = float(window_days) * 86400.0

    # Pool local windows around each switch date with centered running variable.
    keep_idx: list[np.ndarray] = []
    run_days_parts: list[np.ndarray] = []
    post_parts: list[np.ndarray] = []
    for raw_d in switch_dates:
        ts = pd.Timestamp(raw_d)
        if dates.tz is not None and ts.tz is None:
            ts = ts.tz_localize(dates.tz)
        elif dates.tz is None and ts.tz is not None:
            ts = ts.tz_localize(None)
        center = float(ts.value) / 1e9
        diff = t_sec - center
        mask = np.abs(diff) <= w_sec
        idx = np.flatnonzero(mask)
        if idx.size >= 10:
            post = (diff[idx] >= 0.0).astype(np.float64)
            if float(post.sum()) >= 3 and float((1.0 - post).sum()) >= 3:
                keep_idx.append(idx)
                run_days_parts.append(diff[idx] / 86400.0)
                post_parts.append(post)

    if not keep_idx:
        return None, None, None

    all_idx = np.concatenate(keep_idx)
    run_d = np.concatenate(run_days_parts)
    post_arr = np.concatenate(post_parts)
    y_sub = y[all_idx]
    t_sub = t_c[all_idx] - float(np.mean(t_c[all_idx]))
    # Local linear RDD: y = a + tau * 1[t>=0] + b1*r + b2*(r*1[t>=0]) + bT*T + controls
    X_parts = [
        np.ones(len(all_idx), dtype=np.float64),
        post_arr,
        run_d,
        run_d * post_arr,
        t_sub,
    ]
    if Z_nuis.shape[1] > 0:
        X_parts.append(Z_nuis[all_idx])
    X_rdd = np.column_stack(X_parts)
    ridge_mask = np.zeros(X_rdd.shape[1], dtype=bool)
    ridge_mask[4:] = True
    try:
        beta, se, _, _ = _ols_hac_inference(
            X_rdd, y_sub, ridge_mask=ridge_mask, ridge_alpha=1e-4, bandwidth=hac_bandwidth
        )
    except DataError:
        return None, None, None

    jump = float(beta[1])
    se_j = float(se[1])
    if not np.isfinite(se_j) or se_j <= 1e-12:
        return jump, se_j, float("nan")
    z_val = jump / se_j
    from scipy import stats as sp_stats

    p_val = float(2.0 * sp_stats.norm.sf(abs(z_val)))
    return jump, se_j, p_val


def audit_thermal_mediation(
    df: pd.DataFrame,
    target: str = "value",
    *,
    temp_col: str = "t2m",
    dispersion_vars: Sequence[str] | None = None,
    heating_base_c: float | None = None,
    search_range_c: tuple[float, float] = (8.0, 22.0),
    include_warm_kink: bool = False,
    cooling_base_c: float = 24.0,
    smooth_degree: int = 1,
    n_harmonics: int = 2,
    include_trend: bool = True,
    log_transform: bool = False,
    temp_unit: str = "auto",
    switch_dates: Sequence[str | pd.Timestamp] | None = None,
    rdd_window_days: float = 14.0,
    hac_bandwidth: str = "andrews",
) -> ThermalMediationAudit:
    """Test for temperature-driven emissions (:math:`T \\to E \\to Y`) via RKD/HDD.

    Separates non-smooth heating/volatilisation emission thresholds from smooth
    direct physical/chemical temperature responses by fitting a Regression Kink
    Design (RKD) controlling for calendar harmonics, trend, and dispersion
    variables:

    .. math::
        Y_t = \\alpha + \\sum_{d=1}^{D} \\beta_d (T_t - T_0)^d
              + \\gamma_{\\text{hdd}} \\max(0, T_0 - T_t)
              + \\mathbf{Z}_t \\boldsymbol{\\delta} + \\varepsilon_t.

    Smooth dispersion and chemical kinetics have continuous derivatives across
    typical indoor heating balance points (:math:`T_0 \\approx 14\\text{–}18\\,^{\\circ}\\mathrm{C}`),
    whereas residential/district heating turns on sharply below :math:`T_0`,
    producing a positive slope kink :math:`\\gamma_{\\text{hdd}} > 0`. Inference
    uses Andrews (1991) or Newey–West HAC standard errors so hourly serial
    autocorrelation does not inflate significance.

    Parameters
    ----------
    df : pandas.DataFrame
        Input frame containing ``date`` (or DatetimeIndex), ``target``, and ``temp_col``.
    target : str, default "value"
        Concentration column (raw or dispersion-normalised).
    temp_col : str, default "t2m"
        Ambient temperature column (Celsius or Kelvin, auto-detected).
    dispersion_vars : sequence of str, optional
        Pure dispersion covariates (e.g. ``["ws", "blh"]``) partialled out as
        controls so thermal stability confounding does not mimic a heating kink.
    heating_base_c : float, optional
        Heating balance-point temperature in Celsius. When ``None``, selected by
        profile-RSS grid search inside ``search_range_c`` (clamped to the data's
        interior 15th–85th temperature percentiles).
    search_range_c : tuple of (float, float), default (8.0, 22.0)
        Profile search bounds (Celsius) when ``heating_base_c is None``.
    include_warm_kink : bool, default False
        Also test an upper slope kink :math:`\\max(0, T_t - T_{\\text{hot}})`
        for warm-season cooling power demand or BVOC/:math:`\\mathrm{NH_3}` excess.
    cooling_base_c : float, default 24.0
        Upper kink threshold (Celsius) when ``include_warm_kink=True``.
    smooth_degree : {1, 2}, default 1
        Degree of the smooth baseline temperature polynomial. ``2`` additionally
        controls for global quadratic Arrhenius curvature at the cost of higher
        collinearity on short records.
    n_harmonics : int, default 2
        Annual Fourier harmonic order controlled in the nuisance basis.
    include_trend : bool, default True
        Control for a linear time trend.
    log_transform : bool, default False
        Analyse ``log1p(max(Y, 0))`` instead of raw concentration.
    temp_unit : {"auto", "C", "K"}, default "auto"
        Temperature unit.
    switch_dates : sequence of str or Timestamp, optional
        Optional policy heating start dates (e.g. ``["2022-11-15"]``) for a
        supplementary local linear Regression Discontinuity (RDD) test.
    rdd_window_days : float, default 14.0
        Half-width in days around each switch date for the RDD window.
    hac_bandwidth : {"andrews", "newey_west"}, default "andrews"
        Bartlett HAC lag-selection rule.

    Returns
    -------
    ThermalMediationAudit
    """
    if smooth_degree not in (1, 2):
        raise ConfigError(f"`smooth_degree` must be 1 or 2, got {smooth_degree!r}.")

    work = _ensure_dated_frame(df)
    if target not in work.columns:
        raise DataError(f"Target column {target!r} not found.")
    if temp_col not in work.columns:
        raise DataError(f"Temperature column {temp_col!r} not found.")

    y_raw = pd.to_numeric(work[target], errors="coerce").to_numpy(dtype=np.float64)
    t_raw = pd.to_numeric(work[temp_col], errors="coerce").to_numpy(dtype=np.float64)
    t_c_all, unit_det = _temp_to_celsius(t_raw, temp_unit=temp_unit)

    ok = np.isfinite(y_raw) & np.isfinite(t_c_all)
    if log_transform:
        ok &= y_raw >= 0.0
    if int(ok.sum()) < 30:
        raise DataError(f"Need at least 30 finite observations for RKD audit, got {int(ok.sum())}.")

    sub = work.loc[ok].reset_index(drop=True)
    dates = pd.DatetimeIndex(sub["date"])
    y = np.log1p(y_raw[ok]) if log_transform else y_raw[ok]
    t_c = t_c_all[ok]
    Z_nuis, _ = _build_mediation_nuisance(
        dates, sub, dispersion_vars, n_harmonics=n_harmonics, include_trend=include_trend
    )

    # Determine candidate heating balance points.
    q15, q85 = float(np.percentile(t_c, 15.0)), float(np.percentile(t_c, 85.0))
    if heating_base_c is not None:
        base_c = float(heating_base_c)
        cand_grid = np.array([base_c], dtype=np.float64)
    else:
        lo_s = max(float(search_range_c[0]), q15)
        hi_s = min(float(search_range_c[1]), q85)
        if hi_s <= lo_s + 0.5:
            # Record temperature range lies outside default heating bounds; centre on median.
            med_t = float(np.median(t_c))
            cand_grid = np.array([med_t], dtype=np.float64)
        else:
            cand_grid = np.arange(np.floor(lo_s * 2.0) / 2.0, hi_s + 1e-9, 0.5, dtype=np.float64)

    def _design_for_threshold(t0: float) -> tuple[np.ndarray, np.ndarray, int | None]:
        dt = t_c - t0
        hdd = np.maximum(0.0, t0 - t_c)
        parts: list[np.ndarray] = [np.ones(len(t_c), dtype=np.float64), dt]
        if smooth_degree == 2:
            parts.append(dt * dt)
        parts.append(hdd)
        warm_idx: int | None = None
        if include_warm_kink:
            cdd = np.maximum(0.0, t_c - float(cooling_base_c))
            if float(np.std(cdd)) > 1e-9:
                warm_idx = len(parts)
                parts.append(cdd)
        n_core = len(parts)
        if Z_nuis.shape[1] > 0:
            parts.append(Z_nuis)
        X_full = np.column_stack(parts)
        # Never penalise intercept or kink/baseline temperature columns.
        rmask = np.zeros(X_full.shape[1], dtype=bool)
        rmask[n_core:] = True
        return X_full, rmask, warm_idx

    profile_rows: list[dict[str, float]] = []
    best_rss = float("inf")
    best_t0 = float(cand_grid[0])
    for t0 in cand_grid:
        X_try, rmask_try, _ = _design_for_threshold(float(t0))
        xtx = X_try.T @ X_try
        xtx = xtx + np.diag(np.where(rmask_try, 1e-6, 0.0))
        coef = np.linalg.pinv(xtx) @ (X_try.T @ y)
        rss = float(np.sum((y - X_try @ coef) ** 2))
        profile_rows.append({"threshold_c": float(t0), "rss": rss})
        if rss < best_rss:
            best_rss = rss
            best_t0 = float(t0)

    X_best, rmask_best, warm_idx = _design_for_threshold(best_t0)
    hdd_idx = 2 if smooth_degree == 1 else 3
    beta, se, resid, hac_lags = _ols_hac_inference(
        X_best, y, ridge_mask=rmask_best, ridge_alpha=1e-6, bandwidth=hac_bandwidth
    )

    from scipy import stats as sp_stats

    smooth_slope = float(beta[1])
    smooth_se = float(se[1])
    kink_slope = float(beta[hdd_idx])
    kink_se = float(se[hdd_idx])
    kink_z = float(kink_slope / kink_se) if kink_se > 1e-12 else 0.0
    kink_p = float(2.0 * sp_stats.norm.sf(abs(kink_z)))

    warm_base_out: float | None = None
    warm_slope_out: float | None = None
    warm_se_out: float | None = None
    warm_p_out: float | None = None
    if include_warm_kink and warm_idx is not None:
        warm_base_out = float(cooling_base_c)
        warm_slope_out = float(beta[warm_idx])
        warm_se_out = float(se[warm_idx])
        w_z = warm_slope_out / warm_se_out if warm_se_out > 1e-12 else 0.0
        warm_p_out = float(2.0 * sp_stats.norm.sf(abs(w_z)))

    # Thermal signal attribution: HDD kink contribution vs total temperature block.
    hdd_vec = np.maximum(0.0, best_t0 - t_c)
    hdd_contrib_arr = kink_slope * hdd_vec
    dt_best = t_c - best_t0
    smooth_contrib = smooth_slope * dt_best + (
        float(beta[2]) * (dt_best * dt_best) if smooth_degree == 2 else 0.0
    )
    warm_contrib = (
        (warm_slope_out * np.maximum(0.0, t_c - float(cooling_base_c)))
        if (warm_slope_out is not None and warm_base_out is not None)
        else 0.0
    )
    total_thermal = smooth_contrib + hdd_contrib_arr + warm_contrib
    var_hdd = float(np.var(hdd_contrib_arr))
    var_total_therm = float(np.var(total_thermal))
    var_y = float(np.var(y))
    # Share of total thermal signal attributable to the heating kink (bounded in [0, 1]).
    hdd_share = (
        float(np.clip(var_hdd / max(var_hdd + float(np.var(smooth_contrib)), 1e-12), 0.0, 1.0))
        if (kink_slope > 0.0 and var_total_therm > 1e-12)
        else 0.0
    )
    thermal_r2 = float(np.clip(var_total_therm / max(var_y, 1e-12), 0.0, 1.0))

    rdd_jump, rdd_se, rdd_p = _evaluate_switch_rdd(
        dates,
        y,
        t_c,
        Z_nuis,
        switch_dates or (),
        window_days=rdd_window_days,
        hac_bandwidth=hac_bandwidth,
    )

    # Risk classification combining statistical significance and physical share.
    warm_sig = bool(
        warm_p_out is not None
        and np.isfinite(warm_p_out)
        and warm_p_out < 0.05
        and (warm_slope_out or 0.0) > 0.0
    )
    hdd_sig = bool(np.isfinite(kink_p) and kink_p < 0.05 and kink_slope > 0.0)
    rdd_sig = bool(
        rdd_p is not None and np.isfinite(rdd_p) and rdd_p < 0.05 and (rdd_jump or 0.0) > 0.0
    )

    if (hdd_sig and hdd_share >= 0.30) or (hdd_sig and rdd_sig):
        risk = "high"
    elif hdd_sig or warm_sig or rdd_sig:
        risk = "moderate"
    else:
        risk = "low"

    warn_list: list[str] = []
    if risk in ("high", "moderate"):
        warn_list.append(
            f"Significant non-smooth thermal kink detected (risk={risk}): full temperature "
            "normalisation will partially absorb temperature-driven emissions (T -> E -> Y). "
            "Use normalise_path_conditional() for Estimand A or fix an explicit activity mediator."
        )
    if float(np.mean(t_c < best_t0)) < 0.10 or float(np.mean(t_c >= best_t0)) < 0.10:
        warn_list.append(
            f"Temperature support on one side of {best_t0:.1f} C is < 10%; kink slope "
            "identification may be noisy."
        )

    return ThermalMediationAudit(
        n_obs=len(y),
        target_col=target,
        temp_col=temp_col,
        temp_unit_detected=unit_det,
        heating_base_c=best_t0,
        heating_kink_slope=kink_slope,
        heating_kink_se=kink_se,
        heating_kink_z=kink_z,
        heating_kink_p_value=kink_p,
        smooth_temp_slope=smooth_slope,
        smooth_temp_se=smooth_se,
        warm_base_c=warm_base_out,
        warm_kink_slope=warm_slope_out,
        warm_kink_se=warm_se_out,
        warm_kink_p_value=warm_p_out,
        hdd_variance_share=hdd_share,
        thermal_signal_r2=thermal_r2,
        hac_lags=hac_lags,
        rdd_jump=rdd_jump,
        rdd_se=rdd_se,
        rdd_p_value=rdd_p,
        over_adjustment_risk=risk,
        hdd_contribution=pd.Series(hdd_contrib_arr, index=dates, name="hdd_contribution"),
        profile_curve=pd.DataFrame(profile_rows),
        warnings=warn_list,
    )


# ---------------------------------------------------------------------------
# 3. Co-emitted conservative tracer ratio elimination
# ---------------------------------------------------------------------------


@dataclass
class TracerRatioResult:
    """Output of :func:`normalise_tracer_ratio`.

    Algebraically cancels the shared dispersion factor :math:`1 / V(M_{\\text{disp}}^*)`
    by dividing background-subtracted target excess by a co-emitted conservative
    tracer excess (e.g. :math:`\\mathrm{CO}`, traffic :math:`\\mathrm{NO_x}`, or
    :math:`^{222}\\mathrm{Rn}`), and rescales back into concentration units.
    """

    df: pd.DataFrame
    target_col: str
    tracer_col: str
    target_bg_median: float
    tracer_bg_median: float
    reference_tracer_excess: float
    min_tracer_excess: float
    masked_low_snr_fraction: float
    dispersion_r2_observed: float | None
    dispersion_r2_normalised: float | None
    dispersion_wrf: float | None
    trend_observed_per_year: float
    trend_normalised_per_year: float
    trend_ratio_per_year: float
    warnings: list[str] = field(default_factory=list)

    def to_normet_frame(self) -> pd.DataFrame:
        """Return a standard ``observed/normalised`` DataFrame."""
        return self.df[["observed", "normalised", "ratio"]].copy()

    def summary(self) -> str:
        """Human-readable summary of tracer-ratio dispersion elimination."""
        lines = [
            f"Conservative Tracer-Ratio Deweathering ({self.target_col} / {self.tracer_col})",
            f"  Backgrounds (median)    : target={self.target_bg_median:.4g}, "
            f"tracer={self.tracer_bg_median:.4g}",
            f"  Ref tracer excess       : {self.reference_tracer_excess:.4g} "
            f"(floor={self.min_tracer_excess:.4g}, "
            f"masked={100.0 * self.masked_low_snr_fraction:.1f}%)",
            f"  Annual trends (Theil-Sen): observed={self.trend_observed_per_year:+.4g}/yr, "
            f"normalised={self.trend_normalised_per_year:+.4g}/yr, "
            f"ratio={self.trend_ratio_per_year:+.4g}/yr",
        ]
        if self.dispersion_wrf is not None and np.isfinite(self.dispersion_wrf):
            lines.append(
                f"  Dispersion cancellation : WRF={100.0 * self.dispersion_wrf:.1f}% "
                f"(R² {self.dispersion_r2_observed:.3f} -> {self.dispersion_r2_normalised:.3f})"
            )
        if self.warnings:
            lines.append("  Warnings: " + "; ".join(self.warnings))
        return "\n".join(lines)


def _estimate_background(
    values: np.ndarray,
    dates: pd.DatetimeIndex,
    spec: float | pd.Series | str,
    quantile: float,
    window_days: float,
) -> np.ndarray:
    """Resolve constant, quantile, or rolling-quantile background concentration."""
    n = len(values)
    if isinstance(spec, pd.Series):
        aligned = pd.to_numeric(spec, errors="coerce").reindex(dates).to_numpy(dtype=np.float64)
        return aligned
    if isinstance(spec, (int, float, np.floating)):
        return np.full(n, float(spec), dtype=np.float64)
    if spec == "quantile":
        fin = values[np.isfinite(values)]
        bg_val = float(np.percentile(fin, 100.0 * float(quantile))) if fin.size else 0.0
        return np.full(n, bg_val, dtype=np.float64)
    if spec == "rolling_quantile":
        s = pd.Series(values, index=dates)
        win = f"{max(1, int(round(float(window_days))))}D"
        roll = s.rolling(win, center=True, min_periods=max(5, int(round(window_days)))).quantile(
            float(quantile)
        )
        fallback = float(np.nanpercentile(values, 100.0 * float(quantile)))
        return roll.ffill().bfill().fillna(fallback).to_numpy(dtype=np.float64)
    raise ConfigError(
        f"Background spec must be float, Series, 'quantile', or 'rolling_quantile'; got {spec!r}."
    )


def normalise_tracer_ratio(
    df: pd.DataFrame,
    target: str = "value",
    *,
    tracer_col: str,
    target_bg: float | pd.Series | str = "quantile",
    tracer_bg: float | pd.Series | str = "quantile",
    bg_quantile: float = 0.05,
    bg_window_days: float = 30.0,
    min_tracer_excess: float | None = None,
    tracer_floor_quantile: float = 0.10,
    reference_tracer_excess: float | str = "median",
    tracer_normalised_col: str | None = None,
    chem_vars: Sequence[str] | None = None,
    dispersion_vars: Sequence[str] | None = None,
    allow_negative_excess: bool = False,
) -> TracerRatioResult:
    """Eliminate physical dispersion algebraically via a co-emitted tracer ratio.

    For a target pollutant :math:`C_t` and co-emitted conservative tracer
    :math:`C_{\\text{ref}, t}` (such as :math:`\\mathrm{CO}`, traffic
    :math:`\\mathrm{NO_x}`, or :math:`^{222}\\mathrm{Rn}`), both experience the
    same physical dilution operator :math:`1 / V(M_{\\text{disp}, t}^*)`:

    .. math::
        R_t = \\frac{C_t - C_{\\text{bg}, t}}{C_{\\text{ref}, t} - C_{\\text{ref, bg}, t}}
            \\approx \\frac{E_{\\text{target}}(t)}{E_{\\text{ref}}(t)}
            \\cdot \\frac{\\Phi_{\\text{target}}(t)}{\\Phi_{\\text{ref}}(t)}.

    Because :math:`V(M_{\\text{disp}, t}^*)` cancels exactly before any regression
    is fitted, this method is immune to both temperature over-adjustment (when
    the reference tracer is temperature-insensitive) and boundary-layer
    measurement-error attenuation (EIV).

    Parameters
    ----------
    df : pandas.DataFrame
        Input frame containing ``date`` (or DatetimeIndex), ``target``, and
        ``tracer_col``.
    target : str, default "value"
        Target pollutant column.
    tracer_col : str
        Conservative co-emitted tracer column (e.g. ``"CO"``, ``"NOx"``,
        ``"Rn222"``).
    target_bg, tracer_bg : float, Series, {"quantile", "rolling_quantile"}, default "quantile"
        Regional background specification for target and tracer. Set ``0.0`` if
        background is negligible (e.g. :math:`^{222}\\mathrm{Rn}`).
    bg_quantile : float, default 0.05
        Lower quantile used when ``target_bg`` or ``tracer_bg`` is ``"quantile"``
        or ``"rolling_quantile"``.
    bg_window_days : float, default 30.0
        Centered rolling window width (days) for ``"rolling_quantile"``.
    min_tracer_excess : float, optional
        Minimum positive tracer excess required to compute the ratio. Rows
        below this floor are masked as ``NaN`` to prevent low-SNR ratio
        explosion. When ``None``, set to the ``tracer_floor_quantile`` of
        positive tracer excess.
    tracer_floor_quantile : float, default 0.10
        Quantile of positive tracer excess used as automatic floor when
        ``min_tracer_excess is None``.
    reference_tracer_excess : float or {"median", "mean"}, default "median"
        Reference tracer excess used to rescale :math:`R_t` back into target
        concentration units when ``tracer_normalised_col`` is ``None``.
    tracer_normalised_col : str, optional
        Optional column carrying a deweathered reference tracer series; when
        supplied, reconstructed target is
        ``target_bg + ratio * max(tracer_normalised - tracer_bg, 0)``.
    chem_vars : sequence of str, optional
        Optional chemical/radiative covariates (e.g. ``["ssrd", "rh"]``) whose
        residual log-linear effect on :math:`\\log R_t` is partialled out
        without touching dispersion variables.
    dispersion_vars : sequence of str, optional
        Optional dispersion variables (e.g. ``["ws", "blh"]``) used *solely* to
        audit how much dispersion predictability was cancelled by the ratio.
    allow_negative_excess : bool, default False
        If ``False``, clamp target excess below zero to ``0.0``.

    Returns
    -------
    TracerRatioResult
    """
    if not (0.0 <= float(bg_quantile) < 0.5):
        raise ConfigError(f"`bg_quantile` must lie in [0, 0.5), got {bg_quantile!r}.")
    if not (0.0 <= float(tracer_floor_quantile) < 0.9):
        raise ConfigError(
            f"`tracer_floor_quantile` must lie in [0, 0.9), got {tracer_floor_quantile!r}."
        )

    work = _ensure_dated_frame(df)
    if target not in work.columns:
        raise DataError(f"Target column {target!r} not found.")
    if tracer_col not in work.columns:
        raise DataError(f"Tracer column {tracer_col!r} not found.")
    if target == tracer_col:
        raise ConfigError("`target` and `tracer_col` must be distinct columns.")

    dates = pd.DatetimeIndex(work["date"], name="date")
    y_obs = pd.to_numeric(work[target], errors="coerce").to_numpy(dtype=np.float64)
    tr_obs = pd.to_numeric(work[tracer_col], errors="coerce").to_numpy(dtype=np.float64)

    y_bg = _estimate_background(y_obs, dates, target_bg, bg_quantile, bg_window_days)
    tr_bg = _estimate_background(tr_obs, dates, tracer_bg, bg_quantile, bg_window_days)

    y_exc = y_obs - y_bg
    if not allow_negative_excess:
        y_exc = np.where(np.isfinite(y_exc), np.maximum(0.0, y_exc), np.nan)
    tr_exc = tr_obs - tr_bg

    pos_tr = tr_exc[np.isfinite(tr_exc) & (tr_exc > 0.0)]
    if pos_tr.size < 5:
        raise DataError("Tracer column has fewer than 5 positive above-background observations.")

    if min_tracer_excess is None:
        floor_val = max(1e-9, float(np.percentile(pos_tr, 100.0 * float(tracer_floor_quantile))))
    else:
        floor_val = float(min_tracer_excess)
        if floor_val <= 0.0:
            raise ConfigError(f"`min_tracer_excess` must be positive, got {floor_val!r}.")

    valid_ratio = np.isfinite(y_exc) & np.isfinite(tr_exc) & (tr_exc >= floor_val)
    ratio = np.full(len(work), np.nan, dtype=np.float64)
    ratio[valid_ratio] = y_exc[valid_ratio] / tr_exc[valid_ratio]

    masked_frac = float(1.0 - np.mean(valid_ratio))

    # Optional log-linear residual chemistry removal on R_t (only chem_vars, never dispersion).
    ratio_adj = ratio.copy()
    if chem_vars:
        use_chem = [
            c for c in chem_vars if c in work.columns and pd.api.types.is_numeric_dtype(work[c])
        ]
        if use_chem:
            pos_r = valid_ratio & (ratio > 0.0)
            if int(pos_r.sum()) >= len(use_chem) + 10:
                Xc = (
                    work.loc[pos_r, use_chem]
                    .apply(pd.to_numeric, errors="coerce")
                    .to_numpy(dtype=np.float64)
                )
                c_ok = np.all(np.isfinite(Xc), axis=1)
                idx_pos = np.flatnonzero(pos_r)[c_ok]
                if idx_pos.size >= len(use_chem) + 10:
                    Xc_fin = Xc[c_ok]
                    mu_c = np.mean(Xc_fin, axis=0)
                    sd_c = np.std(Xc_fin, axis=0)
                    sd_c = np.where(sd_c > 1e-12, sd_c, 1.0)
                    Zc = (Xc_fin - mu_c) / sd_c
                    X_des = np.column_stack([np.ones(len(idx_pos)), Zc])
                    log_r = np.log(ratio[idx_pos])
                    xtx = X_des.T @ X_des
                    xtx[1:, 1:] += 1.0 * np.eye(len(use_chem))
                    coef = np.linalg.pinv(xtx) @ (X_des.T @ log_r)
                    chem_effect = Zc @ coef[1:]
                    ratio_adj[idx_pos] = ratio[idx_pos] * np.exp(-chem_effect)

    # Determine reference tracer excess for concentration reconstruction.
    if isinstance(reference_tracer_excess, (int, float, np.floating)):
        ref_exc = float(reference_tracer_excess)
    elif reference_tracer_excess == "median":
        ref_exc = (
            float(np.median(tr_exc[valid_ratio]))
            if np.any(valid_ratio)
            else float(np.median(pos_tr))
        )
    elif reference_tracer_excess == "mean":
        ref_exc = (
            float(np.mean(tr_exc[valid_ratio])) if np.any(valid_ratio) else float(np.mean(pos_tr))
        )
    else:
        raise ConfigError(
            "`reference_tracer_excess` must be a float, 'median', or 'mean'; "
            f"got {reference_tracer_excess!r}."
        )

    if tracer_normalised_col is not None:
        if tracer_normalised_col not in work.columns:
            raise DataError(f"Column {tracer_normalised_col!r} not found in DataFrame.")
        tr_norm = pd.to_numeric(work[tracer_normalised_col], errors="coerce").to_numpy(
            dtype=np.float64
        )
        scale_arr = np.maximum(0.0, tr_norm - tr_bg)
    else:
        scale_arr = np.full(len(work), ref_exc, dtype=np.float64)

    y_norm = y_bg + ratio_adj * scale_arr

    out_df = pd.DataFrame(
        {
            "observed": y_obs,
            "tracer": tr_obs,
            "target_bg": y_bg,
            "tracer_bg": tr_bg,
            "target_excess": y_exc,
            "tracer_excess": tr_exc,
            "ratio": ratio_adj,
            "normalised": y_norm,
        },
        index=dates,
    )

    # Optional dispersion cancellation audit.
    disp_r2_obs: float | None = None
    disp_r2_norm: float | None = None
    disp_wrf: float | None = None
    if dispersion_vars:
        d_cols = [
            c
            for c in dispersion_vars
            if c in work.columns and pd.api.types.is_numeric_dtype(work[c])
        ]
        if d_cols:
            Xd = work[d_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
            ok_d = np.all(np.isfinite(Xd), axis=1) & np.isfinite(y_obs) & np.isfinite(y_norm)
            if int(ok_d.sum()) >= 20:
                disp_r2_obs = _oof_linear_r2(Xd[ok_d], y_obs[ok_d])
                disp_r2_norm = _oof_linear_r2(Xd[ok_d], y_norm[ok_d])
                if (
                    disp_r2_obs is not None
                    and disp_r2_norm is not None
                    and np.isfinite(disp_r2_obs)
                    and disp_r2_obs > 1e-6
                ):
                    disp_wrf = float(1.0 - disp_r2_norm / disp_r2_obs)

    trend_obs = _safe_theil_sen_per_year(out_df["observed"])
    trend_norm = _safe_theil_sen_per_year(out_df["normalised"])
    trend_rat = _safe_theil_sen_per_year(out_df["ratio"])

    warn_list: list[str] = []
    if masked_frac > 0.30:
        warn_list.append(
            f"{100.0 * masked_frac:.1f}% of rows were masked due to low tracer excess "
            f"(< {floor_val:.4g}); check tracer background or lower `min_tracer_excess`."
        )
    if disp_wrf is not None and np.isfinite(disp_wrf) and disp_wrf < 0.30:
        warn_list.append(
            f"Low dispersion cancellation WRF ({100.0 * disp_wrf:.1f}%): the tracer and target "
            "may not share the same source footprint or dispersion regime."
        )

    return TracerRatioResult(
        df=out_df,
        target_col=target,
        tracer_col=tracer_col,
        target_bg_median=float(np.nanmedian(y_bg)),
        tracer_bg_median=float(np.nanmedian(tr_bg)),
        reference_tracer_excess=ref_exc,
        min_tracer_excess=floor_val,
        masked_low_snr_fraction=masked_frac,
        dispersion_r2_observed=disp_r2_obs,
        dispersion_r2_normalised=disp_r2_norm,
        dispersion_wrf=disp_wrf,
        trend_observed_per_year=trend_obs,
        trend_normalised_per_year=trend_norm,
        trend_ratio_per_year=trend_rat,
        warnings=warn_list,
    )
