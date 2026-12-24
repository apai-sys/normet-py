"""Pre-intervention placebo falsification and calibrated policy effect intervals (PR 6).

Provides statistically grounded causal falsification and uncertainty quantification
for single-station ``ICNDesign(task_mode="pre_intervention_frozen", freeze_at=...)``
policy evaluations:

* Strictly slices ``pre_df = df[df.index < freeze_at]`` before any placebo cutoff
  selection or model pass so post-intervention target/meteorology mutations leave
  the placebo audit bit-identical (``0.0`` difference).
* Supports fast ``mode="factual"`` (1 forward pass per placebo window under
  realized meteorology, batched with ``cross_learning=False``) and full
  ``mode="level"`` (weather-normalised frozen baseline).
* Enforces the exact finite-sample split-conformal floor
  ``n_placebos >= ceil(1 / alpha) - 1``: when pre-intervention span provides too
  few placebo windows, marks ``conformal_valid=False`` explicitly instead of
  emitting degenerate or misleading coverage claims.
* Computes autocorrelation-aware Newey-West (HAC) intervals, moving-block
  bootstrap intervals, exact two-sided finite-sample placebo p-values,
  horizon-stratified pointwise prediction bands, and checksummed JSON/Markdown
  falsification certificates.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..core.exceptions import DataError
from ..utils.provenance import manifest_output
from ._quantile_math import quantile_grid_mean
from .estimator import add_calendar_covariates
from .in_context import ICNDesign, ICNResult, MetPool, normalise_in_context

__all__ = [
    "PlaceboAuditResult",
    "PolicyEffectSummary",
    "frozen_policy_effect_interval",
    "run_pre_intervention_placebo_audit",
]

_CALENDAR_COLS: tuple[str, ...] = (
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
)


def _align_ts(ts: pd.Timestamp | str, index: pd.DatetimeIndex) -> pd.Timestamp:
    out = pd.Timestamp(ts)
    if index.tz is not None and out.tz is None:
        return out.tz_localize(index.tz)
    if index.tz is None and out.tz is not None:
        return out.tz_convert("UTC").tz_localize(None)
    return out


def _infer_step_hours(index: pd.DatetimeIndex) -> float:
    if len(index) < 2:
        return 1.0
    diffs = np.diff(index.astype("int64").to_numpy())
    pos = diffs[diffs > 0]
    if pos.size == 0:
        return 1.0
    return max(float(np.median(pos)) / 3.6e12, 1e-6)


#: Fewest placebo windows for the t interval; its error rate was 6-10% at a nominal 10% with three
_MIN_PLACEBOS_FOR_T = 3


def _split_conformal_rank(n_placebos: int, alpha: float) -> tuple[int, int, bool]:
    """Return ``(min_placebos, rank_k, valid)`` for exact finite-sample split-conformal coverage."""
    min_for_conf = max(1, int(math.ceil(1.0 / alpha - 1e-12)) - 1)
    rank_k = int(math.ceil((1.0 - alpha) * (n_placebos + 1) - 1e-12))
    valid = bool(n_placebos >= min_for_conf and 1 <= rank_k <= n_placebos)
    return min_for_conf, rank_k, valid


def _norm_ppf(p: float) -> float:
    """Two-sided standard normal quantile without requiring SciPy at import time."""
    from statistics import NormalDist

    return float(NormalDist(0.0, 1.0).inv_cdf(float(p)))


def _fmt_interval(lo: float, hi: float) -> str:
    if np.isfinite(lo) and np.isfinite(hi):
        return f"[{lo:+.3f}, {hi:+.3f}]"
    return "n/a"


def _newey_west_se(residuals: np.ndarray, *, max_lag: int | None = None) -> tuple[float, int]:
    """Bartlett-kernel Newey-West HAC standard error of the sample mean."""
    r = np.asarray(residuals, dtype=np.float64)
    r = r[np.isfinite(r)]
    t = len(r)
    if t < 2:
        return float("nan"), 0
    centered = r - float(np.mean(r))
    gamma0 = float(np.dot(centered, centered) / float(t))
    if gamma0 <= 0.0:
        return 0.0, 0
    auto_lag = int(math.floor(4.0 * ((t / 100.0) ** (2.0 / 9.0))))
    lag = min(max(1, auto_lag if max_lag is None else int(max_lag)), t - 1)
    long_run_var = gamma0
    for ell in range(1, lag + 1):
        w = 1.0 - float(ell) / float(lag + 1)
        gamma_ell = float(np.dot(centered[ell:], centered[:-ell]) / float(t))
        long_run_var += 2.0 * w * gamma_ell
    # Clamp below at i.i.d. variance so finite-sample negative lags never shrink SE below i.i.d.
    var_mean = max(long_run_var, gamma0) / float(t)
    return float(math.sqrt(max(var_mean, 0.0))), lag


def _moving_block_bootstrap_mean(
    residuals: np.ndarray,
    *,
    block_len: int,
    n_boot: int,
    alpha: float,
    seed: int,
) -> tuple[float, float, float]:
    """Moving-block bootstrap SE and equal-tailed ``(1 - alpha)`` CI for the sample mean."""
    r = np.asarray(residuals, dtype=np.float64)
    r = r[np.isfinite(r)]
    t = len(r)
    if t < 2 or int(n_boot) < 10:
        return float("nan"), float("nan"), float("nan")
    blk = max(1, min(int(block_len), max(1, t // 2)))
    n_starts = t - blk + 1
    n_blocks = int(math.ceil(t / float(blk)))
    rng = np.random.default_rng(int(seed))
    boot_means = np.empty(int(n_boot), dtype=np.float64)
    for b in range(int(n_boot)):
        starts = rng.integers(0, n_starts, size=n_blocks)
        idx = np.concatenate([np.arange(int(s), int(s) + blk) for s in starts])[:t]
        boot_means[b] = float(np.mean(r[idx]))
    se = float(np.std(boot_means, ddof=1))
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return se, lo, hi


def _conformal_invalid_reason(
    n_placebos: int, alpha: float, *, non_overlapping: bool = True
) -> str | None:
    """Why the placebo windows cannot carry a split-conformal interval, or ``None`` if they can."""
    min_for_conf, _, enough = _split_conformal_rank(n_placebos, alpha)
    if not enough:
        return (
            f"insufficient_placebo_windows (got n={n_placebos}, "
            f"need >= {min_for_conf} for alpha={alpha:g})"
        )
    if not non_overlapping:
        # Windows sharing hours share errors: n of them carry less than n calibration scores
        return "overlapping_placebo_windows (space cutoffs at least horizon_hours apart)"
    return None


def _placebo_t_halfwidth(effects: np.ndarray, alpha: float) -> float:
    """Half-width of the ``1 - alpha`` prediction interval for one more zero-effect window.

    The placebo effects are taken as draws around zero, so their mean square carries both
    the spread and any bias of the baseline, on ``n`` degrees of freedom.
    """
    from scipy.stats import t as student_t

    e = effects[np.isfinite(effects)]
    n = len(e)
    if n < _MIN_PLACEBOS_FOR_T:
        return float("nan")
    rms = math.sqrt(float(np.mean(e * e)))
    return float(student_t.ppf(1.0 - alpha / 2.0, n) * rms * math.sqrt(1.0 + 1.0 / n))


@dataclass(frozen=True)
class PlaceboAuditResult:
    """Pre-intervention placebo falsification audit for frozen Chronos policy baselines."""

    freeze_at: pd.Timestamp
    mode: str
    horizon_hours: int
    alpha: float
    windows: pd.DataFrame
    horizon_residuals: pd.DataFrame
    residuals_by_hour: pd.DataFrame
    conformal_valid: bool
    conformal_invalid_reason: str | None
    min_placebos_for_conformal: int
    conformal_radius: float
    placebo_mean_effect: float
    placebo_sd_effect: float
    placebo_abs_q: float
    placebo_mean_abs_pct: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "freeze_at": self.freeze_at.isoformat(),
            "mode": self.mode,
            "horizon_hours": int(self.horizon_hours),
            "alpha": float(self.alpha),
            "n_placebos": int(len(self.windows)),
            "conformal_valid": bool(self.conformal_valid),
            "conformal_invalid_reason": self.conformal_invalid_reason,
            "min_placebos_for_conformal": int(self.min_placebos_for_conformal),
            "conformal_radius": (
                None if not np.isfinite(self.conformal_radius) else float(self.conformal_radius)
            ),
            "placebo_mean_effect": float(self.placebo_mean_effect),
            "placebo_sd_effect": float(self.placebo_sd_effect),
            "placebo_abs_q": float(self.placebo_abs_q),
            "placebo_mean_abs_pct": float(self.placebo_mean_abs_pct),
            "windows": self.windows.assign(
                cutoff=self.windows["cutoff"].astype(str),
                window_end=self.windows["window_end"].astype(str),
            ).to_dict(orient="records"),
            "horizon_residuals": self.horizon_residuals.to_dict(orient="records"),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class PolicyEffectSummary:
    """Post-intervention policy effect estimate paired with HAC, block-bootstrap, and placebo intervals.

    The HAC and block-bootstrap intervals describe hour-to-hour variation inside the post
    window with the baseline taken as known. An error of the baseline shared by the whole
    window does not show in them, so excluding zero is not evidence of an effect: with no
    effect, 90% intervals excluded zero in a third to three quarters of simulated windows.
    The placebo windows do carry that error. ``placebo_t_ci_*`` needs three of them and the
    split-conformal interval ``1 / alpha - 1``; prefer the conformal one where available.

    ``effect_exceeds_placebo`` is the rank test of the same windows: ``True`` when they match
    the policy window (disjoint, same length, starting at their cutoff) and
    ``placebo_p_value <= alpha``, which is also when the conformal interval excludes zero.
    ``placebo_band_halfwidth`` is its critical value. Where the test cannot be made
    (``conformal_valid`` is ``False``) the band is NaN and the flag ``False``, which then says
    nothing about the effect.
    """

    freeze_at: pd.Timestamp
    post_start: pd.Timestamp
    post_end: pd.Timestamp
    mode: str
    alpha: float
    n_post_hours: int
    obs_mean: float
    baseline_mean: float
    mean_effect: float
    rel_effect_pct: float
    hac_se: float
    hac_lag: int
    hac_ci_low: float
    hac_ci_high: float
    bootstrap_se: float
    bootstrap_ci_low: float
    bootstrap_ci_high: float
    placebo_band_halfwidth: float
    placebo_p_value: float
    conformal_valid: bool
    conformal_ci_low: float
    conformal_ci_high: float
    effect_exceeds_hac: bool
    effect_exceeds_bootstrap: bool
    effect_exceeds_placebo: bool
    horizon_bands: pd.DataFrame
    placebo_audit: PlaceboAuditResult
    conformal_invalid_reason: str | None = None
    placebo_t_ci_low: float = float("nan")
    placebo_t_ci_high: float = float("nan")

    @property
    def effect_exceeds_placebo_t(self) -> bool:
        """Whether the placebo-based t interval excludes zero (``False`` when unavailable)."""
        return bool(self.placebo_t_ci_low > 0.0 or self.placebo_t_ci_high < 0.0)

    def to_dict(self) -> dict[str, Any]:
        def _opt(val: float) -> float | None:
            return None if not np.isfinite(val) else float(val)

        payload: dict[str, Any] = {
            "schema_version": 1,
            "kind": "chronos_policy_placebo_certificate",
            "freeze_at": self.freeze_at.isoformat(),
            "post_start": self.post_start.isoformat(),
            "post_end": self.post_end.isoformat(),
            "mode": self.mode,
            "alpha": float(self.alpha),
            "n_post_hours": int(self.n_post_hours),
            "obs_mean": float(self.obs_mean),
            "baseline_mean": float(self.baseline_mean),
            "mean_effect": float(self.mean_effect),
            "rel_effect_pct": _opt(self.rel_effect_pct),
            "hac": {
                "se": _opt(self.hac_se),
                "lag": int(self.hac_lag),
                "ci_low": _opt(self.hac_ci_low),
                "ci_high": _opt(self.hac_ci_high),
                "excludes_zero": bool(self.effect_exceeds_hac),
            },
            "block_bootstrap": {
                "se": _opt(self.bootstrap_se),
                "ci_low": _opt(self.bootstrap_ci_low),
                "ci_high": _opt(self.bootstrap_ci_high),
                "excludes_zero": bool(self.effect_exceeds_bootstrap),
            },
            "placebo": {
                "n_placebos": int(len(self.placebo_audit.windows)),
                "windows_non_overlapping": bool(
                    self.placebo_audit.metadata.get("windows_non_overlapping", True)
                ),
                "horizon_matched": bool(
                    abs(
                        (self.post_end - self.post_start).total_seconds() / 3600.0
                        - float(self.placebo_audit.horizon_hours)
                    )
                    <= 1e-6
                ),
                "starts_at_freeze": bool(
                    self.post_start
                    == _align_ts(self.freeze_at, pd.DatetimeIndex([self.post_start]))
                ),
                "band_halfwidth": _opt(self.placebo_band_halfwidth),
                "p_value": _opt(self.placebo_p_value),
                "exceeds_band": bool(self.effect_exceeds_placebo),
                "conformal_valid": bool(self.conformal_valid),
                "conformal_invalid_reason": self.conformal_invalid_reason,
                "conformal_ci_low": _opt(self.conformal_ci_low),
                "conformal_ci_high": _opt(self.conformal_ci_high),
                "t_ci_low": _opt(self.placebo_t_ci_low),
                "t_ci_high": _opt(self.placebo_t_ci_high),
                "t_excludes_zero": self.effect_exceeds_placebo_t,
            },
            "placebo_audit": self.placebo_audit.to_dict(),
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
        payload["certificate_hash"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
        return payload

    def to_markdown(self) -> str:
        pct = f"{self.rel_effect_pct:+.2f}%" if np.isfinite(self.rel_effect_pct) else "n/a"
        conf_str = (
            _fmt_interval(self.conformal_ci_low, self.conformal_ci_high)
            if self.conformal_valid
            else f"n/a ({self.conformal_invalid_reason})"
        )
        non_ov = bool(self.placebo_audit.metadata.get("windows_non_overlapping", True))
        band_str = (
            f"band = `±{self.placebo_band_halfwidth:.3f}` (exceeds band: `{self.effect_exceeds_placebo}`)"
            if self.conformal_valid
            else "band = `n/a` (not testable, see the split-conformal line)"
        )
        lines = [
            f"# Policy Falsification Certificate (`mode={self.mode}`)",
            "",
            f"- **Freeze cutoff**: `{self.freeze_at.isoformat()}`",
            f"- **Evaluation window**: `{self.post_start.isoformat()}` → `{self.post_end.isoformat()}` ({self.n_post_hours} hours)",
            f"- **Mean effect (`obs - baseline`)**: `{self.mean_effect:+.3f}` ({pct}; obs={self.obs_mean:.3f}, baseline={self.baseline_mean:.3f})",
            f"- **Newey-West HAC {(1 - self.alpha) * 100:.0f}% CI** (variation within the window only, lag={self.hac_lag}): `{_fmt_interval(self.hac_ci_low, self.hac_ci_high)}` (excludes 0: `{self.effect_exceeds_hac}`)",
            f"- **Moving-block bootstrap {(1 - self.alpha) * 100:.0f}% CI** (variation within the window only): `{_fmt_interval(self.bootstrap_ci_low, self.bootstrap_ci_high)}` (excludes 0: `{self.effect_exceeds_bootstrap}`)",
            f"- **Pre-intervention placebo test** (n={len(self.placebo_audit.windows)}, non_overlapping={non_ov}): two-sided p = `{self.placebo_p_value:.4f}`, {band_str}",
            f"- **Placebo t {(1 - self.alpha) * 100:.0f}% CI** (includes baseline error): `{_fmt_interval(self.placebo_t_ci_low, self.placebo_t_ci_high)}` (excludes 0: `{self.effect_exceeds_placebo_t}`)",
            f"- **Finite-sample split-conformal {(1 - self.alpha) * 100:.0f}% CI** (includes baseline error): `{conf_str}`",
        ]
        if self.mode == "level":
            lines.append(
                "- **Weather**: the baseline is the level under pooled weather, so the effect "
                "includes the weather of this window. Use `mode=factual` for an effect net of weather."
            )
        return "\n".join(lines) + "\n"

    def save(self, path: str | Path) -> Path:
        """Atomically persist the policy falsification certificate with a SHA-256 provenance sidecar."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        sidecar = Path(str(out_path) + ".provenance.json")
        meta: dict[str, Any] = {
            "kind": "chronos_policy_placebo_certificate",
            "freeze_at": self.freeze_at.isoformat(),
            "mode": self.mode,
            "n_placebos": int(len(self.placebo_audit.windows)),
            "conformal_valid": bool(self.conformal_valid),
            "certificate_hash": payload["certificate_hash"],
        }
        with manifest_output(out_path, sidecar, meta) as tmp:
            if out_path.suffix.lower() in {".md", ".markdown"}:
                tmp.write_text(self.to_markdown(), encoding="utf-8")
            else:
                tmp.write_text(
                    json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
                    encoding="utf-8",
                )
        return out_path

    def plot(
        self,
        *,
        pre_observed: pd.Series | None = None,
        title: str | None = None,
        ylabel: str | None = None,
        unit: str | None = None,
        figsize: tuple[float, float] | None = None,
        axes: Sequence[Any] | None = None,
    ) -> Any:
        """Render the two-panel policy falsification figure via :func:`plot_policy_placebo_audit`."""
        from ..viz.plotting import plot_policy_placebo_audit

        return plot_policy_placebo_audit(
            self,
            pre_observed=pre_observed,
            title=title,
            ylabel=ylabel,
            unit=unit,
            figsize=figsize,
            axes=axes,
        )


def _summarize_horizon_residuals(
    res_df: pd.DataFrame, *, horizon_hours: int, alpha: float
) -> pd.DataFrame:
    """Compute horizon-stratified residual quantiles in 24h bins up to ``horizon_hours``."""
    cols = ["lead_start", "lead_end", "n_obs", "mean_residual", "sd_residual", "q_lo", "q_hi"]
    if res_df.empty:
        return pd.DataFrame(columns=cols)
    bin_w = 24 if int(horizon_hours) >= 24 else max(1, int(horizon_hours))
    edges = list(range(0, int(horizon_hours), bin_w)) + [int(horizon_hours)]
    rows: list[dict[str, Any]] = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        sub = res_df[(res_df["lead_hour"] >= lo) & (res_df["lead_hour"] < hi)]["residual"]
        vals = pd.to_numeric(sub, errors="coerce").dropna().to_numpy(dtype=float)
        if vals.size == 0:
            rows.append(
                {
                    "lead_start": lo,
                    "lead_end": hi,
                    "n_obs": 0,
                    "mean_residual": float("nan"),
                    "sd_residual": float("nan"),
                    "q_lo": float("nan"),
                    "q_hi": float("nan"),
                }
            )
            continue
        rows.append(
            {
                "lead_start": lo,
                "lead_end": hi,
                "n_obs": int(vals.size),
                "mean_residual": float(np.mean(vals)),
                "sd_residual": float(np.std(vals, ddof=1)) if vals.size >= 2 else 0.0,
                "q_lo": float(np.quantile(vals, alpha / 2.0)),
                "q_hi": float(np.quantile(vals, 1.0 - alpha / 2.0)),
            }
        )
    return pd.DataFrame(rows, columns=cols)


def run_pre_intervention_placebo_audit(
    estimator: Any,
    df: pd.DataFrame,
    target: str,
    *,
    freeze_at: pd.Timestamp | str,
    placebo_cutoffs: Sequence[pd.Timestamp | str] | None = None,
    n_placebos: int | None = None,
    horizon_hours: int = 72,
    mode: str = "factual",
    met_features: Sequence[str] | None = None,
    design: ICNDesign | None = None,
    pool: MetPool | pd.DataFrame | None = None,
    alpha: float = 0.10,
    step_hours: int | None = None,
    seed: int = 42,
) -> PlaceboAuditResult:
    """Run rolling pre-intervention placebo freeze checks strictly inside ``t < freeze_at``.

    Parameters
    ----------
    estimator
        Chronos estimator (real or stub).
    df
        Regularly spaced ``DatetimeIndex`` DataFrame containing ``target`` and covariates.
    target
        Target pollutant column name.
    freeze_at
        True intervention cutoff timestamp. All rows ``>= freeze_at`` are discarded
        before selecting or running any placebo window, guaranteeing bit-identical
        invariance to post-intervention data.
    placebo_cutoffs
        Optional explicit sequence of pre-intervention cutoff timestamps. Each window
        ``[cutoff, cutoff + horizon_hours)`` must lie strictly before ``freeze_at``.
    n_placebos
        Optional desired number of automatically placed pre-intervention cutoffs.
    horizon_hours
        Duration of each placebo evaluation window in hours (must match the post
        horizon of interest; default ``72``).
    mode
        ``"factual"`` (default; 1 forward pass per placebo cutoff under realized
        meteorology, batched with ``cross_learning=False``) or ``"level"``
        (weather-normalised frozen baseline via :func:`normalise_in_context`).
        The effect is the observation minus that baseline, so in ``"level"`` mode it
        includes how far the window's own weather is from the pool's; use
        ``"factual"`` for an effect net of weather.
    alpha
        Nominal miscoverage level in ``(0, 1)`` (default ``0.10`` for 90% intervals).
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("df must have a DatetimeIndex")
    if target not in df.columns:
        raise KeyError(f"target {target!r} absent from frame")
    if mode not in ("factual", "level"):
        raise ValueError(f"mode must be 'factual' or 'level', got {mode!r}")
    a_val = float(alpha)
    if not np.isfinite(a_val) or not (0.0 < a_val < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}")
    h_hrs = int(horizon_hours)
    if h_hrs < 1:
        raise ValueError(f"horizon_hours must be >= 1, got {horizon_hours!r}")

    freeze_ts = _align_ts(freeze_at, df.index)
    # HARD CAUSAL BOUNDARY: discard all rows >= freeze_at before touching any data
    pre_raw = df.loc[df.index < freeze_ts].sort_index().copy()
    if pre_raw.empty:
        raise DataError(f"No pre-intervention observations before freeze_at={freeze_ts}")

    if not all(c in pre_raw.columns for c in _CALENDAR_COLS):
        pre_df = add_calendar_covariates(pre_raw)
    else:
        pre_df = pre_raw

    met = (
        list(met_features)
        if met_features is not None
        else [
            c
            for c in pre_df.columns
            if c != target and c not in _CALENDAR_COLS and pd.api.types.is_numeric_dtype(pre_df[c])
        ]
    )
    missing_met = [c for c in met if c not in pre_df.columns]
    if missing_met:
        raise KeyError(f"met_features absent from frame: {missing_met}")
    cal = [c for c in _CALENDAR_COLS if c in pre_df.columns]
    cols = [*met, *cal]

    pre_idx = pd.DatetimeIndex(pre_df.index)
    step_h = _infer_step_hours(pre_idx)
    h_steps = max(1, int(round(float(h_hrs) / step_h)))
    ctx = (
        int(design.context_length)
        if design is not None
        else int(getattr(estimator, "context_length", 168))
    )
    min_ctx = int(design.min_context) if (design is not None and design.min_context) else ctx
    gap_h = int(design.gap_h) if design is not None else 0
    log_tf = bool(design.log_transform) if design is not None else False
    min_start = min_ctx + gap_h
    min_cov = float(getattr(estimator, "min_context_coverage", 0.25))
    point_est = design.point_estimate if design is not None else "quantile_mean"
    n_pre = len(pre_df)

    # Resolve valid placebo cutoff positions strictly inside pre_df
    cutoff_positions: list[int] = []
    if placebo_cutoffs is not None:
        if not placebo_cutoffs:
            raise ValueError("placebo_cutoffs must be non-empty when provided")
        for raw_c in placebo_cutoffs:
            c_ts = _align_ts(raw_c, pre_idx)
            if c_ts + pd.Timedelta(hours=h_hrs) > freeze_ts:
                raise ValueError(
                    f"Placebo cutoff {c_ts} + {h_hrs}h exceeds freeze_at={freeze_ts}; "
                    "placebo windows must lie strictly inside the pre-intervention period."
                )
            pos = int(pre_df.index.searchsorted(c_ts, side="left"))
            if pos < min_start:
                raise ValueError(
                    f"Placebo cutoff {c_ts} has only {pos} pre-cutoff steps (< min_context+gap_h={min_start})."
                )
            if pos + h_steps > n_pre:
                raise ValueError(
                    f"Placebo cutoff {c_ts} leaves fewer than {h_steps} pre-intervention steps before freeze_at."
                )
            cutoff_positions.append(pos)
    else:
        max_start = n_pre - h_steps
        if max_start < min_start:
            raise DataError(
                f"Pre-intervention length ({n_pre} steps) cannot fit context+gap ({min_start}) + "
                f"placebo horizon ({h_steps}) before freeze_at={freeze_ts}."
            )
        if n_placebos is not None:
            k_req = int(n_placebos)
            if k_req < 1:
                raise ValueError(f"n_placebos must be >= 1, got {n_placebos!r}")
            if k_req == 1:
                cutoff_positions = [max_start]
            else:
                raw_pos = np.linspace(min_start, max_start, k_req)
                cutoff_positions = sorted({int(round(p)) for p in raw_pos})
        else:
            stride_steps = (
                max(1, int(round(float(step_hours) / step_h)))
                if step_hours is not None
                else h_steps
            )
            cands = list(range(min_start, max_start + 1, stride_steps))
            # Enough windows for a conformal interval at this alpha (19 at 0.05), and at least 12
            max_windows = max(12, _split_conformal_rank(0, a_val)[0])
            if len(cands) > max_windows:
                # Subsample evenly spaced non-overlapping/strided windows
                pick = np.linspace(0, len(cands) - 1, max_windows)
                cands = [cands[int(round(i))] for i in pick]
            cutoff_positions = sorted(set(cands))

    # Filter out windows with insufficient finite context or target observations
    active_pos: list[int] = []
    obs_all = pd.to_numeric(pre_df[target], errors="coerce").to_numpy(dtype=np.float64)
    if log_tf and bool((obs_all[np.isfinite(obs_all)] < 0.0).any()):
        raise ValueError("log_transform requires non-negative target values")
    work_all = (
        np.where(np.isfinite(obs_all), np.log1p(np.maximum(obs_all, 0.0)), np.nan)
        if log_tf
        else obs_all
    )
    for pos in cutoff_positions:
        past_end = pos - gap_h
        ctx_start = max(0, past_end - ctx)
        hist = obs_all[ctx_start:past_end]
        fut_obs = obs_all[pos : pos + h_steps]
        if (
            len(hist) > 0
            and float(np.isfinite(hist).mean()) >= min_cov
            and int(np.isfinite(fut_obs).sum()) >= max(1, h_steps // 4)
        ):
            active_pos.append(pos)

    if not active_pos:
        raise DataError(
            f"No pre-intervention placebo windows before freeze_at={freeze_ts} met context/observation coverage."
        )

    # Evaluate baselines on each pre-intervention placebo window
    preds_by_pos: dict[int, np.ndarray] = {}
    if mode == "factual":
        orig_ctx = int(getattr(estimator, "context_length", ctx))
        estimator.context_length = ctx
        try:
            items: list[tuple[np.ndarray, pd.DataFrame, pd.DataFrame]] = []
            full_h = gap_h + h_steps
            for pos in active_pos:
                past_end = pos - gap_h
                ctx_start = max(0, past_end - ctx)
                hist_f32 = work_all[ctx_start:past_end].astype(np.float32)
                past_df = pre_df.iloc[ctx_start:past_end][cols]
                fut_df = pre_df.iloc[past_end : pos + h_steps][cols]
                items.append((hist_f32, past_df, fut_df))
            # Single batched forward pass with strict causal isolation (cross_learning=False)
            q_blocks = np.asarray(
                estimator._forecast_blocks(items, cols, full_h, cross_learning=False),
                dtype=np.float64,
            )
            q_levels = np.asarray(estimator.quantile_levels, dtype=np.float64)
            if point_est == "median":
                med_idx = int(np.argmin(np.abs(q_levels - 0.5)))
                point_mat = q_blocks[:, med_idx, -h_steps:]
            else:
                point_mat = quantile_grid_mean(q_blocks, q_levels)[:, -h_steps:]
            if log_tf:
                point_mat = np.maximum(np.expm1(point_mat), 0.0)
            for idx_p, pos in enumerate(active_pos):
                preds_by_pos[pos] = np.asarray(point_mat[idx_p], dtype=np.float64)
        finally:
            estimator.context_length = orig_ctx
    else:
        # Weather-normalised frozen baseline strictly on pre_df (using pre-freeze pool only)
        if pool is not None:
            raw_pool_df = pool.df.copy() if isinstance(pool, MetPool) else pool.copy()
            if isinstance(raw_pool_df.index, pd.DatetimeIndex):
                raw_pool_df = raw_pool_df.loc[
                    raw_pool_df.index < _align_ts(freeze_ts, raw_pool_df.index)
                ].copy()
            pool_pre: MetPool = MetPool.from_frame(raw_pool_df, met)
        else:
            pool_pre = MetPool.from_frame(pre_df, met)
        n_resamp = int(design.n_resamples) if design is not None else 8
        pool_mode = design.pool if design is not None else "record_pointwise"
        agg_mode = design.aggregate if design is not None else "mean"
        clim_pol = design.climatology_empty_policy if design is not None else "fallback"
        surp_tau = float(design.surprise_tau) if design is not None else 0.0
        for j_idx, pos in enumerate(active_pos):
            cutoff_ts = pd.Timestamp(pre_df.index[pos])
            sub_df = pre_df.iloc[: pos + h_steps].copy()
            # min_context=pos on length pos+h_steps pins _iter_anchor_windows to the single exact anchor s=pos
            d_loc = ICNDesign(
                block_h=h_steps,
                stride=h_steps,
                context_length=ctx,
                min_context=pos,
                gap_h=gap_h,
                n_resamples=n_resamp,
                direction="forward",
                task_mode="pre_intervention_frozen",
                freeze_at=str(cutoff_ts),
                pool=pool_mode,
                aggregate=agg_mode,
                point_estimate=point_est,
                log_transform=log_tf,
                climatology_empty_policy=clim_pol,
                surprise_tau=surp_tau,
                seed=int(seed) + j_idx,
            )
            res_loc = normalise_in_context(
                estimator, sub_df, target, design=d_loc, met_features=met, pool=pool_pre
            )
            win_idx = pre_df.index[pos : pos + h_steps]
            preds_by_pos[pos] = res_loc.level.reindex(win_idx).to_numpy(dtype=np.float64)

    win_rows: list[dict[str, Any]] = []
    res_rows: list[dict[str, Any]] = []
    for pos in active_pos:
        win_idx = pre_df.index[pos : pos + h_steps]
        obs_w = obs_all[pos : pos + h_steps]
        base_w = preds_by_pos[pos]
        fin = np.isfinite(obs_w) & np.isfinite(base_w)
        if not bool(fin.any()):
            continue
        diff_w = obs_w[fin] - base_w[fin]
        obs_m = float(np.mean(obs_w[fin]))
        base_m = float(np.mean(base_w[fin]))
        eff_m = float(np.mean(diff_w))
        rel_pct = float(100.0 * eff_m / base_m) if abs(base_m) > 1e-9 else float("nan")
        win_rows.append(
            {
                "cutoff": pd.Timestamp(win_idx[0]),
                "window_end": pd.Timestamp(win_idx[-1]) + pd.Timedelta(hours=step_h),
                "n_hours": int(fin.sum()),
                "obs_mean": obs_m,
                "baseline_mean": base_m,
                "mean_effect": eff_m,
                "rel_effect_pct": rel_pct,
                "abs_effect": abs(eff_m),
                "rmse": float(np.sqrt(np.mean(diff_w * diff_w))),
            }
        )
        for step_i in range(len(win_idx)):
            if bool(fin[step_i]):
                res_rows.append(
                    {
                        "cutoff": pd.Timestamp(win_idx[0]),
                        "timestamp": pd.Timestamp(win_idx[step_i]),
                        "lead_hour": float(step_i * step_h),
                        "observed": float(obs_w[step_i]),
                        "baseline": float(base_w[step_i]),
                        "residual": float(obs_w[step_i] - base_w[step_i]),
                    }
                )

    if not win_rows:
        raise DataError(
            "All pre-intervention placebo windows produced non-finite baseline estimates."
        )

    windows_df = pd.DataFrame(win_rows)
    res_hour_df = pd.DataFrame(res_rows)
    horizon_res_df = _summarize_horizon_residuals(res_hour_df, horizon_hours=h_hrs, alpha=a_val)

    effects = windows_df["mean_effect"].to_numpy(dtype=np.float64)
    abs_effects = np.abs(effects)
    n_p = len(effects)
    sorted_cutoffs = sorted(windows_df["cutoff"].tolist())
    sorted_ends = [
        pd.Timestamp(r["window_end"]) for _, r in windows_df.sort_values("cutoff").iterrows()
    ]
    non_overlapping = all(
        sorted_cutoffs[i + 1] >= sorted_ends[i] for i in range(len(sorted_cutoffs) - 1)
    )

    min_for_conf, rank_k, _ = _split_conformal_rank(n_p, a_val)
    conformal_reason = _conformal_invalid_reason(n_p, a_val, non_overlapping=non_overlapping)
    conformal_valid = conformal_reason is None
    conformal_radius = float(np.sort(abs_effects)[rank_k - 1]) if conformal_valid else float("nan")

    rel_abs = pd.to_numeric(windows_df["rel_effect_pct"], errors="coerce").abs().dropna()
    return PlaceboAuditResult(
        freeze_at=freeze_ts,
        mode=mode,
        horizon_hours=h_hrs,
        alpha=a_val,
        windows=windows_df,
        horizon_residuals=horizon_res_df,
        residuals_by_hour=res_hour_df,
        conformal_valid=conformal_valid,
        conformal_invalid_reason=conformal_reason,
        min_placebos_for_conformal=min_for_conf,
        conformal_radius=conformal_radius,
        placebo_mean_effect=float(np.mean(effects)),
        placebo_sd_effect=float(np.std(effects, ddof=1)) if n_p >= 2 else 0.0,
        placebo_abs_q=float(np.quantile(abs_effects, 1.0 - a_val)),
        placebo_mean_abs_pct=float(rel_abs.mean()) if len(rel_abs) > 0 else float("nan"),
        metadata={
            "target": target,
            "met_features": list(met),
            "context_length": ctx,
            "gap_h": gap_h,
            "log_transform": log_tf,
            "point_estimate": point_est,
            "n_pre_rows": n_pre,
            "windows_non_overlapping": bool(non_overlapping),
            "seed": int(seed),
        },
    )


def frozen_policy_effect_interval(
    res_frozen: ICNResult,
    placebo_audit: PlaceboAuditResult,
    *,
    post_start: pd.Timestamp | str | None = None,
    post_end: pd.Timestamp | str | None = None,
    mode: str | None = None,
    alpha: float | None = None,
    block_hours: int = 24,
    n_boot: int = 500,
    seed: int = 42,
) -> PolicyEffectSummary:
    """Compute post-intervention policy effect with HAC, moving-block bootstrap, and placebo intervals."""
    if res_frozen.observed is None:
        raise ValueError("res_frozen must carry an `observed` series")
    eff_mode = placebo_audit.mode if mode is None else str(mode)
    if eff_mode not in ("factual", "level"):
        raise ValueError(f"mode must be 'factual' or 'level', got {eff_mode!r}")
    if eff_mode != placebo_audit.mode:
        raise ValueError(
            f"mode={eff_mode!r} does not match placebo_audit.mode={placebo_audit.mode!r}; "
            "compare post-intervention effects against a placebo audit run in the same mode."
        )
    a_val = placebo_audit.alpha if alpha is None else float(alpha)
    if not np.isfinite(a_val) or not (0.0 < a_val < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}")
    if int(block_hours) < 1:
        raise ValueError(f"block_hours must be >= 1, got {block_hours!r}")
    if int(n_boot) < 10:
        raise ValueError(f"n_boot must be >= 10, got {n_boot!r}")

    diags = getattr(res_frozen, "diagnostics", None) or {}
    if "task_mode" in diags and diags["task_mode"] != "pre_intervention_frozen":
        raise ValueError(
            "frozen_policy_effect_interval requires an ICNResult run with "
            f"task_mode='pre_intervention_frozen', got {diags['task_mode']!r}"
        )

    obs_s = res_frozen.observed
    base_s = res_frozen.factual if eff_mode == "factual" else res_frozen.level
    if base_s is None:
        raise ValueError(f"res_frozen has no {eff_mode!r} series")
    idx = pd.DatetimeIndex(obs_s.index)
    freeze_aligned = _align_ts(placebo_audit.freeze_at, idx)
    if diags.get("freeze_at") is not None:
        res_freeze = _align_ts(diags["freeze_at"], idx)
        if res_freeze != freeze_aligned:
            raise ValueError(
                f"res_frozen freeze_at ({res_freeze}) does not match "
                f"placebo_audit.freeze_at ({freeze_aligned})"
            )
    p_start = _align_ts(post_start, idx) if post_start is not None else freeze_aligned
    if p_start < freeze_aligned:
        raise ValueError(
            f"post_start ({p_start}) cannot precede freeze_at ({freeze_aligned}); "
            "post-intervention policy evaluation must start at or after freeze_at."
        )
    if post_end is not None:
        p_end = _align_ts(post_end, idx)
    else:
        p_end = p_start + pd.Timedelta(hours=int(placebo_audit.horizon_hours))
    if p_end <= p_start:
        raise ValueError(f"post_end ({p_end}) must be strictly after post_start ({p_start})")

    mask = (idx >= p_start) & (idx < p_end)
    win_idx = idx[mask]
    if len(win_idx) == 0:
        raise DataError(f"No timestamps found in post window [{p_start}, {p_end})")

    obs_arr = pd.to_numeric(obs_s.reindex(win_idx), errors="coerce").to_numpy(dtype=np.float64)
    base_arr = pd.to_numeric(base_s.reindex(win_idx), errors="coerce").to_numpy(dtype=np.float64)
    fin = np.isfinite(obs_arr) & np.isfinite(base_arr)
    if int(fin.sum()) < 2:
        raise DataError(
            f"Fewer than 2 finite post-intervention observations in [{p_start}, {p_end})"
        )

    eff_arr = obs_arr[fin] - base_arr[fin]
    obs_m = float(np.mean(obs_arr[fin]))
    base_m = float(np.mean(base_arr[fin]))
    mean_eff = float(np.mean(eff_arr))
    rel_pct = float(100.0 * mean_eff / base_m) if abs(base_m) > 1e-9 else float("nan")

    # Convert block_hours into data steps so both HAC max_lag and block-bootstrap respect cadence
    step_h = _infer_step_hours(win_idx)
    blk_steps = max(1, int(round(float(block_hours) / step_h)))

    # 1. Newey-West HAC SE & CI
    hac_se, hac_lag = _newey_west_se(eff_arr, max_lag=blk_steps)
    z_crit = _norm_ppf(1.0 - a_val / 2.0)
    hac_lo = float(mean_eff - z_crit * hac_se) if np.isfinite(hac_se) else float("nan")
    hac_hi = float(mean_eff + z_crit * hac_se) if np.isfinite(hac_se) else float("nan")

    # 2. Moving-block bootstrap SE & CI
    boot_se, boot_lo, boot_hi = _moving_block_bootstrap_mean(
        eff_arr, block_len=blk_steps, n_boot=int(n_boot), alpha=a_val, seed=int(seed)
    )

    # 3. Exact finite-sample two-sided placebo p-value & band
    p_effects = np.abs(placebo_audit.windows["mean_effect"].to_numpy(dtype=np.float64))
    n_p = len(p_effects)
    placebo_p = float((1 + int(np.sum(p_effects >= abs(mean_eff)))) / float(1 + n_p))
    # Recompute conformal validity/radius cleanly if caller passed a different alpha
    _, rank_k, _ = _split_conformal_rank(n_p, a_val)
    conf_reason = _conformal_invalid_reason(
        n_p,
        a_val,
        non_overlapping=bool(placebo_audit.metadata.get("windows_non_overlapping", True)),
    )
    # The placebo scores are means over leads [0, horizon): only the same leads are exchangeable
    post_hours = (p_end - p_start).total_seconds() / 3600.0
    comparable = (
        bool(placebo_audit.metadata.get("windows_non_overlapping", True))
        and abs(post_hours - float(placebo_audit.horizon_hours)) <= 1e-6
        and p_start == freeze_aligned
    )
    t_half = _placebo_t_halfwidth(p_effects, a_val) if comparable else float("nan")
    if conf_reason is None and abs(post_hours - float(placebo_audit.horizon_hours)) > 1e-6:
        conf_reason = (
            f"horizon_mismatch (post window is {post_hours:g} h, "
            f"placebo windows are {placebo_audit.horizon_hours} h)"
        )
    if conf_reason is None and p_start != freeze_aligned:
        offset_h = (p_start - freeze_aligned).total_seconds() / 3600.0
        conf_reason = (
            f"lead_mismatch (post window starts {offset_h:g} h after the freeze, "
            "placebo windows start at their cutoff)"
        )
    conf_valid = conf_reason is None
    if conf_valid:
        conf_rad = float(np.sort(p_effects)[rank_k - 1])
        conf_lo = float(mean_eff - conf_rad)
        conf_hi = float(mean_eff + conf_rad)
    else:
        conf_lo = float("nan")
        conf_hi = float("nan")
    # The band is the critical value of the rank test: |effect| > band exactly when p <= alpha
    placebo_bw = conf_rad if conf_valid else float("nan")

    # 4. Horizon-stratified pointwise prediction band (no silent extrapolation past placebo horizon)
    # Lead counts from the freeze, as in the placebo windows, also when post_start is later
    lead_hrs = (win_idx - freeze_aligned).total_seconds().to_numpy(dtype=np.float64) / 3600.0
    h_tbl = placebo_audit.horizon_residuals
    pw_lo = np.full(len(win_idx), np.nan, dtype=np.float64)
    pw_hi = np.full(len(win_idx), np.nan, dtype=np.float64)
    if not h_tbl.empty:
        for i_h, lh in enumerate(lead_hrs):
            match = h_tbl[(h_tbl["lead_start"] <= lh) & (lh < h_tbl["lead_end"])]
            if match.empty:
                continue
            row = match.iloc[0]
            if np.isfinite(base_arr[i_h]) and np.isfinite(row["q_lo"]) and np.isfinite(row["q_hi"]):
                pw_lo[i_h] = float(base_arr[i_h] + float(row["q_lo"]))
                pw_hi[i_h] = float(base_arr[i_h] + float(row["q_hi"]))

    horizon_bands = pd.DataFrame(
        {
            "lead_hour": lead_hrs,
            "observed": obs_arr,
            "baseline": base_arr,
            "effect": obs_arr - base_arr,
            "pointwise_low": pw_lo,
            "pointwise_high": pw_hi,
        },
        index=win_idx,
    )

    exceeds_hac = bool(
        np.isfinite(hac_lo) and np.isfinite(hac_hi) and (hac_lo > 0.0 or hac_hi < 0.0)
    )
    exceeds_boot = bool(
        np.isfinite(boot_lo) and np.isfinite(boot_hi) and (boot_lo > 0.0 or boot_hi < 0.0)
    )
    exceeds_placebo = bool(conf_valid and abs(mean_eff) > placebo_bw)

    return PolicyEffectSummary(
        freeze_at=placebo_audit.freeze_at,
        post_start=p_start,
        post_end=p_end,
        mode=eff_mode,
        alpha=a_val,
        n_post_hours=int(fin.sum()),
        obs_mean=obs_m,
        baseline_mean=base_m,
        mean_effect=mean_eff,
        rel_effect_pct=rel_pct,
        hac_se=hac_se,
        hac_lag=hac_lag,
        hac_ci_low=hac_lo,
        hac_ci_high=hac_hi,
        bootstrap_se=boot_se,
        bootstrap_ci_low=boot_lo,
        bootstrap_ci_high=boot_hi,
        placebo_band_halfwidth=placebo_bw,
        placebo_p_value=placebo_p,
        conformal_valid=conf_valid,
        conformal_ci_low=conf_lo,
        conformal_ci_high=conf_hi,
        effect_exceeds_hac=exceeds_hac,
        effect_exceeds_bootstrap=exceeds_boot,
        effect_exceeds_placebo=exceeds_placebo,
        horizon_bands=horizon_bands,
        placebo_audit=placebo_audit,
        conformal_invalid_reason=conf_reason,
        placebo_t_ci_low=mean_eff - t_half,
        placebo_t_ci_high=mean_eff + t_half,
    )
