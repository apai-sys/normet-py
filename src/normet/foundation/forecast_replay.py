"""Operational vintage-aware forecast replay, native aggregate scoring, and benchmark harness.

Implements PR 2 operational replay primitives for next-day pollutant peak / mean forecasting:

* Explicit weather provenance tagging (``era5_reanalysis``, ``historical_obs``,
  ``operational_forecast``, etc.) so post-hoc reanalysis is never conflated with
  operational NWP forecast archives.
* Strictly causal vintage filtering (:class:`VintageForecastTable`) recording
  ``issue_time``, ``available_time``, ``valid_time``, ``lead_hours``, and
  ``member``; only vintages with ``available_time <= origin`` are ever visible.
* Proper probabilistic scoring: Winkler interval score, quantile-derived
  exceedance probabilities and Brier score, stratified reporting by site,
  season, lead time, and pollution level, plus wall-clock latency and peak
  memory tracking.
* Independent historical holdout split-conformal calibration for aggregate targets
  with zero leakage from test windows.
* Common-sample benchmark harness (:func:`evaluate_aggregate_forecast`) across
  history lengths (7, 14, 30, 90, 365 days), leave-site-out, and walk-forward
  yearly splits against persistence, hourly-proxy, lagged-tree, long-history-tree,
  and direct-aggregate-tree baselines.
"""

from __future__ import annotations

import sys
import time
import tracemalloc
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..analysis.verification import crps_from_quantiles, interval_score, pinball_loss
from ..core.exceptions import DataError
from ._quantile_math import mixture_quantiles
from .calibration import (
    QuantileCalibration,
    _conformal_threshold,
    _one_sided_threshold,
    _round_q,
    _uncertifiable,
)

__all__ = [
    "AGGREGATE_BASELINES",
    "AGGREGATE_TARGETS",
    "DEFAULT_HISTORY_DAYS",
    "POSTHOC_WEATHER_SOURCES",
    "WEATHER_SOURCES",
    "ResolvedVintageWindow",
    "VintageForecastTable",
    "brier_score",
    "build_vintage_table_from_frame",
    "evaluate_aggregate_forecast",
    "exceedance_probabilities",
    "exceedance_probability",
    "fit_aggregate_conformal_calibration",
    "format_threshold_tag",
    "is_posthoc_weather",
    "measure_resources",
    "normalize_weather_source",
    "pollution_level_strata",
    "season_from_timestamps",
    "stratified_forecast_metrics",
    "validate_aggregate_target",
]

AGGREGATE_TARGETS: tuple[str, ...] = ("max", "mean")
WEATHER_SOURCES: tuple[str, ...] = (
    "era5_reanalysis",
    "historical_obs",
    "operational_forecast",
    "climatology",
    "synthetic",
    "unknown",
)
POSTHOC_WEATHER_SOURCES: frozenset[str] = frozenset({"era5_reanalysis", "historical_obs"})
DEFAULT_HISTORY_DAYS: tuple[int, ...] = (7, 14, 30, 90, 365)
AGGREGATE_BASELINES: tuple[str, ...] = (
    "persistence",
    "hourly_proxy",
    "tree_lagged",
    "tree_long_history",
    "tree_direct_aggregate",
)
_BASELINE_Q_LEVELS = np.asarray([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95], dtype=float)
_CALENDAR_COLS: tuple[str, ...] = (
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
)
_RESERVED_VINTAGE_COLS = frozenset(
    {
        "issue_time",
        "available_time",
        "valid_time",
        "lead_hours",
        "member",
        "weather_source",
        "site",
        "lat",
        "lon",
    }
)


def validate_aggregate_target(
    target_aggregation: str, *, require_complete_window: bool = True
) -> str:
    """Validate v1 aggregate forecast target (complete-window ``'max'`` or ``'mean'`` only)."""
    if not require_complete_window:
        raise ValueError(
            "Incomplete-window aggregate forecasting is not supported in v1; "
            "require_complete_window must be True."
        )
    agg = str(target_aggregation).strip().lower()
    if agg not in AGGREGATE_TARGETS:
        opts = ", ".join(repr(x) for x in AGGREGATE_TARGETS)
        raise ValueError(
            f"Unsupported target_aggregation {target_aggregation!r}; "
            f"v1 supports only complete-window ({opts})."
        )
    return agg


def normalize_weather_source(weather_source: str | None) -> str:
    """Validate and canonicalize weather covariate provenance tag."""
    if weather_source is None:
        return "unknown"
    val = str(weather_source).strip().lower()
    if val not in WEATHER_SOURCES:
        opts = ", ".join(repr(x) for x in WEATHER_SOURCES)
        raise ValueError(f"weather_source must be one of ({opts}), got {weather_source!r}")
    return val


def is_posthoc_weather(weather_source: str) -> bool:
    """True when ``weather_source`` reflects post-hoc reanalysis or historical observations."""
    return normalize_weather_source(weather_source) in POSTHOC_WEATHER_SOURCES


def format_threshold_tag(threshold: float) -> str:
    """Column-safe tag for an exceedance threshold (e.g., ``40.0 -> '40'``, ``12.5 -> '12p5'``)."""
    val = float(threshold)
    if not np.isfinite(val):
        raise ValueError(f"threshold must be finite, got {threshold!r}")
    txt = f"{val:g}"
    return txt.replace("-", "m").replace(".", "p")


def _rss_mb() -> float:
    """Current process peak RSS in MiB (macOS reports bytes, Linux reports KiB).

    NaN on Windows, whose Python has no ``resource`` module.
    """
    try:
        import resource
    except ImportError:
        return float("nan")
    ru = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return ru / (1024.0 * 1024.0) if sys.platform == "darwin" else ru / 1024.0


@contextmanager
def measure_resources(*, trace_memory: bool = True) -> Iterator[dict[str, float]]:
    """Measure wall-clock latency (seconds) and peak Python/process memory (MiB).

    Tracing Python allocations slows allocation-heavy code by up to about 2x, and that time is in
    ``latency_s``. Pass ``trace_memory=False`` for an undisturbed latency; ``peak_tracemalloc_mb``
    is then NaN.
    """
    stats: dict[str, float] = {}
    cur0 = 0
    was_tracing = tracemalloc.is_tracing()
    if not trace_memory:
        pass
    elif not was_tracing:
        tracemalloc.start()
    else:
        cur0, _ = tracemalloc.get_traced_memory()
    rss0 = _rss_mb()
    t0 = time.perf_counter()
    try:
        yield stats
    finally:
        elapsed = time.perf_counter() - t0
        rss1 = _rss_mb()
        if not trace_memory:
            peak_tm_mb = float("nan")
        elif not was_tracing:
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peak_tm_mb = peak_bytes / (1024.0 * 1024.0)
        else:
            cur1, peak1 = tracemalloc.get_traced_memory()
            peak_tm_mb = max(0.0, max(cur1, peak1) - cur0) / (1024.0 * 1024.0)
        stats["latency_s"] = float(elapsed)
        stats["peak_tracemalloc_mb"] = float(peak_tm_mb)
        stats["peak_rss_mb"] = float(rss1)
        stats["rss_delta_mb"] = float(np.maximum(0.0, rss1 - rss0))


def _check_tz_compatible(
    a: pd.DatetimeIndex | pd.Timestamp, b: pd.DatetimeIndex | pd.Timestamp
) -> None:
    tz_a = getattr(a, "tz", None)
    tz_b = getattr(b, "tz", None)
    if (tz_a is None) != (tz_b is None):
        raise ValueError(
            f"Timezone mismatch between forecast frame ({tz_a}) and vintage table ({tz_b}); "
            "align both to UTC or both to timezone-naive timestamps."
        )


def _to_ns(ts: pd.Timestamp | pd.DatetimeIndex | pd.Series) -> Any:
    """Convert Timestamp or DatetimeIndex/Series to int64 nanoseconds consistently across pandas versions."""
    if isinstance(ts, pd.Timestamp):
        return int(ts.as_unit("ns").value)
    idx = pd.DatetimeIndex(ts)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return np.asarray(idx.to_numpy("datetime64[ns]").astype("int64"), dtype=np.int64)


@dataclass(frozen=True)
class ResolvedVintageWindow:
    """Causally resolved forecast weather window for one forecast origin."""

    origin: pd.Timestamp
    valid_times: pd.DatetimeIndex
    members: tuple[Any, ...]
    member_frames: dict[Any, pd.DataFrame]
    weather_source: str
    met_issue_time: pd.Timestamp | None
    met_available_time: pd.Timestamp | None
    met_lead_min_hours: float
    met_lead_max_hours: float
    n_incomplete_members_dropped: int = 0
    covariate_columns: tuple[str, ...] = ()


class VintageForecastTable:
    """Release-time-aware weather forecast table enforcing ``available_time <= origin``.

    Required columns:

    * ``issue_time``: NWP cycle initialization / issue timestamp.
    * ``available_time``: Actual arrival / availability timestamp (must be ``>= issue_time``).
    * ``valid_time``: Target valid timestamp (must be ``>= issue_time``).

    Optional standard columns:

    * ``lead_hours``: Forecast lead time in hours ``(valid_time - issue_time) / 1h``.
      Validated against ``valid_time - issue_time`` when present; computed if omitted.
    * ``member``: Ensemble member identifier (defaults to ``"det"``).
    * ``weather_source``: Provenance tag (``"operational_forecast"``, ``"era5_reanalysis"``,
      ``"historical_obs"``, etc.).

    All remaining columns are treated as meteorological covariate values.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        *,
        weather_source: str | None = None,
        site: str | None = None,
        lead_tolerance_hours: float = 1e-3,
    ) -> None:
        if not isinstance(df, pd.DataFrame) or df.empty:
            raise ValueError("vintage_df must be a non-empty DataFrame")
        missing = [c for c in ("issue_time", "available_time", "valid_time") if c not in df.columns]
        if missing:
            raise KeyError(f"vintage_df missing required timestamp column(s): {missing}")

        work = df.copy()
        if "site" in work.columns:
            if site is not None:
                work = work[work["site"].astype(str) == str(site)].copy()
                if work.empty:
                    raise ValueError(f"vintage_df has no rows matching site={site!r}")
            else:
                uniq_sites = [str(s) for s in work["site"].dropna().unique()]
                if len(uniq_sites) > 1:
                    raise ValueError(
                        f"vintage_df contains multiple sites ({uniq_sites[:5]}); "
                        "pass site=... to VintageForecastTable or filter to a single site."
                    )
        for col in ("issue_time", "available_time", "valid_time"):
            work[col] = pd.to_datetime(work[col])
            if work[col].isna().any():
                raise ValueError(f"vintage_df column {col!r} contains NaT/missing timestamps")

        issue_idx = pd.DatetimeIndex(work["issue_time"])
        avail_idx = pd.DatetimeIndex(work["available_time"])
        valid_idx = pd.DatetimeIndex(work["valid_time"])

        # Validate timezone consistency across the three timestamp columns
        _check_tz_compatible(issue_idx, avail_idx)
        _check_tz_compatible(issue_idx, valid_idx)

        bad_avail = avail_idx < issue_idx
        if bool(np.any(bad_avail)):
            n_bad = int(np.sum(bad_avail))
            raise ValueError(
                f"vintage_df has {n_bad} row(s) with available_time < issue_time; "
                "a forecast cannot arrive before it was issued."
            )

        computed_lead = np.asarray((valid_idx - issue_idx).total_seconds(), dtype=float) / 3600.0
        bad_lead = computed_lead < -float(lead_tolerance_hours)
        if bool(np.any(bad_lead)):
            n_bad = int(np.sum(bad_lead))
            raise ValueError(
                f"vintage_df has {n_bad} row(s) with valid_time < issue_time (negative lead_hours)."
            )
        if "lead_hours" in work.columns:
            given_lead = pd.to_numeric(work["lead_hours"], errors="coerce")
            if bool(given_lead.isna().any()):
                raise ValueError("vintage_df column 'lead_hours' contains non-finite values")
            max_diff = float(np.max(np.abs(given_lead.to_numpy(dtype=float) - computed_lead)))
            if max_diff > float(lead_tolerance_hours):
                raise ValueError(
                    f"vintage_df 'lead_hours' disagrees with (valid_time - issue_time) by up to {max_diff:.4f} h"
                )
            work["lead_hours"] = given_lead.astype(float)
        else:
            work["lead_hours"] = computed_lead

        if "member" not in work.columns:
            work["member"] = "det"
        elif work["member"].isna().any():
            raise ValueError("vintage_df column 'member' contains missing values")

        explicit_src = (
            normalize_weather_source(weather_source) if weather_source is not None else None
        )
        if "weather_source" in work.columns:
            norm_vals = [normalize_weather_source(v) for v in work["weather_source"].unique()]
            work["weather_source"] = work["weather_source"].map(normalize_weather_source)
            if explicit_src is not None and explicit_src != "unknown":
                disagree = [v for v in norm_vals if v != explicit_src]
                if disagree:
                    raise ValueError(
                        f"vintage_df weather_source column values {disagree!r} conflict with "
                        f"explicit weather_source={explicit_src!r}"
                    )
            table_source = norm_vals[0] if len(norm_vals) == 1 else "mixed"
        else:
            table_source = explicit_src if explicit_src is not None else "unknown"
            work["weather_source"] = table_source

        cov_cols = tuple(c for c in work.columns if c not in _RESERVED_VINTAGE_COLS)
        if not cov_cols:
            raise ValueError("vintage_df must contain at least one meteorological covariate column")

        # Sort by available_time ascending so causal slicing available_time <= origin is O(log N)
        work = work.sort_values(
            ["available_time", "issue_time", "valid_time"], kind="mergesort"
        ).reset_index(drop=True)

        self.df: pd.DataFrame = work
        self.weather_source: str = table_source
        self.covariate_columns: tuple[str, ...] = cov_cols
        self._tz: Any = pd.DatetimeIndex(work["valid_time"]).tz
        self._avail_ns: np.ndarray = _to_ns(work["available_time"])
        self._valid_ns: np.ndarray = _to_ns(work["valid_time"])

    @classmethod
    def coerce(
        cls,
        vintage: VintageForecastTable | pd.DataFrame,
        *,
        weather_source: str | None = None,
        site: str | None = None,
    ) -> VintageForecastTable:
        if isinstance(vintage, VintageForecastTable):
            if (
                weather_source is not None
                and normalize_weather_source(weather_source) != "unknown"
                and vintage.weather_source != "unknown"
                and vintage.weather_source != normalize_weather_source(weather_source)
            ):
                raise ValueError(
                    f"VintageForecastTable has weather_source={vintage.weather_source!r}, "
                    f"conflicting with requested weather_source={weather_source!r}"
                )
            return vintage
        return cls(vintage, weather_source=weather_source, site=site)

    def resolve_window(
        self,
        origin: pd.Timestamp | str,
        valid_times: pd.DatetimeIndex | pd.Index,
        covariates: Sequence[str] | None = None,
        *,
        require_complete_window: bool = True,
        strict: bool = False,
        require_all_non_calendar: bool = False,
    ) -> ResolvedVintageWindow | None:
        """Select the latest vintage available by ``origin`` (``available_time <= origin``).

        Never inspects any row with ``available_time > origin``. Returns one
        complete DataFrame per ensemble member covering ``valid_times``.
        """
        origin_ts = pd.Timestamp(origin)
        v_idx = pd.DatetimeIndex(valid_times)
        if len(v_idx) == 0:
            raise ValueError("valid_times must be non-empty")
        _check_tz_compatible(v_idx, pd.DatetimeIndex([origin_ts]))
        if (self._tz is None) != (v_idx.tz is None):
            raise ValueError(
                f"Timezone mismatch between valid_times ({v_idx.tz}) and vintage table ({self._tz})."
            )

        if covariates is not None and require_all_non_calendar:
            missing_non_cal = [
                c for c in covariates if c not in _CALENDAR_COLS and c not in self.covariate_columns
            ]
            if missing_non_cal:
                raise KeyError(
                    f"Known-future covariate(s) {missing_non_cal} are absent from vintage_df "
                    f"(available: {list(self.covariate_columns)}); supply them in vintage_df "
                    "or pass them via past_only_covariates to avoid post-hoc weather leakage."
                )

        req_covs = (
            tuple(c for c in covariates if c in self.covariate_columns)
            if covariates is not None
            else self.covariate_columns
        )
        if not req_covs:
            return ResolvedVintageWindow(
                origin=origin_ts,
                valid_times=v_idx,
                members=("det",),
                member_frames={"det": pd.DataFrame(index=v_idx)},
                weather_source=self.weather_source,
                met_issue_time=None,
                met_available_time=None,
                met_lead_min_hours=float("nan"),
                met_lead_max_hours=float("nan"),
                covariate_columns=(),
            )

        origin_ns = _to_ns(
            origin_ts.tz_convert("UTC").tz_localize(None) if origin_ts.tz is not None else origin_ts
        )
        cutoff = int(np.searchsorted(self._avail_ns, origin_ns, side="right"))
        if cutoff == 0:
            if strict:
                raise ValueError(
                    f"No weather forecast vintage arrived by origin {origin_ts} "
                    f"(earliest available_time is {self.df['available_time'].iloc[0]})."
                )
            return None

        v_ns = _to_ns(v_idx)
        v_min, v_max = int(v_ns.min()), int(v_ns.max())
        avail_valid_ns = self._valid_ns[:cutoff]
        in_span = (avail_valid_ns >= v_min) & (avail_valid_ns <= v_max)
        if not bool(in_span.any()):
            if strict:
                raise ValueError(
                    f"No weather forecast vintage available by {origin_ts} covers [{v_idx[0]}, {v_idx[-1]}]."
                )
            return None

        cand_idx = np.flatnonzero(in_span)
        matched = np.isin(avail_valid_ns[cand_idx], v_ns)
        if not bool(matched.any()):
            if strict:
                raise ValueError(
                    f"No weather forecast vintage available by {origin_ts} matches requested valid_times."
                )
            return None

        sub = self.df.iloc[cand_idx[matched]].copy()
        if require_complete_window:
            # A step the newest vintage leaves blank falls back to the newest one that has it
            usable = sub[list(req_covs)].notna().all(axis=1).to_numpy()
            for col in req_covs:
                if pd.api.types.is_numeric_dtype(sub[col]):
                    usable &= np.isfinite(sub[col].to_numpy(dtype=float, na_value=np.nan))
            # A member with no usable row stays, so that it is counted as dropped
            has_usable = set(sub.loc[usable, "member"])
            sub = sub[usable | ~sub["member"].isin(has_usable).to_numpy()]
        # Latest forecast issue_time wins, tie-broken by latest available_time (all <= origin)
        sub = sub.sort_values(["issue_time", "available_time"], kind="mergesort")
        latest = sub.drop_duplicates(subset=["member", "valid_time"], keep="last")

        member_frames: dict[Any, pd.DataFrame] = {}
        used_parts: list[pd.DataFrame] = []
        n_dropped = 0

        for member_id, grp in latest.groupby("member", sort=True):
            reindexed = grp.set_index("valid_time").reindex(v_idx)
            cov_block = reindexed[list(req_covs)]
            if require_complete_window:
                complete = len(cov_block) == len(v_idx)
                if complete:
                    for col in req_covs:
                        s = cov_block[col]
                        if pd.api.types.is_numeric_dtype(s):
                            if not bool(np.isfinite(s.to_numpy(dtype=float)).all()):
                                complete = False
                                break
                        elif bool(s.isna().any()):
                            complete = False
                            break
                if not complete:
                    n_dropped += 1
                    continue
            member_frames[member_id] = cov_block
            used_parts.append(reindexed.dropna(subset=["issue_time"]))

        if not member_frames:
            if strict:
                raise ValueError(
                    f"No complete weather forecast vintage available by {origin_ts} covers all "
                    f"{len(v_idx)} step(s) [{v_idx[0]} .. {v_idx[-1]}] for covariates {list(req_covs)}."
                )
            return None

        used_all = pd.concat(used_parts, ignore_index=True)
        sources = sorted(set(str(s) for s in used_all["weather_source"].dropna().unique()))
        resolved_source = (
            sources[0] if len(sources) == 1 else (self.weather_source if not sources else "mixed")
        )
        return ResolvedVintageWindow(
            origin=origin_ts,
            valid_times=v_idx,
            members=tuple(member_frames.keys()),
            member_frames=member_frames,
            weather_source=resolved_source,
            met_issue_time=pd.Timestamp(used_all["issue_time"].max()),
            met_available_time=pd.Timestamp(used_all["available_time"].max()),
            met_lead_min_hours=float(used_all["lead_hours"].min()),
            met_lead_max_hours=float(used_all["lead_hours"].max()),
            n_incomplete_members_dropped=n_dropped,
            covariate_columns=req_covs,
        )


def build_vintage_table_from_frame(
    df: pd.DataFrame,
    covariates: Sequence[str],
    *,
    issue_times: Sequence[pd.Timestamp | str],
    horizon: int = 24,
    lead_offset_hours: int = 0,
    weather_source: str = "era5_reanalysis",
    arrival_delay_hours: float = 0.0,
    member: Any = "det",
) -> VintageForecastTable:
    """Build an explicitly tagged :class:`VintageForecastTable` from a regular DataFrame.

    Useful for replaying ERA5 reanalysis or historical observations under the
    exact same vintage schema as operational forecasts, while keeping
    ``weather_source`` explicitly labeled (never silently mistaken for an
    operational NWP archive).
    """
    src = normalize_weather_source(weather_source)
    if arrival_delay_hours < 0.0:
        raise ValueError(f"arrival_delay_hours must be >= 0, got {arrival_delay_hours}")
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if lead_offset_hours < 0:
        raise ValueError(f"lead_offset_hours must be >= 0, got {lead_offset_hours}")
    cov_list = list(dict.fromkeys(covariates))
    missing = [c for c in cov_list if c not in df.columns]
    if missing:
        raise KeyError(f"covariate column(s) absent from frame: {missing}")

    delay = pd.Timedelta(hours=float(arrival_delay_hours))
    total_steps = int(lead_offset_hours) + int(horizon)
    blocks: list[pd.DataFrame] = []
    for raw_origin in issue_times:
        origin = pd.Timestamp(raw_origin)
        window = df.loc[df.index >= origin].iloc[:total_steps]
        if len(window) < total_steps:
            continue
        part = window[cov_list].copy()
        part.insert(0, "valid_time", window.index)
        part.insert(0, "available_time", origin + delay)
        part.insert(0, "issue_time", origin)
        part["lead_hours"] = (pd.DatetimeIndex(window.index) - origin).total_seconds() / 3600.0
        part["member"] = member
        part["weather_source"] = src
        blocks.append(part.reset_index(drop=True))
    if not blocks:
        raise ValueError(
            "No complete windows matched issue_times in build_vintage_table_from_frame"
        )
    return VintageForecastTable(pd.concat(blocks, ignore_index=True), weather_source=src)


# ---------------------------------------------------------------------------
# Probabilistic exceedance & stratified verification metrics
# ---------------------------------------------------------------------------


def exceedance_probability(
    q_vals: Sequence[float] | np.ndarray,
    q_levels: Sequence[float] | np.ndarray,
    threshold: float,
) -> float:
    """Compute ``P(Y >= threshold)`` from a quantile distribution with exponential tails.

    Uses piecewise-linear CDF inversion between knots and matches the exponential
    outer-tail model of :mod:`normet.foundation._quantile_math`.
    """
    qv: np.ndarray = np.asarray(q_vals, dtype=float).ravel()
    ql: np.ndarray = np.asarray(q_levels, dtype=float).ravel()
    tau = float(threshold)
    if qv.size != ql.size or qv.size == 0:
        raise ValueError("q_vals and q_levels must be non-empty arrays of equal length")
    if not (np.isfinite(tau) and np.all(np.isfinite(qv)) and np.all(np.isfinite(ql))):
        return float("nan")
    order = np.argsort(ql, kind="stable")
    ql = ql[order]
    qv = np.maximum.accumulate(qv[order])

    if qv.size == 1 or float(qv[-1] - qv[0]) <= 0.0:
        return 1.0 if float(qv[0]) >= tau else 0.0

    if tau < float(qv[0]):
        lo_slope = (qv[1] - qv[0]) / float(ql[1] - ql[0])
        theta_lo = float(ql[0]) * max(float(lo_slope), 0.0)
        if theta_lo <= 1e-12:
            return 1.0
        f_tau = float(ql[0]) * float(np.exp(np.clip((tau - float(qv[0])) / theta_lo, -700.0, 0.0)))
        return float(np.clip(1.0 - f_tau, 0.0, 1.0))

    if tau > float(qv[-1]):
        hi_slope = (qv[-1] - qv[-2]) / float(ql[-1] - ql[-2])
        theta_hi = float(1.0 - ql[-1]) * max(float(hi_slope), 0.0)
        if theta_hi <= 1e-12:
            return 0.0
        p_exc = float(1.0 - ql[-1]) * float(
            np.exp(np.clip(-(tau - float(qv[-1])) / theta_hi, -700.0, 0.0))
        )
        return float(np.clip(p_exc, 0.0, 1.0))

    # Interior [qv[0], qv[-1]]: left-continuous F(tau-) at ties so P(Y >= tau) = 1 - F(tau-)
    idx = int(np.searchsorted(qv, tau, side="left"))
    if idx < qv.size and abs(float(qv[idx]) - tau) <= 1e-12:
        return float(np.clip(1.0 - float(ql[idx]), 0.0, 1.0))
    j = max(0, min(idx - 1, qv.size - 2))
    denom = float(qv[j + 1] - qv[j])
    frac = (tau - float(qv[j])) / denom if denom > 0.0 else 0.0
    f_tau = float(ql[j]) + frac * float(ql[j + 1] - ql[j])
    return float(np.clip(1.0 - f_tau, 0.0, 1.0))


def exceedance_probabilities(
    q_mat: np.ndarray,
    q_levels: Sequence[float] | np.ndarray,
    threshold: float,
) -> np.ndarray:
    """Vectorized ``P(Y >= threshold)`` across rows of ``q_mat`` shaped ``(n_rows, n_levels)``."""
    mat = np.asarray(q_mat, dtype=float)
    if mat.ndim != 2:
        raise ValueError(f"q_mat must be 2-D (rows, levels), got shape {mat.shape}")
    ql = np.asarray(q_levels, dtype=float).ravel()
    return np.asarray(
        [exceedance_probability(mat[i], ql, threshold) for i in range(mat.shape[0])],
        dtype=float,
    )


def brier_score(
    obs: Sequence[float] | np.ndarray,
    prob: Sequence[float] | np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """Compute Brier score and Brier skill score for event ``obs >= threshold``."""
    y = np.asarray(obs, dtype=float).ravel()
    p = np.asarray(prob, dtype=float).ravel()
    if y.size != p.size:
        raise ValueError(f"obs ({y.size}) and prob ({p.size}) must have equal length")
    mask = np.isfinite(y) & np.isfinite(p)
    if not bool(mask.any()):
        return {
            "n_obs": 0.0,
            "brier_score": float("nan"),
            "brier_skill_score": float("nan"),
            "exceedance_rate": float("nan"),
            "mean_pred_prob": float("nan"),
        }
    ev = (y[mask] >= float(threshold)).astype(float)
    pm = np.clip(p[mask], 0.0, 1.0)
    bs = float(np.mean((pm - ev) ** 2))
    rate = float(np.mean(ev))
    bs_clim = rate * (1.0 - rate)
    bss = float(1.0 - bs / bs_clim) if bs_clim > 1e-12 else float("nan")
    return {
        "n_obs": float(mask.sum()),
        "brier_score": bs,
        "brier_skill_score": bss,
        "exceedance_rate": rate,
        "mean_pred_prob": float(np.mean(pm)),
    }


def season_from_timestamps(ts: pd.DatetimeIndex | pd.Series | Sequence[Any]) -> np.ndarray:
    """Map timestamps to meteorological seasons (``DJF``, ``MAM``, ``JJA``, ``SON``)."""
    months = pd.DatetimeIndex(pd.to_datetime(ts)).month
    lut = np.array(
        ["", "DJF", "DJF", "MAM", "MAM", "MAM", "JJA", "JJA", "JJA", "SON", "SON", "SON", "DJF"],
        dtype=object,
    )
    return lut[months.to_numpy(dtype=int)]


def pollution_level_strata(
    obs: Sequence[float] | np.ndarray,
    *,
    bins: Sequence[float] | None = None,
    labels: Sequence[str] | None = None,
) -> np.ndarray:
    """Assign observed values to pollution-level strata (tertiles or user cutoffs)."""
    y = np.asarray(obs, dtype=float).ravel()
    out = np.full(y.size, "missing", dtype=object)
    fin = np.isfinite(y)
    if not bool(fin.any()):
        return out
    yf = y[fin]
    if bins is not None:
        cuts = sorted(float(b) for b in bins)
        if not cuts:
            raise ValueError("pollution_bins must be non-empty when provided")
        if labels is not None:
            if len(labels) != len(cuts) + 1:
                raise ValueError(
                    f"pollution labels length ({len(labels)}) must equal len(bins) + 1 ({len(cuts) + 1})"
                )
            lbls = [str(x) for x in labels]
        else:
            lbls = [f"<={cuts[0]:g}"]
            for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
                lbls.append(f"({lo:g},{hi:g}]")
            lbls.append(f">{cuts[-1]:g}")
        idx = np.digitize(yf, cuts, right=True)
        out[fin] = np.asarray([lbls[int(i)] for i in idx], dtype=object)
        return out

    q33, q67 = np.quantile(yf, [1.0 / 3.0, 2.0 / 3.0])
    if q67 <= q33 + 1e-12:
        out[fin] = "all"
        return out
    strata = np.where(yf <= q33, "low", np.where(yf <= q67, "moderate", "high"))
    out[fin] = strata
    return out


def window_aggregates(values: np.ndarray, window: int, aggregation: str) -> np.ndarray:
    """Maximum or mean of every run of ``window`` values; NaN where a value is missing."""
    v = np.asarray(values, dtype=float).ravel()
    if v.size < int(window):
        return np.empty(0, dtype=float)
    runs = np.lib.stride_tricks.sliding_window_view(v, int(window))
    return np.asarray(runs.max(axis=1) if aggregation == "max" else runs.mean(axis=1), dtype=float)


def climatology_quantiles(
    history: np.ndarray, q_levels: Sequence[float] | np.ndarray
) -> np.ndarray:
    """Quantiles of the values observed before a forecast's origin, as a reference forecast."""
    h = np.asarray(history, dtype=float).ravel()
    h = h[np.isfinite(h)]
    levels = np.asarray(q_levels, dtype=float)
    return np.quantile(h, levels) if h.size >= 2 else np.full(levels.shape, np.nan)


def score_quantile_predictions(
    y: np.ndarray,
    q_mat: np.ndarray,
    q_levels: np.ndarray,
    *,
    pits: np.ndarray | None = None,
    q_reference: np.ndarray | None = None,
    intervals: Sequence[float] = (0.5, 0.8, 0.9),
    thresholds: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Compute point, interval, CRPS, PIT, and exceedance-Brier verification metrics.

    ``q_reference`` holds a second forecast at the same levels, one row per observation,
    that does not depend on the scored one (see :func:`climatology_quantiles`).
    ``crps_skill`` is ``1 - CRPS / CRPS_reference`` over the rows both cover, and NaN without
    a reference.
    """
    y_arr = np.asarray(y, dtype=float).ravel()
    qm = np.asarray(q_mat, dtype=float)
    ql = np.asarray(q_levels, dtype=float).ravel()
    if qm.ndim != 2 or qm.shape[0] != y_arr.size or qm.shape[1] != ql.size:
        raise ValueError(f"Shape mismatch: y={y_arr.shape}, q_mat={qm.shape}, q_levels={ql.shape}")
    mid_i = int(np.argmin(np.abs(ql - 0.5)))
    finite = np.isfinite(y_arr) & np.isfinite(qm).all(axis=1)
    if not bool(finite.any()):
        raise DataError("No finite forecast-observation pairs to score.")

    yf = y_arr[finite]
    qf = np.maximum.accumulate(qm[finite], axis=1)
    med = qf[:, mid_i]
    crps_val = float(crps_from_quantiles(qf, yf, quantiles=list(ql)))
    crps_ref = crps_skill = float("nan")
    if q_reference is not None:
        ref = np.asarray(q_reference, dtype=float)[finite]
        both = np.isfinite(ref).all(axis=1)
        if bool(both.any()):
            crps_ref = float(crps_from_quantiles(ref[both], yf[both], quantiles=list(ql)))
            crps_own = (
                crps_val
                if bool(both.all())
                else float(crps_from_quantiles(qf[both], yf[both], quantiles=list(ql)))
            )
            crps_skill = float(1.0 - crps_own / crps_ref) if crps_ref > 0.0 else float("nan")
    err = med - yf
    ss_tot = float(np.sum((yf - np.mean(yf)) ** 2))

    if pits is not None:
        pf = np.asarray(pits, dtype=float).ravel()[finite]
        pf = pf[np.isfinite(pf)]
    else:
        pf = np.array([], dtype=float)
    if pf.size > 0:
        ps, m = np.sort(pf), pf.size
        ks = float(
            max(
                float(np.max(np.abs(np.arange(1, m + 1) / m - ps))),
                float(np.max(np.abs(np.arange(0, m) / m - ps))),
            )
        )
        pit_mean, pit_std = float(np.mean(pf)), float(np.std(pf))
    else:
        ks = pit_mean = pit_std = float("nan")

    out: dict[str, Any] = {
        "n_obs": int(yf.size),
        "crps": crps_val,
        "crps_reference": crps_ref,
        "crps_skill": crps_skill,
        "pinball_50": float(pinball_loss(med, yf, float(ql[mid_i]))),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err * err))),
        "bias": float(np.mean(err)),
        "r2": float(1.0 - float(np.sum(err * err)) / ss_tot) if ss_tot > 0.0 else float("nan"),
        "pit_mean": pit_mean,
        "pit_std": pit_std,
        "pit_ks_stat": ks,
    }
    for iv in tuple(sorted({float(v) for v in intervals})):
        lo_lvl = 0.5 * (1.0 - iv)
        hi_lvl = 1.0 - lo_lvl
        lo_v = np.array([float(np.interp(lo_lvl, ql, r)) for r in qf], dtype=float)
        hi_v = np.array([float(np.interp(hi_lvl, ql, r)) for r in qf], dtype=float)
        pct = int(round(100.0 * iv))
        out[f"coverage_{pct}"] = float(np.mean((yf >= lo_v) & (yf <= hi_v)))
        out[f"interval_score_{pct}"] = float(
            interval_score(lo_v, hi_v, yf, alpha=1.0 - iv, rearrange=True)
        )

    if thresholds:
        brier_vals: list[float] = []
        for thr in thresholds:
            t_val = float(thr)
            tag = format_threshold_tag(t_val)
            probs = exceedance_probabilities(qf, ql, t_val)
            bs = brier_score(yf, probs, t_val)
            out[f"brier_{tag}"] = bs["brier_score"]
            out[f"brier_skill_{tag}"] = bs["brier_skill_score"]
            out[f"exceedance_rate_{tag}"] = bs["exceedance_rate"]
            if np.isfinite(bs["brier_score"]):
                brier_vals.append(bs["brier_score"])
        out["brier_score"] = float(np.mean(brier_vals)) if brier_vals else float("nan")
    return out


def stratified_forecast_metrics(
    preds_df: pd.DataFrame,
    q_mat: np.ndarray,
    q_levels: Sequence[float] | np.ndarray,
    *,
    intervals: Sequence[float] = (0.5, 0.8, 0.9),
    thresholds: Sequence[float] | None = None,
    stratify_by: Sequence[str] = ("site", "season", "lead", "pollution_level"),
    pollution_bins: Sequence[float] | None = None,
    time_col: str | None = None,
    q_reference: np.ndarray | None = None,
) -> pd.DataFrame:
    """Stratify probabilistic verification metrics by site, season, lead, and pollution level."""
    if preds_df.empty:
        return pd.DataFrame(
            columns=["dimension", "stratum", "n_obs", "mae", "rmse", "bias", "crps"]
        )
    y_arr = pd.to_numeric(preds_df["observed"], errors="coerce").to_numpy(dtype=float)
    qm = np.asarray(q_mat, dtype=float)
    ql = np.asarray(q_levels, dtype=float).ravel()
    pits = (
        pd.to_numeric(preds_df["pit"], errors="coerce").to_numpy(dtype=float)
        if "pit" in preds_df.columns
        else None
    )

    t_col = time_col
    if t_col is None:
        for cand in ("valid_start", "date", "anchor", "issue_time"):
            if cand in preds_df.columns:
                t_col = cand
                break

    rows: list[dict[str, Any]] = []
    # Overall row first
    overall = score_quantile_predictions(
        y_arr,
        qm,
        ql,
        pits=pits,
        q_reference=q_reference,
        intervals=intervals,
        thresholds=thresholds,
    )
    rows.append({"dimension": "overall", "stratum": "all", **overall})

    allowed_dims = {"site", "season", "lead", "lead_hours", "pollution_level"}
    for raw_dim in stratify_by:
        dim = str(raw_dim).strip().lower()
        if dim not in allowed_dims:
            raise ValueError(
                f"Unsupported stratification dimension {raw_dim!r}; choose from {sorted(allowed_dims)}"
            )
        if dim == "site":
            if "site" not in preds_df.columns:
                continue
            labels = preds_df["site"].fillna("unknown").astype(str).to_numpy(dtype=object)
        elif dim == "season":
            if t_col is None:
                continue
            labels = season_from_timestamps(preds_df[t_col])
        elif dim in ("lead", "lead_hours"):
            col_name = (
                "lead_hours"
                if "lead_hours" in preds_df.columns
                else ("lead" if "lead" in preds_df.columns else None)
            )
            if col_name is None:
                continue
            dim = col_name
            labels = preds_df[col_name].astype(str).to_numpy(dtype=object)
        else:  # pollution_level
            labels = pollution_level_strata(y_arr, bins=pollution_bins)

        unique_vals = sorted(set(str(v) for v in labels if str(v) != "missing"))
        for stratum in unique_vals:
            mask = np.asarray([str(v) == stratum for v in labels], dtype=bool)
            fin = mask & np.isfinite(y_arr) & np.isfinite(qm).all(axis=1)
            if not bool(fin.any()):
                continue
            sub_metrics = score_quantile_predictions(
                y_arr[fin],
                qm[fin],
                ql,
                pits=pits[fin] if pits is not None else None,
                q_reference=q_reference[fin] if q_reference is not None else None,
                intervals=intervals,
                thresholds=thresholds,
            )
            rows.append({"dimension": dim, "stratum": stratum, **sub_metrics})

    out = pd.DataFrame(rows)
    lead_cols = ["dimension", "stratum", "n_obs", "mae", "rmse", "bias", "crps"]
    rest = [c for c in out.columns if c not in lead_cols]
    return out[[*lead_cols, *rest]]


# ---------------------------------------------------------------------------
# Independent historical holdout conformal calibration for aggregate targets
# ---------------------------------------------------------------------------


def fit_aggregate_conformal_calibration(
    raw_blocks: Sequence[np.ndarray] | np.ndarray,
    obs_values: Sequence[float] | np.ndarray,
    native_levels: Sequence[float] | np.ndarray,
    *,
    intervals: Sequence[float] = (0.5, 0.8, 0.9),
    tails: str = "symmetric",
    tolerance: float = 0.10,
) -> QuantileCalibration:
    """Fit a leak-free split-conformal :class:`QuantileCalibration` on historical aggregate blocks.

    ``raw_blocks`` has shape ``(n_cal, n_native_levels, 1)`` (or ``(n_cal, n_native_levels)``)
    and ``obs_values`` has shape ``(n_cal,)``, all strictly preceding the held-out
    test origins.
    """
    if tails not in ("symmetric", "separate"):
        raise ValueError(f"tails must be 'symmetric' or 'separate', got {tails!r}")
    ql = np.asarray(native_levels, dtype=float).ravel()
    arr = np.asarray(raw_blocks, dtype=float)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    if arr.ndim != 3 or arr.shape[1] != ql.size or arr.shape[2] != 1:
        raise ValueError(f"raw_blocks must have shape (n_cal, {ql.size}, 1), got {arr.shape}")
    y = np.asarray(obs_values, dtype=float).ravel()
    if y.size != arr.shape[0]:
        raise ValueError(f"raw_blocks ({arr.shape[0]}) and obs_values ({y.size}) length mismatch")

    fin = np.isfinite(y) & np.isfinite(arr[:, :, 0]).all(axis=1)
    if not bool(fin.any()):
        raise DataError(
            "No finite historical calibration origins for aggregate conformal calibration."
        )
    q_cal = np.maximum.accumulate(arr[fin, :, 0], axis=1)
    y_cal = y[fin]
    n_cal = int(y_cal.size)

    def _q_index(level: float) -> int:
        return int(np.argmin(np.abs(ql - float(level))))

    idx_med = _q_index(0.5)
    idx_lo_span = _q_index(0.05)
    idx_hi_span = _q_index(0.95)
    med = q_cal[:, idx_med]
    span = np.maximum((q_cal[:, idx_hi_span] - q_cal[:, idx_lo_span]) / 2.0, 1e-6)
    signed = (y_cal - med) / span

    band_levels = tuple(sorted({_round_q(0.5 + 0.5 * float(iv)) for iv in intervals}))
    thresholds_hi: list[float] = []
    thresholds_lo: list[float] = []
    hw_factors: list[float] = []
    cov_rows: list[dict[str, Any]] = []
    warn_list: list[str] = []

    for b in band_levels:
        nom = float(2.0 * b - 1.0)
        lo_raw = q_cal[:, _q_index(_round_q(1.0 - b))]
        hi_raw = q_cal[:, _q_index(b)]
        emp_raw = float(np.mean((y_cal >= lo_raw) & (y_cal <= hi_raw)))

        if tails == "symmetric":
            t_hi = _conformal_threshold(signed, nom)
            t_lo = t_hi
        else:
            alpha = 1.0 - nom
            t_hi = _one_sided_threshold(signed, 1.0 - alpha / 2.0)
            t_lo = _one_sided_threshold(-signed, 1.0 - alpha / 2.0)

        thresholds_hi.append(float(t_hi))
        thresholds_lo.append(float(t_lo))
        raw_hw = float(np.mean(np.maximum(hi_raw - lo_raw, 0.0) / 2.0))
        cal_hw = float(np.mean(span * (t_hi + t_lo) / 2.0))
        hw_factors.append(cal_hw / raw_hw if raw_hw > 1e-12 else 1.0)

        # Leave-one-out empirical coverage on calibration origins for honest diagnostics
        if n_cal >= 2:
            loo_hits = []
            for i in range(n_cal):
                others = np.delete(signed, i)
                if tails == "symmetric":
                    ti_hi = ti_lo = _conformal_threshold(others, nom)
                else:
                    alpha = 1.0 - nom
                    ti_hi = _one_sided_threshold(others, 1.0 - alpha / 2.0)
                    ti_lo = _one_sided_threshold(-others, 1.0 - alpha / 2.0)
                loo_hits.append(
                    (y_cal[i] >= med[i] - span[i] * ti_lo)
                    and (y_cal[i] <= med[i] + span[i] * ti_hi)
                )
            emp_cal = float(np.mean(loo_hits))
        else:
            emp_cal = float(np.mean((y_cal >= med - span * t_lo) & (y_cal <= med + span * t_hi)))
        dev = abs(emp_cal - nom)
        if _uncertifiable(n_cal, nom):
            warn_list.append(f"{int(round(nom * 100))}% (uncertifiable: n_cal={n_cal})")
        elif dev > float(tolerance):
            warn_list.append(f"{int(round(nom * 100))}% (emp={emp_cal:.2f})")
        cov_rows.append(
            {
                "level": b,
                "nominal_coverage": nom,
                "empirical_uncalibrated": emp_raw,
                "empirical_calibrated": emp_cal,
                "abs_deviation": dev,
            }
        )

    # Enforce monotone non-decreasing thresholds across nested bands
    thresholds_hi = list(np.maximum.accumulate(thresholds_hi))
    thresholds_lo = list(np.maximum.accumulate(thresholds_lo))

    return QuantileCalibration(
        levels=band_levels,
        threshold=thresholds_hi,
        half_width_factor=hw_factors,
        coverage=pd.DataFrame(cov_rows),
        warnings=tuple(warn_list),
        method=f"aggregate_conformal_{tails}",
        n_points=n_cal,
        n_blocks=n_cal,
        threshold_lower=thresholds_lo if tails == "separate" else None,
    )


# ---------------------------------------------------------------------------
# Baselines & multi-history / multi-split evaluation harness
# ---------------------------------------------------------------------------


def _window_agg_value(values: np.ndarray, aggregation: str) -> float:
    if values.size == 0 or not bool(np.isfinite(values).all()):
        return float("nan")
    return float(np.max(values)) if aggregation == "max" else float(np.mean(values))


def _ensure_calendar_columns(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in _CALENDAR_COLS if c not in df.columns]
    if not missing:
        return df
    from .estimator import add_calendar_covariates

    return add_calendar_covariates(df)


def _make_tree_regressor(seed: int = 42, *, quantile_alpha: float | None = None) -> Any:
    """Create a fast deterministic tree regressor (LightGBM primary, sklearn fallback)."""
    try:
        from lightgbm import LGBMRegressor

        if quantile_alpha is not None:
            return LGBMRegressor(
                objective="quantile",
                alpha=float(quantile_alpha),
                n_jobs=1,
                random_state=int(seed),
                n_estimators=60,
                num_leaves=12,
                min_child_samples=5,
                learning_rate=0.06,
                verbosity=-1,
            )
        return LGBMRegressor(
            n_jobs=1,
            random_state=int(seed),
            n_estimators=60,
            num_leaves=12,
            min_child_samples=5,
            learning_rate=0.06,
            verbosity=-1,
        )
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingRegressor

        if quantile_alpha is not None:
            return HistGradientBoostingRegressor(
                loss="quantile",
                quantile=float(quantile_alpha),
                max_iter=60,
                max_leaf_nodes=12,
                min_samples_leaf=5,
                learning_rate=0.06,
                random_state=int(seed),
            )
        return HistGradientBoostingRegressor(
            max_iter=60,
            max_leaf_nodes=12,
            min_samples_leaf=5,
            learning_rate=0.06,
            random_state=int(seed),
        )


def _build_hourly_lag_features(
    df: pd.DataFrame,
    target: str,
    met_cols: Sequence[str],
    *,
    future_override: pd.DataFrame | None = None,
    origin: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Strictly causal hourly lag feature matrix (mirrors Codex availability.py)."""
    work = _ensure_calendar_columns(df)
    feats = work[list(_CALENDAR_COLS)].copy()
    tgt = work[target].copy()
    if origin is not None:
        # Guarantee zero leakage from target at or after origin
        tgt.loc[tgt.index >= origin] = np.nan
    for lag in (24, 48, 168):
        feats[f"y_lag_{lag}"] = tgt.shift(lag)
    feats["y_roll_mean_6"] = tgt.shift(24).rolling(6, min_periods=1).mean()
    feats["y_roll_mean_24"] = tgt.shift(24).rolling(24, min_periods=1).mean()
    feats["y_roll_max_24"] = tgt.shift(24).rolling(24, min_periods=1).max()
    for col in met_cols:
        if col in work.columns and pd.api.types.is_numeric_dtype(work[col]):
            past_met = work[col].copy()
            if origin is not None:
                past_met.loc[past_met.index >= origin] = np.nan
            feats[f"{col}_lag_24"] = past_met.shift(24)
            fut_series = work[col].copy()
            if future_override is not None and col in future_override.columns:
                fut_series.loc[future_override.index] = future_override[col].to_numpy()
            feats[f"{col}_fut"] = fut_series
    return feats


def _build_window_summary_features(
    df: pd.DataFrame,
    target: str,
    met_cols: Sequence[str],
    *,
    origin: pd.Timestamp,
    valid_times: pd.DatetimeIndex | pd.Index,
    horizon: int,
    aggregation: str,
    future_met: pd.DataFrame,
) -> dict[str, float]:
    """Strictly causal window-level features for direct aggregate tree regression."""
    v_dt = pd.DatetimeIndex(valid_times)
    past = df.loc[df.index < origin]
    y_past = past[target].to_numpy(dtype=float)
    row: dict[str, float] = {}
    for lag_days in (1, 2, 7):
        end_i = len(y_past) - (lag_days - 1) * horizon
        start_i = end_i - horizon
        if start_i >= 0 and end_i <= len(y_past):
            blk = y_past[start_i:end_i]
            fin = blk[np.isfinite(blk)]
            row[f"y_prev{lag_days}_agg"] = (
                (float(np.max(fin)) if aggregation == "max" else float(np.mean(fin)))
                if fin.size > 0
                else float("nan")
            )
            row[f"y_prev{lag_days}_mean"] = float(np.mean(fin)) if fin.size > 0 else float("nan")
            row[f"y_prev{lag_days}_max"] = float(np.max(fin)) if fin.size > 0 else float("nan")
        else:
            row[f"y_prev{lag_days}_agg"] = float("nan")
            row[f"y_prev{lag_days}_mean"] = float("nan")
            row[f"y_prev{lag_days}_max"] = float("nan")

    recent = y_past[-horizon:] if len(y_past) >= horizon else y_past
    recent_fin = recent[np.isfinite(recent)]
    row["y_recent_std"] = float(np.std(recent_fin)) if recent_fin.size > 1 else 0.0
    row["y_recent_last"] = float(recent_fin[-1]) if recent_fin.size > 0 else float("nan")

    # Target-window calendar features
    row["dow_sin"] = float(np.mean(np.sin(2.0 * np.pi * v_dt.dayofweek / 7.0)))
    row["dow_cos"] = float(np.mean(np.cos(2.0 * np.pi * v_dt.dayofweek / 7.0)))
    row["doy_sin"] = float(np.mean(np.sin(2.0 * np.pi * v_dt.dayofyear / 365.25)))
    row["doy_cos"] = float(np.mean(np.cos(2.0 * np.pi * v_dt.dayofyear / 365.25)))

    # Causally resolved future weather window summaries
    for col in met_cols:
        if col in future_met.columns and pd.api.types.is_numeric_dtype(future_met[col]):
            vals = future_met[col].to_numpy(dtype=float)
            fin_v = vals[np.isfinite(vals)]
            row[f"{col}_fut_mean"] = float(np.mean(fin_v)) if fin_v.size > 0 else float("nan")
            row[f"{col}_fut_min"] = float(np.min(fin_v)) if fin_v.size > 0 else float("nan")
            row[f"{col}_fut_max"] = float(np.max(fin_v)) if fin_v.size > 0 else float("nan")
    return row


def _historical_agg_volatility(
    y_past: np.ndarray, horizon: int, aggregation: str, fallback: float = 1.0
) -> float:
    """Strictly causal scale of complete-window aggregate fluctuations from pre-origin history.

    Consistent across both early calibration origins and late test origins, preventing
    in-sample vs out-of-sample scale jumps that break conformal score exchangeability.
    """
    n_win = len(y_past) // int(horizon)
    if n_win >= 3:
        trimmed = y_past[len(y_past) - n_win * int(horizon) :].reshape(n_win, int(horizon))
        vals = [
            _window_agg_value(trimmed[k], aggregation)
            for k in range(n_win)
            if bool(np.isfinite(trimmed[k]).all())
        ]
        if len(vals) >= 3:
            diffs = np.diff(np.asarray(vals, dtype=float))
            sd = float(np.std(diffs, ddof=1)) if diffs.size >= 2 else float(np.std(vals, ddof=1))
            if np.isfinite(sd) and sd > 1e-3:
                return sd
    fin = y_past[np.isfinite(y_past)]
    if fin.size >= 3:
        sd = float(np.std(fin, ddof=1))
        if np.isfinite(sd) and sd > 1e-3:
            return sd
    return max(float(fallback), 1.0)


def _check_hourly(index: pd.Index, site: str) -> None:
    """Reject a record on which history days, lags and lead hours would not mean what they say."""
    from .estimator import IrregularIndexError

    if not isinstance(index, pd.DatetimeIndex) or len(index) < 2:
        return
    steps = np.diff(index.to_numpy("datetime64[ns]").astype("int64"))
    n_off = int((steps != 3_600_000_000_000).sum())
    if n_off:
        raise IrregularIndexError(
            f"site {site!r}: {n_off} of {len(steps)} time steps are not one hour; "
            "history_days, lags and lead hours count rows as hours here. Resample to hourly, "
            "or fill gaps with normet.foundation.estimator.to_regular_index first."
        )


def _index_step_hours(index: pd.Index) -> float:
    if len(index) < 2:
        return 1.0
    dt = pd.DatetimeIndex(index[:2])
    step_h = float((dt[1] - dt[0]).total_seconds() / 3600.0)
    return step_h if step_h > 0.0 else 1.0


def _point_to_quantile_row(
    point: float,
    residual_scale: float,
    q_levels: np.ndarray,
) -> np.ndarray:
    """Turn a point forecast + historical residual scale into a monotone quantile row."""
    from scipy.stats import norm

    z = norm.ppf(np.clip(q_levels, 1e-4, 1.0 - 1e-4))
    scale = max(float(residual_scale), 1e-3)
    return np.maximum.accumulate(float(point) + scale * z)


def _calibrate_and_package_origin_records(
    records: list[dict[str, Any]],
    raw_q_list: list[np.ndarray],
    q_levels: np.ndarray,
    *,
    cal_mask: np.ndarray,
    test_mask: np.ndarray,
    intervals: Sequence[float],
    thresholds: Sequence[float] | None,
    resources: dict[str, float],
    q_reference: np.ndarray | None = None,
) -> tuple[
    pd.DataFrame, dict[str, Any], dict[str, Any], QuantileCalibration | None, np.ndarray, np.ndarray
]:
    """Fit strictly historical conformal calibration on ``cal_mask`` and score ``test_mask``."""
    preds_df = pd.DataFrame(records)
    raw_q = np.vstack(raw_q_list)
    obs = preds_df["observed"].to_numpy(dtype=float)

    cal_obj: QuantileCalibration | None = None
    cal_q = raw_q.copy()
    if bool(cal_mask.any()) and bool(test_mask.any()):
        cal_obj = fit_aggregate_conformal_calibration(
            raw_q[cal_mask][:, :, None],
            obs[cal_mask],
            q_levels,
            intervals=intervals,
        )

        def _q_idx(level: float) -> int:
            return int(np.argmin(np.abs(q_levels - float(level))))

        for i in range(len(raw_q)):
            rescaled = cal_obj.rescale_block(raw_q[i][:, None], _q_idx)[:, 0]
            cal_q[i] = np.maximum.accumulate(rescaled)

    # Without test origins, score what calibration did not use: never the calibration rows
    eval_mask = test_mask if bool(test_mask.any()) else ~cal_mask
    if not bool(eval_mask.any()):
        raise DataError("No test origins are left to score after the calibration split.")
    ref = q_reference[eval_mask] if q_reference is not None else None
    raw_summary = score_quantile_predictions(
        obs[eval_mask],
        raw_q[eval_mask],
        q_levels,
        q_reference=ref,
        intervals=intervals,
        thresholds=thresholds,
    )
    cal_summary = score_quantile_predictions(
        obs[eval_mask],
        cal_q[eval_mask],
        q_levels,
        q_reference=ref,
        intervals=intervals,
        thresholds=thresholds,
    )
    for summ in (raw_summary, cal_summary):
        summ["latency_s"] = float(resources.get("latency_s", float("nan")))
        summ["peak_tracemalloc_mb"] = float(resources.get("peak_tracemalloc_mb", float("nan")))
        summ["peak_rss_mb"] = float(resources.get("peak_rss_mb", float("nan")))

    preds_df["q10"] = [float(np.interp(0.1, q_levels, r)) for r in raw_q]
    preds_df["q50"] = [float(np.interp(0.5, q_levels, r)) for r in raw_q]
    preds_df["q90"] = [float(np.interp(0.9, q_levels, r)) for r in raw_q]
    preds_df["cal_q10"] = [float(np.interp(0.1, q_levels, r)) for r in cal_q]
    preds_df["cal_q50"] = [float(np.interp(0.5, q_levels, r)) for r in cal_q]
    preds_df["cal_q90"] = [float(np.interp(0.9, q_levels, r)) for r in cal_q]
    preds_df["is_calibration"] = cal_mask.astype(bool)
    preds_df["is_test"] = eval_mask.astype(bool)
    if thresholds:
        for thr in thresholds:
            tag = format_threshold_tag(float(thr))
            preds_df[f"p_exceed_{tag}"] = exceedance_probabilities(raw_q, q_levels, float(thr))
            preds_df[f"cal_p_exceed_{tag}"] = exceedance_probabilities(cal_q, q_levels, float(thr))
    return preds_df, raw_summary, cal_summary, cal_obj, raw_q, cal_q


def _enumerate_candidate_origins(
    site_frames: Mapping[str, pd.DataFrame],
    target: str,
    *,
    horizon: int,
    stride: int,
    lead_offsets: Sequence[int],
    min_history_hours: int,
    target_aggregation: str,
    vintage_tables: Mapping[str, VintageForecastTable] | None,
    met_cols: Sequence[str],
) -> list[dict[str, Any]]:
    """Enumerate all complete-window candidate origins across sites and lead offsets."""
    origins: list[dict[str, Any]] = []
    max_lead_offset = max(int(lo) for lo in lead_offsets)
    for site_name, df in site_frames.items():
        if target not in df.columns:
            raise KeyError(f"site {site_name!r} missing target column {target!r}")
        vtab = vintage_tables.get(site_name) if vintage_tables is not None else None
        n = len(df)
        step_h = _index_step_hours(df.index)
        for s in range(int(min_history_hours), n - (horizon + max_lead_offset) + 1, int(stride)):
            origin_ts = pd.Timestamp(df.index[s])
            # Require at least one full previous horizon observed for persistence/lags
            prev_obs = df[target].iloc[max(0, s - horizon) : s].to_numpy(dtype=float)
            if len(prev_obs) < horizon or not bool(np.isfinite(prev_obs).any()):
                continue
            for lo in lead_offsets:
                lo_int = int(lo)
                v_start_i = s + lo_int
                v_end_i = v_start_i + horizon
                if v_end_i > n:
                    continue
                y_win = df[target].iloc[v_start_i:v_end_i].to_numpy(dtype=float)
                obs_agg = _window_agg_value(y_win, target_aggregation)
                if not np.isfinite(obs_agg):
                    continue
                full_future_idx = df.index[s:v_end_i]
                target_valid_idx = df.index[v_start_i:v_end_i]
                resolved_vintage: ResolvedVintageWindow | None = None
                if vtab is not None:
                    resolved_vintage = vtab.resolve_window(
                        origin_ts,
                        full_future_idx,
                        covariates=met_cols,
                        require_complete_window=True,
                        strict=False,
                        require_all_non_calendar=True,
                    )
                    if resolved_vintage is None:
                        continue
                else:
                    # Verify future met covariates are finite for complete window
                    fut_met_ok = True
                    for col in met_cols:
                        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                            vals = df[col].iloc[s:v_end_i].to_numpy(dtype=float)
                            if not bool(np.isfinite(vals).all()):
                                fut_met_ok = False
                                break
                    if not fut_met_ok:
                        continue
                lead_start_h = float(
                    (pd.Timestamp(target_valid_idx[0]) - origin_ts).total_seconds() / 3600.0
                )
                origins.append(
                    {
                        "site": site_name,
                        "origin_idx": s,
                        "issue_time": origin_ts,
                        "valid_start": pd.Timestamp(target_valid_idx[0]),
                        "valid_end": pd.Timestamp(target_valid_idx[-1]),
                        "lead_offset_hours": lo_int,
                        "lead_hours": float(lead_start_h + horizon * step_h),
                        "observed": float(obs_agg),
                        "resolved_vintage": resolved_vintage,
                    }
                )
    return origins


def _collect_window_training_rows(
    df: pd.DataFrame,
    target: str,
    met_cols: Sequence[str],
    *,
    start_idx: int,
    end_idx: int,
    horizon: int,
    step: int,
    aggregation: str,
    row_cache: dict[int, tuple[dict[str, float], float] | None] | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Build strictly causal historical window training set for direct aggregate tree.

    A window's row depends only on its start, not on the origin that trains on it. ``row_cache``
    keeps the rows of one ``(df, target, met_cols, horizon, aggregation)`` between calls.
    """
    x_rows: list[dict[str, float]] = []
    y_rows: list[float] = []
    s0 = max(int(start_idx), horizon)
    for s in range(s0, int(end_idx) - horizon + 1, max(1, int(step))):
        if row_cache is not None and s in row_cache:
            if (hit := row_cache[s]) is not None:
                x_rows.append(hit[0])
                y_rows.append(hit[1])
            continue
        y_win = df[target].iloc[s : s + horizon].to_numpy(dtype=float)
        y_agg = _window_agg_value(y_win, aggregation)
        if not np.isfinite(y_agg):
            if row_cache is not None:
                row_cache[s] = None
            continue
        origin = pd.Timestamp(df.index[s])
        v_idx = df.index[s : s + horizon]
        fut_met = df.loc[v_idx, [c for c in met_cols if c in df.columns]]
        x_rows.append(
            _build_window_summary_features(
                df,
                target,
                met_cols,
                origin=origin,
                valid_times=v_idx,
                horizon=horizon,
                aggregation=aggregation,
                future_met=fut_met,
            )
        )
        y_rows.append(float(y_agg))
        if row_cache is not None:
            row_cache[s] = (x_rows[-1], y_rows[-1])
    if not x_rows:
        return pd.DataFrame(), np.array([], dtype=float)
    return pd.DataFrame(x_rows), np.asarray(y_rows, dtype=float)


def evaluate_aggregate_forecast(
    data: pd.DataFrame | Mapping[str, pd.DataFrame],
    target: str,
    *,
    estimator: Any | None = None,
    covariates: Sequence[str] | None = None,
    past_only_covariates: Sequence[str] | None = None,
    target_aggregation: str = "max",
    horizon: int = 24,
    stride: int = 24,
    lead_offsets: Sequence[int] = (0,),
    history_days: Sequence[int] = DEFAULT_HISTORY_DAYS,
    models: Sequence[str] = (
        "chronos_aggregate",
        "hourly_proxy",
        "persistence",
        "tree_lagged",
        "tree_long_history",
        "tree_direct_aggregate",
    ),
    split_mode: str = "rolling",
    vintage_df: VintageForecastTable
    | pd.DataFrame
    | Mapping[str, VintageForecastTable | pd.DataFrame]
    | None = None,
    weather_source: str = "unknown",
    intervals: Sequence[float] = (0.5, 0.8, 0.9),
    thresholds: Sequence[float] | None = None,
    calibration_frac: float = 0.4,
    common_samples: bool = True,
    stratify_by: Sequence[str] = ("site", "season", "lead", "pollution_level"),
    pollution_bins: Sequence[float] | None = None,
    seed: int = 42,
    trace_memory: bool = False,
) -> dict[str, Any]:
    """Run PR 2 aggregate forecast acceptance benchmark with common-sample alignment.

    Supports:

    * Multiple available-history horizons (e.g. ``(7, 14, 30, 90, 365)`` days)
      evaluated on identical common valid origins.
    * Three split protocols: ``"rolling"``, ``"leave_site_out"``, and
      ``"walk_forward_yearly"``.
    * Native Chronos aggregate vs hourly-quantile proxy, persistence, lagged tree,
      long-history tree, and direct-aggregate tree baselines.
    * Independent historical holdout conformal calibration (zero leakage).
    * Stratified reporting (site, season, lead, pollution level), latency, peak
      memory, and an explicit ``promotion_readiness`` gate.

    ``vintage_df`` with a ``site`` column is matched to the sites of ``data`` by name when
    ``data`` holds several. ``trace_memory=True`` also traces Python allocations for
    ``peak_tracemalloc_mb`` (NaN otherwise); it can more than double the tree models' run time,
    and that time counts towards their reported latency.
    """
    agg = validate_aggregate_target(target_aggregation, require_complete_window=True)
    w_source = normalize_weather_source(weather_source)
    if split_mode not in ("rolling", "leave_site_out", "walk_forward_yearly"):
        raise ValueError(
            f"split_mode must be 'rolling', 'leave_site_out', or 'walk_forward_yearly', got {split_mode!r}"
        )
    if not (0.0 < float(calibration_frac) < 1.0):
        raise ValueError(f"calibration_frac must be in (0, 1), got {calibration_frac}")
    if int(horizon) < 1 or int(stride) < 1:
        raise ValueError(f"horizon ({horizon}) and stride ({stride}) must be >= 1")

    h_days = tuple(sorted({int(d) for d in history_days}))
    if not h_days or any(d < 1 for d in h_days):
        raise ValueError(f"history_days must contain positive integers, got {history_days!r}")
    lo_tuple = tuple(sorted({int(lo) for lo in lead_offsets}))
    if not lo_tuple or any(lo < 0 for lo in lo_tuple):
        raise ValueError(f"lead_offsets must be non-negative integers, got {lead_offsets!r}")

    model_list = list(dict.fromkeys(str(m).strip().lower() for m in models))
    known_models = {"chronos_aggregate", *AGGREGATE_BASELINES}
    bad_models = [m for m in model_list if m not in known_models]
    if bad_models:
        raise ValueError(f"Unknown model(s) {bad_models!r}; choose from {sorted(known_models)}")
    if any(m in ("chronos_aggregate", "hourly_proxy") for m in model_list) and estimator is None:
        raise ValueError(
            "estimator is required when evaluating 'chronos_aggregate' or 'hourly_proxy'"
        )

    if isinstance(data, pd.DataFrame):
        site_frames: dict[str, pd.DataFrame] = {"site_0": _ensure_calendar_columns(data)}
    else:
        if not data:
            raise ValueError("data mapping is empty")
        site_frames = {str(k): _ensure_calendar_columns(v) for k, v in data.items()}

    if split_mode == "leave_site_out" and len(site_frames) < 2:
        raise ValueError("split_mode='leave_site_out' requires at least 2 sites in data")

    for name, frame in site_frames.items():
        _check_hourly(frame.index, name)

    # Resolve vintage tables per site
    vintage_tables: dict[str, VintageForecastTable] | None = None
    if vintage_df is not None:
        if isinstance(vintage_df, Mapping):
            vintage_tables = {
                str(k): VintageForecastTable.coerce(
                    v, weather_source=None if w_source == "unknown" else w_source
                )
                for k, v in vintage_df.items()
            }
        else:
            vt_source = None if w_source == "unknown" else w_source
            raw_vt = vintage_df.df if isinstance(vintage_df, VintageForecastTable) else vintage_df
            if "site" in raw_vt.columns and len(site_frames) > 1:
                named = set(raw_vt["site"].astype(str))
                if absent := sorted(set(site_frames) - named):
                    raise ValueError(
                        f"vintage_df has no forecasts for site(s) {absent}; its `site` column "
                        f"holds {sorted(named)[:5]}. One site's weather is not used for another."
                    )
                vintage_tables = {
                    k: VintageForecastTable.coerce(raw_vt, weather_source=vt_source, site=k)
                    for k in site_frames
                }
            else:
                single_vt = VintageForecastTable.coerce(vintage_df, weather_source=vt_source)
                vintage_tables = {k: single_vt for k in site_frames}
        if w_source == "unknown":
            srcs = {vt.weather_source for vt in vintage_tables.values()}
            if len(srcs) == 1:
                w_source = next(iter(srcs))

    # Resolve known-future met covariates (excluding calendar and target)
    sample_df = next(iter(site_frames.values()))
    if covariates is not None:
        met_cols = list(dict.fromkeys(covariates))
        if target in met_cols:
            raise ValueError(f"target {target!r} cannot be included in covariates")
    else:
        excl = {target, *_CALENDAR_COLS, *(past_only_covariates or ())}
        met_cols = [
            c
            for c in sample_df.columns
            if c not in excl and pd.api.types.is_numeric_dtype(sample_df[c])
        ]
    all_covs = list(
        dict.fromkeys([*met_cols, *(c for c in _CALENDAR_COLS if c in sample_df.columns)])
    )

    # Check Chronos aggregation capability up front if requested
    if "chronos_aggregate" in model_list and estimator is not None:
        estimator._check_aggregation_support(
            agg, int(horizon) + max(lo_tuple), require_complete_window=True
        )

    # Minimum history hours for common-sample origin enumeration
    common_min_hours = max(h_days) * 24 if common_samples else min(h_days) * 24

    # Build splits: list of (split_label, eval_sites, external_train_sites, min_year_filter, max_year_filter)
    splits: list[dict[str, Any]] = []
    if split_mode == "rolling":
        splits.append(
            {
                "split": "rolling",
                "eval_sites": list(site_frames.keys()),
                "train_sites": [],
                "test_year": None,
            }
        )
    elif split_mode == "leave_site_out":
        for held_out in site_frames:
            splits.append(
                {
                    "split": f"lso:{held_out}",
                    "eval_sites": [held_out],
                    "train_sites": [s for s in site_frames if s != held_out],
                    "test_year": None,
                }
            )
    else:  # walk_forward_yearly
        all_years = sorted(
            {
                int(y)
                for df in site_frames.values()
                for y in pd.DatetimeIndex(df.index).year.unique()
            }
        )
        if len(all_years) < 2:
            raise ValueError(
                f"split_mode='walk_forward_yearly' requires at least 2 distinct calendar years, found {all_years}"
            )
        for yr in all_years[1:]:
            splits.append(
                {
                    "split": f"wf_year:{yr}",
                    "eval_sites": list(site_frames.keys()),
                    "train_sites": [],
                    "test_year": int(yr),
                }
            )

    summary_rows: list[dict[str, Any]] = []
    pred_frames: list[pd.DataFrame] = []
    strat_frames: list[pd.DataFrame] = []
    resource_rows: list[dict[str, Any]] = []
    common_keys_summary: dict[str, int] = {}
    # Training windows recur across origins, history lengths and splits of the same site
    window_rows: dict[str, dict[int, tuple[dict[str, float], float] | None]] = {}

    for sp in splits:
        split_name = str(sp["split"])
        eval_map = {k: site_frames[k] for k in sp["eval_sites"]}
        train_sites: list[str] = list(sp["train_sites"])
        test_year: int | None = sp["test_year"]

        # Enumerate candidate origins for this split
        all_origins = _enumerate_candidate_origins(
            eval_map,
            target,
            horizon=int(horizon),
            stride=int(stride),
            lead_offsets=lo_tuple,
            min_history_hours=common_min_hours if test_year is None else min(h_days) * 24,
            target_aggregation=agg,
            vintage_tables=vintage_tables,
            met_cols=met_cols,
        )
        if test_year is not None:
            # In walk_forward_yearly, keep origins in years <= test_year that have max(h_days) history
            all_origins = [
                o
                for o in all_origins
                if o["issue_time"].year <= test_year
                and o["origin_idx"] >= (max(h_days) * 24 if common_samples else min(h_days) * 24)
            ]
        if len(all_origins) < 2:
            raise DataError(
                f"Split {split_name!r} has fewer than 2 complete valid origins ({len(all_origins)}) "
                f"after history_days={h_days} and horizon={horizon}."
            )

        # Sort chronologically for leak-free historical calibration prefix
        all_origins.sort(key=lambda o: (o["issue_time"], o["site"], o["lead_offset_hours"]))

        # Determine calibration vs test mask (strictly no overlap: cal valid_end < first test issue_time)
        if test_year is not None:
            test_mask = np.asarray(
                [o["issue_time"].year == test_year for o in all_origins], dtype=bool
            )
            if not bool(test_mask.any()):
                continue
            first_test_issue = min(
                o["issue_time"] for o, is_t in zip(all_origins, test_mask, strict=True) if is_t
            )
            cal_mask = np.asarray(
                [
                    (not is_t) and (o["valid_end"] < first_test_issue)
                    for o, is_t in zip(all_origins, test_mask, strict=True)
                ],
                dtype=bool,
            )
            if not bool(cal_mask.any()):
                # Fallback to chronological prefix of test year if prior year lacked complete origins
                test_indices = np.flatnonzero(test_mask)
                n_cal_local = max(1, int(round(len(test_indices) * float(calibration_frac))))
                cal_mask = np.zeros(len(all_origins), dtype=bool)
                cal_mask[test_indices[:n_cal_local]] = True
                test_mask = np.zeros(len(all_origins), dtype=bool)
                first_t = all_origins[test_indices[min(n_cal_local, len(test_indices) - 1)]][
                    "issue_time"
                ]
                for idx_o in test_indices[n_cal_local:]:
                    if all_origins[idx_o]["issue_time"] >= first_t:
                        test_mask[idx_o] = True
                cal_mask &= np.asarray([o["valid_end"] < first_t for o in all_origins], dtype=bool)
        else:
            unique_issues = sorted({o["issue_time"] for o in all_origins})
            if len(unique_issues) < 2:
                raise DataError(
                    f"Split {split_name!r} needs at least 2 distinct issue_time origins for holdout calibration."
                )
            n_cal_issues = max(
                1,
                min(
                    len(unique_issues) - 1, int(round(len(unique_issues) * float(calibration_frac)))
                ),
            )
            first_test_issue = unique_issues[n_cal_issues]
            test_mask = np.asarray(
                [o["issue_time"] >= first_test_issue for o in all_origins], dtype=bool
            )
            cal_mask = np.asarray(
                [o["valid_end"] < first_test_issue for o in all_origins], dtype=bool
            )
            if not bool(cal_mask.any()):
                # If stride < horizon caused valid_end >= first_test_issue, step test forward to first disjoint origin
                earliest_valid_end = min(o["valid_end"] for o in all_origins)
                disjoint_test = np.asarray(
                    [o["issue_time"] > earliest_valid_end for o in all_origins], dtype=bool
                )
                if bool(disjoint_test.any()):
                    first_test_issue = min(
                        o["issue_time"]
                        for o, is_t in zip(all_origins, disjoint_test, strict=True)
                        if is_t
                    )
                    test_mask = np.asarray(
                        [o["issue_time"] >= first_test_issue for o in all_origins], dtype=bool
                    )
                    cal_mask = np.asarray(
                        [o["valid_end"] < first_test_issue for o in all_origins], dtype=bool
                    )

        common_keys_summary[split_name] = int(test_mask.sum())

        # Precompute external cross-site training data strictly BEFORE first_test_issue
        # so leave-site-out never leaks contemporaneous future synoptic states into test.
        ext_hourly_x: list[pd.DataFrame] = []
        ext_hourly_y: list[pd.Series] = []
        ext_win_x: list[pd.DataFrame] = []
        ext_win_y: list[np.ndarray] = []
        if train_sites:
            for ts_name in train_sites:
                tdf_full = site_frames[ts_name]
                tdf = tdf_full.loc[tdf_full.index < first_test_issue]
                if tdf.empty:
                    continue
                hf = _build_hourly_lag_features(tdf, target, met_cols)
                valid_y = tdf[target].dropna()
                if len(valid_y) > 0:
                    ext_hourly_x.append(hf.loc[valid_y.index])
                    ext_hourly_y.append(valid_y)
                wx, wy = _collect_window_training_rows(
                    tdf,
                    target,
                    met_cols,
                    start_idx=horizon,
                    end_idx=len(tdf),
                    horizon=int(horizon),
                    step=max(int(stride), int(horizon)),
                    aggregation=agg,
                )
                if not wx.empty:
                    ext_win_x.append(wx)
                    ext_win_y.append(wy)

        # One reference for every model and history length: the windows of the longest history
        site_windows = {
            name: window_aggregates(frame[target].to_numpy(dtype=float), int(horizon), agg)
            for name, frame in eval_map.items()
        }

        def _reference_rows(
            origins: Sequence[Mapping[str, Any]],
            levels: np.ndarray,
            windows: Mapping[str, np.ndarray] = site_windows,
        ) -> np.ndarray:
            rows = []
            for o in origins:
                end = int(o["origin_idx"])
                start = max(0, end - max(h_days) * 24)
                past = windows[o["site"]][start : max(start, end - int(horizon) + 1)]
                rows.append(climatology_quantiles(past, levels))
            return np.vstack(rows)

        # Evaluate each (model, history_days) combination on the exact same origins
        for hist_d in h_days:
            hist_hours = int(hist_d) * 24
            if common_samples:
                run_origins = all_origins
                run_cal_mask = cal_mask
                run_test_mask = test_mask
            else:
                keep_h = np.asarray(
                    [int(o["origin_idx"]) >= hist_hours for o in all_origins], dtype=bool
                )
                run_origins = [o for o, k in zip(all_origins, keep_h, strict=True) if k]
                run_cal_mask = cal_mask[keep_h]
                run_test_mask = test_mask[keep_h]
                if not run_origins:
                    continue
            for model_name in model_list:
                # Some models do not vary with short history_days (e.g., tree_long_history),
                # but we still evaluate them on the exact same common origins so the table is complete.
                records: list[dict[str, Any]] = []
                raw_q_rows: list[np.ndarray] = []
                q_levels_used: np.ndarray = (
                    np.asarray(estimator.quantile_levels, dtype=float)
                    if (
                        estimator is not None
                        and model_name in ("chronos_aggregate", "hourly_proxy")
                    )
                    else _BASELINE_Q_LEVELS
                )

                with measure_resources(trace_memory=trace_memory) as res_stats:
                    if model_name == "persistence":
                        for o in run_origins:
                            df_s = eval_map[o["site"]]
                            s = int(o["origin_idx"])
                            y_past_all = (
                                df_s[target].iloc[max(0, s - hist_hours) : s].to_numpy(dtype=float)
                            )
                            prev_blk = (
                                df_s[target]
                                .iloc[max(0, s - int(horizon)) : s]
                                .to_numpy(dtype=float)
                            )
                            fin_prev = prev_blk[np.isfinite(prev_blk)]
                            pt = (
                                (
                                    float(np.max(fin_prev))
                                    if agg == "max"
                                    else float(np.mean(fin_prev))
                                )
                                if fin_prev.size > 0
                                else float(np.nanmedian(df_s[target].iloc[:s]))
                            )
                            # Consistent pre-origin target-aggregate volatility scale across all origins
                            scale = _historical_agg_volatility(
                                y_past_all, int(horizon), agg, fallback=max(abs(pt) * 0.15, 1.0)
                            )
                            q_row = _point_to_quantile_row(pt, scale, q_levels_used)
                            rv: ResolvedVintageWindow | None = o["resolved_vintage"]
                            records.append(
                                {
                                    "split": split_name,
                                    "site": o["site"],
                                    "model": model_name,
                                    "history_days": hist_d,
                                    "issue_time": o["issue_time"],
                                    "available_time": rv.met_available_time
                                    if rv is not None
                                    else o["issue_time"],
                                    "valid_start": o["valid_start"],
                                    "valid_end": o["valid_end"],
                                    "lead_hours": o["lead_hours"],
                                    "member": "det",
                                    "n_members": 1,
                                    "weather_source": rv.weather_source
                                    if rv is not None
                                    else w_source,
                                    "observed": o["observed"],
                                }
                            )
                            raw_q_rows.append(q_row)

                    elif model_name in ("chronos_aggregate", "hourly_proxy"):
                        assert estimator is not None
                        orig_ctx = int(estimator.context_length)
                        estimator.context_length = min(orig_ctx, hist_hours)
                        try:
                            # Batch origins by (total_h, lo_int) for consistent low-latency inference
                            grouped_idx: dict[tuple[int, int], list[int]] = {}
                            for idx_o, o in enumerate(run_origins):
                                lo_int = int(o["lead_offset_hours"])
                                grouped_idx.setdefault((lo_int + int(horizon), lo_int), []).append(
                                    idx_o
                                )
                            ordered_rec: list[dict[str, Any] | None] = [None] * len(run_origins)
                            ordered_q: list[np.ndarray | None] = [None] * len(run_origins)

                            for (total_h, lo_int), idx_list in grouped_idx.items():
                                batch_items: list[
                                    tuple[np.ndarray, pd.DataFrame, pd.DataFrame]
                                ] = []
                                slices: list[
                                    tuple[int, int, int, list[Any], ResolvedVintageWindow | None]
                                ] = []
                                for idx_o in idx_list:
                                    o = run_origins[idx_o]
                                    df_s = eval_map[o["site"]]
                                    s = int(o["origin_idx"])
                                    rv = o["resolved_vintage"]
                                    full_end = s + total_h
                                    ctx_start = max(0, s - int(estimator.context_length))
                                    past_df = df_s.iloc[ctx_start:s]
                                    hist_arr = past_df[target].to_numpy(dtype=np.float32)
                                    base_fut = df_s.iloc[s:full_end].copy()
                                    base_fut[target] = np.nan
                                    member_frames_map = (
                                        rv.member_frames
                                        if rv is not None
                                        else {"det": pd.DataFrame(index=base_fut.index)}
                                    )
                                    k0 = len(batch_items)
                                    for mf in member_frames_map.values():
                                        fut_m = base_fut.copy()
                                        for c in mf.columns:
                                            fut_m[c] = mf[c].to_numpy()
                                        batch_items.append((hist_arr, past_df, fut_m))
                                    slices.append(
                                        (
                                            idx_o,
                                            k0,
                                            len(batch_items),
                                            list(member_frames_map.keys()),
                                            rv,
                                        )
                                    )

                                if model_name == "chronos_aggregate":
                                    agg_indices = (
                                        list(range(lo_int, lo_int + int(horizon)))
                                        if lo_int > 0
                                        else None
                                    )
                                    batch_out = estimator._forecast_aggregate_blocks(
                                        batch_items,
                                        all_covs,
                                        total_h,
                                        past_only_cols=list(past_only_covariates or ()),
                                        aggregation=agg,
                                        aggregation_indices=agg_indices,
                                    )
                                else:
                                    p_only = list(past_only_covariates or ())
                                    hourly_out = (
                                        estimator._forecast_blocks(
                                            batch_items, all_covs, total_h, past_only_cols=p_only
                                        )
                                        if p_only
                                        else estimator._forecast_blocks(
                                            batch_items, all_covs, total_h
                                        )
                                    )
                                    sub_blk = hourly_out[:, :, lo_int : lo_int + int(horizon)]
                                    batch_out = (
                                        np.max(sub_blk, axis=2)
                                        if agg == "max"
                                        else np.mean(sub_blk, axis=2)
                                    )

                                for idx_o, k0, k1, mem_ids, rv in slices:
                                    o = run_origins[idx_o]
                                    if k1 - k0 == 1:
                                        q_row = np.asarray(batch_out[k0], dtype=float)
                                        member_lbl = str(mem_ids[0])
                                    else:
                                        q_row = mixture_quantiles(
                                            np.asarray(batch_out[k0:k1, :, None], dtype=float),
                                            q_levels_used,
                                            q_levels_used,
                                        )[:, 0]
                                        member_lbl = "ensemble_mixture"
                                    ordered_rec[idx_o] = {
                                        "split": split_name,
                                        "site": o["site"],
                                        "model": model_name,
                                        "history_days": hist_d,
                                        "issue_time": o["issue_time"],
                                        "available_time": rv.met_available_time
                                        if rv is not None
                                        else o["issue_time"],
                                        "valid_start": o["valid_start"],
                                        "valid_end": o["valid_end"],
                                        "lead_hours": o["lead_hours"],
                                        "member": member_lbl,
                                        "n_members": len(mem_ids),
                                        "weather_source": rv.weather_source
                                        if rv is not None
                                        else w_source,
                                        "observed": o["observed"],
                                    }
                                    ordered_q[idx_o] = q_row

                            records = [r for r in ordered_rec if r is not None]
                            raw_q_rows = [q for q in ordered_q if q is not None]
                        finally:
                            estimator.context_length = orig_ctx

                    elif model_name in ("tree_lagged", "tree_long_history"):
                        # Pre-fit cross-site long-history model once for leave_site_out when external sites exist
                        lso_pretrained: Any | None = None
                        if model_name == "tree_long_history" and ext_hourly_x:
                            X_ext = pd.concat(ext_hourly_x, ignore_index=True)
                            y_ext = pd.concat(ext_hourly_y, ignore_index=True)
                            lso_pretrained = _make_tree_regressor(seed=seed)
                            lso_pretrained.fit(X_ext, y_ext)

                        for o in run_origins:
                            df_s = eval_map[o["site"]]
                            s = int(o["origin_idx"])
                            lo_int = int(o["lead_offset_hours"])
                            rv = o["resolved_vintage"]
                            full_end = s + lo_int + int(horizon)
                            train_start = (
                                0 if model_name == "tree_long_history" else max(0, s - hist_hours)
                            )

                            if rv is not None:
                                member_frames_map = rv.member_frames
                            else:
                                member_frames_map = {
                                    "det": pd.DataFrame(index=df_s.index[s:full_end])
                                }

                            # Fit strictly pre-origin hourly model on [train_start, s)
                            if lso_pretrained is not None:
                                reg = lso_pretrained
                            else:
                                sub_df = df_s.iloc[train_start:full_end]
                                feats_train_all = _build_hourly_lag_features(
                                    sub_df, target, met_cols, origin=o["issue_time"]
                                )
                                y_hist = df_s[target].iloc[train_start:s].dropna()
                                if len(y_hist) < 8:
                                    reg = None
                                else:
                                    reg = _make_tree_regressor(seed=seed)
                                    X_tr = feats_train_all.loc[y_hist.index]
                                    reg.fit(X_tr, y_hist)

                            member_pts: list[float] = []
                            for mf in member_frames_map.values():
                                sub_df = df_s.iloc[max(0, s - 192) : full_end]
                                feats_m = _build_hourly_lag_features(
                                    sub_df,
                                    target,
                                    met_cols,
                                    future_override=mf if not mf.empty else None,
                                    origin=o["issue_time"],
                                )
                                X_pred = feats_m.loc[df_s.index[s + lo_int : full_end]]
                                if reg is None:
                                    member_pts.append(float(np.nanmedian(df_s[target].iloc[:s])))
                                else:
                                    hourly_pred = np.asarray(reg.predict(X_pred), dtype=float)
                                    member_pts.append(
                                        float(np.max(hourly_pred))
                                        if agg == "max"
                                        else float(np.mean(hourly_pred))
                                    )

                            # Consistent strictly causal pre-origin aggregate volatility scale
                            # (avoids in-sample vs out-of-sample scale jump during conformal calibration)
                            y_past_scale = (
                                df_s[target].iloc[max(0, s - hist_hours) : s].to_numpy(dtype=float)
                            )
                            scale = _historical_agg_volatility(
                                y_past_scale,
                                int(horizon),
                                agg,
                                fallback=max(abs(float(np.mean(member_pts))) * 0.15, 1.0),
                            )
                            if len(member_pts) == 1:
                                q_row = _point_to_quantile_row(member_pts[0], scale, q_levels_used)
                                member_lbl = str(next(iter(member_frames_map.keys())))
                            else:
                                mem_q = np.stack(
                                    [
                                        _point_to_quantile_row(p, scale, q_levels_used)[:, None]
                                        for p in member_pts
                                    ],
                                    axis=0,
                                )
                                q_row = mixture_quantiles(mem_q, q_levels_used, q_levels_used)[:, 0]
                                member_lbl = "ensemble_mixture"

                            records.append(
                                {
                                    "split": split_name,
                                    "site": o["site"],
                                    "model": model_name,
                                    "history_days": hist_d,
                                    "issue_time": o["issue_time"],
                                    "available_time": rv.met_available_time
                                    if rv is not None
                                    else o["issue_time"],
                                    "valid_start": o["valid_start"],
                                    "valid_end": o["valid_end"],
                                    "lead_hours": o["lead_hours"],
                                    "member": member_lbl,
                                    "n_members": len(member_frames_map),
                                    "weather_source": rv.weather_source
                                    if rv is not None
                                    else w_source,
                                    "observed": o["observed"],
                                }
                            )
                            raw_q_rows.append(q_row)

                    else:  # tree_direct_aggregate
                        # Direct window-level aggregate tree model (quantile regressors + conformal calibration)
                        lso_direct_models: dict[float, Any] | None = None
                        lso_direct_cols: list[str] = []
                        if ext_win_x:
                            X_dw = pd.concat(ext_win_x, ignore_index=True)
                            y_dw = np.concatenate(ext_win_y)
                            if len(y_dw) >= 6:
                                lso_direct_cols = list(X_dw.columns)
                                lso_direct_models = {}
                                for qa in (0.1, 0.5, 0.9):
                                    m_q = _make_tree_regressor(seed=seed, quantile_alpha=qa)
                                    m_q.fit(X_dw, y_dw)
                                    lso_direct_models[qa] = m_q

                        for o in run_origins:
                            df_s = eval_map[o["site"]]
                            s = int(o["origin_idx"])
                            lo_int = int(o["lead_offset_hours"])
                            rv = o["resolved_vintage"]
                            full_end = s + lo_int + int(horizon)
                            v_idx = df_s.index[s + lo_int : full_end]
                            train_start = max(0, s - hist_hours)

                            if rv is not None:
                                member_frames_map = {
                                    mid: mf.reindex(v_idx) for mid, mf in rv.member_frames.items()
                                }
                            else:
                                member_frames_map = {
                                    "det": df_s.loc[
                                        v_idx, [c for c in met_cols if c in df_s.columns]
                                    ]
                                }

                            if lso_direct_models is not None:
                                q_models = lso_direct_models
                                feat_cols = lso_direct_cols
                            else:
                                X_dw, y_dw = _collect_window_training_rows(
                                    df_s,
                                    target,
                                    met_cols,
                                    start_idx=train_start,
                                    end_idx=s,
                                    horizon=int(horizon),
                                    step=int(horizon),
                                    aggregation=agg,
                                    row_cache=window_rows.setdefault(o["site"], {}),
                                )
                                if len(y_dw) >= 6:
                                    feat_cols = list(X_dw.columns)
                                    q_models = {}
                                    for qa in (0.1, 0.5, 0.9):
                                        m_q = _make_tree_regressor(seed=seed, quantile_alpha=qa)
                                        m_q.fit(X_dw, y_dw)
                                        q_models[qa] = m_q
                                else:
                                    q_models = None
                                    feat_cols = []

                            y_past_scale = (
                                df_s[target].iloc[max(0, s - hist_hours) : s].to_numpy(dtype=float)
                            )
                            fallback_scale = _historical_agg_volatility(
                                y_past_scale, int(horizon), agg, fallback=1.0
                            )
                            mem_q_blocks: list[np.ndarray] = []
                            for mf in member_frames_map.values():
                                if q_models is None:
                                    prev_blk = (
                                        df_s[target]
                                        .iloc[max(0, s - int(horizon)) : s]
                                        .to_numpy(dtype=float)
                                    )
                                    fin_p = prev_blk[np.isfinite(prev_blk)]
                                    pt = (
                                        (
                                            float(np.max(fin_p))
                                            if agg == "max"
                                            else float(np.mean(fin_p))
                                        )
                                        if fin_p.size > 0
                                        else float(np.nanmedian(df_s[target].iloc[:s]))
                                    )
                                    mem_q_blocks.append(
                                        _point_to_quantile_row(pt, fallback_scale, q_levels_used)[
                                            :, None
                                        ]
                                    )
                                else:
                                    f_dict = _build_window_summary_features(
                                        df_s,
                                        target,
                                        met_cols,
                                        origin=o["issue_time"],
                                        valid_times=v_idx,
                                        horizon=int(horizon),
                                        aggregation=agg,
                                        future_met=mf,
                                    )
                                    X_one = pd.DataFrame([f_dict]).reindex(columns=feat_cols)
                                    p10 = float(q_models[0.1].predict(X_one)[0])
                                    p50 = float(q_models[0.5].predict(X_one)[0])
                                    p90 = float(q_models[0.9].predict(X_one)[0])
                                    # Guard against collapsed quantile trees on very short histories
                                    if p90 - p10 < 0.05 * fallback_scale:
                                        mem_q_blocks.append(
                                            _point_to_quantile_row(
                                                p50, fallback_scale, q_levels_used
                                            )[:, None]
                                        )
                                    else:
                                        knots_q = np.array([0.1, 0.5, 0.9], dtype=float)
                                        knots_v = np.maximum.accumulate(
                                            np.array([p10, p50, p90], dtype=float)
                                        )
                                        # Extrapolate 0.05 and 0.95 smoothly around p10..p90
                                        lo_slope = (knots_v[1] - knots_v[0]) / 0.4
                                        hi_slope = (knots_v[2] - knots_v[1]) / 0.4
                                        vals = np.interp(q_levels_used, knots_q, knots_v)
                                        below = q_levels_used < 0.1
                                        above = q_levels_used > 0.9
                                        if bool(below.any()):
                                            vals[below] = knots_v[0] - (
                                                0.1 - q_levels_used[below]
                                            ) * max(lo_slope, 1e-3)
                                        if bool(above.any()):
                                            vals[above] = knots_v[2] + (
                                                q_levels_used[above] - 0.9
                                            ) * max(hi_slope, 1e-3)
                                        mem_q_blocks.append(np.maximum.accumulate(vals)[:, None])

                            if len(mem_q_blocks) == 1:
                                q_row = mem_q_blocks[0][:, 0]
                                member_lbl = str(next(iter(member_frames_map.keys())))
                            else:
                                stacked = np.stack(mem_q_blocks, axis=0)
                                q_row = mixture_quantiles(stacked, q_levels_used, q_levels_used)[
                                    :, 0
                                ]
                                member_lbl = "ensemble_mixture"

                            records.append(
                                {
                                    "split": split_name,
                                    "site": o["site"],
                                    "model": model_name,
                                    "history_days": hist_d,
                                    "issue_time": o["issue_time"],
                                    "available_time": rv.met_available_time
                                    if rv is not None
                                    else o["issue_time"],
                                    "valid_start": o["valid_start"],
                                    "valid_end": o["valid_end"],
                                    "lead_hours": o["lead_hours"],
                                    "member": member_lbl,
                                    "n_members": len(member_frames_map),
                                    "weather_source": rv.weather_source
                                    if rv is not None
                                    else w_source,
                                    "observed": o["observed"],
                                }
                            )
                            raw_q_rows.append(q_row)

                q_ref = _reference_rows(run_origins, q_levels_used)
                preds_df, raw_sum, cal_sum, _cal_obj, _raw_q, cal_q = (
                    _calibrate_and_package_origin_records(
                        records,
                        raw_q_rows,
                        q_levels_used,
                        cal_mask=run_cal_mask,
                        test_mask=run_test_mask,
                        intervals=intervals,
                        thresholds=thresholds,
                        resources=res_stats,
                        q_reference=q_ref,
                    )
                )
                pred_frames.append(preds_df)
                resource_rows.append(
                    {
                        "split": split_name,
                        "model": model_name,
                        "history_days": hist_d,
                        "n_origins": len(records),
                        "latency_s": res_stats["latency_s"],
                        "latency_per_origin_ms": 1000.0
                        * res_stats["latency_s"]
                        / max(len(records), 1),
                        "peak_tracemalloc_mb": res_stats["peak_tracemalloc_mb"],
                        "peak_rss_mb": res_stats["peak_rss_mb"],
                        "rss_delta_mb": res_stats["rss_delta_mb"],
                    }
                )
                for is_cal, summ in ((False, raw_sum), (True, cal_sum)):
                    summary_rows.append(
                        {
                            "split": split_name,
                            "model": model_name,
                            "history_days": hist_d,
                            "calibrated": is_cal,
                            "weather_source": w_source,
                            "is_posthoc_weather": is_posthoc_weather(w_source),
                            "target_aggregation": agg,
                            **summ,
                        }
                    )

                eval_mask = preds_df["is_test"].to_numpy(dtype=bool)
                st_df = stratified_forecast_metrics(
                    preds_df.loc[eval_mask].reset_index(drop=True),
                    cal_q[eval_mask],
                    q_levels_used,
                    intervals=intervals,
                    thresholds=thresholds,
                    stratify_by=stratify_by,
                    pollution_bins=pollution_bins,
                    q_reference=q_ref[eval_mask],
                )
                st_df.insert(0, "history_days", hist_d)
                st_df.insert(0, "model", model_name)
                st_df.insert(0, "split", split_name)
                strat_frames.append(st_df)

    summary_df = pd.DataFrame(summary_rows)
    preds_all = pd.concat(pred_frames, ignore_index=True) if pred_frames else pd.DataFrame()
    strat_all = pd.concat(strat_frames, ignore_index=True) if strat_frames else pd.DataFrame()
    res_df = pd.DataFrame(resource_rows)

    # Adoption gate: require operational_forecast weather + held-out site gains before ever flipping defaults
    uses_operational = w_source == "operational_forecast"
    uses_heldout_site = split_mode == "leave_site_out"
    chronos_beats_all_mae = False
    chronos_beats_all_is80 = False
    chronos_beats_all_brier: bool | None = None
    if not summary_df.empty and "chronos_aggregate" in model_list:
        cal_only = summary_df[summary_df["calibrated"]]
        ch_rows = cal_only[cal_only["model"] == "chronos_aggregate"]
        base_rows = cal_only[cal_only["model"] != "chronos_aggregate"]
        if not ch_rows.empty and not base_rows.empty:
            chronos_beats_all_mae = bool(
                float(ch_rows["mae"].mean()) < float(base_rows.groupby("model")["mae"].mean().min())
            )
            if "interval_score_80" in cal_only.columns:
                chronos_beats_all_is80 = bool(
                    float(ch_rows["interval_score_80"].mean())
                    < float(base_rows.groupby("model")["interval_score_80"].mean().min())
                )
            if thresholds and "brier_score" in cal_only.columns:
                chronos_beats_all_brier = bool(
                    float(ch_rows["brier_score"].mean())
                    < float(base_rows.groupby("model")["brier_score"].mean().min())
                )

    brier_ok = True if chronos_beats_all_brier is None else chronos_beats_all_brier
    promotion_readiness = {
        "default_changed": False,
        "uses_operational_forecast_weather": uses_operational,
        "uses_heldout_site_split": uses_heldout_site,
        "chronos_beats_baselines_mae": chronos_beats_all_mae,
        "chronos_beats_baselines_interval_score_80": chronos_beats_all_is80,
        "chronos_beats_baselines_brier": chronos_beats_all_brier,
        "ready_for_default_adoption": bool(
            uses_operational
            and uses_heldout_site
            and chronos_beats_all_mae
            and chronos_beats_all_is80
            and brier_ok
        ),
    }

    return {
        "summary": summary_df,
        "predictions": preds_all,
        "stratified": strat_all,
        "resources": res_df,
        "common_sample_counts": common_keys_summary,
        "promotion_readiness": promotion_readiness,
    }
