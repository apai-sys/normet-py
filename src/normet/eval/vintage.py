"""Operational vintage-aware forecast tables, weather provenance, and probabilistic scoring."""

from __future__ import annotations

import sys
import time
import tracemalloc
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..core.exceptions import DataError
from ..core.verification import crps_from_quantiles, interval_score, pinball_loss

__all__ = [
    "AGGREGATE_TARGETS",
    "POSTHOC_WEATHER_SOURCES",
    "WEATHER_SOURCES",
    "ResolvedVintageWindow",
    "VintageForecastTable",
    "brier_score",
    "build_vintage_table_from_frame",
    "climatology_quantiles",
    "exceedance_probabilities",
    "exceedance_probability",
    "format_threshold_tag",
    "is_posthoc_weather",
    "measure_resources",
    "normalize_weather_source",
    "pollution_level_strata",
    "score_quantile_predictions",
    "season_from_timestamps",
    "stratified_forecast_metrics",
    "validate_aggregate_target",
    "window_aggregates",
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
    outer-tail model of :mod:`normet.core._quantile_math`.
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


def _index_step_hours(index: pd.Index) -> float:
    if len(index) < 2:
        return 1.0
    dt = pd.DatetimeIndex(index[:2])
    step_h = float((dt[1] - dt[0]).total_seconds() / 3600.0)
    return step_h if step_h > 0.0 else 1.0
