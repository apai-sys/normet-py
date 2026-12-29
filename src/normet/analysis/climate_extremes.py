"""Paired historical weather interventions and distributional air-quality summaries."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats

from ..core.engine import CounterfactualEngine, CounterfactualResult, EngineFit, resolve_engine
from ..core.exceptions import ConfigError, DataError
from ..core.hac import newey_west_se_slope
from ..core.met_coords import _is_time_feature
from ..core.specs import ReferenceClimateSpec
from ..core.time_align import _align_timestamp
from ..utils.prepare import process_date
from ._resampling import _extract_strata, _parse_stratify_by

__all__ = [
    "ClimatePenaltyResult",
    "DistributionalTailResult",
    "decompose_climate_penalty",
    "normalise_distributional_tails",
]

_COMPONENTS = ("emission_static", "emission_shifting", "climate_penalty")


@dataclass(frozen=True)
class ClimatePenaltyResult:
    """Timestamp levels, annualised slopes and pointwise monthly trend confidence bands.

    The offset ratio divides the penalty slope by the magnitude of a declining
    static slope. It is undefined for flat or increasing static levels.
    """

    df: pd.DataFrame
    trends: pd.DataFrame
    bands: pd.DataFrame
    climate_offset_ratio: float | None
    climate_penalty_dominant: bool | None
    metadata: dict[str, Any]


@dataclass(frozen=True)
class DistributionalTailResult:
    """Daily concentration distribution by period, with strict threshold exceedances."""

    df: pd.DataFrame
    tail_method: str
    threshold: float
    tail_mean_divergence: bool | None
    metadata: dict[str, Any]


def _integer(name: str, value: int, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ConfigError(f"{name} must be an integer >= {minimum}.")


def _dates(frame: pd.DataFrame) -> pd.DatetimeIndex:
    if not isinstance(frame, pd.DataFrame) or len(frame) == 0 or not frame.columns.is_unique:
        raise DataError("Expected a non-empty frame with distinct columns.")
    if isinstance(frame.index, pd.DatetimeIndex):
        idx = frame.index
        if "date" in frame and not idx.equals(pd.DatetimeIndex(frame["date"])):
            raise DataError("Conflicting date column and DatetimeIndex.")
    else:
        try:
            idx = pd.DatetimeIndex(process_date(frame)["date"])
        except (TypeError, ValueError) as exc:
            raise DataError("A dated frame is required.") from exc
    if idx.hasnans or not idx.is_unique or not idx.is_monotonic_increasing:
        raise DataError("Timestamps must be valid, unique and increasing.")
    return idx.rename("date")


def _bound(value: str, dates: pd.DatetimeIndex) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if stamp.tz is not None and dates.tz is None:
        stamp = stamp.tz_convert("UTC")
    return _align_timestamp(stamp, dates)


def _static_reference(
    frame: pd.DataFrame,
    dates: pd.DatetimeIndex,
    spec: ReferenceClimateSpec,
    pools: Mapping[str, pd.DataFrame] | None,
) -> tuple[pd.DataFrame | None, pd.Timestamp | None]:
    if spec.static_pool is not None:
        if pools is None or set(pools) != {spec.static_pool}:
            raise ConfigError(
                f"Bind exactly the static_pool {spec.static_pool!r} in resample_pools."
            )
        pool = pools[spec.static_pool]
        pool_dates = _dates(pool)
        if pool_dates.tz != dates.tz:
            raise ConfigError("The historical pool and record must use the same time zone.")
        return pool, pool_dates[-1]
    if pools is not None:
        raise ConfigError("resample_pools requires a named static_pool.")
    if spec.static_window is None:
        return None, None
    start, end = (_bound(s, dates) for s in spec.static_window)
    pool = frame.loc[(dates >= start) & (dates <= end)]
    if pool.empty:
        raise ConfigError("The static_window contains no observations.")
    return pool, end


def _evaluation_mask(frame: pd.DataFrame) -> np.ndarray:
    """Unlabelled frames are supplied by the caller as out-of-sample prediction rows."""
    if "set" not in frame:
        return np.ones(len(frame), dtype=bool)
    if not frame["set"].isin(["training", "embargo", "testing"]).all():
        raise ConfigError("Unrecognised split labels in the fitted frame.")
    testing = frame["set"].eq("testing").to_numpy(dtype=bool)
    if not testing.any() or not testing[np.argmax(testing) :].all():
        raise ConfigError("Use split_method='ts' with a final held-out testing block.")
    return testing


def _check_pool(
    target: pd.DataFrame,
    pool: pd.DataFrame,
    variables: list[str],
    spec: ReferenceClimateSpec,
    covariates: Sequence[str],
) -> None:
    if pool.empty or not set(variables) <= set(pool):
        raise ConfigError("Each climate pool needs rows and every selected weather variable.")
    required = variables.copy()
    strata = _parse_stratify_by(spec.stratify_by)
    support = len(pool)
    if strata:
        if set(strata).intersection({"value", "set", "date"}):
            raise ConfigError("Invalid stratify_by columns.")
        for source in (target, pool):
            if any(c in source and source[c].isna().any() for c in strata):
                raise DataError("Missing stratify_by values in climate comparison.")
        wanted = _extract_strata(target, strata, label="evaluation")
        available = _extract_strata(pool, strata, label="climate pool")
        counts = pd.Series(available).value_counts()
        if set(wanted) - set(counts.index):
            raise ConfigError("stratify_by has strata missing from a climate pool.")
        support = int(counts.loc[np.unique(wanted)].min())
    if spec.conditional_k is not None:
        fixed = [
            c
            for c in covariates
            if c not in variables
            and not _is_time_feature(c)
            and c in target
            and pd.api.types.is_numeric_dtype(target[c])
        ]
        if not fixed or any(
            c not in pool or not pd.api.types.is_numeric_dtype(pool[c]) for c in fixed
        ):
            raise ConfigError("conditional_k requires fixed numeric covariates in both pools.")
        if spec.conditional_k > support:
            raise ConfigError("conditional_k exceeds the available support in a climate pool.")
        if not np.isfinite(target[fixed].to_numpy(dtype=float)).all():
            raise DataError("Missing conditional_k covariates in the evaluation block.")
        required.extend(fixed)
    values = pool[required]
    if (
        values.isna().any().any()
        or not np.isfinite(values.select_dtypes("number").to_numpy(dtype=float)).all()
    ):
        raise DataError("Missing or non-finite climate pool values.")


def _climate_frame(
    engine: CounterfactualEngine,
    fit: EngineFit,
    spec: ReferenceClimateSpec,
    *,
    variables_resample: Sequence[str] | None,
    resample_pools: Mapping[str, pd.DataFrame] | None,
    n_samples: int,
    seed: int,
    options: Mapping[str, Any],
) -> pd.DataFrame:
    """Roll a trailing reference at month boundaries, keeping one fitted model."""
    if (
        not isinstance(fit, EngineFit)
        or fit.model is None
        or len(fit.species) != 1
        or not isinstance(engine, CounterfactualEngine)
        or not engine.capabilities().supports_paired
    ):
        raise ConfigError("Climate interventions require one fitted, paired single-species engine.")
    _integer("n_samples", n_samples, 1)
    _integer("seed", seed, 0)
    years = spec.shifting_window_years
    if years is None:
        raise ConfigError("A shifting climate window is required.")
    frame = fit.df
    dates = _dates(frame)
    covariates = fit.options.get("covariates", ())
    if set(covariates).intersection({"value", "date", "set", *fit.species}):
        raise ConfigError("Fitted covariates cannot include the target or reserved columns.")
    variables = (
        [c for c in covariates if not _is_time_feature(c)]
        if variables_resample is None
        else list(variables_resample)
    )
    reserved = {"date", "value", "set", *fit.species}
    if (
        isinstance(variables_resample, str)
        or not variables
        or len(set(variables)) != len(variables)
        or any(c in reserved or _is_time_feature(c) or c not in frame for c in variables)
        or (covariates and not set(variables) <= set(covariates))
    ):
        raise ConfigError("variables_resample must select distinct fitted weather covariates.")
    if set(_parse_stratify_by(spec.stratify_by)).intersection(fit.species):
        raise ConfigError("stratify_by cannot include the target.")
    static, end = _static_reference(frame, dates, spec, resample_pools)
    eligible = _evaluation_mask(frame)
    if end is not None:
        eligible &= dates > end
    kwargs = dict(options, variables_resample=variables, method="mc", n_samples=n_samples)
    for key in ("stratify_by", "conditional_k"):
        if (value := getattr(spec, key)) is not None:
            kwargs[key] = value
    pieces = []
    month_ids = dates.year * 12 + dates.month
    for month in month_ids[eligible].unique():
        positions = np.flatnonzero(eligible & (month_ids == month))
        stop = dates[positions[0]].normalize().replace(day=1)
        start = stop - pd.DateOffset(years=years)
        if start < dates[0].normalize():
            continue
        moving = frame.iloc[dates.searchsorted(start) : dates.searchsorted(stop)]
        block = replace(fit, df=frame.iloc[positions].copy())
        # A stable seed per calendar block makes earlier outputs invariant to appends.
        month_seed = int(np.random.SeedSequence([seed, int(month)]).generate_state(1)[0])
        results = []
        for pool in [moving] if static is None else [moving, static]:
            _check_pool(block.df, pool, variables, spec, covariates)
            result = engine.intervene(block, resample_df=pool, seed=month_seed, **kwargs)
            out = result.df
            if (
                result.species != fit.species
                or not out.columns.is_unique
                or "normalised" not in out
                or not out.index.equals(dates[positions])
                or not np.isfinite(out["normalised"].to_numpy(dtype=float)).all()
            ):
                raise DataError(
                    "Expected aligned, finite normalised levels for the fitted species."
                )
            results.append(out)
        piece = results[0].copy()
        piece.attrs.clear()
        piece["emission_shifting"] = piece["normalised"]
        if static is not None:
            piece["emission_static"] = results[1]["normalised"]
            piece["climate_penalty"] = piece["emission_shifting"] - piece["emission_static"]
        pieces.append(piece)
    if not pieces:
        raise ConfigError(
            f"{spec.mode} has no eligible rows after the history and holdout cutoffs."
        )
    output = pd.concat(pieces)
    output.attrs["reference_climate"] = spec.to_dict()
    output.attrs["climate_intervention"] = {
        "engine": engine.name,
        "variables_resample": variables,
        "n_samples": n_samples,
        "seed": seed,
        "sampling": options.get("sampling", "engine default"),
    }
    return output


def _penalty_summary(
    frame: pd.DataFrame,
    *,
    n_boot: int,
    block_length: int | None,
    confidence_level: float,
    seed: int,
) -> ClimatePenaltyResult:
    """Resample paired monthly OLS residuals on a circle with a fixed calendar design."""
    monthly = frame[list(_COMPONENTS)].groupby(pd.Grouper(freq="MS")).mean().dropna()
    n = len(monthly)
    metadata: dict[str, Any] = {
        **{str(k): v for k, v in frame.attrs.items()},
        "n_months": n,
        "confidence_level": confidence_level,
        "n_boot": n_boot,
        "window_end": "exclusive start of evaluation month",
    }
    if n < 3:
        metadata.update(
            status="unavailable", reason="Trends need at least three evaluation months."
        )
        return ClimatePenaltyResult(frame, pd.DataFrame(), pd.DataFrame(), None, None, metadata)
    size = block_length if block_length is not None else max(1, round(n ** (1 / 3)))
    if size >= n:
        raise ConfigError("block_length must be smaller than the number of evaluation months.")
    metadata.update(status="ok", block_length=size)
    y = monthly.to_numpy(dtype=float)
    index = pd.DatetimeIndex(monthly.index)
    months = (index.year * 12 + index.month).to_numpy(dtype=float)
    months -= months[0]
    metadata["missing_months"] = int(months[-1] + 1 - n)
    x = (months - months.mean()) / 12
    weights = x / (x @ x)
    center = y.mean(axis=0)
    slopes = weights @ (y - center)
    line = center + x[:, None] * slopes
    residuals = y - line
    rng = np.random.default_rng(seed)
    boot = np.empty((n_boot, 2, 3))
    for b in range(n_boot):
        starts = rng.integers(n, size=(n + size - 1) // size)
        indices = (starts[:, None] + np.arange(size)).ravel()[:n] % n
        errors = residuals[indices]
        boot[b, 0] = center + errors.mean(axis=0)
        boot[b, 1] = slopes + weights @ errors
    alpha = (1 - confidence_level) / 2
    quantiles = [alpha, 1 - alpha]
    rows = []
    bands = pd.DataFrame(index=monthly.index)
    for j, name in enumerate(_COMPONENTS):
        slope, se, lags = newey_west_se_slope(y[:, j], days=months)
        lo, hi = np.quantile(boot[:, 1, j], quantiles)
        rows.append(
            {
                "theil_sen": stats.theilslopes(y[:, j], x).slope,
                "hac_slope": 12 * slope,
                "hac_se": 12 * se,
                "hac_lags": lags,
                "ci_low": lo,
                "ci_high": hi,
            }
        )
        fitted = boot[:, 0, j, None] + x * boot[:, 1, j, None]
        bands[name] = line[:, j]
        bands[name + "_low"], bands[name + "_high"] = np.quantile(fitted, quantiles, axis=0)
    trends = pd.DataFrame(rows, index=list(_COMPONENTS))
    static, _, penalty = trends.hac_slope
    tol = 64 * np.finfo(float).eps * max(1.0, float(np.abs(y).max())) / np.ptp(x)
    ratio = float(penalty / -static) if static < -tol else None
    dominant = bool(penalty > tol and penalty >= abs(static) - tol)
    frame.attrs["climate_penalty"] = {
        "climate_offset_ratio": ratio,
        "climate_penalty_dominant": dominant,
    }
    return ClimatePenaltyResult(frame, trends, bands, ratio, dominant, metadata)


def decompose_climate_penalty(
    fit: EngineFit,
    climate_spec: ReferenceClimateSpec,
    *,
    engine: str | CounterfactualEngine = "tree",
    variables_resample: Sequence[str] | None = None,
    resample_pools: Mapping[str, pd.DataFrame] | None = None,
    n_samples: int = 300,
    sampling: Literal["iid", "balanced"] | None = None,
    seed: int = 7_654_321,
    n_boot: int = 499,
    block_length: int | None = None,
    confidence_level: float = 0.95,
) -> ClimatePenaltyResult:
    """Contrast historical and trailing weather on a single fitted response surface.

    Use a chronological testing suffix or an independently fitted model with an
    unlabelled prediction frame. The historical reference is an inclusive window
    or a dated pool in resample_pools. For each eligible month the moving pool
    spans the preceding shifting_window_years, ending before the first of the month.
    Both calls share the same model, timestamps and Monte Carlo seed.

    Trend inference uses equally weighted monthly means. Block length counts
    observed months. HAC lags retain elapsed calendar months. The circular
    bootstrap covers the linear trend conditional on the fitted model,
    excluding model-training uncertainty.
    """
    if (
        not isinstance(climate_spec, ReferenceClimateSpec)
        or climate_spec.mode != "dual_climate_penalty"
    ):
        raise ConfigError("Expected a dual_climate_penalty ReferenceClimateSpec.")
    _integer("n_boot", n_boot, 2)
    if block_length is not None:
        _integer("block_length", block_length, 1)
    if not isinstance(confidence_level, (int, float)) or not 0 < confidence_level < 1:
        raise ConfigError("confidence_level must lie in (0, 1).")
    options: dict[str, Any] = {"paired": False}
    if sampling is not None:
        if sampling not in ("iid", "balanced"):
            raise ConfigError("sampling must be iid or balanced.")
        options["sampling"] = sampling
    adapter = resolve_engine(engine) if isinstance(engine, str) else engine
    frame = _climate_frame(
        adapter,
        fit,
        climate_spec,
        variables_resample=variables_resample,
        resample_pools=resample_pools,
        n_samples=n_samples,
        seed=seed,
        options=options,
    )
    return _penalty_summary(
        frame,
        n_boot=n_boot,
        block_length=block_length,
        confidence_level=confidence_level,
        seed=seed,
    )


# WHO 2021, Table 3.26. Concentrations in µg/m³, except CO in mg/m³.
_WHO_2021 = {"PM25": 15.0, "PM10": 45.0, "NO2": 25.0, "SO2": 40.0, "CO": 4.0, "O3": 100.0}
_PERCENTILES = (50, 90, 95, 98, 99)


def _daily_draws(
    draws: np.ndarray,
    dates: pd.DatetimeIndex,
    *,
    ozone: bool,
    min_hours_per_day: int = 18,
) -> tuple[np.ndarray, pd.DatetimeIndex, int]:
    """Form daily values within each trajectory, never across weather replicates.

    For hourly inputs, days with at least ``min_hours_per_day`` valid hourly
    observations (default 18, matching the standard 75% WHO/EPA/DEFRA daily
    capture threshold) are averaged independently per trajectory; days with
    fewer hours are dropped and counted in the third return element.
    """
    _integer("min_hours_per_day", min_hours_per_day, 1)
    if min_hours_per_day > 24:
        raise ConfigError("min_hours_per_day must be between 1 and 24.")
    values = np.asarray(draws, dtype=float)
    if (
        values.ndim not in (2, 3)
        or min(values.shape) == 0
        or values.shape[-1] != len(dates)
        or not np.isfinite(values).all()
    ):
        raise DataError("Expected finite draws of shape (weather, [conditional,] time).")
    if dates.hasnans or not dates.is_unique or not dates.is_monotonic_increasing:
        raise DataError("Dates must be valid, unique and increasing.")
    days = dates.normalize()
    if days.is_unique:
        return values.reshape(values.shape[0], -1, len(days)), days, 0
    if ozone:
        raise ConfigError("Supply precomputed daily maximum 8-hour means for the O3 preset.")
    offsets = dates - days
    if (offsets % pd.Timedelta(hours=1) != pd.Timedelta(0)).any():
        raise DataError("Sub-daily draws must align to whole-hour timestamps.")
    reshaped = values.reshape(values.shape[0], -1, len(dates))
    codes, raw_unique = pd.factorize(days, sort=False)
    unique = pd.DatetimeIndex(raw_unique)
    counts = np.bincount(codes)
    if (counts > 25).any():
        raise DataError("Sub-daily draws must have at most one observation per hour.")
    if (
        len(days) == 24 * len(unique)
        and (counts == 24).all()
        and (offsets == pd.to_timedelta(np.tile(np.arange(24), len(unique)), unit="h")).all()
    ):
        hourly = reshaped.reshape(values.shape[0], -1, len(unique), 24)
        return _bounded_mean(hourly, axis=-1), unique, 0
    valid = counts >= min_hours_per_day
    dropped = int((~valid).sum())
    if not valid.any():
        raise DataError(
            f"No days meet min_hours_per_day={min_hours_per_day} "
            f"({len(unique)} incomplete day(s); max {int(counts.max())} hours)."
        )
    edges = np.r_[0, np.cumsum(counts)]
    kept_indices = np.flatnonzero(valid)
    daily = np.empty((reshaped.shape[0], reshaped.shape[1], len(kept_indices)), dtype=float)
    for out_pos, day_idx in enumerate(kept_indices):
        daily[..., out_pos] = _bounded_mean(
            reshaped[..., edges[day_idx] : edges[day_idx + 1]], axis=-1
        )
    return daily, unique[valid], dropped


def _bounded_mean(values: np.ndarray, *, axis: int) -> np.ndarray:
    """Keep exact ties at a strict threshold even when summation rounds up."""
    return np.clip(values.mean(axis=axis), values.min(axis=axis), values.max(axis=axis))


@dataclass(frozen=True)
class _Peaks:
    cutoff: float
    shape: float
    scale: float


def _fit_peaks(samples: np.ndarray, quantile: float) -> _Peaks:
    """Fit excesses exclusively in the pre-evaluation time block."""
    cutoff = float(np.quantile(samples, quantile, method="inverted_cdf"))
    excess = samples[samples > cutoff] - cutoff
    if excess.size < 20 or np.unique(excess).size < 3:
        raise DataError("POT needs at least 20 non-degenerate calibration exceedances.")
    shape, _, scale = stats.genpareto.fit(excess, floc=0)
    if (
        not np.isfinite([shape, scale]).all()
        or scale <= 0
        or not np.isfinite(stats.genpareto.logpdf(excess, shape, scale=scale)).all()
    ):
        raise DataError("Invalid GPD fit on the calibration block.")
    return _Peaks(cutoff, shape, scale)


def _summarise_period(
    values: np.ndarray, threshold: float, *, barycenter: bool, peaks: _Peaks | None
) -> dict[str, float]:
    # Each weather path has equal mass and an entire empirical conditional CDF.
    # Equal support sizes make the 1-D W2 quantile integral an exact rank average.
    paths = values.reshape(values.shape[0], -1)
    samples = _bounded_mean(np.sort(paths, axis=1), axis=0) if barycenter else paths.ravel()
    levels = np.asarray(_PERCENTILES) / 100
    estimates = np.quantile(samples, levels, method="inverted_cdf")
    probability = float(np.mean(samples > threshold))
    row = {"mean": float(samples.mean())}
    if peaks is not None:
        mass = float(np.mean(samples > peaks.cutoff))
        if mass <= 0.01:
            raise DataError(
                "POT cutoff leaves P99 outside the fitted tail in an evaluation period."
            )
        tail = levels > 1 - mass
        gpd = stats.genpareto(peaks.shape, scale=peaks.scale)
        estimates[tail] = peaks.cutoff + gpd.isf((1 - levels[tail]) / mass)
        if threshold > peaks.cutoff:
            probability = mass * float(gpd.sf(threshold - peaks.cutoff))
        if not np.isfinite(estimates).all() or not np.isfinite(probability):
            raise DataError("Non-finite GPD tail estimates.")
        row["tail_mass"] = mass
    row.update({f"p{p}": float(v) for p, v in zip(_PERCENTILES, estimates, strict=True)})
    row.update(
        exceedance_probability=probability, expected_exceedance_days=probability * values.shape[-1]
    )
    return row


def _divergence(frame: pd.DataFrame) -> bool | None:
    """Compare mean and P98 slopes within like seasons using a common year scale."""
    table = frame.reset_index()
    scores = table[["year", "mean", "p98"]].astype(float)
    if "season" in table:
        centered = scores - scores.groupby(table["season"]).transform("mean")
    else:
        centered = scores - scores.mean()
    if not centered.year.any():
        return None
    time, mean, high = centered.to_numpy(dtype=float).T
    slopes = np.array([time @ mean, time @ high]) / (time @ time)
    scales = np.abs(scores[["mean", "p98"]].to_numpy(dtype=float)).max(axis=0)
    if np.any(np.abs(slopes) <= 64 * np.finfo(float).eps * scales):
        return False
    return bool(np.sign(slopes[0]) != np.sign(slopes[1]))


def _pollutant_key(name: str) -> str:
    if not isinstance(name, str):
        raise ConfigError("pollutant must be a name.")
    return name.strip().upper().replace(".", "").replace("_", "")


def normalise_distributional_tails(
    draws: CounterfactualResult | np.ndarray,
    *,
    dates: pd.DatetimeIndex | None = None,
    tail_method: Literal[
        "mixture_quantile", "wasserstein_barycenter", "pot_gpd"
    ] = "mixture_quantile",
    period: Literal["year", "season"] = "year",
    threshold: float | Literal["WHO2021"] = "WHO2021",
    pollutant: str | None = None,
    calibration_end: str | None = None,
    pot_quantile: float | None = None,
    min_hours_per_day: int = 18,
) -> DistributionalTailResult:
    """Standardise tails from complete conditional samples on a common daily grid.

    Pass an engine result containing raw draws, or an array with axes
    (weather, time) or (weather, conditional replicate, time) and a DatetimeIndex.
    Each path must use the same reference climate and represent an out-of-sample
    trajectory. For each year or meteorological season, pool all equal-mass samples
    for the mixture inverse CDF, or average sorted path distributions for W2.
    December belongs to the following year's DJF.

    WHO2021 uses daily means in µg/m³ (CO in mg/m³) or daily maximum 8-hour
    means for O3. Hourly inputs are averaged separately per trajectory for every
    day with at least ``min_hours_per_day`` hours (default 18, matching standard
    75% daily air-quality data capture); days below this threshold are dropped
    and counted in ``metadata["n_days_dropped_incomplete"]``. A numeric threshold
    uses the supplied concentration units. Expected counts cover only represented
    days.

    POT requires a disjoint calibration block ending on calibration_end (inclusive).
    One subsequent day is embargoed. Fit a GPD above its empirical pot_quantile
    (default 0.90), then combine that fixed excess law with each held-out period's
    empirical bulk and exceedance mass. The mean is always empirical.
    """
    if tail_method not in ("mixture_quantile", "wasserstein_barycenter", "pot_gpd"):
        raise ConfigError(f"Unknown tail_method {tail_method!r}.")
    if period not in ("year", "season"):
        raise ConfigError("period must be 'year' or 'season'.")
    if isinstance(draws, CounterfactualResult):
        if dates is not None or len(draws.species) != 1 or draws.draws is None:
            raise ConfigError("Supply a single-species result with raw draws and its own dates.")
        dates = _dates(draws.df)
        if threshold == "WHO2021":
            species = _pollutant_key(draws.species[0])
            if pollutant is None:
                pollutant = draws.species[0]
            elif species in _WHO_2021 and _pollutant_key(pollutant) != species:
                raise ConfigError("WHO2021 pollutant conflicts with the result species.")
        array = draws.draws
    else:
        if not isinstance(dates, pd.DatetimeIndex):
            raise ConfigError("Array draws require dates as a DatetimeIndex.")
        array = draws
    ozone = False
    if threshold == "WHO2021":
        key = _pollutant_key(pollutant or "")
        if key not in _WHO_2021:
            raise ConfigError("WHO2021 requires a recognised pollutant or a numeric threshold.")
        level = _WHO_2021[key]
        ozone = key == "O3"
    else:
        if (
            pollutant is not None
            or isinstance(threshold, bool)
            or not isinstance(threshold, (float, int))
            or not np.isfinite(threshold)
        ):
            raise ConfigError("Use a finite threshold or select WHO2021 with a pollutant.")
        level = float(threshold)
    values, days, dropped_days = _daily_draws(
        array, dates, ozone=ozone, min_hours_per_day=min_hours_per_day
    )
    metadata: dict[str, Any] = {
        "period": period,
        "weather_draws": values.shape[0],
        "conditional_replicates": values.shape[1],
        "pollutant": pollutant,
        "threshold_source": threshold,
        "min_hours_per_day": min_hours_per_day,
        "n_days_retained": int(len(days)),
        "n_days_dropped_incomplete": dropped_days,
    }
    peaks = None
    if tail_method == "pot_gpd":
        if calibration_end is None:
            raise ConfigError("pot_gpd needs calibration_end before the evaluation period.")
        q = 0.9 if pot_quantile is None else pot_quantile
        if not isinstance(q, (float, int)) or not 0 < q < 1:
            raise ConfigError("pot_quantile must lie in (0, 1).")
        try:
            day = date.fromisoformat(calibration_end)
            if day.isoformat() != calibration_end:
                raise ValueError
            end = _bound(calibration_end, days)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ConfigError(
                "calibration_end must be an inclusive ISO date (YYYY-MM-DD)."
            ) from exc
        training = days <= end
        evaluation = days > end + pd.DateOffset(days=1)
        if training.sum() < 2 or not evaluation.any():
            raise ConfigError("POT requires earlier calibration days and a later held-out block.")
        peaks = _fit_peaks(values[..., training], q)
        metadata.update(
            calibration_end=str(end),
            embargo_days=1,
            pot_quantile=q,
            cutoff=peaks.cutoff,
            shape=peaks.shape,
            scale=peaks.scale,
        )
        values, days = values[..., evaluation], days[evaluation]
    elif calibration_end is not None or pot_quantile is not None:
        raise ConfigError("calibration_end and pot_quantile require pot_gpd.")

    labels = pd.DataFrame({"year": days.year})
    if period == "season":
        labels["year"] += (days.month == 12).astype(int)
        labels["season"] = np.array(["DJF", "MAM", "JJA", "SON"])[days.month % 12 // 3]
    rows = []
    for indices in labels.groupby(list(labels), sort=False).indices.values():
        summary = _summarise_period(
            values[..., indices],
            level,
            barycenter=tail_method == "wasserstein_barycenter",
            peaks=peaks,
        )
        rows.append({**labels.iloc[indices[0]].to_dict(), "n_days": len(indices), **summary})
    frame = pd.DataFrame(rows).set_index(list(labels))
    divergence = _divergence(frame)
    frame.attrs["distributional_tails"] = {"tail_mean_divergence": divergence}
    return DistributionalTailResult(frame, tail_method, level, divergence, metadata)
