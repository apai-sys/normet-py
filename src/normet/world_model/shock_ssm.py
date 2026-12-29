"""Sparse emission steps in a transformed, single-site concentration series.

The training block identifies weather and selects both penalties. Forward
estimates use only the right endpoint of each trailing window. A separate
retrospective inversion dates changes as of the last observation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.linalg import solve_banded
from scipy.special import gammaln, logsumexp

from ..core.exceptions import ConfigError, DataError, ModelError
from ..core.met_coords import _DIRECTIONS, _is_time_feature
from ._common import _gam_basis_apply, _gam_basis_fit

__all__ = ["ShockSSMConfig", "ShockSSMResult", "ShockSSMWorldModel"]


@dataclass(frozen=True)
class ShockSSMConfig:
    """Parameters in observation steps and latent concentration units.

    By default the first 14 days (at least 60 observations) form the training
    block. A contiguous training/testing split in the set column takes precedence.
    Leave either penalty unset to select it by training-block EBIC.
    """

    train_size: int | None = None
    embargo: int = 1
    transform: Literal["log", "identity"] = "log"
    n_knots: int = 4
    rounds: int = 3
    lambda_1: float | None = None
    lambda_2: float | None = None
    n_boot: int = 499
    block_length: int | None = None
    seed: int = 42

    def __post_init__(self) -> None:
        for name, minimum in (
            ("train_size", 40),
            ("embargo", 0),
            ("n_knots", 2),
            ("rounds", 2),
            ("n_boot", 20),
            ("block_length", 1),
            ("seed", 0),
        ):
            v = getattr(self, name)
            if v is None and name in ("train_size", "block_length"):
                continue
            if isinstance(v, bool) or not isinstance(v, int) or v < minimum:
                raise ConfigError(f"{name} must be an integer >= {minimum}.")
        if self.rounds > 3:
            raise ConfigError("rounds must be 2 or 3.")
        if self.transform not in ("log", "identity"):
            raise ConfigError("transform must be log or identity.")
        for name in ("lambda_1", "lambda_2"):
            v = getattr(self, name)
            if v is not None and (
                isinstance(v, bool) or not isinstance(v, (float, int)) or not isfinite(v) or v <= 0
            ):
                raise ConfigError(f"{name} must be finite and positive.")


@dataclass
class ShockSSMResult:
    """Forward counterfactuals and separate retrospective states and step intervals."""

    df: pd.DataFrame
    events: pd.DataFrame
    states: pd.DataFrame
    metadata: dict[str, Any]

    def to_normet_frame(self) -> pd.DataFrame:
        """Copy the concentration-scale outputs, retaining the calibration gap."""
        return self.df.copy()


def _bands(n: int, l2: float, rho: float) -> np.ndarray:
    # D2 D2' + I/(2 lambda_2) + rho D1 D1'. Both differences have n-2 rows.
    bands = np.empty((5, n - 2))
    bands[0] = bands[4] = 1.0
    bands[1] = bands[3] = -4.0 - rho
    bands[2] = 6.0 + 0.5 / l2 + 2.0 * rho
    return bands


def _transpose_diff(x: np.ndarray) -> np.ndarray:
    return -np.diff(x, axis=0, prepend=0.0, append=0.0)


def _admm(r: np.ndarray, l1: float, l2: float) -> tuple[np.ndarray, np.ndarray]:
    """Solve independent columns with time on axis zero, in O(T) per iteration.

    In the dual, p = 2 lambda_2 D2 trend and q = D1' p is constrained
    to the TV box [-lambda_1, lambda_1]. Split off a projected copy of q.
    The multiplier of that equality is D1 shock. At optimality the
    observation residual is D1' q. Anchor shock[0] = 0 to fix the free level.
    """
    n, count = r.shape
    rhs = np.diff(r, n=2, axis=0)
    p = solve_banded((2, 2), _bands(n, l2, 0), rhs)
    q = _transpose_diff(p)
    # Feasible unconstrained solutions already satisfy all KKT conditions.
    active = np.max(np.abs(q), axis=0) > l1
    shock = np.zeros((n, count))
    if active.any():
        # Dense jump solutions (small TV penalty) need a larger ADMM step.
        # Group by each column's own scale. A shared batch statistic would
        # allow later windows to change earlier stopping points.
        roughness = np.median(np.abs(np.diff(r, axis=0)), axis=0)
        steps = np.select([roughness > 10 * l1, roughness > l1], [16.0, 1.0], default=0.06)
        for rho in np.unique(steps[active]):
            cols = np.flatnonzero(active & (steps == rho))
            jumps = _tv_jumps(r[:, cols], q[:, cols], l1, l2, rho)
            shock[1:, cols] = np.cumsum(jumps, axis=0)
        # Solve once more conditional on the recovered jumps. This avoids
        # magnifying the ADMM stopping tolerance by a large curvature penalty.
        rhs = np.diff((r - shock)[:, active], n=2, axis=0)
        q[:, active] = _transpose_diff(solve_banded((2, 2), _bands(n, l2, 0), rhs))
    return r - shock - _transpose_diff(q), shock


def _tv_jumps(r: np.ndarray, q: np.ndarray, l1: float, l2: float, rho: float) -> np.ndarray:
    """Project dual gradients onto the TV box and return the multipliers."""
    bands = _bands(len(r), l2, rho)
    jumps = np.zeros_like(q)
    active = np.arange(r.shape[1])
    v = np.clip(q, -l1, l1)
    u = np.zeros_like(v)
    rhs = np.diff(r, n=2, axis=0)
    tol = 1e-7 * np.maximum(np.ptp(r, axis=0), 1e-8)
    for _ in range(5000):
        if not active.size:
            break
        p = solve_banded((2, 2), bands, rhs + rho * np.diff(v - u, axis=0), check_finite=False)
        q = _transpose_diff(p)
        relaxed = 1.7 * q - 0.7 * v + u
        projected = np.clip(relaxed, -l1, l1)
        u = relaxed - projected
        # Stop each column independently so later windows cannot change it.
        primal = np.max(np.abs(q - projected), axis=0)
        dual = rho * np.max(np.abs(np.diff(projected - v, axis=0)), axis=0)
        done = np.maximum(primal, dual) <= tol[active]
        v = projected
        if done.any():
            jumps[:, active[done]] = rho * u[:, done]
            active = active[~done]
            v, u, rhs = v[:, ~done], u[:, ~done], rhs[:, ~done]
    if active.size:
        raise ModelError("ShockSSM ADMM did not converge within 5000 iterations.")
    return jumps


def _scale(x: np.ndarray) -> float:
    return max(1e-9, 1.4826 * float(np.median(np.abs(x - np.median(x)))))


def _penalties(r: np.ndarray, per_day: float, cfg: ShockSSMConfig) -> tuple[float, float]:
    """Training-only extended BIC with a spectral estimate of smoother df."""
    if cfg.lambda_1 is not None and cfg.lambda_2 is not None:
        return cfg.lambda_1, cfg.lambda_2
    n = len(r)
    sigma = _scale(np.diff(r)) / np.sqrt(2)
    length = float(np.clip(2 * per_day, 6, 48))
    grid2 = [cfg.lambda_2] if cfg.lambda_2 else [(s * length) ** 4 / 2 for s in (0.5, 2)]
    freq = np.pi * np.arange(1, n - 1) / n
    choices = []
    for l2 in grid2:
        # Two unpenalised linear modes, remaining curvature modes approximated
        # by the frequency response of a second-difference smoother.
        df = 2 + np.sum(1 / (1 + 2 * l2 * (2 - 2 * np.cos(freq)) ** 2))
        unit = sigma * (2 * l2) ** 0.125
        grid1 = [cfg.lambda_1] if cfg.lambda_1 else [unit * s for s in (0.8, 1.6)]
        for l1 in grid1:
            trend, shock = _admm(r[:, None], l1, l2)
            k = np.count_nonzero(np.diff(shock[:, 0]))
            mse = np.mean((r - trend[:, 0] - shock[:, 0]) ** 2)
            log_models = gammaln(n) - gammaln(k + 1) - gammaln(n - k)
            score = n * np.log(max(mse, 1e-18)) + (df + k) * np.log(n) + 2 * log_models
            choices.append((score, float(l1), float(l2)))
    _, best1, best2 = min(choices)
    return best1, best2


def _highpass_fit(x: np.ndarray, y: np.ndarray, slopes: np.ndarray) -> np.ndarray:
    """Partial out calendar differences jointly with the weather splines.

    Huber reweighting bounds the influence of steps at weather transitions.
    """
    # A linear emission drift is an intercept in differences. Project it
    # out even when the calendar window spans a fractional cycle.
    dx = np.column_stack([np.diff(x, axis=0), np.ones(len(y) - 1)])
    dy = np.diff(y)
    w = np.ones_like(dy)
    # Penalise spline bends and harmonics. Leave the physical linear slopes
    # essentially unshrunk so clean linear responses do not create false steps.
    ridge = 0.1 * np.eye(dx.shape[1])
    ridge[slopes, slopes] = 1e-10
    ridge[-1, -1] = 0.0
    for _ in range(6):
        xt = dx.T * w
        beta = np.linalg.solve(xt @ dx + ridge, xt @ dy)
        error = dy - dx @ beta
        w = np.minimum(1.0, 1.5 * _scale(error) / np.maximum(np.abs(error), 1e-12))
    return beta[:-1]


def _numeric(frame: pd.DataFrame, name: str) -> np.ndarray:
    series = frame[name]
    if pd.api.types.is_datetime64_any_dtype(series) or pd.api.types.is_complex_dtype(series):
        raise DataError(f"Expected real numbers in {name!r}.")
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(values).all():
        raise DataError(f"Expected finite values in {name!r}.")
    return values


def _weather(frame: pd.DataFrame, cols: Sequence[str]) -> np.ndarray:
    if missing := set(cols).difference(frame):
        raise ConfigError(f"Missing meteorological predictors: {sorted(missing)}.")
    columns = []
    for name in cols:
        values = _numeric(frame, name)
        if name.lower().removesuffix("_era5") in _DIRECTIONS:
            angle = np.deg2rad(values % 360)
            columns.extend([np.cos(angle), np.sin(angle)])
        else:
            columns.append(values)
    return np.column_stack(columns)


def _calendar(index: pd.DatetimeIndex) -> np.ndarray:
    # Local clock phase, including the repeated hour at the end of DST.
    local = index.tz_localize(None)
    day = (local - local.normalize()).total_seconds().to_numpy() / 86400
    week = (index.dayofweek.to_numpy() + day) / 7
    angle = 2 * np.pi * np.column_stack([day, 2 * day, week, 2 * week])
    return np.column_stack([np.sin(angle), np.cos(angle)])


def _season(month: np.ndarray) -> np.ndarray:
    angle = 2 * np.pi * (month - 1) / 12
    return np.column_stack([np.ones_like(angle), np.sin(angle), np.cos(angle)])


def _time_index(df: pd.DataFrame) -> pd.DatetimeIndex | None:
    if not isinstance(df, pd.DataFrame) or df.empty or not df.columns.is_unique:
        raise DataError("Expected a nonempty frame with distinct columns.")
    if "date" in df:
        index = pd.DatetimeIndex(pd.to_datetime(df["date"], errors="coerce"))
        if isinstance(df.index, pd.DatetimeIndex) and not df.index.equals(index):
            raise DataError("Conflicting date column and DatetimeIndex.")
        return index
    return df.index if isinstance(df.index, pd.DatetimeIndex) else None


def _dates(df: pd.DataFrame) -> pd.DatetimeIndex:
    index = _time_index(df)
    if index is None:
        raise DataError("Expected a date column or DatetimeIndex.")
    if len(index) < 3 or index.hasnans or not index.is_monotonic_increasing or not index.is_unique:
        raise DataError("Expected strictly increasing unique dates.")
    if (index[1:] - index[:-1] != index[1] - index[0]).any():
        raise DataError("ShockSSM requires regularly spaced observations.")
    return index.rename("date")


def _train_size(df: pd.DataFrame, per_day: float, cfg: ShockSSMConfig) -> int:
    n = cfg.train_size
    if "set" in df:
        training = df["set"].eq("training").fillna(False).to_numpy(dtype=bool)
        split = int(training.sum())
        if (
            not training[:split].all()
            or not df["set"].iloc[split:].eq("testing").fillna(False).all()
        ):
            raise DataError("Expected contiguous training then testing blocks.")
        if n is not None and split != n:
            raise ConfigError("train_size conflicts with the labelled training block.")
        n = split
    if n is None:
        n = max(60, round(14 * per_day))
    if n < 40 or n + cfg.embargo >= len(df):
        raise DataError(
            "Need at least 40 training rows and a holdout after embargo. Set train_size."
        )
    if cfg.block_length is not None and cfg.block_length >= n:
        raise ConfigError("block_length must be shorter than the training block.")
    return n


@dataclass(frozen=True)
class _Step:
    start: int
    stop: int
    window: slice
    contrast: np.ndarray


def _bootstrap_errors(fit: _Fit, design: np.ndarray, steps: list[_Step]) -> np.ndarray:
    """Jointly propagate serial noise and uncertainty in the differenced head.

    Hold the selected knots, state paths and boundaries fixed. Refit the
    calendar/weather head on each synthetic training prefix only. Use the
    same residual draw in the step contrast, including any training overlap.
    """
    cfg, n = fit.config, fit.size
    rng = np.random.default_rng(cfg.seed)
    length = cfg.block_length or round(n ** (1 / 3))
    count = (len(design) + length - 1) // length
    training = design[:n]
    fitted = training @ fit.beta
    exposure = np.stack([step.contrast @ design[step.window] for step in steps])
    errors = np.empty((cfg.n_boot, len(steps)))
    for i in range(cfg.n_boot):
        starts = rng.integers(n, size=count)
        blocks = (starts[:, None] + np.arange(length)) % n
        noise = fit.noise[blocks.ravel()[: len(design)]]
        beta = _highpass_fit(training, fitted + noise[:n], fit.slopes)
        direct = np.array([step.contrast @ noise[step.window] for step in steps])
        errors[i] = direct - exposure @ (beta - fit.beta)
    return np.quantile(errors, [0.975, 0.025], axis=0).T


def _steps(r: np.ndarray, shock: np.ndarray, noise: np.ndarray) -> list[_Step]:
    """Find resolved TV changes and local contrasts for removing shrinkage."""
    # Report only resolved changes, not each nonzero subgradient fluctuation.
    threshold = max(3 * _scale(noise), 1e-5 * np.ptp(r))
    breaks = np.flatnonzero(np.abs(np.diff(shock)) > threshold) + 1
    bounds = np.r_[0, breaks, len(r)]
    steps = []
    j = 1
    while j <= len(breaks):
        left, start, stop = bounds[j - 1 : j + 2]
        j += 1
        width = min(start - left, stop - start, len(noise))
        if width < 3:
            continue
        # If the exit restores the previous level, both flanks identify
        # drift. Otherwise use only the plateaus either side of the step.
        closes = stop < len(r) and abs(shock[stop] - shock[start - 1]) <= threshold
        right = start + width
        if closes and stop - start <= len(noise):
            right = min(bounds[j + 1], stop + width)
        # Remove TV shrinkage. Keep the local linear contrast fixed across draws.
        x = np.arange(start - width, right)
        design = np.column_stack([np.ones_like(x), x - start, (x >= start) & (x < stop)])
        steps.append(_Step(start, stop, slice(start - width, right), np.linalg.pinv(design)[-1]))
        if closes:
            j += 1
    return steps


def _events(
    index: pd.DatetimeIndex,
    r: np.ndarray,
    shock: np.ndarray,
    fit: _Fit,
    design: np.ndarray,
) -> pd.DataFrame:
    """Refit local step contrasts conditional on the selected TV support."""
    fields = ["start", "end", "amplitude", "ci_low", "ci_high", "right_censored", "as_of"]
    if fit.config.transform == "log":
        fields.extend(["relative_change", "relative_low", "relative_high"])
    steps = _steps(r, shock, fit.noise)
    if not steps:
        return pd.DataFrame(columns=fields)
    rows = []
    errors = _bootstrap_errors(fit, design, steps)
    for step, quantiles in zip(steps, errors, strict=True):
        start, stop = step.start, step.stop
        amplitude = float(step.contrast @ r[step.window])
        low, high = amplitude - quantiles
        if low <= 0 <= high:
            continue
        row = dict(
            start=index[start],
            end=index[stop - 1],
            amplitude=amplitude,
            ci_low=low,
            ci_high=high,
            right_censored=stop == len(index),
            as_of=index[-1],
        )
        if fit.config.transform == "log":
            row.update(
                relative_change=np.expm1(amplitude),
                relative_low=np.expm1(low),
                relative_high=np.expm1(high),
            )
        rows.append(row)
    return pd.DataFrame(rows, columns=fields)


def _endpoints(r: np.ndarray, width: int, l1: float, l2: float) -> np.ndarray:
    """One-sided latent level at each date, using bounded working memory."""
    windows = np.lib.stride_tricks.sliding_window_view(r, width)
    levels = np.empty(len(windows))
    for i in range(0, len(windows), 256):
        trend, shock = _admm(windows[i : i + 256].T, l1, l2)
        levels[i : i + trend.shape[1]] = trend[-1] + shock[-1]
    return levels


@dataclass(frozen=True)
class _Fit:
    frame: pd.DataFrame
    target: str
    met: tuple[str, ...]
    size: int
    basis: dict[str, Any]
    phases: int
    beta: np.ndarray
    slopes: np.ndarray
    l1: float
    l2: float
    noise: np.ndarray
    phi: float
    config: ShockSSMConfig


def _design(index: pd.DatetimeIndex, weather: np.ndarray, phases: int) -> tuple[np.ndarray, int]:
    calendar = _calendar(index)
    phase = _season(index.month.to_numpy())[:, :phases]
    return np.column_stack([calendar, *(weather * f[:, None] for f in phase.T)]), calendar.shape[1]


def _encode(df: pd.DataFrame, target: str, config: ShockSSMConfig) -> np.ndarray:
    if target not in df:
        raise DataError(f"Missing target {target!r}.")
    y = _numeric(df, target)
    if config.transform == "identity":
        return y
    if (y <= 0).any():
        raise DataError("Log ShockSSM needs positive observations. Consider transform='identity'.")
    return np.log(y)


def _mean_shift(x: np.ndarray, cfg: ShockSSMConfig) -> np.ndarray:
    """Latent shift equivalent to the exact mean on the observation scale."""
    if cfg.transform == "log":
        return logsumexp(x, axis=0) - np.log(len(x))
    return x.mean(axis=0)


class ShockSSMWorldModel:
    """Fit a robust differenced weather head and invert sparse emission steps."""

    counterfactual_engine = "shock_ssm"

    def __init__(self, config: ShockSSMConfig | None = None):
        if config is not None and not isinstance(config, ShockSSMConfig):
            raise ConfigError("Expected a ShockSSMConfig.")
        self.config = config or ShockSSMConfig()
        self._fit: _Fit | None = None

    def fit(self, df: pd.DataFrame, target: str, covariates: Sequence[str]) -> ShockSSMWorldModel:
        """Calibrate on the initial chronological block and retain the evaluation frame."""
        if not isinstance(target, str) or not target or target in ("date", "set"):
            raise ConfigError("ShockSSM requires one target column.")
        if isinstance(covariates, str) or not all(isinstance(c, str) and c for c in covariates):
            raise ConfigError("Expected a sequence of predictor names.")
        met = tuple(c for c in covariates if not _is_time_feature(c))
        if not met or len(set(met)) != len(met) or {target, "date", "set"}.intersection(met):
            raise ConfigError("Specify distinct weather predictors excluding target, date and set.")
        cfg = self.config
        index = _dates(df)
        per_day = float(pd.Timedelta(days=1) / (index[1] - index[0]))
        n = _train_size(df, per_day, cfg)
        train = df.iloc[:n]
        y = _encode(train, target, cfg)
        weather, basis = _gam_basis_fit(_weather(train, met), n_knots=cfg.n_knots)
        # Only estimate annual modulation with at least half a year of weather.
        phases = 3 if n / per_day >= 180 else 1
        x, k = _design(index[:n], weather, phases)
        widths = [1 + len(knots) for knots in basis["knots"]]
        slopes = k + np.cumsum([0, *widths[:-1]])
        state = np.zeros(n)
        for iteration in range(cfg.rounds):
            beta = _highpass_fit(x, y - state, slopes)
            r = y - x @ beta
            if iteration == 0:
                l1, l2 = _penalties(r, per_day, cfg)
            trend, shock = _admm(r[:, None], l1, l2)
            state = trend[:, 0] + shock[:, 0]
        noise = r - state
        lag_power = float(noise[:-1] @ noise[:-1])
        phi = (
            float(np.clip(noise[1:] @ noise[:-1] / lag_power, -0.99, 0.99))
            if lag_power > 1e-16
            else 0.0
        )
        self._fit = _Fit(
            df.copy(), target, met, n, basis, phases, beta, slopes, l1, l2, noise, phi, cfg
        )
        return self

    def normalise(
        self,
        df: pd.DataFrame | None = None,
        *,
        pool_df: pd.DataFrame | None = None,
        paired: bool = True,
    ) -> ShockSSMResult:
        """Integrate fixed joint weather exactly, preserving observed noise when paired.

        A replacement record must include the original training prefix. Truncate
        the record here to date retrospective events at an earlier cutoff.
        """
        fit = self._fit
        if fit is None:
            raise ModelError("Fit ShockSSM before normalising.")
        if not isinstance(paired, bool):
            raise ConfigError("paired must be boolean.")
        cfg, n = fit.config, fit.size
        df = fit.frame if df is None else df
        index = _dates(df)
        train = fit.frame.iloc[:n]
        if not df.iloc[:n].equals(train) or len(df) <= n + cfg.embargo:
            raise DataError("Expected the fitted training prefix followed by an evaluation block.")
        ref = train if pool_df is None else pool_df
        times = _time_index(ref)
        if times is not None and (
            times.hasnans or times.tz != index.tz or times.max() > index[n - 1]
        ):
            raise DataError("Dated reference weather must lie within or before training.")
        if "set" in ref and not ref["set"].eq("training").fillna(False).all():
            raise DataError("A labelled reference pool may contain only training rows.")
        pool = _gam_basis_apply(_weather(ref, fit.met), fit.basis)
        weather = _gam_basis_apply(_weather(df, fit.met), fit.basis)
        design, k = _design(index, weather, fit.phases)
        monthly = _season(np.arange(1, 13))[:, : fit.phases] @ fit.beta[k:].reshape(fit.phases, -1)
        reference = _mean_shift(pool @ monthly.T, cfg)
        month = index.month.to_numpy() - 1
        z = _encode(df, fit.target, cfg)
        cal = design[:, :k] @ fit.beta[:k]
        h = np.sum(weather * monthly[month], axis=1)
        r = z - cal - h

        # Use separate, strictly trailing inversions for deployed estimates.
        first = n + cfg.embargo
        width = min(n, 96)
        level = _endpoints(r[first - width :], width, fit.l1, fit.l2)
        lagged = r[first - 1 : -1] - level[:-1]
        innovation = fit.noise[1:] - fit.phi * fit.noise[:-1]
        baseline = level[1:] + cal[first:] + fit.phi * lagged + _mean_shift(innovation, cfg)
        outputs = dict(normalised=baseline + reference[month[first:]], factual=baseline + h[first:])
        if paired:
            outputs["paired"] = (z - h)[first:] + reference[month[first:]]
        frame = pd.DataFrame({"observed": df[fit.target].to_numpy(dtype=float)}, index=index)
        for name, values in outputs.items():
            with np.errstate(over="ignore", under="ignore"):
                decoded = np.exp(values) if cfg.transform == "log" else values
            if not np.isfinite(decoded).all() or (cfg.transform == "log" and (decoded == 0).any()):
                raise ModelError(f"{name} exceeds the representable concentration range.")
            frame[name] = np.r_[np.full(first, np.nan), decoded]

        # Retrospective states use the entire supplied record and never feed back
        # into the weather coefficients, penalties, reference or forward outputs.
        t, s = _admm(r[:, None], fit.l1, fit.l2)
        eta = r - t[:, 0] - s[:, 0]
        states = pd.DataFrame(
            dict(
                trend=t[:, 0],
                shock=s[:, 0],
                calendar=cal,
                weather=h,
                eta=eta,
                innovation=eta - fit.phi * np.r_[0.0, eta[:-1]],
            ),
            index=index,
        )
        events = _events(index, r, s[:, 0], fit, design)
        metadata = dict(
            method="exact",
            paired=paired,
            train_end=index[n - 1],
            evaluation_start=index[first],
            retrospective_as_of=index[-1],
            window=width,
            reference_size=len(ref),
            transform=cfg.transform,
            rounds=cfg.rounds,
            phi=fit.phi,
            penalty_selection="fixed" if cfg.lambda_1 and cfg.lambda_2 else "ebic",
            lambda_1=fit.l1,
            lambda_2=fit.l2,
            block_length=cfg.block_length or round(n ** (1 / 3)),
            n_boot=cfg.n_boot,
        )
        return ShockSSMResult(frame, events, states, metadata)
