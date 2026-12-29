"""Sparse emission steps in a transformed, single-site concentration series.

The training block identifies weather and selects both penalties. Forward
estimates use only the right endpoint of each trailing window. A separate
retrospective inversion dates changes as of the last observation. Missing
regular-grid timestamps and NaN observations are handled natively via masked
state-space inversion without fabricating target values.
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
from sklearn.ensemble import HistGradientBoostingRegressor

from ..core.exceptions import ConfigError, DataError, ModelError
from ..core.met_coords import _DIRECTIONS, _is_time_feature

__all__ = ["ShockSSMConfig", "ShockSSMResult", "ShockSSMWorldModel"]

_SPEED_NAMES = {"ws", "wind_speed", "windspeed"}
_BLH_NAMES = {"blh", "pblh", "boundary_layer_height", "mixdepth"}


@dataclass(frozen=True)
class ShockSSMConfig:
    """Parameters in observation steps and latent concentration units.

    By default the first 14 days (at least 60 grid steps) form the training
    block. A contiguous training/testing split in the ``set`` column takes
    precedence. Leave either penalty unset to select it by training-block
    AR(1)-aware EBIC. Set ``met_head="tree"`` for strongly nonlinear urban
    dispersion (e.g. street-canyon wind direction x speed x BLH interactions).
    """

    train_size: int | None = None
    embargo: int = 1
    transform: Literal["log", "identity"] = "log"
    met_head: Literal["gam", "tree"] = "gam"
    allow_gaps: bool = True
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
        if self.met_head not in ("gam", "tree"):
            raise ConfigError("met_head must be gam or tree.")
        if not isinstance(self.allow_gaps, bool):
            raise ConfigError("allow_gaps must be boolean.")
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
            jumps = _tv_jumps(r[:, cols], q[:, cols], l1, l2, float(rho))
            shock[1:, cols] = np.cumsum(jumps, axis=0)
        # Solve once more conditional on the recovered jumps. This avoids
        # magnifying the ADMM stopping tolerance by a large curvature penalty.
        rhs = np.diff((r - shock)[:, active], n=2, axis=0)
        q[:, active] = _transpose_diff(solve_banded((2, 2), _bands(n, l2, 0), rhs))
    return r - shock - _transpose_diff(q), shock


def _tv_jumps_single(
    r_col: np.ndarray, q_col: np.ndarray, l1: float, l2: float, rho: float
) -> np.ndarray:
    """Adaptive-rho fallback for a single stiff column (batch-independent)."""
    n = len(r_col)
    rhs = np.diff(r_col, n=2)
    v = np.clip(q_col, -l1, l1)
    u = np.zeros_like(v)
    tol = 1e-7 * max(float(np.ptp(r_col)), 1e-8)
    bands = _bands(n, l2, rho)
    for it in range(6000):
        p = solve_banded((2, 2), bands, rhs + rho * np.diff(v - u), check_finite=False)
        q = _transpose_diff(p)
        relaxed = 1.7 * q - 0.7 * v + u
        proj = np.clip(relaxed, -l1, l1)
        u = relaxed - proj
        primal = float(np.max(np.abs(q - proj)))
        dual = float(rho * np.max(np.abs(np.diff(proj - v))))
        v = proj
        if max(primal, dual) <= tol:
            return rho * u
        if (it + 1) % 40 == 0 and primal > 0 and dual > 0:
            if primal > 10.0 * dual and rho < 1e4:
                rho *= 2.0
                u *= 0.5
                bands = _bands(n, l2, rho)
            elif dual > 10.0 * primal and rho > 1e-5:
                rho *= 0.5
                u *= 2.0
                bands = _bands(n, l2, rho)
    raise ModelError("ShockSSM ADMM did not converge within 6000 iterations.")


def _tv_jumps(r: np.ndarray, q: np.ndarray, l1: float, l2: float, rho: float) -> np.ndarray:
    """Project dual gradients onto the TV box and return the multipliers."""
    bands = _bands(len(r), l2, rho)
    jumps = np.zeros_like(q)
    active = np.arange(r.shape[1])
    v = np.clip(q, -l1, l1)
    u = np.zeros_like(v)
    rhs = np.diff(r, n=2, axis=0)
    tol = 1e-7 * np.maximum(np.ptp(r, axis=0), 1e-8)
    for _ in range(2500):
        if not active.size:
            break
        p = solve_banded((2, 2), bands, rhs + rho * np.diff(v - u, axis=0), check_finite=False)
        q_cur = _transpose_diff(p)
        relaxed = 1.7 * q_cur - 0.7 * v + u
        projected = np.clip(relaxed, -l1, l1)
        u = relaxed - projected
        # Stop each column independently so later windows cannot change it.
        primal = np.max(np.abs(q_cur - projected), axis=0)
        dual = rho * np.max(np.abs(np.diff(projected - v, axis=0)), axis=0)
        done = np.maximum(primal, dual) <= tol[active]
        v = projected
        if done.any():
            jumps[:, active[done]] = rho * u[:, done]
            active = active[~done]
            v, u, rhs = v[:, ~done], u[:, ~done], rhs[:, ~done]
    # Any remaining stiff columns are solved independently with residual balancing.
    for col in active:
        jumps[:, col] = _tv_jumps_single(r[:, col], q[:, col], l1, l2, rho)
    return jumps


def _masked_admm_batch(
    r_mat: np.ndarray,
    w_mat: np.ndarray,
    l1: float,
    l2: float,
    *,
    max_iter: int = 15,
    tol: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized masked dual-MM ADMM for a batch of columns (shape ``(width, k)``).

    Each column uses its own convergence mask and scale so columns remain
    independent (future trailing windows cannot alter earlier estimates).
    """
    n, k = r_mat.shape
    idx = np.arange(n, dtype=float)
    r_work = np.empty((n, k), dtype=float)
    scales = np.empty(k, dtype=float)
    for j in range(k):
        wj = w_mat[:, j]
        rj = r_mat[:, j]
        r_work[:, j] = np.interp(idx, idx[wj], rj[wj])
        scales[j] = max(float(np.ptp(rj[wj])), 1e-8)
    trend = np.zeros((n, k), dtype=float)
    shock = np.zeros((n, k), dtype=float)
    active = np.arange(k)
    for _ in range(max_iter):
        if not active.size:
            break
        t_cur, s_cur = _admm(r_work[:, active], l1, l2)
        pred = t_cur + s_cur
        w_act = w_mat[:, active]
        diff = np.where(~w_act, np.abs(pred - r_work[:, active]), 0.0).max(axis=0)
        r_sub = r_work[:, active]
        r_sub[~w_act] = pred[~w_act]
        r_work[:, active] = r_sub
        done = diff <= tol * scales[active]
        trend[:, active] = t_cur
        shock[:, active] = s_cur
        active = active[~done]
    return trend, shock


def _masked_admm(
    r: np.ndarray,
    mask: np.ndarray,
    l1: float,
    l2: float,
    *,
    max_iter: int = 50,
    tol: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact masked trend+shock inversion via convex MM over the dual banded solver.

    At convergence, unobserved entries satisfy ``r_work[~mask] == trend[~mask] + shock[~mask]``,
    so their data-fidelity residuals vanish identically (exact masked KKT optimality).
    """
    arr = np.asarray(r, dtype=float)
    w = np.asarray(mask, dtype=bool)
    if w.all():
        t, s = _admm(arr[:, None], l1, l2)
        return t[:, 0], s[:, 0]
    if w.sum() < 3:
        raise DataError("Need at least three observed timestamps for state inversion.")
    idx = np.arange(len(arr), dtype=float)
    r_work = np.interp(idx, idx[w], arr[w])
    scale = max(float(np.ptp(arr[w])), 1e-8)
    trend = np.zeros_like(arr)
    shock = np.zeros_like(arr)
    for _ in range(max_iter):
        t_mat, s_mat = _admm(r_work[:, None], l1, l2)
        trend, shock = t_mat[:, 0], s_mat[:, 0]
        pred = trend + shock
        diff = float(np.max(np.abs(pred[~w] - r_work[~w])))
        r_work[~w] = pred[~w]
        if diff <= tol * scale:
            break
    return trend, shock


def _scale(x: np.ndarray) -> float:
    return max(1e-9, 1.4826 * float(np.median(np.abs(x - np.median(x)))))


def _estimate_ar1(eta: np.ndarray, mask: np.ndarray) -> float:
    """Estimate lag-1 autocorrelation on consecutive observed residual pairs."""
    pair = mask[1:] & mask[:-1]
    if int(pair.sum()) < 8:
        return 0.0
    prev = eta[:-1][pair]
    curr = eta[1:][pair]
    denom = float(prev @ prev)
    if denom <= 1e-16:
        return 0.0
    return float(np.clip(float(curr @ prev) / denom, -0.95, 0.95))


def _robust_ar1(r: np.ndarray, mask: np.ndarray) -> float:
    """Shock- and drift-immune lag-1 autocorrelation from MAD of 1st and 2nd differences.

    For an AR(1) noise process with sparse piecewise-constant jumps, jumps affect
    only O(K) differences out of n, so Var(D2 eta) / Var(D1 eta) = 3 - phi is
    identifiable via robust MAD ratios even when a large step falls inside training.
    """
    pair = mask[1:] & mask[:-1]
    triple = mask[2:] & mask[1:-1] & mask[:-2]
    if int(pair.sum()) < 12 or int(triple.sum()) < 12:
        return 0.0
    s1 = _scale(np.diff(r)[pair])
    s2 = _scale(np.diff(r, n=2)[triple])
    if s1 <= 1e-12:
        return 0.0
    ratio2 = (s2 / s1) ** 2
    return float(np.clip(3.0 - ratio2, -0.95, 0.90))


def _penalties(
    r: np.ndarray, mask: np.ndarray, per_day: float, cfg: ShockSSMConfig
) -> tuple[float, float]:
    """Training-only AR(1)-aware extended BIC with spectral smoother df."""
    if cfg.lambda_1 is not None and cfg.lambda_2 is not None:
        return cfg.lambda_1, cfg.lambda_2
    n = len(r)
    n_obs = int(mask.sum())
    pair = mask[1:] & mask[:-1]
    length = float(np.clip(2 * per_day, 6, 48))
    grid2 = [cfg.lambda_2] if cfg.lambda_2 else [(s * length) ** 4 / 2 for s in (0.5, 2.0)]
    sigma_diff = _scale(np.diff(r)[pair]) / np.sqrt(2.0) if pair.any() else _scale(r[mask])
    phi_pos = max(0.0, _robust_ar1(r, mask))
    # Preserve tight white-noise scaling for low/moderate-AR series; inflate to
    # exact AR(1) long-run standard deviation when strong persistence (phi > 0.55)
    # is present so hourly weather excursions do not trigger false shocks.
    if phi_pos > 0.55:
        sigma_eff = max(sigma_diff, sigma_diff * np.sqrt(1.0 + phi_pos) / max(1.0 - phi_pos, 0.20))
        l1_mults: tuple[float, ...] = (1.2, 2.0, 2.8)
    else:
        sigma_eff = sigma_diff
        l1_mults = (0.8, 1.6)
    freq = np.pi * np.arange(1, n - 1) / n
    choices = []
    for l2 in grid2:
        df = 2 + np.sum(1 / (1 + 2 * l2 * (2 - 2 * np.cos(freq)) ** 2))
        unit = sigma_eff * (2 * l2) ** 0.125
        grid1 = [cfg.lambda_1] if cfg.lambda_1 else [unit * s for s in l1_mults]
        for l1 in grid1:
            trend, shock = _masked_admm(r, mask, l1, l2)
            eta = r - trend - shock
            if phi_pos > 0.55 and int(pair.sum()) >= 8:
                innov = eta[1:][pair] - phi_pos * eta[:-1][pair]
                mse = float(np.mean(innov**2))
                n_lik = int(pair.sum())
            else:
                mse = float(np.mean(eta[mask] ** 2))
                n_lik = n_obs
            k = int(np.count_nonzero(np.abs(np.diff(shock)) > 1e-6))
            k_eff = min(k, n_lik - 1)
            log_models = gammaln(n_lik) - gammaln(k_eff + 1) - gammaln(n_lik - k_eff)
            score = n_lik * np.log(max(mse, 1e-18)) + (df + k_eff) * np.log(n_lik) + 2 * log_models
            choices.append((float(score), float(l1), float(l2)))
    _, best1, best2 = min(choices)
    return best1, best2


def _highpass_fit(
    x: np.ndarray, y: np.ndarray, slopes: np.ndarray, mask: np.ndarray | None = None
) -> np.ndarray:
    """Partial out calendar differences jointly with weather splines on consecutive pairs.

    Huber reweighting bounds the influence of steps at weather transitions.
    """
    n = len(y)
    pair = np.ones(n - 1, dtype=bool) if mask is None else mask[1:] & mask[:-1]
    if int(pair.sum()) < 3:
        raise DataError(
            "Insufficient consecutive observed training rows for differenced weather fit."
        )
    dx = np.column_stack([np.diff(x, axis=0)[pair], np.ones(int(pair.sum()))])
    dy = np.diff(y)[pair]
    w = np.ones_like(dy)
    # Penalise spline bends and harmonics more strongly when p/n is high, while
    # keeping primary linear weather slopes essentially unshrunk.
    bend_ridge = max(0.1, 1.5 * dx.shape[1] / max(len(dy), 1))
    ridge = bend_ridge * np.eye(dx.shape[1])
    ridge[slopes, slopes] = 1e-10
    ridge[-1, -1] = 0.0
    for _ in range(6):
        xt = dx.T * w
        beta = np.linalg.solve(xt @ dx + ridge, xt @ dy)
        error = dy - dx @ beta
        w = np.minimum(1.0, 1.5 * _scale(error) / np.maximum(np.abs(error), 1e-12))
    return beta[:-1]


def _numeric(frame: pd.DataFrame, name: str, *, allow_nan: bool = False) -> np.ndarray:
    series = frame[name]
    if pd.api.types.is_datetime64_any_dtype(series) or pd.api.types.is_complex_dtype(series):
        raise DataError(f"Expected real numbers in {name!r}.")
    raw_na = pd.isna(series).to_numpy(dtype=bool)
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    # Reject non-numeric strings coerced into NaN even when allow_nan=True.
    if (np.isnan(values) & ~raw_na).any():
        raise DataError(f"Expected real numbers in {name!r}.")
    if np.isinf(values).any():
        raise DataError(f"Expected finite values in {name!r}.")
    if not allow_nan and np.isnan(values).any():
        raise DataError(f"Expected finite values in {name!r}.")
    return values


def _weather(
    frame: pd.DataFrame, cols: Sequence[str], *, allow_nan: bool = False
) -> tuple[np.ndarray, int]:
    """Extract weather predictors plus periodic wind-vector/ventilation interactions.

    Returns ``(matrix, n_primary)`` where the first ``n_primary`` columns are
    direct weather variables (including circular ``cos/sin`` for wind direction)
    and any trailing columns are derived interactions regularized as bends.
    """
    if missing := set(cols).difference(frame):
        raise ConfigError(f"Missing meteorological predictors: {sorted(missing)}.")
    columns: list[np.ndarray] = []
    raw_map: dict[str, np.ndarray] = {}
    for name in cols:
        values = _numeric(frame, name, allow_nan=allow_nan)
        key = name.lower().removesuffix("_era5")
        raw_map[key] = values
        if key in _DIRECTIONS:
            angle = np.deg2rad(values % 360)
            columns.extend([np.cos(angle), np.sin(angle)])
        else:
            columns.append(values)
    n_primary = len(columns)
    # When wind speed and direction are both present, add periodic wind-vector
    # components (u, v) and second-harmonic canyon alignment (plus ventilation
    # proxy when BLH is also available). Strictly 360-degree periodic in wd.
    ws_k = next((k for k in raw_map if k in _SPEED_NAMES), None)
    wd_k = next((k for k in raw_map if k in _DIRECTIONS), None)
    blh_k = next((k for k in raw_map if k in _BLH_NAMES), None)
    if ws_k is not None and wd_k is not None:
        angle = np.deg2rad(raw_map[wd_k] % 360)
        ws_v = raw_map[ws_k]
        columns.extend(
            [ws_v * np.cos(angle), ws_v * np.sin(angle), np.cos(2 * angle), np.sin(2 * angle)]
        )
        if blh_k is not None:
            vent = np.maximum(ws_v, 0.0) * np.maximum(raw_map[blh_k], 0.0)
            columns.append(np.log1p(vent))
    return np.column_stack(columns), n_primary


def _dedup_knots(q: np.ndarray, *, min_gap: float = 1e-5) -> np.ndarray:
    kept: list[float] = []
    for val in np.sort(q):
        v = float(val)
        if np.isfinite(v) and (not kept or v - kept[-1] >= min_gap):
            kept.append(v)
    return np.asarray(kept, dtype=float)


def _bounded_gam_fit(
    x: np.ndarray, *, n_knots: int = 4, mask: np.ndarray | None = None
) -> tuple[np.ndarray, dict[str, Any]]:
    """Standardize weather on finite training rows and build continuous linear spline knots."""
    ok = np.isfinite(x).all(axis=1) if mask is None else (mask & np.isfinite(x).all(axis=1))
    if not ok.any():
        raise DataError("No finite meteorological training rows.")
    x_ok = x[ok]
    mu = np.mean(x_ok, axis=0)
    sd = np.std(x_ok, axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    z_ok = (x_ok - mu) / sd
    q_probs = np.linspace(0.10, 0.90, max(2, int(n_knots)))
    knots = [_dedup_knots(np.quantile(z_ok[:, j], q_probs)) for j in range(z_ok.shape[1])]
    state: dict[str, Any] = {"mu": mu, "sd": sd, "knots": knots}
    return _bounded_gam_apply(x, state), state


def _bounded_gam_apply(x: np.ndarray, state: dict[str, Any]) -> np.ndarray:
    mu, sd = state["mu"], state["sd"]
    filled = np.where(np.isfinite(x), x, mu[None, :])
    z = (filled - mu[None, :]) / sd[None, :]
    return np.column_stack(
        [
            term
            for j, ks in enumerate(state["knots"])
            for term in (z[:, j], *(np.maximum(z[:, j] - float(qk), 0.0) for qk in ks))
        ]
    )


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


def _align_regular_grid(
    df: pd.DataFrame, *, allow_gaps: bool
) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex, pd.Timedelta, np.ndarray]:
    """Validate timestamps and map onto a regular step grid when ``allow_gaps`` is True."""
    index = _time_index(df)
    if index is None:
        raise DataError("Expected a date column or DatetimeIndex.")
    if len(index) < 3 or index.hasnans or not index.is_monotonic_increasing or not index.is_unique:
        raise DataError("Expected strictly increasing unique dates.")
    diffs = index[1:] - index[:-1]
    step = diffs.min()
    if step <= pd.Timedelta(0):
        raise DataError("Expected strictly increasing unique dates.")
    if (diffs == step).all():
        return index.rename("date"), index.rename("date"), step, np.arange(len(index), dtype=int)
    if not allow_gaps:
        raise DataError("ShockSSM requires regularly spaced observations.")
    if ((diffs % step) != pd.Timedelta(0)).any():
        raise DataError("ShockSSM requires timestamps aligned to a regular base step.")
    grid = pd.date_range(index[0], index[-1], freq=step).rename("date")
    if len(grid) > 10 * len(index) + 1000:
        raise DataError("Timestamp gaps are too sparse for a regular grid.")
    positions = grid.get_indexer(index)
    if (positions < 0).any():
        raise DataError("ShockSSM could not align timestamps onto a regular grid.")
    return index.rename("date"), grid, step, positions


def _train_size(
    df: pd.DataFrame,
    grid_len: int,
    positions: np.ndarray,
    per_day: float,
    cfg: ShockSSMConfig,
) -> int:
    """Return the training prefix length in caller-row coordinates and grid coordinates."""
    n_rows = cfg.train_size
    if "set" in df:
        training = df["set"].eq("training").fillna(False).to_numpy(dtype=bool)
        split = int(training.sum())
        if (
            not training[:split].all()
            or not df["set"].iloc[split:].eq("testing").fillna(False).all()
        ):
            raise DataError("Expected contiguous training then testing blocks.")
        if n_rows is not None and split != n_rows:
            raise ConfigError("train_size conflicts with the labelled training block.")
        n_rows = split
    if n_rows is None:
        n_grid = max(60, round(14 * per_day))
    else:
        if n_rows < 40 or n_rows >= len(df):
            raise DataError(
                "Need at least 40 training rows and a holdout after embargo. Set train_size."
            )
        n_grid = int(positions[n_rows - 1]) + 1
    if n_grid < 40 or n_grid + cfg.embargo >= grid_len:
        raise DataError(
            "Need at least 40 training rows and a holdout after embargo. Set train_size."
        )
    if cfg.block_length is not None and cfg.block_length >= n_grid:
        raise ConfigError("block_length must be shorter than the training block.")
    return n_grid


@dataclass(frozen=True)
class _Step:
    start: int
    stop: int
    window: slice
    contrast: np.ndarray


def _bootstrap_errors(fit: _Fit, design: np.ndarray, steps: list[_Step]) -> np.ndarray:
    """Jointly propagate serial noise and uncertainty in the differenced head.

    Hold the selected knots, state paths and boundaries fixed. For GAM heads,
    refit the calendar/weather head on each synthetic training prefix; for tree
    heads, refit the calendar head and propagate the OOF serial residual noise.
    """
    cfg, n = fit.config, fit.size
    rng = np.random.default_rng(cfg.seed)
    length = cfg.block_length or round(n ** (1 / 3))
    obs_noise = fit.noise[fit.train_mask & np.isfinite(fit.noise)]
    m_noise = len(obs_noise)
    if m_noise == 0:
        return np.zeros((len(steps), 2), dtype=float)
    length = min(length, max(1, m_noise))
    count = (len(design) + length - 1) // length
    training = design[:n]
    errors = np.empty((cfg.n_boot, len(steps)))
    if fit.tree_model is None:
        fitted = training @ fit.beta
        exposure = np.stack([step.contrast @ design[step.window] for step in steps])
        for i in range(cfg.n_boot):
            starts = rng.integers(m_noise, size=count)
            blocks = (starts[:, None] + np.arange(length)) % m_noise
            noise = obs_noise[blocks.ravel()[: len(design)]]
            beta = _highpass_fit(training, fitted + noise[:n], fit.slopes, fit.train_mask)
            direct = np.array([step.contrast @ noise[step.window] for step in steps])
            errors[i] = direct - exposure @ (beta - fit.beta)
    else:
        cal_tr = training[fit.train_mask]
        k = cal_tr.shape[1]
        cal_pinv = np.linalg.pinv(np.column_stack([cal_tr, np.ones(len(cal_tr))]))[:k]
        exposure = np.stack([step.contrast @ design[step.window] for step in steps])
        for i in range(cfg.n_boot):
            starts = rng.integers(m_noise, size=count)
            blocks = (starts[:, None] + np.arange(length)) % m_noise
            noise = obs_noise[blocks.ravel()[: len(design)]]
            delta_cal = cal_pinv @ noise[:n][fit.train_mask]
            direct = np.array([step.contrast @ noise[step.window] for step in steps])
            errors[i] = direct - exposure @ delta_cal
    return np.quantile(errors, [0.975, 0.025], axis=0).T


def _steps(
    r: np.ndarray,
    shock: np.ndarray,
    noise: np.ndarray,
    mask: np.ndarray,
    *,
    per_day: float,
    phi: float,
) -> list[_Step]:
    """Find resolved TV changes (clustering multi-step transitions on high-AR data)."""
    d_shock = np.diff(shock)
    obs_noise = noise[np.isfinite(noise)]
    sig = _scale(obs_noise) if len(obs_noise) else 1e-9
    ptp_r = float(np.ptp(r[mask])) if mask.any() else 1.0
    if phi <= 0.55:
        min_jump = max(3.0 * sig, 1e-5 * ptp_r)
        breaks = np.flatnonzero(np.abs(d_shock) > min_jump) + 1
        left_plateaus = breaks - 1
        right_plateaus = breaks.copy()
    else:
        # Cluster adjacent same-sign TV sub-steps within up to one day when
        # strong hourly persistence spreads a transition across nearby hours.
        step_eps = max(0.25 * sig, 1e-4 * ptp_r)
        raw_idx = np.flatnonzero(np.abs(d_shock) > step_eps)
        if not raw_idx.size:
            return []
        merge_gap = max(1, round(per_day))
        clusters: list[list[int]] = [[int(raw_idx[0])]]
        for idx in raw_idx[1:]:
            prev = clusters[-1][-1]
            if int(idx) - prev <= merge_gap and np.sign(d_shock[int(idx)]) == np.sign(
                d_shock[prev]
            ):
                clusters[-1].append(int(idx))
            else:
                clusters.append([int(idx)])
        min_jump = max(1.5 * sig, 1e-5 * ptp_r)
        breaks_list: list[int] = []
        left_list: list[int] = []
        right_list: list[int] = []
        for cl in clusters:
            weights = np.abs(d_shock[cl])
            if float(weights.sum()) > min_jump:
                center = int(round(float(np.sum(np.asarray(cl) * weights) / weights.sum()))) + 1
                if not breaks_list or center > breaks_list[-1]:
                    breaks_list.append(center)
                    left_list.append(cl[0])
                    right_list.append(min(len(r) - 1, cl[-1] + 1))
        if not breaks_list:
            return []
        breaks = np.asarray(breaks_list, dtype=int)
        left_plateaus = np.asarray(left_list, dtype=int)
        right_plateaus = np.asarray(right_list, dtype=int)
    if not breaks.size:
        return []
    bounds = np.r_[0, breaks, len(r)]
    steps = []
    j = 1
    while j <= len(breaks):
        left, start, stop = bounds[j - 1 : j + 2]
        left_p = int(left_plateaus[j - 1])
        next_right_p = int(right_plateaus[j]) if j < len(breaks) else len(r) - 1
        j += 1
        width = min(start - left, stop - start, len(noise))
        if width < 3:
            continue
        closes = stop < len(r) and abs(shock[next_right_p] - shock[left_p]) <= min_jump
        right = start + width
        if closes and stop - start <= len(noise):
            right = min(bounds[j + 1], stop + width)
        win = slice(start - width, right)
        w_win = mask[win]
        if int(w_win.sum()) < 6:
            continue
        x = np.arange(start - width, right)
        design = np.column_stack([np.ones_like(x), x - start, (x >= start) & (x < stop)])
        design_masked = design * w_win[:, None]
        if np.linalg.matrix_rank(design_masked) < 3:
            continue
        contrast = np.linalg.pinv(design_masked)[-1] * w_win
        steps.append(_Step(start, stop, win, contrast))
        if closes:
            j += 1
    return steps


def _events(
    grid: pd.DatetimeIndex,
    r: np.ndarray,
    shock: np.ndarray,
    mask: np.ndarray,
    fit: _Fit,
    design: np.ndarray,
) -> pd.DataFrame:
    """Refit local step contrasts conditional on the selected TV support."""
    fields = ["start", "end", "amplitude", "ci_low", "ci_high", "right_censored", "as_of"]
    if fit.config.transform == "log":
        fields.extend(["relative_change", "relative_low", "relative_high"])
    steps = _steps(r, shock, fit.noise[fit.train_mask], mask, per_day=fit.per_day, phi=fit.phi)
    if not steps:
        return pd.DataFrame(columns=fields)
    r_safe = np.where(mask, r, 0.0)
    rows = []
    errors = _bootstrap_errors(fit, design, steps)
    for step, quantiles in zip(steps, errors, strict=True):
        start, stop = step.start, step.stop
        amplitude = float(step.contrast @ r_safe[step.window])
        low, high = amplitude - quantiles
        if low <= 0 <= high:
            continue
        row = dict(
            start=grid[start],
            end=grid[stop - 1],
            amplitude=amplitude,
            ci_low=low,
            ci_high=high,
            right_censored=stop == len(grid),
            as_of=grid[-1],
        )
        if fit.config.transform == "log":
            row.update(
                relative_change=np.expm1(amplitude),
                relative_low=np.expm1(low),
                relative_high=np.expm1(high),
            )
        rows.append(row)
    return pd.DataFrame(rows, columns=fields)


def _endpoints(r: np.ndarray, mask: np.ndarray, width: int, l1: float, l2: float) -> np.ndarray:
    """One-sided latent level at each date, using bounded working memory."""
    windows = np.lib.stride_tricks.sliding_window_view(r, width)
    w_windows = np.lib.stride_tricks.sliding_window_view(mask, width)
    levels = np.full(len(windows), np.nan, dtype=float)
    for i in range(0, len(windows), 256):
        w_chunk = w_windows[i : i + 256]
        r_chunk = windows[i : i + 256]
        complete = w_chunk.all(axis=1)
        if complete.any():
            c_idx = np.flatnonzero(complete)
            trend, shock = _admm(r_chunk[c_idx].T, l1, l2)
            levels[i + c_idx] = trend[-1] + shock[-1]
        partial = (~complete) & (w_chunk.sum(axis=1) >= 3)
        if partial.any():
            p_idx = np.flatnonzero(partial)
            t_b, s_b = _masked_admm_batch(r_chunk[p_idx].T, w_chunk[p_idx].T, l1, l2)
            levels[i + p_idx] = t_b[-1] + s_b[-1]
    return levels


@dataclass(frozen=True)
class _Fit:
    frame: pd.DataFrame
    train_prefix_rows: int
    grid: pd.DatetimeIndex
    step: pd.Timedelta
    per_day: float
    target: str
    met: tuple[str, ...]
    size: int
    train_mask: np.ndarray
    basis: dict[str, Any]
    phases: int
    beta: np.ndarray
    slopes: np.ndarray
    l1: float
    l2: float
    noise: np.ndarray
    phi: float
    config: ShockSSMConfig
    tree_model: HistGradientBoostingRegressor | None = None
    tree_offset: float = 0.0
    cal_beta: np.ndarray | None = None


def _design(index: pd.DatetimeIndex, weather: np.ndarray, phases: int) -> tuple[np.ndarray, int]:
    calendar = _calendar(index)
    phase = _season(index.month.to_numpy())[:, :phases]
    return np.column_stack([calendar, *(weather * f[:, None] for f in phase.T)]), calendar.shape[1]


def _encode(
    df: pd.DataFrame, target: str, config: ShockSSMConfig, *, allow_nan: bool = False
) -> np.ndarray:
    if target not in df:
        raise DataError(f"Missing target {target!r}.")
    y = _numeric(df, target, allow_nan=allow_nan)
    if config.transform == "identity":
        return y
    finite = np.isfinite(y)
    if (y[finite] <= 0).any():
        raise DataError("Log ShockSSM needs positive observations. Consider transform='identity'.")
    out = np.full_like(y, np.nan)
    out[finite] = np.log(y[finite])
    return out


def _mean_shift(x: np.ndarray, cfg: ShockSSMConfig) -> np.ndarray:
    """Latent shift equivalent to the exact mean on the observation scale."""
    if cfg.transform == "log":
        return logsumexp(x, axis=0) - np.log(len(x))
    return x.mean(axis=0)


def _fit_tree_head(
    x_met_tr: np.ndarray,
    x_cal_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    per_day: float,
    cfg: ShockSSMConfig,
) -> tuple[HistGradientBoostingRegressor, float, np.ndarray, np.ndarray, float, float]:
    """Fit a regularized tree weather head with 3-fold blocked OOF penalty calibration."""
    n = len(y_tr)
    obs_idx = np.flatnonzero(w_tr)
    min_leaf = max(8, min(20, len(obs_idx) // 30))

    def _fit_pair(
        tr_mask: np.ndarray,
    ) -> tuple[HistGradientBoostingRegressor, float, np.ndarray]:
        xc = x_cal_tr[tr_mask]
        xm = x_met_tr[tr_mask]
        yt = y_tr[tr_mask]
        model = HistGradientBoostingRegressor(
            max_iter=60,
            max_depth=4,
            min_samples_leaf=min_leaf,
            l2_regularization=2.0,
            random_state=cfg.seed,
        )
        h_cur = np.zeros(len(yt))
        cb = np.zeros(xc.shape[1])
        h_mu = 0.0
        for _ in range(cfg.rounds):
            coef = np.linalg.lstsq(np.column_stack([xc, np.ones(len(xc))]), yt - h_cur, rcond=None)[
                0
            ]
            cb = coef[:-1]
            model.fit(xm, yt - xc @ cb)
            h_raw = model.predict(xm)
            h_mu = float(np.mean(h_raw))
            h_cur = h_raw - h_mu
        return model, h_mu, cb

    # 3-fold blocked CV on training prefix yields honest out-of-sample residuals
    # so tree in-sample overfitting never underestimates l1 or noise scale.
    oof_r = np.full(n, np.nan)
    edges = np.linspace(0, n, 4, dtype=int)
    for k in range(3):
        te = np.zeros(n, dtype=bool)
        te[edges[k] : edges[k + 1]] = True
        tr = (~te) & w_tr
        te_ok = te & w_tr
        if int(tr.sum()) < 20 or not te_ok.any():
            continue
        m_k, mu_k, cb_k = _fit_pair(tr)
        oof_r[te_ok] = y_tr[te_ok] - x_cal_tr[te_ok] @ cb_k - (m_k.predict(x_met_tr[te_ok]) - mu_k)
    oof_mask = w_tr & np.isfinite(oof_r)
    model, h_mu, cal_beta = _fit_pair(w_tr)
    if int(oof_mask.sum()) >= 30:
        l1, l2 = _penalties(oof_r, oof_mask, per_day, cfg)
        t_oof, s_oof = _masked_admm(oof_r, oof_mask, l1, l2)
        noise = np.where(oof_mask, oof_r - t_oof - s_oof, np.nan)
    else:
        h_tr = np.zeros(n)
        h_tr[w_tr] = model.predict(x_met_tr[w_tr]) - h_mu
        r_tr = np.where(w_tr, y_tr - x_cal_tr @ cal_beta - h_tr, np.nan)
        l1, l2 = _penalties(r_tr, w_tr, per_day, cfg)
        t_tr, s_tr = _masked_admm(r_tr, w_tr, l1, l2)
        noise = np.where(w_tr, r_tr - t_tr - s_tr, np.nan)
    return model, h_mu, cal_beta, noise, l1, l2


class ShockSSMWorldModel:
    """Fit a robust weather head and invert sparse emission steps."""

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
        _, grid, step, positions = _align_regular_grid(df, allow_gaps=cfg.allow_gaps)
        per_day = float(pd.Timedelta(days=1) / step)
        n = _train_size(df, len(grid), positions, per_day, cfg)
        train_row_mask = positions < n
        train_prefix_rows = int(train_row_mask.sum())
        if train_prefix_rows < 40:
            raise DataError(
                "Need at least 40 training rows and a holdout after embargo. Set train_size."
            )
        train_df = df.iloc[:train_prefix_rows]
        y_rows = _encode(train_df, target, cfg, allow_nan=cfg.allow_gaps)
        w_raw_rows, n_primary = _weather(train_df, met, allow_nan=cfg.allow_gaps)
        row_ok = np.isfinite(y_rows) & np.isfinite(w_raw_rows).all(axis=1)
        if int(row_ok.sum()) < 40:
            raise DataError("Need at least 40 finite training observations.")
        # Map training observations onto the regular grid [0, n).
        y_grid = np.full(n, np.nan, dtype=float)
        w_raw_grid = np.full((n, w_raw_rows.shape[1]), np.nan, dtype=float)
        train_mask = np.zeros(n, dtype=bool)
        pos_tr = positions[:train_prefix_rows]
        y_grid[pos_tr] = y_rows
        w_raw_grid[pos_tr] = w_raw_rows
        train_mask[pos_tr] = row_ok

        if cfg.met_head == "tree":
            x_cal_tr = _calendar(grid[:n])
            tree_model, tree_offset, cal_beta, noise, l1, l2 = _fit_tree_head(
                w_raw_grid, x_cal_tr, y_grid, train_mask, per_day, cfg
            )
            phi = _estimate_ar1(np.where(train_mask, noise, 0.0), train_mask)
            self._fit = _Fit(
                frame=df.copy(),
                train_prefix_rows=train_prefix_rows,
                grid=grid[:n],
                step=step,
                per_day=per_day,
                target=target,
                met=met,
                size=n,
                train_mask=train_mask,
                basis={},
                phases=1,
                beta=np.empty(0, dtype=float),
                slopes=np.empty(0, dtype=int),
                l1=l1,
                l2=l2,
                noise=noise,
                phi=phi,
                config=cfg,
                tree_model=tree_model,
                tree_offset=tree_offset,
                cal_beta=cal_beta,
            )
            return self

        weather_grid, basis = _bounded_gam_fit(w_raw_grid, n_knots=cfg.n_knots, mask=train_mask)
        # Only estimate annual modulation with at least half a year of weather.
        phases = 3 if n / per_day >= 180 else 1
        x, k = _design(grid[:n], weather_grid, phases)
        widths = [1 + len(knots) for knots in basis["knots"]]
        # Leave only the primary non-derived linear weather slopes unshrunk;
        # regularise spline bends and derived interaction terms via bend_ridge.
        slopes = k + np.cumsum([0, *widths[:-1]])[:n_primary]
        state = np.zeros(n)
        l1, l2 = 1.0, 1.0
        for iteration in range(cfg.rounds):
            beta = _highpass_fit(x, y_grid - state, slopes, train_mask)
            r = np.where(train_mask, y_grid - x @ beta, np.nan)
            if iteration == 0:
                l1, l2 = _penalties(r, train_mask, per_day, cfg)
            trend, shock = _masked_admm(r, train_mask, l1, l2)
            state = trend + shock
        noise = np.where(train_mask, r - state, np.nan)
        phi = _estimate_ar1(np.where(train_mask, noise, 0.0), train_mask)
        self._fit = _Fit(
            frame=df.copy(),
            train_prefix_rows=train_prefix_rows,
            grid=grid[:n],
            step=step,
            per_day=per_day,
            target=target,
            met=met,
            size=n,
            train_mask=train_mask,
            basis=basis,
            phases=phases,
            beta=beta,
            slopes=slopes,
            l1=l1,
            l2=l2,
            noise=noise,
            phi=phi,
            config=cfg,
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
        index, grid, step, positions = _align_regular_grid(df, allow_gaps=cfg.allow_gaps)
        if step != fit.step:
            raise DataError("Evaluation record step conflicts with the fitted cadence.")
        train_rows = fit.frame.iloc[: fit.train_prefix_rows]
        if (
            len(df) <= fit.train_prefix_rows
            or not df.iloc[: fit.train_prefix_rows].equals(train_rows)
            or len(grid) <= n + cfg.embargo
        ):
            raise DataError("Expected the fitted training prefix followed by an evaluation block.")
        ref = train_rows if pool_df is None else pool_df
        times = _time_index(ref)
        if times is not None and (
            times.hasnans or times.tz != index.tz or times.max() > fit.grid[-1]
        ):
            raise DataError("Dated reference weather must lie within or before training.")
        if "set" in ref and not ref["set"].eq("training").fillna(False).all():
            raise DataError("A labelled reference pool may contain only training rows.")

        # Validate/extract weather & target onto the regular grid.
        w_pool_raw, _ = _weather(ref, fit.met, allow_nan=pool_df is None and cfg.allow_gaps)
        pool_ok = np.isfinite(w_pool_raw).all(axis=1)
        if not pool_ok.any():
            raise DataError("Reference weather pool contains no finite rows.")
        w_pool_raw = w_pool_raw[pool_ok]

        w_df_raw, _ = _weather(df, fit.met, allow_nan=cfg.allow_gaps)
        z_df = _encode(df, fit.target, cfg, allow_nan=cfg.allow_gaps)
        row_met_ok = np.isfinite(w_df_raw).all(axis=1)
        row_obs_ok = row_met_ok & np.isfinite(z_df)

        t_len = len(grid)
        z_grid = np.full(t_len, np.nan, dtype=float)
        w_raw_grid = np.full((t_len, w_df_raw.shape[1]), np.nan, dtype=float)
        obs_mask = np.zeros(t_len, dtype=bool)
        met_mask = np.zeros(t_len, dtype=bool)
        z_grid[positions] = z_df
        w_raw_grid[positions] = w_df_raw
        obs_mask[positions] = row_obs_ok
        met_mask[positions] = row_met_ok

        month = grid.month.to_numpy() - 1
        if fit.tree_model is not None and fit.cal_beta is not None:
            design = _calendar(grid)
            cal = design @ fit.cal_beta
            h_pool = fit.tree_model.predict(w_pool_raw) - fit.tree_offset
            ref_scalar = float(_mean_shift(h_pool[:, None], cfg)[0])
            reference = np.full(12, ref_scalar, dtype=float)
            h = np.full(t_len, np.nan, dtype=float)
            if met_mask.any():
                h[met_mask] = fit.tree_model.predict(w_raw_grid[met_mask]) - fit.tree_offset
        else:
            pool_gam = _bounded_gam_apply(w_pool_raw, fit.basis)
            weather_gam = _bounded_gam_apply(w_raw_grid, fit.basis)
            design, k = _design(grid, weather_gam, fit.phases)
            monthly = _season(np.arange(1, 13))[:, : fit.phases] @ fit.beta[k:].reshape(
                fit.phases, -1
            )
            reference = _mean_shift(pool_gam @ monthly.T, cfg)
            cal = design[:, :k] @ fit.beta[:k]
            h = np.where(met_mask, np.sum(weather_gam * monthly[month], axis=1), np.nan)

        r = np.where(obs_mask, z_grid - cal - h, np.nan)

        # Use separate, strictly trailing inversions for deployed estimates.
        first = n + cfg.embargo
        width = min(n, 96)
        level = _endpoints(r[first - width :], obs_mask[first - width :], width, fit.l1, fit.l2)
        lagged = np.where(
            obs_mask[first - 1 : -1] & np.isfinite(level[:-1]),
            r[first - 1 : -1] - level[:-1],
            0.0,
        )
        noise_ok = fit.train_mask & np.isfinite(fit.noise)
        pair_tr = noise_ok[1:] & noise_ok[:-1]
        if pair_tr.any():
            innovation = fit.noise[1:][pair_tr] - fit.phi * fit.noise[:-1][pair_tr]
            innov_shift = float(_mean_shift(innovation, cfg))
        else:
            innov_shift = 0.0
        baseline = level[1:] + cal[first:] + fit.phi * lagged + innov_shift
        outputs_grid: dict[str, np.ndarray] = {
            "normalised": np.r_[np.full(first, np.nan), baseline + reference[month[first:]]],
            "factual": np.r_[np.full(first, np.nan), baseline + h[first:]],
        }
        if paired:
            outputs_grid["paired"] = np.r_[
                np.full(first, np.nan), (z_grid - h)[first:] + reference[month[first:]]
            ]

        frame = pd.DataFrame(
            {"observed": pd.to_numeric(df[fit.target], errors="coerce").to_numpy(dtype=float)},
            index=index,
        )
        for name, grid_vals in outputs_grid.items():
            vals = grid_vals[positions]
            finite = np.isfinite(vals)
            decoded = np.full(len(vals), np.nan, dtype=float)
            with np.errstate(over="ignore", under="ignore"):
                decoded[finite] = np.exp(vals[finite]) if cfg.transform == "log" else vals[finite]
            if (finite & ~np.isfinite(decoded)).any() or (
                cfg.transform == "log" and (finite & (decoded == 0)).any()
            ):
                raise ModelError(f"{name} exceeds the representable concentration range.")
            frame[name] = decoded

        # Retrospective states use the entire supplied record and never feed back
        # into the weather coefficients, penalties, reference or forward outputs.
        t_grid, s_grid = _masked_admm(r, obs_mask, fit.l1, fit.l2)
        eta_grid = np.where(obs_mask, r - t_grid - s_grid, np.nan)
        eta_prev = np.r_[0.0, np.where(obs_mask[:-1], eta_grid[:-1], 0.0)]
        innov_grid = np.where(obs_mask, eta_grid - fit.phi * eta_prev, np.nan)
        states = pd.DataFrame(
            dict(
                trend=t_grid[positions],
                shock=s_grid[positions],
                calendar=cal[positions],
                weather=h[positions],
                eta=eta_grid[positions],
                innovation=innov_grid[positions],
            ),
            index=index,
        )
        events = _events(grid, r, s_grid, obs_mask, fit, design)
        metadata = dict(
            method="exact",
            met_head=cfg.met_head,
            allow_gaps=cfg.allow_gaps,
            n_missing_steps=int(len(grid) - int(obs_mask.sum())),
            paired=paired,
            train_end=fit.grid[-1],
            evaluation_start=grid[first],
            retrospective_as_of=grid[-1],
            window=width,
            reference_size=len(w_pool_raw),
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
