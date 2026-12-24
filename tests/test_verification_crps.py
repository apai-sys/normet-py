"""The vectorised CRPS against the row-by-row integral it replaced."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from normet.analysis import verification
from normet.analysis.verification import _crps_rows, crps_from_quantiles, crps_from_samples


def _reference(vs: np.ndarray, tv: np.ndarray, y: float) -> float:
    """Exact piecewise-linear quantile CDF integral ``int (F(x) - 1{x >= y})^2 dx`` for one row, break point by break point."""
    order = np.argsort(vs, kind="stable")
    vs, tv = vs[order], tv[order].astype(float)
    v, inv = np.unique(vs, return_inverse=True)
    m = v.size
    lo, hi = np.full(m, np.inf), np.zeros(m)
    np.minimum.at(lo, inv, tv)
    np.maximum.at(hi, inv, tv)
    grid = np.unique(np.concatenate([v, [y]]))
    pos = np.searchsorted(v, grid, side="right") - 1

    left, right = np.zeros(grid.size), np.zeros(grid.size)
    below, above, at_min, at_max = grid < v[0], grid > v[-1], grid == v[0], grid == v[-1]
    between = ~(below | above | at_min | at_max)
    k = np.clip(pos, 0, max(m - 2, 0))
    denom = v[k + 1] - v[k] if m >= 2 else np.zeros(k.size)
    with np.errstate(invalid="ignore", divide="ignore"):
        t = np.where(denom > 0, (grid - v[k]) / np.where(denom > 0, denom, 1.0), 0.0)
    line = hi[k] + t * (lo[k + 1] - hi[k]) if m >= 2 else np.zeros(grid.size)
    at_value, idx = np.isin(grid, v), np.clip(pos, 0, m - 1)
    left[between] = np.where(at_value[between], lo[idx[between]], line[between])
    right[between] = np.where(at_value[between], hi[idx[between]], line[between])
    if m == 1:
        left[at_min], right[at_min] = 0.0, 1.0
    else:
        right[at_min], left[at_max], right[at_max] = hi[0], lo[-1], 1.0
    left[above] = right[above] = 1.0

    a, b, d = right[:-1], left[1:], np.diff(grid)
    c = a - (grid[:-1] >= y).astype(float)
    slope = np.where(d > 0, (b - a) / np.where(d > 0, d, 1.0), 0.0)
    return float((c * c * d + c * slope * d * d + (slope * slope * d * d * d) / 3.0).sum())


def _check(q: np.ndarray, levels: np.ndarray, y: np.ndarray) -> None:
    expected = [_reference(row, levels, obs) for row, obs in zip(q, y, strict=True)]
    np.testing.assert_allclose(_crps_rows(q, list(levels), y), expected, rtol=1e-11, atol=1e-13)


@pytest.mark.parametrize("rows, k", [(17, 1), (17, 5), (200, 64), (3, 257)])
def test_matches_the_row_integral(rows: int, k: int) -> None:
    """Tied values, crossing quantiles, unsorted levels, observations on and outside the values."""
    rng = np.random.default_rng(rows * 1000 + k)
    levels = rng.uniform(0.001, 0.999, k)
    q = np.round(rng.normal(10.0, 2.0, (rows, k)), 1)
    y = np.round(rng.normal(10.0, 3.0, rows), 1)
    y[0] = q[0, 0]
    _check(q, levels, y)
    _check(np.sort(q, axis=1), np.sort(levels), y)


def test_constant_rows_are_a_single_jump() -> None:
    q = np.full((5, 4), 2.0)
    q[0] = [1.0, 2.0, 2.0, 3.0]
    _check(q, np.array([0.2, 0.4, 0.6, 0.8]), np.array([2.0, 1.0, 2.5, 4.0, 0.0]))


def test_blocks_do_not_change_the_scores(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(3)
    q, y, levels = rng.normal(size=(100, 7)), rng.normal(size=100), np.linspace(0.05, 0.95, 7)
    whole = _crps_rows(q, list(levels), y)
    monkeypatch.setattr(verification, "_CRPS_BLOCK_CELLS", 7 * 13)
    np.testing.assert_array_equal(_crps_rows(q, list(levels), y), whole)


def test_mean_and_rows_skip_the_same_missing_rows() -> None:
    rng = np.random.default_rng(7)
    levels = np.linspace(0.025, 0.975, 39)
    frame = pd.DataFrame(
        rng.normal(10.0, 2.0, (300, levels.size)),
        columns=[f"q{int(round(1000 * level)):03d}" for level in levels],
    )
    obs = pd.Series(rng.normal(10.0, 3.0, 300))
    frame.iloc[::7, 0], obs.iloc[::11] = np.nan, np.nan
    for score in (crps_from_quantiles, crps_from_samples):
        rows = score(frame, obs, return_rows=True)
        gone = frame.isna().any(axis=1).to_numpy() | obs.isna().to_numpy()
        np.testing.assert_array_equal(np.isnan(rows), gone)
        assert score(frame, obs) == pytest.approx(np.nanmean(rows), rel=1e-14)
