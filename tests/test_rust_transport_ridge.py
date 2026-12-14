"""Batched (non-negative) ridge kernel behind the footprint inversions.

The Rust path is compared with the scipy/numpy solvers it replaces, task by
task and end to end (``rust_accel._kernel`` patched to ``None`` forces the
original code).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import nnls

from normet.analysis import transport as T
from normet.core import rust_accel
from normet.core.rust_accel import load_rust

rs = load_rust()
needs_kernel = pytest.mark.skipif(
    rs is None or not hasattr(rs, "ridge_batch"), reason="normet_rust ridge_batch not built"
)


@pytest.fixture
def numpy_only(monkeypatch):
    class _Ctx:
        def __enter__(self):
            monkeypatch.setattr(rust_accel, "_kernel", lambda name: None)

        def __exit__(self, *exc):
            monkeypatch.undo()

    return _Ctx()


def _footprints(n: int, p: int, seed: int) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=n, freq="h")
    F = rng.gamma(0.6, 1.0, size=(n, p)) * (rng.random((n, p)) < 0.4)
    beta = np.abs(rng.normal(2, 1.5, p))
    beta[: p // 4] = 0.0
    fp = pd.DataFrame(F, index=dates, columns=[f"r{i}" for i in range(p)])
    return fp, pd.Series(10 + F @ beta + rng.normal(0, 1.0, n), index=dates, name="pm")


def test_bootstrap_indices_match_the_concatenated_blocks():
    seen: list[np.ndarray] = []

    def capture(idx_list):
        seen.extend(idx_list)
        return np.zeros((len(idx_list), 2))

    n, L, seed = 103, 5, 11
    T._bootstrap_beta_ci(capture, n, 2, 7, L, seed)
    rng = np.random.default_rng(seed)
    for got in seen:
        starts = rng.integers(0, n - L + 1, size=int(np.ceil(n / L)))
        want = np.concatenate([np.arange(s, s + L) for s in starts])[:n]
        np.testing.assert_array_equal(got, want)


@needs_kernel
@pytest.mark.parametrize("center", [True, False])
@pytest.mark.parametrize("alpha", [0.0, 0.3, 40.0])
def test_nonneg_tasks_match_scipy_nnls_on_the_stacked_system(center, alpha):
    rng = np.random.default_rng(3)
    n, p = 400, 9
    F = rng.normal(size=(n, p))
    y = F @ np.where(np.arange(p) % 3 == 0, -1.0, 1.5) + rng.normal(0, 0.2, n) + 4
    S = rng.normal(size=(p, p)) * 0.5
    sets = [np.arange(n), rng.integers(0, n, size=n), np.arange(50, 380)]
    res = rust_accel.rust_ridge_batch(
        F, y, sets, np.full(3, alpha), non_negative=True, center=center, spatial_gram=S.T @ S
    )
    assert res is not None
    betas, intercepts, ok = res
    assert ok.all()
    for k, idx in enumerate(sets):
        Fk, yk = F[idx], y[idx]
        f_mu, y_mu = (Fk.mean(axis=0), yk.mean()) if center else (np.zeros(p), 0.0)
        blocks_A, blocks_b = [Fk - f_mu], [yk - y_mu]
        if alpha > 0:
            blocks_A.append(np.sqrt(alpha) * np.eye(p))
            blocks_b.append(np.zeros(p))
        blocks_A.append(S)
        blocks_b.append(np.zeros(p))
        want = nnls(np.vstack(blocks_A), np.concatenate(blocks_b))[0]
        np.testing.assert_allclose(betas[k], want, rtol=1e-9, atol=1e-10)
        assert (betas[k] == 0).sum() == (want == 0).sum()
        b0 = y_mu - f_mu @ want if center else 0.0
        assert intercepts[k] == pytest.approx(b0, abs=1e-9)


@needs_kernel
def test_declined_task_falls_back_to_numpy():
    rng = np.random.default_rng(4)
    F = rng.normal(size=(60, 3))
    F[:, 2] = F[:, 0]  # singular Gram without a penalty
    y = rng.normal(size=60)
    sets = [np.arange(60)]
    res = rust_accel.rust_ridge_batch(F, y, sets, np.zeros(1), non_negative=False, center=True)
    assert res is not None and not res[2][0]
    ((b0, b),) = T._ridge_batch(F, y, sets, [0.0], False, center=True)
    b0_np, b_np = T._solve_centered_ridge(F, y, 0.0, False)
    np.testing.assert_array_equal(b, b_np)
    assert b0 == b0_np


@needs_kernel
@pytest.mark.parametrize("non_negative", [True, False])
def test_single_site_inversion_matches_scipy(numpy_only, non_negative):
    fp, y = _footprints(3000, 10, 1)
    kw: dict[str, Any] = dict(
        non_negative=non_negative, n_bootstrap=60, window_days=20, step_days=5
    )
    a = T.invert_source_footprints(fp, y, **kw)
    with numpy_only:
        b = T.invert_source_footprints(fp, y, **kw)
    assert a.alpha == b.alpha
    ra, rb = a.regions.set_index("region"), b.regions.set_index("region")
    np.testing.assert_array_equal(ra["beta"], rb["beta"])
    cols = ["beta_ci_low", "beta_ci_high"]
    np.testing.assert_allclose(ra[cols].to_numpy(), rb[cols].to_numpy(), rtol=1e-8, atol=1e-9)
    assert a.rolling_beta is not None and b.rolling_beta is not None
    np.testing.assert_allclose(a.rolling_beta.to_numpy(), b.rolling_beta.to_numpy(), atol=1e-8)


@needs_kernel
def test_multisite_spatial_inversion_matches_scipy(numpy_only):
    sites = {f"S{i}": _footprints(1500, 8, 10 + i) for i in range(3)}
    coords = {f"r{i}": (50 + 0.3 * (i % 4), -2 + 0.4 * (i // 4)) for i in range(8)}
    kw: dict[str, Any] = dict(
        region_coords=coords, spatial_alpha=5.0, spatial_scale_km=80.0, n_bootstrap=60
    )
    fps, ys = {k: v[0] for k, v in sites.items()}, {k: v[1] for k, v in sites.items()}
    a = T.invert_multisite_footprints(fps, ys, **kw)
    with numpy_only:
        b = T.invert_multisite_footprints(fps, ys, **kw)
    assert a.alpha == b.alpha
    ra, rb = a.regions.set_index("region"), b.regions.set_index("region")
    np.testing.assert_array_equal(ra["beta"], rb["beta"])
    cols = ["beta_ci_low", "beta_ci_high"]
    np.testing.assert_allclose(ra[cols].to_numpy(), rb[cols].to_numpy(), rtol=1e-8, atol=1e-9)
