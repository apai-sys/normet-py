"""Parity of the Accelerate/AMX synthetic-control kernels against the numpy paths.

Each test runs the same computation twice: once with the compiled kernels and
once with ``rust_accel._kernel`` patched to return ``None``, which sends every
call site down its original numpy code.
"""

from __future__ import annotations

import platform
import sys
from typing import Any

import numpy as np
import pandas as pd
import pytest

from normet.core import rust_accel
from normet.core.rust_accel import load_rust

rs = load_rust()
pytestmark = pytest.mark.skipif(
    rs is None or not hasattr(rs, "mcnnm_core"),
    reason="normet_rust extension with the AMX kernels not built",
)


@pytest.fixture
def numpy_only(monkeypatch):
    """Force the numpy code paths for the duration of a block."""

    class _Ctx:
        def __enter__(self):
            monkeypatch.setattr(rust_accel, "_kernel", lambda name: None)

        def __exit__(self, *exc):
            monkeypatch.undo()

    return _Ctx()


def _panel(n_units: int = 9, n_hours: int = 24 * 40, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=n_hours, freq="h")
    hour = np.arange(n_hours)
    f = np.column_stack(
        [
            np.sin(2 * np.pi * hour / 24),
            rng.normal(size=n_hours).cumsum() * 0.05,
            np.cos(2 * np.pi * hour / (24 * 7)),
        ]
    )
    Y = f @ rng.uniform(0.3, 1.5, size=(3, n_units)) + rng.normal(0, 0.3, (n_hours, n_units)) + 20
    Y[dates >= pd.Timestamp("2023-01-28"), 0] += 4.0
    units = ["T"] + [f"D{i}" for i in range(1, n_units)]
    return pd.DataFrame(
        {"date": np.repeat(dates, n_units), "ID": np.tile(units, n_hours), "value": Y.ravel()}
    )


_KW: dict[str, Any] = dict(
    date_col="date", unit_col="ID", outcome_col="value", treated_unit="T", cutoff_date="2023-01-28"
)


def test_backend_reports_accelerate_on_apple_silicon():
    backend = rust_accel.blas_backend()
    assert backend in {"apple-accelerate-amx", "apple-accelerate", "matrixmultiply"}
    if sys.platform == "darwin" and platform.machine() == "arm64":
        assert backend == "apple-accelerate-amx"


@pytest.mark.parametrize("shape", [(700, 13), (13, 700), (40, 40)])
@pytest.mark.parametrize("rel_lam", [0.0, 0.01, 0.3])
def test_soft_threshold_gram_matches_lapack(shape, rel_lam):
    from normet.causal.variants import _soft_threshold_svd

    rng = np.random.default_rng(1)
    r, c = shape
    M = rng.normal(size=(r, c)) * np.geomspace(30, 0.5, c)
    lam = rel_lam * float(np.linalg.svd(M, compute_uv=False)[0])
    assert rs is not None
    out, sigma_max, rank = rs.soft_threshold_gram(M, lam)
    ref = _soft_threshold_svd(M, lam)
    np.testing.assert_allclose(out, ref, rtol=0, atol=1e-9 * np.abs(M).max())
    assert sigma_max == pytest.approx(np.linalg.svd(M, compute_uv=False)[0], rel=1e-12)
    assert rank == int(np.sum(np.linalg.svd(M, compute_uv=False) > lam))


def test_ridge_augment_matches_numpy(numpy_only):
    from normet.causal.scm import _ridge_augment

    rng = np.random.default_rng(5)
    J, n_pre, T = 14, 600, 1500
    Xd = rng.normal(size=(J, n_pre)).cumsum(axis=1) * 0.1
    Xt = Xd.mean(axis=0, keepdims=True) + rng.normal(size=(1, n_pre)) * 0.1
    Y = rng.normal(size=(T, J)) + np.linspace(0, 3, J)
    alphas = np.arange(1, 101) / 10.0

    a_rs, mt_rs, md_rs = _ridge_augment(Xd, Xt, Y, alphas)
    with numpy_only:
        a_np, mt_np, md_np = _ridge_augment(Xd, Xt, Y, alphas)

    same = a_rs == a_np
    # Different summation orders may break an exact LOO tie the other way.
    assert same.mean() >= 0.999
    np.testing.assert_allclose(mt_rs[same], mt_np[same], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(md_rs[same], md_np[same], rtol=1e-10, atol=1e-10)
    assert md_rs.shape == (T, J) and mt_rs.shape == (T,)


@pytest.mark.parametrize(
    "unit_fe,time_fe", [(True, True), (True, False), (False, True), (False, False)]
)
def test_mcnnm_core_matches_numpy(numpy_only, unit_fe, time_fe):
    from normet.causal.variants import _mcnnm_core

    rng = np.random.default_rng(9)
    T, N = 600, 10
    Y = rng.normal(size=(T, 2)) @ rng.normal(size=(2, N)) + rng.normal(0, 0.2, (T, N)) + 5
    M = rng.random((T, N)) > 0.15
    M[T // 2 :, -1] = False
    Y[~M] = np.nan
    lam = 0.05 * float(np.linalg.svd(np.where(M, Y, 0.0), compute_uv=False)[0])
    kw: dict[str, Any] = dict(max_iter=400, tol=1e-7, with_unit_fe=unit_fe, with_time_fe=time_fe)

    fit_rs = _mcnnm_core(Y, M, lam, **kw)
    with numpy_only:
        fit_np = _mcnnm_core(Y, M, lam, **kw)
    np.testing.assert_allclose(fit_rs, fit_np, rtol=0, atol=1e-8)


def test_mcnnm_core_declines_below_accuracy_floor():
    rng = np.random.default_rng(2)
    Y = rng.normal(size=(200, 6))
    M = np.ones_like(Y, dtype=bool)
    sigma = float(np.linalg.svd(Y, compute_uv=False)[0])
    assert (
        rust_accel.rust_mcnnm_core(
            Y, M, 1e-6 * sigma, max_iter=5, tol=1e-6, with_unit_fe=False, with_time_fe=False
        )
        is None
    )
    assert (
        rust_accel.rust_mcnnm_core(
            Y, M, 0.1 * sigma, max_iter=5, tol=1e-6, with_unit_fe=False, with_time_fe=False
        )
        is not None
    )


@pytest.mark.parametrize("n,J,l2", [(900, 12, 0.0), (900, 12, 25.0), (12, 900, 1e-6)])
def test_simplex_weights_match_numpy(numpy_only, n, J, l2):
    from normet.causal._common import solve_simplex_weights_fast

    rng = np.random.default_rng(n + J)
    X = rng.normal(size=(n, J))
    y = X @ rng.dirichlet(np.ones(J)) + rng.normal(0, 0.1, n)
    w_rs = solve_simplex_weights_fast(X, y, l2_penalty=l2)
    with numpy_only:
        w_np = solve_simplex_weights_fast(X, y, l2_penalty=l2)
    assert w_rs.sum() == pytest.approx(1.0, abs=1e-12) and (w_rs >= 0).all()

    def obj(w):
        return float(np.sum((y - X @ w) ** 2) + l2 * w @ w)

    assert obj(w_rs) == pytest.approx(obj(w_np), rel=1e-9)
    if n > J:
        np.testing.assert_allclose(w_rs, w_np, atol=1e-7)


def test_simplex_weights_fall_back_on_bad_input():
    from normet.causal._common import solve_simplex_weights_fast

    X = np.ones((5, 3))
    X[0, 0] = np.nan
    with pytest.raises(np.linalg.LinAlgError):
        solve_simplex_weights_fast(X, np.ones(5))


@pytest.mark.parametrize("backend", ["scm", "mcnnm", "sdid", "ascm"])
def test_backends_match_numpy_end_to_end(numpy_only, backend):
    from normet.causal import run_scm

    df = _panel()
    out_rs = run_scm(df=df, donors=None, scm_backend=backend, **_KW)
    with numpy_only:
        out_np = run_scm(df=df, donors=None, scm_backend=backend, **_KW)
    pd.testing.assert_index_equal(out_rs.index, out_np.index)
    scale = float(np.nanmax(np.abs(out_np["observed"].to_numpy())))
    np.testing.assert_allclose(
        out_rs["synthetic"].to_numpy(), out_np["synthetic"].to_numpy(), rtol=0, atol=1e-6 * scale
    )


@pytest.mark.parametrize("shape", [(15, 400), (400, 15)])
def test_ridge_deltas_match_the_svd_formula(shape):
    from normet.causal.ascm import _ridge_deltas

    rng = np.random.default_rng(6)
    X = rng.normal(size=shape)
    Xc = X - X.mean(axis=0)
    b = rng.normal(size=shape[1])
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    lams = np.geomspace(1e-3, 1e3, 7) * float(s[0] ** 2)
    got = _ridge_deltas(Xc, b, lams)
    assert got is not None
    for k, lam in enumerate(lams):
        want = U @ ((s / (s**2 + lam)) * (Vt @ b))
        np.testing.assert_allclose(got[k], want, rtol=1e-10, atol=1e-12 * np.abs(want).max())
    # A penalty too small for the Gram route keeps the SVD.
    assert _ridge_deltas(Xc, b, np.array([1e-12 * float(s[0] ** 2)])) is None


@pytest.mark.parametrize("lp,q", [(False, 1.0), (True, 1.0), (True, 2.0), (True, 1.5)])
def test_perm_stats_match_numpy_rows(lp, q):
    from normet.causal.inference import _stat_values_2d

    rng = np.random.default_rng(8)
    T = 500
    u = rng.normal(size=T)
    u[[17, 230]] = np.nan
    post = np.arange(380, T)
    shifts = np.arange(T)
    stat = "lp" if lp else "mean"
    got = rust_accel.rust_perm_stats(u, post, lp=lp, q=q, shifts=shifts)
    want = _stat_values_2d(np.concatenate([u, u])[post[None, :] + shifts[:, None]], stat, q)
    np.testing.assert_allclose(got, want, rtol=1e-13, atol=1e-15)
    perms = np.stack([rng.permutation(T)[post] for _ in range(40)])
    got_iid = rust_accel.rust_perm_stats(u, post, lp=lp, q=q, idx=perms)
    want_iid = _stat_values_2d(u[perms], stat, q)
    np.testing.assert_allclose(got_iid, want_iid, rtol=1e-13, atol=1e-15)


@pytest.mark.parametrize(
    "backend,permutation,statistic",
    [("sdid", "circular", "mean"), ("sdid", "iid", "lp"), ("ascm", "circular", "mean")],
)
def test_conformal_inference_matches_numpy(numpy_only, backend, permutation, statistic):
    from normet.causal import conformal_inference

    df = _panel(n_units=7, n_hours=24 * 30)
    kw: dict[str, Any] = dict(
        date_col="date",
        unit_col="ID",
        outcome_col="value",
        treated_unit="T",
        cutoff_date="2023-01-22",
        scm_backend=backend,
        permutation=permutation,
        statistic=statistic,
        n_perm=200 if permutation == "iid" else None,
        grid_points=11,
    )
    a = conformal_inference(df, **kw)
    with numpy_only:
        b = conformal_inference(df, **kw)
    assert a["p_value"] == b["p_value"]
    np.testing.assert_array_equal(a["grid"]["p_value"], b["grid"]["p_value"])
    for key in ("att", "low", "high"):
        assert a[key] == pytest.approx(b[key], rel=1e-9, abs=1e-9), key
