"""Robinson partialling of the DML time term.

In ``y = Phi(t) theta + g(W) + e`` with seasonal weather ``W``, regressing ``y`` on
the time basis alone absorbs the seasonal mean of ``g(W)`` into ``theta``.
Residualising both ``y`` and ``Phi`` on ``W``, and regressing residual on
residual, recovers ``theta``.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest

from normet.core.exceptions import ConfigError

nrm = importlib.import_module("normet.analysis.normalise")


def _panel(n: int = 4000, seed: int = 0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / n
    # The time basis passes the seasonal frequency (k = 6, three "years"), as the
    # DML cosine basis does, so the weather's seasonal mean is confounded with it.
    phi = np.column_stack([np.cos(np.pi * k * t) for k in range(1, 9)])
    season = phi[:, 5]
    w = season + 0.6 * rng.normal(size=n)  # seasonal weather with its own variation
    w2 = rng.normal(size=n)
    theta = np.array([1.0, -0.5, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0])
    y = phi @ theta + 2.0 * np.tanh(w) + 0.5 * w2 + 0.2 * rng.normal(size=n)
    return phi, np.column_stack([w, w2]), y, theta


def _folds(n: int, k: int = 5):
    b = np.arange(n) // 200
    return [(np.flatnonzero(b % k != f), np.flatnonzero(b % k == f)) for f in range(k)]


def test_robinson_recovers_the_time_coefficients_the_naive_fit_biases():
    phi, W, y, theta = _panel()
    T = np.column_stack([y, phi])
    folds_data = [(W[tr], T[tr], W[te], T[te], te) for tr, te in _folds(len(y))]
    got = nrm._robinson_time_coefficients(folds_data, ridge_alpha=0.0, pen_diag=np.zeros(8), seed=0)
    naive = np.linalg.lstsq(np.column_stack([np.ones(len(y)), phi]), y, rcond=None)[0][1:]
    err_rob = float(np.abs(got - theta).max())
    err_naive = float(np.abs(naive - theta).max())
    assert err_rob < 0.25
    assert err_naive > 2 * err_rob


def test_dml_normalise_rejects_an_unknown_partialling():
    import pandas as pd

    import normet as nm

    df = pd.DataFrame(
        {"date": pd.date_range("2024-01-01", periods=48, freq="h"), "pm": 1.0, "ws": 1.0}
    )
    with pytest.raises(ConfigError, match="partialling"):
        nm.dml_normalise(df, target="pm", covariates=["ws"], partialling="both")
