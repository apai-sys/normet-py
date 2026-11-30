"""What the fast normalisation track is worth, measured against an exact answer.

``method="auto"`` is the default for every model, so its accuracy is not a
detail -- it decides every number the package reports. These tests pin the
fast track's discretisation error on a model whose meteorological response is
known analytically, so a change to the strata scheme cannot move the default
silently (the switch from Monte Carlo to the fast track moved it by ~0.4 %
without a test noticing).

The construction: ``y = f(w)`` with no noise, so the counterfactual mean at
every timestamp is the pool expectation ``E_pool[f(w)]``. That number is the
analytic truth here (a fine quadrature over the same pool), and each method's
mean normalised value is compared to it.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from normet.analysis import normalise


class _AnalyticModel:
    """``predict`` is exactly ``2 + 3 sin(w) + 0.1 w^2``; nothing else is read."""

    backend: str = "flaml"

    def __init__(self, features: list[str]) -> None:
        self.feature_names_in_ = np.array(features, dtype=object)
        self.feature_importances_ = np.ones(len(features), dtype=float)

    @staticmethod
    def f(w: np.ndarray) -> np.ndarray:
        return 2.0 + 3.0 * np.sin(w) + 0.1 * np.square(w)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        w = np.asarray(pd.to_numeric(X["ws"], errors="coerce"), dtype=float)
        return np.asarray(self.f(w), dtype=float).reshape(-1)


def _panel(n: int = 3000, seed: int = 2, pool: str = "gamma") -> tuple[pd.DataFrame, float]:
    """A noisy-looking panel with **no** residual, plus the exact pool mean."""
    rng = np.random.default_rng(seed)
    if pool == "gamma":
        ws = rng.gamma(2.0, 1.5, n)
    elif pool == "lognormal":
        ws = rng.lognormal(0.5, 0.5, n)
    else:  # uniform
        ws = rng.uniform(0.2, 10.0, n)
    idx = pd.date_range("2023-01-01", periods=n, freq="h")
    df = pd.DataFrame({"date": idx, "value": _AnalyticModel.f(ws), "ws": ws})
    # Exact pool expectation by quadrature on a very fine quantile grid.
    # numpy renamed ``trapz`` to ``trapezoid`` in 2.0; the local env is 1.26.
    q = np.linspace(0.0, 1.0, 200_001)
    integrate = getattr(np, "trapezoid", None) or np.trapz
    truth = float(integrate(_AnalyticModel.f(np.quantile(ws, q)), q))
    return df, truth


def _mean_error(df: pd.DataFrame, truth: float, **kwargs: Any) -> float:
    """Relative error (%) of the mean normalised value against ``truth``."""
    out = normalise(
        df,
        _AnalyticModel(["ws"]),
        covariates=["ws"],
        variables_resample=["ws"],
        seed=1,
        n_cores=1,
        **kwargs,
    )
    est = float(np.nanmean(out["normalised"].to_numpy()))
    return abs(est - truth) / abs(truth) * 100.0


@pytest.mark.parametrize("pool", ["gamma", "lognormal", "uniform"])
def test_fast_track_stays_within_its_documented_error(pool: str) -> None:
    """The fast track's discretisation error is bounded, not open-ended.

    Measured across six seeds and three pool shapes, ``n_strata=40`` stays
    below 0.9 % on the awkward (gamma) pool and below 0.12 % on a uniform one.
    The bound is deliberately loose: it is a regression fence around a
    deterministic bias, not a claim about typical accuracy.
    """
    df, truth = _panel(seed=2, pool=pool)
    err = _mean_error(df, truth, method="fast", n_strata=40)
    assert err < 1.0, f"fast(n_strata=40) error {err:.4f}% exceeds its documented bound"


def test_more_strata_reduce_the_fast_tracks_error() -> None:
    """``n_strata`` is a real accuracy dial: 160 must beat 40.

    This held on all 18 (seed, pool) combinations measured; the point of the
    test is that the knob is monotone *at this pair*, so a change to the tail
    refinement (``k_tail = max(2, k // 5)``) which silently flattens it is
    caught.
    """
    df, truth = _panel(seed=11, pool="gamma")
    err_40 = _mean_error(df, truth, method="fast", n_strata=40)
    err_160 = _mean_error(df, truth, method="fast", n_strata=160)
    assert err_160 < err_40, (
        f"n_strata=160 (err {err_160:.4f}%) should beat n_strata=40 (err {err_40:.4f}%)"
    )


def test_auto_is_the_fast_track_for_a_plain_call() -> None:
    """``method="auto"`` on an ordinary call must give exactly the fast result.

    The default changed from Monte Carlo to the fast track; that is only
    acceptable while the default is *documented* to be deterministic. Pinning
    the equality means a future fallback condition cannot quietly send plain
    calls back to MC (or to a third scheme) without failing here.
    """
    df, _ = _panel(n=600, seed=5, pool="gamma")
    kwargs: dict[str, Any] = {
        "covariates": ["ws"],
        "variables_resample": ["ws"],
        "seed": 1,
        "n_cores": 1,
    }
    auto = normalise(df, _AnalyticModel(["ws"]), **kwargs)["normalised"].to_numpy()
    fast = normalise(df, _AnalyticModel(["ws"]), method="fast", **kwargs)["normalised"].to_numpy()
    np.testing.assert_array_equal(auto, fast)


def test_the_fast_track_carries_no_seed_dependence() -> None:
    """Deterministic by construction: a different seed must not move a value."""
    df, _ = _panel(n=600, seed=5, pool="lognormal")
    seed_one = normalise(
        df,
        _AnalyticModel(["ws"]),
        covariates=["ws"],
        variables_resample=["ws"],
        seed=1,
        n_cores=1,
        method="fast",
    )["normalised"].to_numpy()
    seed_two = normalise(
        df,
        _AnalyticModel(["ws"]),
        covariates=["ws"],
        variables_resample=["ws"],
        seed=999,
        n_cores=1,
        method="fast",
    )["normalised"].to_numpy()
    np.testing.assert_array_equal(seed_one, seed_two)


def test_mc_specific_options_still_select_the_mc_engine() -> None:
    """The fast track cannot express these, so ``auto`` must fall back to MC."""
    df, _ = _panel(n=400, seed=3, pool="gamma")
    kwargs: dict[str, Any] = {
        "covariates": ["ws"],
        "variables_resample": ["ws"],
        "n_samples": 50,
        "seed": 1,
        "n_cores": 1,
    }
    iid_fast = normalise(df, _AnalyticModel(["ws"]), **kwargs)["normalised"].to_numpy()
    balanced = normalise(df, _AnalyticModel(["ws"]), sampling="balanced", **kwargs)[
        "normalised"
    ].to_numpy()
    # A different engine (and a different draw scheme) must produce a
    # different answer; equality would mean the fallback never happened.
    assert not np.array_equal(iid_fast, balanced)
