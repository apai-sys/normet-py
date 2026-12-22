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

    With the first-order representative correction the measured level is much
    lower (0.056 % / 0.0057 % / 0.00095 % on gamma / lognormal / uniform), so
    the fence is set at 0.2 % -- tight enough that losing the correction
    fails here (the uncorrected gamma error is 0.74 %).
    """
    df, truth = _panel(seed=2, pool=pool)
    err = _mean_error(df, truth, method="fast", n_strata=40)
    assert err < 0.2, f"fast(n_strata=40) error {err:.4f}% exceeds its documented bound"


def test_more_strata_reduce_the_fast_tracks_error() -> None:
    """``n_strata`` is a real accuracy dial: 160 must beat 40.

    This held on all 18 (seed, pool) combinations measured; the point of the
    test is that the knob is monotone *at this pair*, so a change to the tail
    refinement which silently flattens it is caught.

    Note: after the first-order correction the mean is stratified-invariant
    on a single resampled covariate, so the two agree rather than "160 wins".
    The assertion is therefore "not worse", which is the property that has to
    hold; the earlier version demanded a strict improvement and would now fail
    because the improvement has been made absolute.
    """
    df, truth = _panel(seed=11, pool="gamma")
    err_40 = _mean_error(df, truth, method="fast", n_strata=40)
    err_160 = _mean_error(df, truth, method="fast", n_strata=160)
    assert err_160 <= err_40 * 1.01, (
        f"n_strata=160 (err {err_160:.6f}%) must not exceed n_strata=40 (err {err_40:.6f}%)"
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


def test_the_default_is_160_strata() -> None:
    """The default is a documented accuracy decision, not an incidental value.

    160 costs 2.5-4.2x the runtime of 40 but is ~10x more accurate on records
    of 8 760 rows or more; a change back to 40 (or to any other number) must
    be deliberate, so it fails here first.
    """
    from normet.analysis.normalise import NormaliseConfig

    assert NormaliseConfig().n_strata == 160


def test_a_larger_default_keeps_its_accuracy_on_a_real_record() -> None:
    """At a year of hourly rows the default must clear the tighter bound.

    40 strata measured 0.7552 % here and 160 measured 0.0690 %; 0.3 % sits
    between the two, so this fails if the default ever slides back.
    """
    df, truth = _panel(n=8760, seed=2, pool="gamma")
    err = _mean_error(df, truth)  # no n_strata: the default must be used
    assert err < 0.3, f"the default n_strata gave {err:.4f}% error at 8 760 rows"


def test_the_default_is_faster_than_the_mc_it_replaced() -> None:
    """Whatever the default costs, it must still beat 300-draw Monte Carlo.

    The fast track replaced MC(300) as the default path for ordinary calls;
    an accuracy increase that made it slower than the engine it replaced
    would defeat the purpose.
    """
    import time
    from statistics import median

    df, _ = _panel(n=8760, seed=2, pool="gamma")
    kwargs: dict[str, Any] = {
        "covariates": ["ws"],
        "variables_resample": ["ws"],
        "seed": 1,
        "n_cores": 1,
    }
    timings: dict[str, list[float]] = {"auto": [], "mc": []}
    for i in range(4):
        for method in ("auto", "mc") if i % 2 == 0 else ("mc", "auto"):
            t0 = time.perf_counter()
            normalise(df, _AnalyticModel(["ws"]), method=method, n_samples=300, **kwargs)
            if i:
                timings[method].append((time.perf_counter() - t0) * 1000)
    fast_ms, mc_ms = median(timings["auto"]), median(timings["mc"])
    assert fast_ms < mc_ms, f"default fast track {fast_ms:.1f} ms vs MC(300) {mc_ms:.1f} ms"


def test_discretisation_band_is_off_by_default() -> None:
    """Existing callers must see exactly the columns they saw before.

    The band needs a (k, n) array, so making it unconditional would raise the
    fast track's memory by an order of magnitude for a column most callers do
    not read. It is opt-in, and this pins that.
    """
    df, _ = _panel(n=600, seed=5, pool="gamma")
    out = normalise(
        df,
        _AnalyticModel(["ws"]),
        covariates=["ws"],
        variables_resample=["ws"],
        seed=1,
        n_cores=1,
        method="fast",
        n_strata=40,
    )
    assert list(out.columns) == ["observed", "normalised"]


def test_discretisation_band_is_a_column_that_costs_no_extra_pass() -> None:
    """The band is built from the per-stratum contributions already computed.

    It must be finite, non-negative and the same length as the frame; nothing
    about the point estimate may change.
    """
    df, _ = _panel(n=2000, seed=5, pool="gamma")
    kwargs: dict[str, Any] = {
        "covariates": ["ws"],
        "variables_resample": ["ws"],
        "seed": 1,
        "n_cores": 1,
        "method": "fast",
        "n_strata": 40,
    }
    plain = normalise(df, _AnalyticModel(["ws"]), **kwargs)
    banded = normalise(df, _AnalyticModel(["ws"]), return_discretisation_band=True, **kwargs)
    assert "discretisation_band" in banded.columns
    band = banded["discretisation_band"].to_numpy(dtype=float)
    assert band.shape == (len(banded),)
    assert np.isfinite(band).all()
    assert (band >= 0.0).all()
    # The point estimate is untouched: the band is a side product, not a
    # different computation.
    np.testing.assert_array_equal(
        plain["normalised"].to_numpy(dtype=float),
        banded["normalised"].to_numpy(dtype=float),
    )


def test_discretisation_band_shrinks_when_strata_double() -> None:
    """Its job is comparison: more strata must mean a smaller band.

    Measured on the gamma pool, 40 strata give a band of 0.372 and 160 give
    0.198 -- roughly a half. A change that leaves the band flat, or flips it,
    breaks the only reading the number supports. It is the quadrature's own
    band, so anchoring is off: with no covariate held fixed one anchor makes
    the answer exact and the band 0.
    """
    df, _ = _panel(n=2000, seed=2, pool="gamma")
    kw: dict[str, Any] = {
        "covariates": ["ws"],
        "variables_resample": ["ws"],
        "seed": 1,
        "n_cores": 1,
        "method": "fast",
        "return_discretisation_band": True,
        "n_anchors": 0,
    }
    band_40 = float(
        normalise(df, _AnalyticModel(["ws"]), n_strata=40, **kw)["discretisation_band"].mean()
    )
    band_160 = float(
        normalise(df, _AnalyticModel(["ws"]), n_strata=160, **kw)["discretisation_band"].mean()
    )
    assert 0.0 < band_160 < band_40, f"band 40 -> {band_40:.4g}, 160 -> {band_160:.4g}"


def test_discretisation_band_on_repeated_dates_matches_unique_dates_on_the_log_scale() -> None:
    """Geometric back-transform: the band takes the delta-method factor exp(mean_z).

    With repeated dates (two sites sharing timestamps) the band was multiplied by
    expm1 of the already back-transformed series -- expm1 applied twice, ~1e7
    too wide at a log-scale mean of 3. Two copies of the same rows must give the
    band the unique-date path gives them.
    """
    df, _ = _panel(n=600, seed=5, pool="gamma")
    kw: dict[str, Any] = {
        "covariates": ["ws"],
        "variables_resample": ["ws"],
        "resample_df": df,
        "seed": 1,
        "n_cores": 1,
        "method": "fast",
        "n_strata": 40,
        "log_transform": True,
        "back_transform": "geometric",
        "return_discretisation_band": True,
    }
    unique = normalise(df, _AnalyticModel(["ws"]), **kw)
    twice = normalise(pd.concat([df, df], ignore_index=True), _AnalyticModel(["ws"]), **kw)
    np.testing.assert_allclose(
        twice["discretisation_band"].to_numpy(dtype=float),
        unique["discretisation_band"].to_numpy(dtype=float),
        rtol=1e-9,
    )


@pytest.mark.parametrize("back_transform", ["arithmetic", "smearing"])
def test_fast_track_corrects_strata_on_the_back_transformed_scale(back_transform: str) -> None:
    """The within-stratum correction is added to concentrations, so it is one.

    With only the resampled variable in the model, every row's response is the
    stratifying score itself, and the corrected stratified mean is the pool mean
    exactly. The correction was once taken on the log scale and added to the
    back-transformed predictions, which left this case off by ~0.3 %.
    """
    df, _ = _panel(n=2000, seed=2, pool="gamma")
    out = normalise(
        df,
        _AnalyticModel(["ws"]),
        covariates=["ws"],
        variables_resample=["ws"],
        resample_df=df,
        seed=1,
        n_cores=1,
        method="fast",
        n_strata=40,
        log_transform=True,
        back_transform=back_transform,
        **({"smearing_factor": 1.05} if back_transform == "smearing" else {}),
    )
    phi = 1.05 if back_transform == "smearing" else 1.0
    truth = float(np.mean(phi * np.exp(_AnalyticModel.f(df["ws"].to_numpy())) - 1.0))
    np.testing.assert_allclose(out["normalised"].to_numpy(dtype=float), truth, rtol=1e-12)


def test_cached_normalise_keys_the_discretisation_band(tmp_path) -> None:
    """A cached run without the band must not answer a request for it."""
    df, _ = _panel(n=400, seed=5, pool="gamma")
    kw: dict[str, Any] = {
        "covariates": ["ws"],
        "variables_resample": ["ws"],
        "seed": 1,
        "n_cores": 1,
        "method": "fast",
        "n_strata": 40,
        "cache": str(tmp_path),
    }
    assert "discretisation_band" not in normalise(df, _AnalyticModel(["ws"]), **kw).columns
    banded = normalise(df, _AnalyticModel(["ws"]), return_discretisation_band=True, **kw)
    assert "discretisation_band" in banded.columns


def test_discretisation_band_is_zero_on_a_pool_smaller_than_the_strata_count() -> None:
    """Every pool row is evaluated exactly there, so there is nothing to band."""
    df, _ = _panel(n=120, seed=5, pool="gamma")
    out = normalise(
        df,
        _AnalyticModel(["ws"]),
        covariates=["ws"],
        variables_resample=["ws"],
        seed=1,
        n_cores=1,
        method="fast",
        n_strata=160,
        return_discretisation_band=True,
    )
    np.testing.assert_array_equal(
        out["discretisation_band"].to_numpy(dtype=float), np.zeros(len(out))
    )


def test_tail_edges_are_a_fixed_density_not_a_redrawn_grid() -> None:
    """Edges must come from one fixed density, so raising ``k`` refines it.

    The old scheme (``k_tail = max(2, k // 5)``) moved **every** edge when k
    crossed a multiple of 5, and the midpoint rounding on top moved the chosen
    rows by ~26 positions on average between consecutive k -- which is why the
    error jittered instead of converging.

    A fixed density gives two checkable properties: the edge set of k is a
    subset of the edge set of 2k (refinement, not redrawing), and the
    tail:core spacing ratio stays constant across k.
    """
    from normet.analysis.normalise import _tail_refined_edges

    for k in (20, 40, 80, 160):
        fine = _tail_refined_edges(2 * k)
        coarse = _tail_refined_edges(k)
        # Every coarse edge must still be present in the finer grid.
        nearest = np.abs(fine[:, None] - coarse[None, :]).min(axis=0)
        assert nearest.max() < 1e-12, f"k={k} edges were redrawn at k={2 * k}"

    # The tail:core spacing ratio is a property of the density, not of k.
    ratios = []
    for k in (40, 160, 640):
        e = _tail_refined_edges(k)
        d = np.diff(e)
        tail_gap = d[np.searchsorted(e, 0.05) - 1]
        core_gap = d[np.searchsorted(e, 0.5) - 1]
        ratios.append(core_gap / tail_gap)
    assert max(ratios) - min(ratios) < 1e-9, f"tail:core ratio moved with k: {ratios}"


def test_tail_edges_are_strictly_increasing_and_span_the_unit_interval() -> None:
    """A duplicate edge is a zero-width stratum, which divides by zero later."""
    from normet.analysis.normalise import _tail_refined_edges

    for k in (2, 3, 10, 40, 160, 400):
        e = _tail_refined_edges(k)
        assert len(e) == k + 1
        assert e[0] == 0.0 and e[-1] == 1.0
        assert (np.diff(e) > 0.0).all(), f"k={k} produced a repeated edge"


def test_a_larger_strata_count_does_not_raise_the_error() -> None:
    """More strata must never make the estimate worse, and now they do not move it.

    Before the fix a dense sweep went up about as often as down (10 local
    increases over 24 steps). The first-order correction aligns each
    representative row with its stratum's centre, which removes the
    discretisation error from the *mean* altogether: k=40 and k=160 now agree
    to machine precision. So the knob matters only for the quantiles, and this
    test asserts the stronger property -- agreement, not just "not worse".
    """
    df, truth = _panel(n=8760, seed=2, pool="gamma")
    err_40 = _mean_error(df, truth, method="fast", n_strata=40)
    err_160 = _mean_error(df, truth, method="fast", n_strata=160)
    assert err_160 <= err_40 * 1.01, (
        f"k=160 ({err_160:.6f}%) must not be worse than k=40 ({err_40:.6f}%)"
    )
    # The mean is now stratification-invariant on a single resampled covariate.
    assert abs(err_160 - err_40) < 1e-6, (
        f"the correction should make the mean k-invariant: "
        f"k=40 {err_40:.9f}% vs k=160 {err_160:.9f}%"
    )


def test_a_constant_model_normalises_to_that_constant_exactly() -> None:
    """A model predicting one value everywhere has nothing to de-weather.

    The weighted sum over strata is that value in exact arithmetic, but
    ``np.dot`` accumulates in BLAS/SIMD order and leaves a few ULP behind --
    equal weights ``1/m`` are off by ~1e-15 for 268 of the 298 ``m`` in
    [2, 300), and ``math.fsum`` does not help because each ``w*y`` product is
    already rounded. That surfaced as a CI failure on
    ``test_analysis_normalise.py::test_normalise_core_runs``, whose assertion
    is an exact ``== 10.0``: it passed locally on ``m=30`` (a lucky exact
    case) and failed on the CI runner's numpy.

    The fast track now pins the result when every stratum's prediction is the
    same constant, so this holds for every stratum count, not just the ones
    whose weight sum happens to round exactly.
    """
    import sys

    import normet.analysis.normalise  # noqa: F401 -- ensure the module is loaded
    from normet.analysis.normalise import normalise

    mod = sys.modules["normet.analysis.normalise"]
    rng = np.random.default_rng(0)
    n = 30
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=n, freq="D"),
            "value": rng.normal(20.0, 2.0, n),
            "ws": rng.uniform(0.5, 10.0, n),
            "wd": rng.uniform(0.0, 360.0, n),
        }
    )

    original = mod.ml_predict
    mod.ml_predict = lambda model, frame, **kw: np.full(len(frame), 10.0)
    try:
        for k in (2, 5, 9, 30, 40, 160):
            out = normalise(
                df=df,
                model="dummy",
                covariates=["ws", "wd"],
                variables_resample=["ws", "wd"],
                n_samples=5,
                aggregate=True,
                n_strata=k,
                n_cores=1,
                verbose=False,
            )
            values = out["normalised"].to_numpy()
            assert (values == 10.0).all(), (
                f"n_strata={k}: a constant model must normalise to exactly 10.0, "
                f"max deviation {np.abs(values - 10.0).max():.3e}"
            )
    finally:
        mod.ml_predict = original


# ---------------------------------------------------------------------------
# Anchors: rows averaged exactly over the pool pin the quadrature
# ---------------------------------------------------------------------------


class _InteractionModel:
    """``(1 + 0.8 sin(2 pi hour / 24)) * (2 + 3 sin(ws) + 0.1 ws^2)``: hour scales the
    weather response, so each row's response differs from the reference row's by more
    than a constant, which the single-reference correction cannot see."""

    backend: str = "flaml"

    def __init__(self, step: int = 1) -> None:
        self.feature_names_in_ = np.array(["ws", "hour"], dtype=object)
        self.feature_importances_ = np.ones(2, dtype=float)
        self.step = step

    def g(self, hour: np.ndarray) -> np.ndarray:
        h = np.asarray(hour, dtype=float) // self.step * self.step
        return 1.0 + 0.8 * np.sin(2 * np.pi * h / 24.0)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        ws = np.asarray(pd.to_numeric(X["ws"]), dtype=float)
        return self.g(X["hour"].to_numpy()) * _AnalyticModel.f(ws)


def _interaction_panel(n: int = 2400, step: int = 1) -> tuple[pd.DataFrame, np.ndarray]:
    df, _ = _panel(n=n, seed=5, pool="gamma")
    df["hour"] = df["date"].dt.hour
    g = _InteractionModel(step).g(df["hour"].to_numpy())
    return df, g * float(_AnalyticModel.f(df["ws"]).mean())


def _fast(df: pd.DataFrame, step: int = 1, **kw: Any) -> pd.DataFrame:
    return normalise(
        df,
        _InteractionModel(step),
        covariates=["ws", "hour"],
        variables_resample=["ws"],
        method="fast",
        n_strata=40,
        seed=1,
        n_cores=1,
        **kw,
    )


def test_anchors_are_exact_when_rows_take_few_responses():
    """Each row's exact pool mean is ``g(hour) * mean(f(ws))``. Unanchored, a row's error
    is proportional to ``g(hour)/g(ref) - 1``, the same on every row of an hour. Taking
    the hour in 3-hour steps leaves 5 distinct ``g``: within the budget of 10 anchors
    (a quarter of 40 strata), every row shares its response with its anchor and the
    answer is the exact pool mean."""
    df, truth = _interaction_panel(step=3)
    old = _fast(df, step=3, n_anchors=0)["normalised"].to_numpy() - truth
    new = _fast(df, step=3)["normalised"].to_numpy() - truth
    assert np.abs(old).mean() / np.abs(truth).mean() > 1e-3
    assert np.abs(new).max() < 1e-9 * np.abs(truth).mean()


def test_anchors_remove_most_of_the_error_a_row_interaction_leaves():
    """Hourly ``g`` takes 13 values, more than the 10 anchors: hours that share an anchor
    keep ``(g_r - g_c)`` times the quadrature error."""
    df, truth = _interaction_panel()
    old = _fast(df, n_anchors=0)["normalised"].to_numpy() - truth
    new = _fast(df)["normalised"].to_numpy() - truth
    rel = np.abs(truth).mean()
    assert np.abs(old).mean() / rel > 1e-3
    assert np.abs(new).mean() < 0.05 * np.abs(old).mean()
    # The old error changes sign with g(hour) - g(ref), so it cancels in the overall
    # mean; per hour it is systematic.
    hour = df["hour"].to_numpy()
    per_hour = lambda e: np.abs(pd.Series(e).groupby(hour).mean()).max()  # noqa: E731
    assert per_hour(new) < 0.15 * per_hour(old)


def test_anchors_shrink_the_band_with_the_error():
    df, _ = _interaction_panel()
    band_old = _fast(df, n_anchors=0, return_discretisation_band=True)["discretisation_band"]
    band_new = _fast(df, return_discretisation_band=True)["discretisation_band"]
    assert float(band_new.mean()) < 0.1 * float(band_old.mean())


def test_one_anchor_is_exact_when_no_covariate_is_held_fixed():
    df, _ = _panel(n=2000, seed=2, pool="gamma")
    out = normalise(
        df,
        _AnalyticModel(["ws"]),
        covariates=["ws"],
        variables_resample=["ws"],
        method="fast",
        seed=1,
        n_cores=1,
        return_discretisation_band=True,
    )
    exact = float(_AnalyticModel.f(df["ws"]).mean())
    np.testing.assert_allclose(out["normalised"], exact, rtol=1e-12)
    assert (out["discretisation_band"] == 0.0).all()


def test_anchors_are_skipped_when_the_pool_dwarfs_the_rows():
    """24 exact pool passes must not cost more than a quarter of the quadrature."""
    df, _ = _interaction_panel(n=48)
    pool, _ = _panel(n=40_000, seed=9, pool="gamma")
    kw: dict[str, Any] = {"resample_df": pool[["ws"]]}
    np.testing.assert_array_equal(
        _fast(df, **kw)["normalised"], _fast(df, n_anchors=0, **kw)["normalised"]
    )


@pytest.mark.parametrize("bad", [-1, 2.5, True])
def test_n_anchors_must_be_a_non_negative_integer(bad):
    from normet.core.exceptions import ConfigError

    df, _ = _interaction_panel(n=200)
    with pytest.raises(ConfigError, match="n_anchors"):
        _fast(df, n_anchors=bad)


class _NanHourModel(_InteractionModel):
    """Returns NaN for every prediction at hour 5."""

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        y = super().predict(X)
        return np.where(X["hour"].to_numpy() == 5, np.nan, y)


def test_rows_a_model_cannot_predict_stay_nan_and_the_rest_are_anchored():
    df, truth = _interaction_panel(step=3)
    kw: dict[str, Any] = {
        "covariates": ["ws", "hour"],
        "variables_resample": ["ws"],
        "method": "fast",
        "n_strata": 40,
        "seed": 1,
        "n_cores": 1,
    }
    out = normalise(df, _NanHourModel(step=3), **kw)["normalised"].to_numpy()
    nan_rows = df["hour"].to_numpy() == 5
    assert np.isnan(out[nan_rows]).all()
    assert np.abs(out[~nan_rows] - truth[~nan_rows]).max() < 1e-9 * np.abs(truth).mean()


# ---------------------------------------------------------------------------
# The result says how the weather was averaged
# ---------------------------------------------------------------------------


def _integration(out: pd.DataFrame) -> dict[str, Any]:
    from normet.analysis.normalise import INTEGRATION_ATTR

    return dict(out.attrs[INTEGRATION_ATTR])


def test_the_result_records_the_quadrature_and_the_anchors_it_used():
    df, _ = _interaction_panel(step=3)
    # 5 distinct responses, within the budget of 10: 5 anchors.
    assert _integration(_fast(df, step=3)) == {
        "route": "quadrature",
        "n_strata": 40,
        "n_anchors": 5,
    }
    assert _integration(_fast(df, step=3, n_anchors=0))["n_anchors"] == 0
    # A pool no larger than the strata is averaged row by row: exact.
    small = _fast(df, step=3, resample_df=df[["ws"]].iloc[:30])
    assert _integration(small) == {"route": "exact"}


def test_the_result_records_draws_and_a_single_pass():
    df, _ = _interaction_panel(n=600, step=3)
    kw: dict[str, Any] = {"covariates": ["ws", "hour"], "seed": 1, "n_cores": 1}
    mc = normalise(
        df, _InteractionModel(3), variables_resample=["ws"], method="mc", n_samples=7, **kw
    )
    assert _integration(mc) == {"route": "monte_carlo", "n_samples": 7}
    single = normalise(df, _InteractionModel(3), variables_resample=[], **kw)
    assert _integration(single) == {"route": "single_pass"}


def test_the_rust_paths_record_themselves():
    from normet.core.rust_accel import load_rust

    if load_rust() is None:
        pytest.skip("normet_rust extension not built")
    import normet as nm

    df, _ = _interaction_panel(n=600, step=3)
    model = nm.train_model(
        df,
        target="value",
        backend="lightgbm",
        covariates=["ws", "hour"],
        model_config={"n_trials": 1, "cv_folds": 2, "nrounds": 20},
        seed=1,
    )
    kw: dict[str, Any] = {"covariates": ["ws", "hour"], "variables_resample": ["ws"], "seed": 1}
    assert _integration(normalise(df, model, method="fast", **kw)) == {"route": "exact"}
    mc = normalise(df, model, method="mc", n_samples=9, **kw)
    assert _integration(mc) == {"route": "monte_carlo", "n_samples": 9}
