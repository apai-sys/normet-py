"""Tests for the Chronos foundation estimator (Chronos-2 and Chronos-3).

Split into two groups. The structural tests exercise covariate resolution,
calendar encoding and the guard rails, and need no model weights. The inference
tests are gated on ``chronos-forecasting`` plus ``torch`` being installed and hit
the real 119M-parameter checkpoint, so they use short contexts and horizons.

The covariate test is the one that matters most: a Chronos call without
covariates is a univariate forecast, and calling that "de-weathering" is exactly
the failure this module exists to prevent.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pandas as pd
import pytest

from normet.analysis.decomposition import DecomposeConfig, _rank_by_sensitivity
from normet.core.exceptions import ConfigError
from normet.foundation import (
    CHRONOS_BACKEND,
    DEFAULT_MODEL,
    FINETUNE_MODEL,
    ChronosEstimator,
    CounterfactualResult,
    InsufficientContextError,
    IrregularIndexError,
    QuantileCalibration,
    is_chronos_backend,
    to_normet_frame,
    to_regular_index,
)
from normet.foundation.estimator import (
    _CHRONOS3_RAW_PREDICT_KWARGS,
    _pipeline_family,
    add_calendar_covariates,
)


def _has(pkg: str) -> bool:
    return importlib.util.find_spec(pkg) is not None


needs_chronos = pytest.mark.skipif(
    not (_has("chronos") and _has("torch")),
    reason="chronos-forecasting/torch not installed",
)


@pytest.fixture(scope="session")
def loaded_pipeline(chronos3_pipeline):
    """The session-shared default (Chronos-3-small) checkpoint and its native quantiles."""
    return chronos3_pipeline, np.asarray(chronos3_pipeline.quantiles, dtype=float)


@pytest.fixture
def make_estimator(loaded_pipeline, chronos_device):
    """Build estimators that reuse the session-loaded default (Chronos-3-small) pipeline."""
    pipeline, quantiles = loaded_pipeline

    def _factory(**kwargs) -> ChronosEstimator:
        kwargs.setdefault("device", chronos_device)
        kwargs.setdefault("model_name", DEFAULT_MODEL)
        est = ChronosEstimator(**kwargs)
        est._pipeline = pipeline
        est._quantiles = quantiles
        return est

    return _factory


@pytest.fixture
def make_finetune_estimator(chronos2_pipeline, chronos_device):
    """Build fine-tuning estimators wired to ``FINETUNE_MODEL`` (``amazon/chronos-2``)."""
    quantiles = np.asarray(chronos2_pipeline.quantiles, dtype=float)

    def _factory(**kwargs) -> ChronosEstimator:
        kwargs.setdefault("device", chronos_device)
        kwargs.setdefault("model_name", FINETUNE_MODEL)
        est = ChronosEstimator(**kwargs)
        est._pipeline = chronos2_pipeline
        est._quantiles = quantiles
        return est

    return _factory


@pytest.fixture
def met_frame() -> pd.DataFrame:
    """Hourly frame whose target is driven by wind speed plus a diurnal cycle."""
    rng = np.random.default_rng(0)
    idx = pd.date_range("2020-01-01", periods=3000, freq="h")
    ws = 2.0 + np.abs(rng.normal(2.0, 1.0, len(idx)))
    blh = 300.0 + 500.0 * np.abs(np.sin(2 * np.pi * np.arange(len(idx)) / 24.0))
    diurnal = 20.0 * (1 + np.sin(2 * np.pi * idx.hour / 24.0))
    value = 60.0 / ws + diurnal + rng.normal(0, 2.0, len(idx))
    df = pd.DataFrame({"value": value, "ws": ws, "blh": blh}, index=idx)
    return add_calendar_covariates(df)


# --------------------------------------------------------------- structural


def test_rejects_chronos_one_checkpoints():
    """Chronos-1/Bolt silently drop covariates, so they must not be selectable."""
    with pytest.raises(ValueError, match="does not accept covariates"):
        ChronosEstimator(model_name="amazon/chronos-t5-base")
    with pytest.raises(ValueError, match="does not accept covariates"):
        ChronosEstimator(model_name="amazon/chronos-bolt-small")


def test_default_model_is_chronos_three_small():
    """The default moved to Chronos-3-small; its measured paired NRMSE beat Chronos-2."""
    assert DEFAULT_MODEL == "amazon/chronos-3-small"
    assert ChronosEstimator().model_name == DEFAULT_MODEL


def test_chronos_backend_canonical_only():
    """Only the canonical generic name 'chronos' resolves as a Chronos backend."""
    import normet.foundation as fnd

    assert CHRONOS_BACKEND == "chronos"
    assert not hasattr(fnd, "CHRONOS_BACKEND_ALIASES")
    for alias in ("chronos", " Chronos ", "CHRONOS"):
        assert is_chronos_backend(alias)
    for other in ("chronos-2", "chronos-3", "flaml", "lgbm", "world_model", "", None):
        assert not is_chronos_backend(other)


def test_pipeline_family_is_read_from_the_class_name():
    """Detection must work without importing chronos, so tests can stub it."""

    class Chronos3Pipeline:
        pass

    class Chronos2Pipeline:
        pass

    assert _pipeline_family(Chronos3Pipeline()) == "chronos-3"
    assert _pipeline_family(Chronos3Pipeline) == "chronos-3"
    assert _pipeline_family(Chronos2Pipeline()) == "chronos-2"
    assert _pipeline_family(None) == "chronos-2"


def test_predict_raw_switches_off_the_chronos3_post_processing():
    """Raw quantiles must be the model's own, as they are on the Chronos-2 path.

    Chronos-3 clips negatives, snaps to integers and zero-fills all-missing
    contexts by default; normet's de-weathering arithmetic expects the raw
    levels, and a caller-supplied keyword still wins.
    """

    class Chronos3Pipeline:
        kwargs: dict[str, object] = {}

        def predict(self, inputs, **kwargs):
            self.kwargs = kwargs
            return [np.zeros((1, 3, kwargs["prediction_length"])) for _ in inputs]

    est = ChronosEstimator(device="cpu")
    pipe = Chronos3Pipeline()
    est._pipeline = pipe
    est._quantiles = np.asarray([0.1, 0.5, 0.9])

    est._predict_raw([{}], horizon=4)
    for key, value in _CHRONOS3_RAW_PREDICT_KWARGS.items():
        assert pipe.kwargs[key] == value

    pipe.kwargs = {}
    est._predict_raw([{}], horizon=4, clip_nonnegative=True)
    assert pipe.kwargs["clip_nonnegative"] is True
    assert pipe.kwargs["snap_integers"] is _CHRONOS3_RAW_PREDICT_KWARGS["snap_integers"]


def test_predict_raw_leaves_other_pipelines_alone():
    """A Chronos-2 (or stub) pipeline must not receive Chronos-3 keywords."""

    class Stub:
        kwargs: dict[str, object] = {}

        def predict(self, inputs, **kwargs):
            self.kwargs = kwargs
            return [np.zeros((1, 3, kwargs["prediction_length"])) for _ in inputs]

    est = ChronosEstimator(device="cpu")
    pipe = Stub()
    est._pipeline = pipe
    est._quantiles = np.asarray([0.1, 0.5, 0.9])

    est._predict_raw([{}], horizon=4)
    assert not set(_CHRONOS3_RAW_PREDICT_KWARGS) & set(pipe.kwargs)


def test_finetune_defaults_to_the_chronos2_checkpoint():
    """Chronos-3 cannot be fine-tuned, so the adapter default must stay Chronos-2."""
    assert FINETUNE_MODEL == "amazon/chronos-2"


def test_pipeline_for_finetune_reuses_a_loaded_checkpoint(monkeypatch):
    class Chronos2Pipeline:
        def fit(self, *args, **kwargs):
            raise AssertionError("fit must not be called here")

    sentinel = Chronos2Pipeline()

    def _must_not_load(*args, **kwargs):
        raise AssertionError("a matching loaded pipeline must be reused")

    import normet.foundation.estimator as est_mod

    monkeypatch.setattr(est_mod, "_load_pipeline_on", _must_not_load)
    est = ChronosEstimator(model_name=FINETUNE_MODEL, device="cpu")
    est._pipeline = sentinel
    assert est._pipeline_for_finetune(FINETUNE_MODEL) is sentinel


def test_pipeline_for_finetune_loads_the_requested_checkpoint(monkeypatch):
    loaded = []

    class Chronos2Pipeline:
        quantiles = np.asarray([0.1, 0.5, 0.9])

        def fit(self, *args, **kwargs):
            raise AssertionError("fit must not be called here")

    def _fake_load(name, device, auto):
        loaded.append((name, device))
        return Chronos2Pipeline(), "cpu"

    import normet.foundation.estimator as est_mod

    monkeypatch.setattr(est_mod, "_load_pipeline_on", _fake_load)
    est = ChronosEstimator(model_name="amazon/chronos-3-small", device="cpu")
    est._pipeline = object()
    pipe = est._pipeline_for_finetune(FINETUNE_MODEL)
    assert loaded == [(FINETUNE_MODEL, "cpu")]
    assert isinstance(pipe, Chronos2Pipeline)
    # A different checkpoint must not replace the estimator's own pipeline.
    assert est.model_name == "amazon/chronos-3-small"


def test_pipeline_for_finetune_refuses_a_pipeline_without_fit(monkeypatch):
    """A Chronos-Bolt checkpoint loads but has no fit(); say so by name.

    ``_pipeline_family`` only knows the two Chronos families, so a Bolt
    pipeline would otherwise fail later with a bare AttributeError.
    """

    class ChronosBoltPipeline:
        pass

    import normet.foundation.estimator as est_mod

    monkeypatch.setattr(est_mod, "_load_pipeline_on", lambda *a: (ChronosBoltPipeline(), "cpu"))
    est = ChronosEstimator(model_name=FINETUNE_MODEL, device="cpu")
    with pytest.raises(ValueError, match="no fit"):
        est._pipeline_for_finetune("amazon/chronos-bolt-small")


def test_pipeline_for_finetune_refuses_a_chronos3_checkpoint(monkeypatch):
    class Chronos3Pipeline:
        pass

    import normet.foundation.estimator as est_mod

    monkeypatch.setattr(est_mod, "_load_pipeline_on", lambda *a: (Chronos3Pipeline(), "cpu"))
    est = ChronosEstimator(model_name=FINETUNE_MODEL, device="cpu")
    with pytest.raises(ValueError, match="Chronos3Pipeline.fit"):
        est._pipeline_for_finetune("amazon/chronos-3-small")


def test_batch_size_cannot_be_zero():
    """A zero or negative batch would make the chunking loop skip every draw."""
    assert ChronosEstimator(batch_size=0).batch_size == 1
    assert ChronosEstimator(batch_size=-4).batch_size == 1
    assert ChronosEstimator().batch_size == 32


def test_calendar_covariates_are_cyclical(met_frame):
    for col in ("hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos"):
        assert col in met_frame
        assert np.isfinite(met_frame[col]).all()
        assert met_frame[col].abs().max() <= 1.0 + 1e-6
    # midnight and the following midnight encode identically
    assert met_frame["hour_sin"].iloc[0] == pytest.approx(met_frame["hour_sin"].iloc[24])


def test_calendar_covariates_require_datetime_index():
    with pytest.raises(TypeError, match="DatetimeIndex"):
        add_calendar_covariates(pd.DataFrame({"value": [1.0, 2.0]}))


def test_covariate_resolution_picks_up_met_and_calendar(met_frame):
    est = ChronosEstimator()
    cols = est._resolve_covariates(met_frame, "value")
    assert "ws" in cols and "blh" in cols
    assert "hour_sin" in cols
    assert "value" not in cols


def test_explicit_covariates_are_validated(met_frame):
    est = ChronosEstimator(met_covariates=["ws", "not_a_column"])
    with pytest.raises(KeyError, match="not_a_column"):
        est._resolve_covariates(met_frame, "value")


def test_fit_records_metadata_without_training(met_frame):
    est = ChronosEstimator()
    out = est.fit(met_frame[["ws", "blh"]], met_frame["value"])
    assert out is est
    assert est.target_col == "value"
    assert est.feature_cols == ["ws", "blh"]


def test_counterfactual_rejects_insufficient_history(met_frame):
    est = ChronosEstimator(context_length=2048)
    with pytest.raises(ValueError, match="pre-intervention hours"):
        est.counterfactual(met_frame, "value", "2020-01-05", validation_hours=720)


def test_counterfactual_rejects_empty_post_window(met_frame):
    est = ChronosEstimator(context_length=64)
    with pytest.raises(ValueError, match="no post-intervention data"):
        est.counterfactual(met_frame, "value", met_frame.index[-1] + pd.Timedelta("1h"))


def test_counterfactual_result_to_dataframe_roundtrip():
    idx = pd.date_range("2020-01-01", periods=5, freq="h")
    s = pd.Series(np.arange(5.0), index=idx)
    res = CounterfactualResult(
        observed=s,
        counterfactual_p50=s,
        counterfactual_p10=s,
        counterfactual_p90=s,
        absolute_impact_p50=s * 0,
        relative_impact_pct_p50=s * 0,
        pre_intervention_bias_pct=1.5,
    )
    out = res.to_dataframe()
    assert list(out.columns) == [
        "observed",
        "counterfactual_p50",
        "counterfactual_p10",
        "counterfactual_p90",
        "impact_p50",
        "impact_pct_p50",
    ]
    assert len(out) == 5


# ---------------------------------------------------------------- inference


@needs_chronos
def test_native_quantile_levels_are_exposed(make_estimator):
    est = make_estimator()
    q = est.quantile_levels
    assert len(q) >= 9
    assert q.min() < 0.1 < 0.5 < 0.9 < q.max()


@needs_chronos
def test_predict_quantiles_are_ordered_and_aligned(met_frame, make_estimator):
    est = make_estimator(context_length=512, prediction_length=48)
    out = est.predict_quantiles(met_frame, "value", anchor=met_frame.index[1000], horizon=48)
    assert len(out) == 48
    assert (out.index == met_frame.index[1000:1048]).all()
    assert (out["q0.1"] <= out["q0.5"] + 1e-6).all()
    assert (out["q0.5"] <= out["q0.9"] + 1e-6).all()


@needs_chronos
def test_forecast_responds_to_meteorology(met_frame, make_estimator):
    """Permuting the future weather must move the forecast.

    If it does not, the model is autoregressing and no de-weathering it produces
    carries meteorological information.
    """
    est = make_estimator(context_length=512, prediction_length=48)
    sens = est.covariate_sensitivity(
        met_frame, "value", anchor=met_frame.index[1000], horizon=48, random_state=0
    )
    assert sens["mean_abs_shift"] > 0.1
    assert sens["pct_of_prediction"] > 1.0


@needs_chronos
def test_counterfactual_reports_its_own_pre_intervention_bias(met_frame, make_estimator):
    est = make_estimator(context_length=512, prediction_length=48)
    res = est.counterfactual(
        met_frame,
        "value",
        intervention_date=met_frame.index[2000],
        validation_hours=96,
        max_horizon=96,
    )
    assert np.isfinite(res.pre_intervention_bias_pct)
    # an untreated series should not produce a large apparent effect
    assert abs(res.summary["net_impact_pct"]) < 50.0
    assert res.summary["validation_hours"] == 96
    assert len(res.counterfactual_p50) == 96
    assert (res.counterfactual_p10 <= res.counterfactual_p90 + 1e-6).all()


@needs_chronos
def test_deweather_returns_expectation_over_resampled_weather(met_frame, make_estimator):
    est = make_estimator(context_length=512, prediction_length=96)
    small = met_frame.iloc[:800]
    out = est.deweather(small, "value", met_features=["ws", "blh"], n_samples=2, random_state=0)
    assert list(out.columns) == ["observed", "dew_mean", "dew_p10", "dew_p50", "dew_p90"]
    assert len(out) == len(small)
    # the head is backcast, not copied: every row is a projection
    assert np.isfinite(out[["dew_mean", "dew_p10", "dew_p50", "dew_p90"]]).all().all()
    assert out.attrs["seeded_rows"] == 0
    assert not np.allclose(out["dew_p50"].iloc[:512], small["value"].iloc[:512])
    assert (out["dew_p10"] <= out["dew_p90"] + 1e-6).all()
    seeded = est.deweather(
        small, "value", met_features=["ws", "blh"], n_samples=2, random_state=0, head="observed"
    )
    # only the first min_context rows (one week by default) are left to the head
    assert seeded.attrs["seeded_rows"] == 168
    assert seeded["dew_p50"].iloc[:168].to_numpy() == pytest.approx(small["value"].to_numpy()[:168])


@needs_chronos
def test_batching_draws_does_not_change_the_answer(met_frame, make_estimator):
    """Draws sent together must give what draws sent one at a time give.

    Batching buys ~3x on a GPU and nothing on a single-threaded CPU, which is
    compute-bound rather than dispatch-bound; it is therefore only worth having
    if it leaves the numbers alone. It does: ``predict`` is deterministic, and
    the draws for a given ``random_state`` are taken in the same order whichever
    way they are sent, so the two runs differ only by float32 accumulation order.

    ``batch_size=3`` against ``n_samples=4`` also exercises a ragged final chunk.
    """
    small = met_frame.iloc[:800]
    kwargs = {"met_features": ["ws", "blh"], "n_samples": 4, "random_state": 0}
    one_at_a_time = make_estimator(context_length=512, prediction_length=96, batch_size=1)
    batched = make_estimator(context_length=512, prediction_length=96, batch_size=3)
    a = one_at_a_time.deweather(small, "value", **kwargs)["dew_p50"].to_numpy()
    b = batched.deweather(small, "value", **kwargs)["dew_p50"].to_numpy()
    assert a == pytest.approx(b, rel=1e-4)


@needs_chronos
def test_predict_batches_blocks_without_changing_them(met_frame, make_estimator):
    """``predict`` rolls over independent blocks, so batching them is safe.

    Each block conditions on observed history rather than on the previous
    block's output. The frame length here leaves a short final block, which has
    to leave the batch because a batch shares one horizon.
    """
    frame = met_frame.iloc[:700]  # 512 context + 48 + a 44 h tail
    one_at_a_time = make_estimator(context_length=512, prediction_length=48, batch_size=1)
    batched = make_estimator(context_length=512, prediction_length=48, batch_size=8)
    one_at_a_time.target_col = batched.target_col = "value"
    a = one_at_a_time.predict(frame)
    b = batched.predict(frame)
    assert len(a) == len(frame)
    assert np.isfinite(a).all()
    assert a[:512] == pytest.approx(frame["value"].to_numpy()[:512])  # seeded head
    assert a == pytest.approx(b, rel=1e-4)


def test_empty_context_is_refused_not_silently_projected(met_frame):
    """A context with no observed target must raise, not return a forecast.

    Chronos-2 masks NaNs rather than failing, so an all-missing conditioning
    window yields a forecast scaled to nothing -- observed at Belfast Centre,
    where a record gap across the window produced a business-as-usual level of
    0.25 ug/m3 against 26 ug/m3 observed, i.e. an apparent +10,000% effect.
    """
    est = ChronosEstimator(context_length=512, prediction_length=48)
    blank = met_frame.copy()
    blank.loc[blank.index[:1500], "value"] = np.nan
    with pytest.raises(InsufficientContextError, match="finite"):
        est.predict_quantiles(blank, "value", anchor=blank.index[1000], horizon=48)


def test_partial_context_is_allowed(met_frame):
    """Ordinary gappy records must still project; only near-empty ones are refused."""
    est = ChronosEstimator(context_length=512, prediction_length=48, min_context_coverage=0.25)
    gappy = met_frame.copy()
    gappy.loc[gappy.index[600:900], "value"] = np.nan  # ~60% of a 512 h context intact
    est._check_context(gappy["value"].to_numpy()[488:1000])


# ------------------------------------------------ record gaps on rolling paths
#
# A stub stands in for the forward pass: it forecasts the mean of the observed
# context, and it refuses -- exactly as the real one does -- any block whose
# context is too sparse. So these tests pin which blocks are left NaN without
# loading weights, and would fail if a sparse block ever reached the model.

GAP_L, GAP_STEP = 48, 24


def _stub_estimator() -> ChronosEstimator:
    est = ChronosEstimator(context_length=GAP_L, prediction_length=GAP_STEP, device="cpu")
    est._pipeline = object()
    est._quantiles = np.array([0.1, 0.5, 0.9])

    def forecast(items, cols, horizon):
        for hist, _, _ in items:
            est._check_context(hist)
        return np.stack([np.full((3, horizon), np.nanmean(hist)) for hist, _, _ in items])

    est._forecast_blocks = forecast  # type: ignore[method-assign]
    return est


def _gappy_frame(gap: tuple[int, int] = (100, 250), n: int = 400) -> pd.DataFrame:
    t = np.arange(n)
    value = 10.0 + np.sin(t / 5.0)
    value[gap[0] : gap[1]] = np.nan
    idx = pd.date_range("2024-01-01", periods=n, freq="h")
    return pd.DataFrame({"value": value, "ws": 1.0 + t / n}, index=idx)


def _sparse_blocks(value: np.ndarray, cover: float = 0.25, burn: int = 0) -> list[tuple[int, int]]:
    """Blocks whose context has less than ``cover`` of the target observed.

    With a ``burn``-hour burn-in the context ends ``burn`` hours before the block.
    """
    spans = [(s, min(s + GAP_STEP, len(value))) for s in range(GAP_L, len(value), GAP_STEP)]
    return [
        (s, e)
        for s, e in spans
        if np.isfinite(value[max(0, s - burn - GAP_L) : max(1, s - burn)]).mean() < cover
    ]


def _nan_rows(value: np.ndarray, blocks: list[tuple[int, int]]) -> np.ndarray:
    mask = np.zeros(len(value), dtype=bool)
    for s, e in blocks:
        mask[s:e] = True
    return mask


def test_deweather_leaves_blocks_after_a_long_gap_nan(caplog):
    """A gap longer than the context used to abort the whole run."""
    df = _gappy_frame()
    sparse = _sparse_blocks(df["value"].to_numpy())
    assert len(sparse) == 5  # the blocks the 150 h gap starves of context

    with caplog.at_level("WARNING"):
        out = _stub_estimator().deweather(df, "value", n_samples=2, random_state=0, burn_in=0)

    expected = _nan_rows(df["value"].to_numpy(), sparse)
    np.testing.assert_array_equal(out["dew_p50"].isna().to_numpy(), expected)
    assert any("5 of 15 de-weathering blocks" in r.getMessage() for r in caplog.records)


def test_predict_leaves_blocks_after_a_long_gap_nan():
    df = _gappy_frame()
    pred = _stub_estimator().predict(df)

    expected = _nan_rows(df["value"].to_numpy(), _sparse_blocks(df["value"].to_numpy()))
    np.testing.assert_array_equal(np.isnan(pred), expected)


def test_rolling_paths_refuse_when_no_block_has_context():
    df = _gappy_frame(gap=(10, 400))
    with pytest.raises(InsufficientContextError, match="nothing can be projected"):
        _stub_estimator().deweather(df, "value", n_samples=2, random_state=0, burn_in=0)
    with pytest.raises(InsufficientContextError, match="nothing can be projected"):
        _stub_estimator().predict(df)


def test_a_record_without_gaps_skips_nothing(caplog):
    df = _gappy_frame(gap=(0, 0))
    with caplog.at_level("WARNING"):
        out = _stub_estimator().deweather(df, "value", n_samples=2, random_state=0, burn_in=0)
    assert out["dew_p50"].notna().all()
    assert not [r for r in caplog.records if "left NaN" in r.getMessage()]


class _RecordingStub:
    """A forward pass that keeps its inputs and answers from the future covariate.

    Each draw's median is ``hist mean + 10 * mean(future ws)``. Its quantiles are
    spread asymmetrically around that, at 0.1/0.5/0.9: -1 and +4. So the draws
    differ only through the redrawn weather, and the right skew is known.
    """

    def __init__(self, est: ChronosEstimator) -> None:
        self.calls: list[tuple[np.ndarray, pd.DataFrame, pd.DataFrame]] = []
        self.est = est

    def __call__(self, items, cols, horizon):
        out = []
        for hist, past, future in items:
            self.est._check_context(hist)
            self.calls.append((hist, past, future))
            centre = np.nanmean(hist) + 10.0 * future["ws"].to_numpy(dtype=float)
            out.append(np.stack([centre - 1.0, centre, centre + 4.0]))
        return np.stack(out)


def _recording_estimator() -> tuple[ChronosEstimator, _RecordingStub]:
    est = _stub_estimator()
    stub = _RecordingStub(est)
    est._forecast_blocks = stub  # type: ignore[method-assign]
    return est, stub


def _met_frame(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    idx = pd.date_range("2024-01-01", periods=n, freq="h")
    ws = rng.uniform(0.0, 1.0, n)
    return pd.DataFrame({"value": 20.0 + 10.0 * ws, "ws": ws}, index=idx)


def test_deweather_keeps_the_context_meteorology_paired_with_the_target():
    """Zero-shot Chronos learns the met effect from the context's (y, met) pairs.

    Redrawing the context's meteorology breaks those pairs and hides the effect.
    On a synthetic series that left a correlation of 0.58 with the driver,
    against 0.04 when only the block's own meteorology is redrawn.
    """
    df = _met_frame()
    est, stub = _recording_estimator()
    est.deweather(df, "value", met_features=["ws"], n_samples=3, random_state=0, head="nan")
    assert stub.calls
    for _, past, future in stub.calls:
        np.testing.assert_array_equal(past["ws"].to_numpy(), df.loc[past.index, "ws"].to_numpy())
        assert not np.array_equal(future["ws"].to_numpy(), df.loc[future.index, "ws"].to_numpy())


def test_deweather_backcasts_the_head_instead_of_copying_it():
    df = _met_frame()
    est, stub = _recording_estimator()
    out = est.deweather(df, "value", met_features=["ws"], n_samples=2, random_state=0)
    assert out.attrs["seeded_rows"] == 0
    assert out["dew_mean"].notna().all()
    # a head block is conditioned on the rows after it, read backwards
    head_calls = [c for c in stub.calls if c[2].index.max() < df.index[GAP_L]]
    assert head_calls
    for hist, past, future in head_calls:
        assert past.index.min() > future.index.max()
        assert past.index.is_monotonic_decreasing
        np.testing.assert_array_equal(hist, df.loc[past.index, "value"].to_numpy())
    # projections, not copies: the head is pulled towards E[10 * ws'] like the rest
    assert not np.allclose(out["dew_mean"].iloc[:GAP_L], df["value"].iloc[:GAP_L])

    copied = est.deweather(
        df, "value", met_features=["ws"], n_samples=2, random_state=0, head="observed"
    )
    assert copied.attrs["seeded_rows"] == GAP_L
    np.testing.assert_array_equal(copied["dew_mean"].iloc[:GAP_L], df["value"].iloc[:GAP_L])
    blank = est.deweather(df, "value", met_features=["ws"], n_samples=2, random_state=0, head="nan")
    assert (
        blank["dew_mean"].iloc[:GAP_L].isna().all() and blank["dew_mean"].iloc[GAP_L:].notna().all()
    )
    normet = est.deweather(
        df, "value", met_features=["ws"], n_samples=2, schema="normet", head="observed"
    )
    assert normet.attrs["seeded_rows"] == GAP_L


def test_deweather_point_estimate_is_the_mean_and_bands_are_the_weather_mixture():
    """``normalised`` is E_W'[E[Y | W']]: the mean, not the median, of a skewed law.

    The bands are quantiles of the mixture over the weather draws. Averaging
    each draw's quantiles (Vincentization) gives a band narrower than the
    weather spread itself.
    """
    df = _met_frame(400)
    est, _ = _recording_estimator()
    # No weather redrawn: one draw with quantiles (c-1, c, c+4) at 0.1/0.5/0.9.
    # Trapezoid inside plus exponential tails gives E[Y] = c + 0.975, and p50 = c.
    one = est.deweather(df, "value", met_features=[], n_samples=1, head="nan").iloc[GAP_L:]
    np.testing.assert_allclose(one["dew_mean"] - one["dew_p50"], 0.975, atol=1e-9)

    out = est.deweather(df, "value", met_features=["ws"], n_samples=40, random_state=0, head="nan")
    tail = out.iloc[GAP_L:]
    # with 10 * ws' uniform over [0, 10], the mixture p10..p90 spans most of it;
    # averaging the draws' own p10 and p90 would give their spread, 5.
    width = (tail["dew_p90"] - tail["dew_p10"]).to_numpy()
    assert width.mean() > 5.0 + 3.0
    median = est.deweather(
        df,
        "value",
        met_features=["ws"],
        n_samples=40,
        random_state=0,
        head="nan",
        schema="normet",
        point_estimate="median",
    )
    np.testing.assert_allclose(median["normalised"].iloc[GAP_L:], tail["dew_p50"])
    mean = est.deweather(
        df, "value", met_features=["ws"], n_samples=40, random_state=0, head="nan", schema="normet"
    )
    np.testing.assert_allclose(mean["normalised"].iloc[GAP_L:], tail["dew_mean"])


def test_deweather_burn_in_moves_the_context_end_back_and_drops_the_burn_in_hours():
    """With a burn-in the block starts from a state the redrawn weather made, not the real one."""
    df = _met_frame()
    est, stub = _recording_estimator()
    out = est.deweather(
        df, "value", met_features=["ws"], n_samples=2, random_state=0, head="nan", burn_in=6
    )
    assert stub.calls
    for hist, past, future in stub.calls:
        # the context stops 6 h before the block; those 6 h are forecast, with redrawn weather
        assert len(future) > 6  # each block carries its 6 burn-in hours
        assert past.index.max() < future.index.min()
        np.testing.assert_array_equal(past["ws"].to_numpy(), df.loc[past.index, "ws"].to_numpy())
    first = stub.calls[0]
    assert (
        first[2].index.min() == df.index[GAP_L - 6] and first[1].index.max() == df.index[GAP_L - 7]
    )
    assert out["dew_mean"].iloc[GAP_L:].notna().all() and len(out) == len(df)
    with pytest.raises(ValueError, match="burn_in"):
        est.deweather(df, "value", met_features=["ws"], n_samples=2, burn_in=GAP_L)


def test_deweather_min_context_projects_the_early_rows_forwards():
    """Only the first min_context rows are left to the head; later ones use the history they have."""
    df = _met_frame()
    est, stub = _recording_estimator()
    out = est.deweather(
        df,
        "value",
        met_features=["ws"],
        n_samples=2,
        random_state=0,
        burn_in=0,
        min_context=12,
        head="nan",
    )
    starts = sorted(c[2].index.min() for c in stub.calls)
    assert starts[0] == df.index[12]  # the first forward block starts at min_context
    first = min(stub.calls, key=lambda c: c[2].index.min())
    assert len(first[1]) == 12  # from the 12 h of history it has, not GAP_L
    assert out["dew_mean"].iloc[:12].isna().all() and out["dew_mean"].iloc[12:].notna().all()
    for bad in (0, GAP_L + 1):
        with pytest.raises(ValueError, match="min_context"):
            est.deweather(df, "value", met_features=["ws"], n_samples=2, min_context=bad)


def test_deweather_rejects_unknown_options():
    df = _met_frame()
    est, _ = _recording_estimator()
    for kw in ({"head": "copy"}, {"point_estimate": "mode"}):
        with pytest.raises(ValueError):
            est.deweather(df, "value", met_features=["ws"], n_samples=2, **kw)


def test_deweather_lhs_batch_invariance_and_per_step_stratification():
    """Per-step LHS redraws remain invariant to batch_size and stratify every forecast step."""
    df = _met_frame(200)
    est1, stub1 = _recording_estimator()
    est3, stub3 = _recording_estimator()
    est1.batch_size = 1
    est3.batch_size = 3
    kw = {
        "met_features": ["ws"],
        "n_samples": 10,
        "random_state": 7,
        "burn_in": 4,
        "head": "nan",
    }
    out1 = est1.deweather(df, "value", **kw)
    out3 = est3.deweather(df, "value", **kw)
    pd.testing.assert_frame_equal(out1, out3)

    # First block's 10 draws cover all 10 empirical decile strata of ws at every step independently.
    first_block_ws = np.stack([c[2]["ws"].to_numpy() for c in stub1.calls[:10]], axis=0)
    sorted_ws = np.sort(df["ws"].to_numpy())
    for step_idx in range(first_block_ws.shape[1]):
        ranks = np.searchsorted(sorted_ws, first_block_ws[:, step_idx])
        np.testing.assert_array_equal(np.sort(ranks // 20), np.arange(10))

    # Categorical / string covariate columns in met do not crash _weather_rank_order.
    df_cat = df.assign(regime=np.where(np.arange(len(df)) % 2 == 0, "urban", "rural"))
    est_cat, _ = _recording_estimator()
    out_cat = est_cat.deweather(
        df_cat, "value", met_features=["ws", "regime"], n_samples=4, random_state=3, head="nan"
    )
    assert out_cat["dew_mean"].iloc[GAP_L:].notna().all()


def test_zero_shot_decomposition_survives_a_long_gap():
    """Every coalition skips the same blocks, so the gap stays NaN and the rest closes."""
    from normet import decompose

    df = _gappy_frame().reset_index().rename(columns={"index": "date"})
    df["blh"] = 500.0 + np.arange(len(df))
    res = decompose(
        df,
        _stub_estimator(),
        target="value",
        method="meteorology",
        backend="chronos",
        covariates=["ws", "blh"],
        groups={"wind": ["ws"], "mixing": ["blh"]},
        n_samples=2,
    )

    # decompose runs deweather with its default burn-in: min(24, context_length // 4)
    expected = _nan_rows(
        df["value"].to_numpy(), _sparse_blocks(df["value"].to_numpy(), burn=GAP_L // 4)
    )
    np.testing.assert_array_equal(res["emi_total"].isna().to_numpy(), expected)
    ok = ~expected & res["observed"].notna().to_numpy()
    np.testing.assert_allclose(
        (res["met_base"] + res["met_noise"] + res["wind"] + res["mixing"])[ok],
        res["met_total"][ok],
    )


def test_zero_shot_ranking_survives_a_gap_at_the_end_of_the_record():
    """The sequential order is ranked from one forecast, which was anchored at the
    record's end and so refused a trailing outage that deweather skips."""
    from normet import decompose

    df = _gappy_frame(gap=(330, 400)).reset_index().rename(columns={"index": "date"})
    df["blh"] = 500.0 + np.arange(len(df))
    res = decompose(
        df,
        _stub_estimator(),
        target="value",
        method="meteorology",
        backend="chronos",
        covariates=["ws", "blh"],
        n_samples=2,
    )

    # decompose runs deweather with its default burn-in: min(24, context_length // 4)
    expected = _nan_rows(
        df["value"].to_numpy(), _sparse_blocks(df["value"].to_numpy(), burn=GAP_L // 4)
    )
    np.testing.assert_array_equal(res["emi_total"].isna().to_numpy(), expected)
    ok = ~expected & res["observed"].notna().to_numpy()
    np.testing.assert_allclose(
        (res["met_base"] + res["met_noise"] + res["ws"] + res["blh"])[ok], res["met_total"][ok]
    )


def test_ranking_anchors_at_the_last_context_the_model_accepts():
    est = _stub_estimator()
    anchors: list[pd.Timestamp] = []

    def sensitivity(frame, target, anchor, **kwargs):
        anchors.append(pd.Timestamp(anchor))
        return {"mean_abs_shift": 1.0}

    est.covariate_sensitivity = sensitivity  # type: ignore[method-assign]
    df = _gappy_frame(gap=(336, 400))
    _rank_by_sensitivity(est, df, ["ws"], DecomposeConfig())

    # The context [i - 48, i) holds 384 - i observed rows: 25% of 48 up to i = 372.
    assert anchors == [df.index[372]]


def test_ranking_keeps_the_given_order_when_no_context_is_observed(caplog):
    est = _stub_estimator()
    est.covariate_sensitivity = lambda *a, **k: pytest.fail("ranked from missing data")  # type: ignore[method-assign]
    df = _gappy_frame(gap=(1, 400)).assign(blh=1.0)

    with caplog.at_level("WARNING"):
        order = _rank_by_sensitivity(est, df, ["ws", "blh"], DecomposeConfig())

    assert order == ["ws", "blh"]
    assert any("given covariate order is kept" in r.getMessage() for r in caplog.records)


@needs_chronos
def test_deweather_with_a_long_gap_on_the_real_model(met_frame, make_estimator):
    """Same contract on the checkpoint: no exception, NaN exactly where starved."""
    est = make_estimator(context_length=256, prediction_length=48)
    frame = met_frame.iloc[:900].copy()
    frame.loc[frame.index[400:700], "value"] = np.nan

    # burn_in=0 and min_context=context_length: the starved blocks are the ones whose
    # unshifted full-length context is sparse
    out = est.deweather(
        frame,
        "value",
        met_features=["ws", "blh"],
        n_samples=2,
        random_state=0,
        burn_in=0,
        min_context=256,
    )

    value = frame["value"].to_numpy()
    spans = [(s, min(s + 48, len(value))) for s in range(256, len(value), 48)]
    sparse = [(s, e) for s, e in spans if np.isfinite(value[max(0, s - 256) : s]).mean() < 0.25]
    assert sparse  # the gap does starve some blocks
    mask = np.zeros(len(value), dtype=bool)
    for s, e in sparse:
        mask[s:e] = True
    np.testing.assert_array_equal(out["dew_p50"].isna().to_numpy(), mask)


def test_irregular_index_is_refused(met_frame):
    """Dropped rows must raise: Chronos-2 reads position as time, not the timestamp.

    A frame that drops its missing hours is read as if those hours never existed,
    shifting every later point against its own calendar covariates. On the UK
    network this raised projected business-as-usual levels by roughly 40%.
    """
    est = ChronosEstimator(context_length=512, prediction_length=48)
    gappy = met_frame.drop(met_frame.index[700:740])
    with pytest.raises(IrregularIndexError, match="not uniformly spaced"):
        est.predict_quantiles(gappy, "value", anchor=gappy.index[1000], horizon=48)


def test_to_regular_index_restores_the_grid(met_frame):
    gappy = met_frame.drop(met_frame.index[700:740])
    fixed = to_regular_index(gappy)
    assert len(fixed) == len(met_frame)
    assert (fixed.index == met_frame.index).all()
    assert fixed["value"].isna().sum() == 40  # the dropped hours come back as missing
    ChronosEstimator()._check_index(fixed.index)  # no longer raises


def test_regular_index_passes_unchanged(met_frame):
    ChronosEstimator()._check_index(met_frame.index)


def test_index_order_and_calendar_spacing_are_checked(met_frame):
    """Descending time is refused; month-end spacing is accepted.

    A reversed frame passes an "all steps equal" test (they are all -1 h),
    but every caller slices the past by position, so it would condition on
    the record's oldest rows and project backwards. And a monthly index is
    uniform in position -- the unit Chronos-2's horizon counts -- though its
    nanosecond steps differ, so it must not be refused as gappy.
    """
    est = ChronosEstimator()
    with pytest.raises(IrregularIndexError, match="not increasing"):
        est._check_index(met_frame.index[::-1])
    monthly = pd.date_range("2020-01-01", periods=48, freq="MS")
    est._check_index(monthly)  # calendar frequency: no raise
    with pytest.raises(IrregularIndexError, match="duplicate"):
        est._check_index(
            pd.DatetimeIndex(["2020-01-01 00:00", "2020-01-01 00:00", "2020-01-01 00:00"])
        )


# ----------------------------------------------------------- normet schema


@pytest.fixture
def dew_frame() -> pd.DataFrame:
    """A frame shaped like ``ChronosEstimator.deweather``'s native output."""
    idx = pd.date_range("2020-01-01", periods=48, freq="h")
    base = np.linspace(10.0, 30.0, len(idx))
    return pd.DataFrame(
        {
            "observed": base + 2.0,
            "dew_p10": base - 3.0,
            "dew_p50": base,
            "dew_p90": base + 3.0,
        },
        index=idx,
    )


def test_quantile_column_names_match_normalise():
    """The two formatters must not drift; report._auto_plot parses these names."""
    from normet.analysis.normalise import _format_quantile_name
    from normet.foundation.estimator import _qname

    for q in (0.0, 0.025, 0.1, 0.5, 0.9, 0.975, 1.0):
        assert _qname(q) == _format_quantile_name(q)


def test_to_normet_frame_matches_normalise_schema(dew_frame):
    out = to_normet_frame(
        dew_frame,
        point_col="dew_p50",
        quantile_cols={0.1: "dew_p10", 0.5: "dew_p50", 0.9: "dew_p90"},
    )
    assert out.index.name == "date"
    assert {"observed", "normalised"} <= set(out.columns)
    assert [c for c in out.columns if c.startswith("q")] == ["q100", "q500", "q900"]
    assert out["normalised"].to_numpy() == pytest.approx(dew_frame["dew_p50"].to_numpy())
    assert (out.index == dew_frame.index).all()


def test_to_normet_frame_reports_missing_columns(dew_frame):
    with pytest.raises(KeyError, match="dew_p50"):
        to_normet_frame(dew_frame.drop(columns=["dew_p50"]), point_col="dew_p50")
    with pytest.raises(KeyError, match="not_a_column"):
        to_normet_frame(dew_frame, point_col="dew_p50", quantile_cols={0.1: "not_a_column"})


def test_converted_frame_drives_normalise_plot(dew_frame):
    """The rename is only worth anything if the plotting entry point accepts it."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from normet import normalise_plot

    out = to_normet_frame(
        dew_frame, point_col="dew_p50", quantile_cols={0.1: "dew_p10", 0.9: "dew_p90"}
    )
    ax = normalise_plot(out, ci_low="q100", ci_high="q900")
    assert ax is not None


def test_converted_frame_drives_the_html_report(dew_frame, tmp_path):
    """report._auto_plot dispatches on the column names, so this is the real check."""
    pytest.importorskip("matplotlib")
    from normet import generate_html_report, make_run
    from normet.reporting.report import _auto_plot

    out = to_normet_frame(
        dew_frame, point_col="dew_p50", quantile_cols={0.1: "dew_p10", 0.9: "dew_p90"}
    )
    run = make_run(out, kind="chronos_deweather")
    assert _auto_plot(run) is not None, "report did not recognise the converted frame"
    path = generate_html_report(run, tmp_path / "report.html")
    assert path.exists() and path.stat().st_size > 0


def test_counterfactual_result_converts_to_normet_schema():
    idx = pd.date_range("2020-01-01", periods=6, freq="h")
    obs = pd.Series(np.arange(6.0), index=idx)
    post = obs.iloc[3:]
    res = CounterfactualResult(
        observed=obs,
        counterfactual_p50=post,
        counterfactual_p10=post - 1,
        counterfactual_p90=post + 1,
        absolute_impact_p50=post * 0,
        relative_impact_pct_p50=post * 0,
        pre_intervention_bias_pct=1.5,
    )
    out = res.to_normet_frame()
    assert out.index.name == "date"
    assert list(out.columns) == ["observed", "normalised", "q100", "q900"]
    # the projection only exists after the intervention; history stays observed-only
    assert out["normalised"].iloc[:3].isna().all()
    assert out["normalised"].iloc[3:].to_numpy() == pytest.approx(post.to_numpy())
    assert out["observed"].to_numpy() == pytest.approx(obs.to_numpy())


def test_deweather_rejects_unknown_schema_before_loading_weights(met_frame):
    """The guard must fire up front -- deweather is minutes of forward passes."""
    est = ChronosEstimator(context_length=64, prediction_length=12)
    with pytest.raises(ValueError, match="schema must be"):
        est.deweather(met_frame, "value", schema="normett")
    assert est._pipeline is None


needs_torch = pytest.mark.skipif(not _has("torch"), reason="torch not installed")


@needs_torch
def test_resolve_device_returns_an_explicit_request_unchanged():
    """A named device is the caller's decision, including one torch cannot serve.

    Second-guessing it would hide torch's own error behind a silent downgrade.
    """
    from normet.foundation import resolve_device

    for name in ("cpu", "cuda", "mps", "cuda:1", "nonsense"):
        assert resolve_device(name) == name


@needs_torch
@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [(True, True, "cuda"), (True, False, "cuda"), (False, True, "mps"), (False, False, "cpu")],
)
def test_resolve_device_prefers_an_accelerator_over_the_cpu(monkeypatch, cuda, mps, expected):
    """Apple Silicon must not be skipped.

    The check this replaced was ``"cuda" if is_available() else "cpu"``, which put
    every Mac on the CPU path however capable its GPU — and de-weathering spends
    one full forward pass per Monte-Carlo sample, so that is the difference
    between minutes and hours.
    """
    import torch

    from normet.foundation import resolve_device

    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    if getattr(torch.backends, "mps", None) is not None:
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    elif mps:
        pytest.skip("this torch build has no mps backend to stub")
    assert resolve_device(None) == expected
    assert resolve_device("auto") == expected


@needs_torch
def test_auto_selected_device_falls_back_to_the_cpu_but_an_explicit_one_does_not():
    """MPS can refuse a dtype that CUDA and the CPU accept, and it fails at load.

    Falling back is right when we guessed; when the caller named the device, the
    error is the answer they asked for.
    """
    import normet.foundation.estimator as est_mod

    calls: list[str] = []

    class _Boom:
        quantiles = [0.1, 0.5, 0.9]

        def fit(self, *args, **kwargs):
            return self

        @staticmethod
        def from_pretrained(name, device_map):
            calls.append(device_map)
            if device_map != "cpu":
                raise RuntimeError("no kernel for this dtype")
            return _Boom()

    monkey = pytest.MonkeyPatch()
    monkey.setattr(est_mod, "_import_foundation", lambda: (None, _Boom))
    try:
        pipe, landed = est_mod._load_pipeline_on("amazon/chronos-2", "mps", auto=True)
        assert landed == "cpu" and pipe is not None
        assert calls == ["mps", "cpu"]

        calls.clear()
        monkey.setattr(est_mod, "resolve_device", lambda req=None: "mps")
        est_auto = est_mod.ChronosEstimator(model_name="amazon/chronos-2", device="auto")
        est_auto._pipeline_for_finetune("amazon/chronos-2")
        assert est_auto.device == "cpu"
        assert calls == ["mps", "cpu"]

        calls.clear()
        with pytest.raises(RuntimeError, match="no kernel"):
            est_mod._load_pipeline_on("amazon/chronos-2", "mps", auto=False)
        assert calls == ["mps"]
    finally:
        monkey.undo()


def test_chronos_on_mps_installs_shims_and_stays_on_mps():
    """Chronos runs natively on MPS once the 1-D float64 / int64-scatter_reduce shims are installed."""
    import normet.foundation.estimator as est_mod

    calls: list[str] = []
    shim_calls: list[int] = []

    class Chronos3Pipeline:
        @staticmethod
        def from_pretrained(name, device_map):
            calls.append(device_map)
            return Chronos3Pipeline()

    orig_shim = est_mod._install_chronos_mps_shims
    monkey = pytest.MonkeyPatch()
    try:
        monkey.setattr(est_mod, "_import_foundation", lambda: (None, Chronos3Pipeline))
        monkey.setattr(est_mod, "_install_chronos_mps_shims", lambda: shim_calls.append(1))

        pipe, landed = est_mod._load_pipeline_on("amazon/chronos-3-small", "mps", auto=True)
        assert landed == "mps" and isinstance(pipe, Chronos3Pipeline)
        assert calls == ["mps"]
        assert shim_calls == [1]

        calls.clear()
        shim_calls.clear()
        pipe, landed = est_mod._load_pipeline_on("amazon/chronos-3-small", "mps", auto=False)
        assert landed == "mps" and isinstance(pipe, Chronos3Pipeline)
        assert calls == ["mps"]
        assert shim_calls == [1]
    finally:
        monkey.undo()
    # Real shim installer is idempotent when chronos is available
    orig_shim()
    orig_shim()


@needs_chronos
def test_chronos_mps_shims_match_cpu_semantics():
    """Verify the four shimmed Chronos helpers match exact CPU outputs on MPS tensors."""
    import torch

    mps = getattr(torch.backends, "mps", None)
    if mps is None or not mps.is_available():
        pytest.skip("MPS device not available on this host")
    try:
        import chronos.chronos3.model as cm
        import chronos.chronos3.text_layers as tl
        import chronos.chronos3.trend as tr
    except ImportError:
        pytest.skip("chronos.chronos3 not installed")

    from normet.foundation.estimator import _install_chronos_mps_shims

    _install_chronos_mps_shims()

    ctx_cpu = torch.tensor(
        [
            [float("nan"), 1.0, 2.0, 3.1, 4.0, 5.2, 6.1, 7.0],
            [5.0, 2.0, 4.0, 1.0, 3.0, 2.5, 4.5, 1.5],
        ],
        dtype=torch.float32,
    )
    scale_cpu = torch.tensor([[2.0], [1.5]], dtype=torch.float32)
    csf_cpu = tl.context_scale_features(ctx_cpu, scale_cpu)
    csf_mps = tl.context_scale_features(ctx_cpu.to("mps"), scale_cpu.to("mps"))
    assert csf_mps.device.type == "mps"
    assert torch.allclose(csf_mps.cpu(), csf_cpu, atol=1e-6)

    lin_cpu = tr._linear(ctx_cpu, 0.85)
    lin_mps = tr._linear(ctx_cpu.to("mps"), 0.85)
    assert lin_mps.device.type == "mps"
    assert torch.equal(lin_mps.cpu(), lin_cpu)

    rt_cpu = tr._running_total(ctx_cpu)
    rt_mps = tr._running_total(ctx_cpu.to("mps"))
    assert rt_mps.device.type == "mps"
    assert torch.equal(rt_mps.cpu(), rt_cpu)

    tr_cpu = tr.is_trending(ctx_cpu, 0.85, 4)
    tr_mps = tr.is_trending(ctx_cpu.to("mps"), 0.85, 4)
    assert tr_mps.device.type == "mps"
    assert torch.equal(tr_mps.cpu(), tr_cpu)

    mask_cpu = torch.tensor([[False, True, True], [True, True, True]], dtype=torch.bool)
    pos_cpu = torch.tensor([[10, 11, 12], [20, 21, 22]], dtype=torch.int64)
    grp_cpu = torch.tensor([0, 0], dtype=torch.int64)
    fop_cpu = cm._first_observed_position(mask_cpu, pos_cpu, grp_cpu, False)
    fop_mps = cm._first_observed_position(
        mask_cpu.to("mps"), pos_cpu.to("mps"), grp_cpu.to("mps"), False
    )
    assert fop_mps.device.type == "mps"
    assert torch.equal(fop_mps.cpu(), fop_cpu)


@needs_chronos
def test_a_lora_adapter_directory_loads_through_the_chronos2_pipeline(tmp_path, monkeypatch):
    """A LoRA folder carries adapter_config.json and no config.json.

    BaseChronosPipeline dispatches through AutoConfig, which cannot recognise
    that folder, so loading a fine-tuned adapter would fail without the check
    that hands the directory to Chronos2Pipeline's PEFT path.
    """
    import chronos

    import normet.foundation.estimator as est_mod

    (tmp_path / "adapter_config.json").write_text("{}")
    calls: list[tuple[str, str]] = []

    class _Base:
        @staticmethod
        def from_pretrained(name, device_map):
            raise AssertionError("the generic loader cannot read an adapter directory")

    class _AdapterPipe:
        @staticmethod
        def from_pretrained(name, device_map):
            calls.append((str(name), device_map))
            return _AdapterPipe()

    monkeypatch.setattr(est_mod, "_import_foundation", lambda: (None, _Base))
    monkeypatch.setattr(
        chronos.Chronos2Pipeline, "from_pretrained", staticmethod(_AdapterPipe.from_pretrained)
    )
    pipe, landed = est_mod._load_pipeline_on(str(tmp_path), "cpu", auto=True)
    assert isinstance(pipe, _AdapterPipe) and landed == "cpu"
    assert calls == [(str(tmp_path), "cpu")]


@needs_chronos
def test_do_all_runs_the_zero_shot_path_and_returns_the_estimator(chronos3_pipeline, monkeypatch):
    """`do_all` keeps its three-tuple shape but skips the middle step entirely.

    The AutoML path is prepare -> train -> normalise. Nothing is fitted here, so
    the model slot holds the loaded estimator instead of a trained model, and
    model_config carries the constructor settings the search parameters would
    have carried.
    """
    import normet.foundation.estimator as est_mod
    from normet import do_all

    monkeypatch.setattr(est_mod, "_load_pipeline_on", lambda *a: (chronos3_pipeline, "cpu"))

    n = 900
    rng = np.random.default_rng(3)
    dates = pd.date_range("2024-01-01", periods=n, freq="h")
    t = np.arange(n)
    blh = 800 + 400 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 40, n)
    t2m = 10 + 8 * np.sin(2 * np.pi * t / (24 * 30)) + rng.normal(0, 1, n)
    pm = np.clip(20 - 0.01 * blh + 0.2 * (t2m - t2m.mean()) ** 2 + rng.normal(0, 2, n), 0, None)
    df = pd.DataFrame({"date": dates, "PM2.5": pm, "t2m": t2m, "blh": blh})

    out, model, df_prep = do_all(
        df,
        target="PM2.5",
        backend="chronos",
        covariates=["t2m", "blh"],
        variables_resample=["t2m", "blh"],
        n_samples=2,
        model_config={"context_length": 512, "prediction_length": 48, "device": "cpu"},
    )

    assert isinstance(model, ChronosEstimator)
    assert model.context_length == 512 and model.device == "cpu"
    # Same schema as normalise, so the existing plot and report paths apply.
    assert {"observed", "normalised"} <= set(out.columns)
    assert out.index.name == "date"
    assert len(out) == n
    assert out["normalised"].notna().all()
    # The leading context is backcast rather than copied: no row is a seed.
    assert out.attrs.get("seeded_rows", 0) == 0
    assert not np.allclose(out["normalised"][:512], out["observed"][:512])
    assert not np.allclose(out["normalised"][512:], out["observed"][512:])
    assert "set" in df_prep.columns


@needs_chronos
def test_do_all_zero_shot_log_transform_back_transforms(chronos3_pipeline, monkeypatch):
    """The chronos branch honours log_transform: the de-weathering runs on the
    log1p scale and the result comes back through expm1, so the observed
    column is exactly the input target and nothing is negative."""
    import normet.foundation.estimator as est_mod
    from normet import do_all

    monkeypatch.setattr(est_mod, "_load_pipeline_on", lambda *a: (chronos3_pipeline, "cpu"))

    n = 900
    rng = np.random.default_rng(3)
    dates = pd.date_range("2024-01-01", periods=n, freq="h")
    t = np.arange(n)
    blh = 800 + 400 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 40, n)
    t2m = 10 + 8 * np.sin(2 * np.pi * t / (24 * 30)) + rng.normal(0, 1, n)
    pm = np.clip(20 - 0.01 * blh + 0.2 * (t2m - t2m.mean()) ** 2 + rng.normal(0, 2, n), 0, None)
    df = pd.DataFrame({"date": dates, "PM2.5": pm, "t2m": t2m, "blh": blh})

    out, _, df_prep = do_all(
        df,
        target="PM2.5",
        backend="chronos",
        covariates=["t2m", "blh"],
        variables_resample=["t2m", "blh"],
        n_samples=2,
        log_transform=True,
        model_config={"context_length": 512, "prediction_length": 48, "device": "cpu"},
    )

    # The prepared frame is the log1p space the estimator conditioned on.
    assert np.allclose(df_prep["value"], np.log1p(pm))
    # The result is in the original units: observed is exactly the input.
    assert np.allclose(out["observed"], pm)
    assert (out["normalised"] >= 0).all()
    assert out["normalised"].notna().all()  # the backcast head comes back through expm1 too


def test_do_all_zero_shot_defaults_to_a_sane_sample_count():
    """300 Monte-Carlo samples is a tree-ensemble budget, not a transformer one.

    Each sample here is a full forward pass, so carrying the AutoML default
    across would run for days. An explicit n_samples must still win.
    """
    from normet.foundation import (
        CHRONOS_BACKEND,
        CHRONOS_DEFAULT_SAMPLES,
        resolve_n_samples,
    )
    from normet.pipeline import CHRONOS_BACKEND as REEXPORTED

    # These live in normet.foundation next to the model they describe; the
    # pipeline re-exports the backend name because that is where callers meet it.
    assert REEXPORTED == CHRONOS_BACKEND

    assert resolve_n_samples(None, "flaml") == 300
    assert resolve_n_samples(None, CHRONOS_BACKEND) == CHRONOS_DEFAULT_SAMPLES
    assert resolve_n_samples(300, CHRONOS_BACKEND) == 300
    assert resolve_n_samples(1, "flaml") == 1


@needs_chronos
def test_do_all_zero_shot_needs_meteorological_covariates():
    """Without covariates the run is a plain forecast wearing the wrong name.

    This must fail before the ~500 MB checkpoint download, not after it.
    """
    from normet import do_all

    df = pd.DataFrame(
        {"date": pd.date_range("2024-01-01", periods=48, freq="h"), "PM2.5": range(48)}
    )
    with pytest.raises(ValueError, match="meteorological covariates"):
        do_all(df, target="PM2.5", backend="chronos", covariates=[])


def test_do_all_zero_shot_allows_the_meteorology_via_variables_resample(monkeypatch):
    """The covariates guard must not fire for the zero-shot backend.

    `_do_all_zero_shot` documents the meteorology as passable through
    `variables_resample` instead of `covariates` (nothing is trained), but the
    shared `covariates must be provided` guard sits before the branch dispatch
    and rejected exactly that documented form -- the call never reached the
    zero-shot check that owns the error. The branch is stubbed so the test
    needs no checkpoint: only the dispatch matters here.
    """
    from normet import do_all

    do_all_mod = importlib.import_module("normet.pipeline.do_all")
    seen = []

    def _fake_zero_shot(df, cfg):
        seen.append(cfg)
        return (None, None, None)

    monkeypatch.setattr(do_all_mod, "_do_all_zero_shot", _fake_zero_shot)
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=48, freq="h"),
            "PM2.5": range(48),
            "t2m": 10.0,
            "blh": 500.0,
        }
    )
    do_all(
        df,
        target="PM2.5",
        backend="chronos",
        variables_resample=["t2m", "blh"],
        n_samples=2,
    )
    assert len(seen) == 1
    assert seen[0].variables_resample == ["t2m", "blh"]


@needs_chronos
def test_do_all_zero_shot_keeps_the_meteorology_in_the_prepared_frame(
    chronos3_pipeline, monkeypatch
):
    """A variables_resample-only call must still carry the weather into the frame.

    prepare keeps exactly the columns its covariates list names, so a call that
    names the meteorology through variables_resample alone used to hand the
    de-weathering a frame with no weather in it; the prepared frame must carry
    the resampled columns for the condition to mean anything.
    """
    import normet.foundation.estimator as est_mod
    from normet import do_all

    monkeypatch.setattr(est_mod, "_load_pipeline_on", lambda *a: (chronos3_pipeline, "cpu"))

    n = 900
    rng = np.random.default_rng(3)
    dates = pd.date_range("2024-01-01", periods=n, freq="h")
    t = np.arange(n)
    blh = 800 + 400 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 40, n)
    t2m = 10 + 8 * np.sin(2 * np.pi * t / (24 * 30)) + rng.normal(0, 1, n)
    pm = np.clip(20 - 0.01 * blh + 0.2 * (t2m - t2m.mean()) ** 2 + rng.normal(0, 2, n), 0, None)
    df = pd.DataFrame({"date": dates, "PM2.5": pm, "t2m": t2m, "blh": blh})

    out, model, df_prep = do_all(
        df,
        target="PM2.5",
        backend="chronos",
        variables_resample=["t2m", "blh"],
        n_samples=2,
        model_config={"context_length": 512, "prediction_length": 48, "device": "cpu"},
    )

    assert {"t2m", "blh"} <= set(df_prep.columns)
    assert {"observed", "normalised"} <= set(out.columns)
    assert not np.allclose(out["normalised"][:512], out["observed"][:512])
    assert not np.allclose(out["normalised"][512:], out["observed"][512:])


@needs_chronos
def test_embed_multisite_returns_one_vector_per_site(chronos3_pipeline, monkeypatch):
    """The long-to-wide pivot is what connects multi-site frames to the embedder.

    Site keys must come back as the caller's own values, not stringified, so the
    result joins against their frame directly.
    """
    import normet.foundation.chronos as chr_mod
    from normet import embed_multisite

    monkeypatch.setattr(chr_mod, "_load_pipeline_on", lambda *a: (chronos3_pipeline, "cpu"))

    n = 400
    rng = np.random.default_rng(11)
    dates = pd.date_range("2024-01-01", periods=n, freq="h")
    t = np.arange(n)
    frames = []
    for site, period in ((101, 24), (202, 12), (303, 168)):
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "site": site,
                    "PM2.5": 20 + 6 * np.sin(2 * np.pi * t / period) + rng.normal(0, 0.5, n),
                }
            )
        )
    df = pd.concat(frames, ignore_index=True)

    vectors = embed_multisite(df, "site", "PM2.5", context_length=256, device="cpu")
    assert set(vectors) == {101, 202, 303}
    assert all(v.shape == (768,) for v in vectors.values())
    # Sites with different dynamics must not collapse onto the same vector.
    assert not np.allclose(vectors[101], vectors[303])


@needs_chronos
def test_zero_shot_meteorology_decomposition_adds_up(chronos3_pipeline, monkeypatch):
    """Nested de-weathering, one feature fixed at a time -- same shape as decom_met.

    The identity that matters is that the pieces reconstruct the whole: observed
    minus emi_total is met_total, and met_total minus met_base minus the summed
    per-feature contributions is met_noise. If the successive differences were
    misaligned this would not close.
    """
    import normet.foundation.estimator as est_mod
    from normet import decompose

    monkeypatch.setattr(est_mod, "_load_pipeline_on", lambda *a: (chronos3_pipeline, "cpu"))

    n = 800
    rng = np.random.default_rng(5)
    dates = pd.date_range("2024-01-01", periods=n, freq="h")
    t = np.arange(n)
    blh = 800 + 400 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 40, n)
    t2m = 10 + 8 * np.sin(2 * np.pi * t / (24 * 30)) + rng.normal(0, 1, n)
    pm = np.clip(40 - 0.01 * blh + 0.3 * t2m + rng.normal(0, 1.5, n), 0, None)
    df = pd.DataFrame({"date": dates, "PM2.5": pm, "t2m": t2m, "blh": blh})

    out = decompose(
        df,
        target="PM2.5",
        method="meteorology",
        backend="chronos",
        covariates=["t2m", "blh"],
        n_samples=2,
        model_config={"context_length": 256, "prediction_length": 48, "device": "cpu"},
    )

    for col in ("observed", "emi_total", "t2m", "blh", "met_total", "met_base", "met_noise"):
        assert col in out.columns, col
    assert len(out) == n

    np.testing.assert_allclose(
        out["met_total"], out["observed"] - out["emi_total"], rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        out["met_noise"],
        out["met_total"] - (out["met_base"] + out[["t2m", "blh"]].sum(axis=1)),
        rtol=1e-6,
        atol=1e-6,
    )


@needs_chronos
def test_zero_shot_decomposition_honours_an_explicit_variable_order(chronos3_pipeline, monkeypatch):
    """Without fitted importances the order comes from covariate sensitivity.

    That is a measurement, so it can move between runs; variable_order pins it
    for results that stay comparable. A wrong set must be rejected rather than
    silently partially applied.
    """
    import normet.foundation.estimator as est_mod
    from normet import decompose
    from normet.core.exceptions import ConfigError

    monkeypatch.setattr(est_mod, "_load_pipeline_on", lambda *a: (chronos3_pipeline, "cpu"))

    n = 700
    rng = np.random.default_rng(6)
    dates = pd.date_range("2024-01-01", periods=n, freq="h")
    t = np.arange(n)
    blh = 800 + 400 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 40, n)
    t2m = 10 + 8 * np.sin(2 * np.pi * t / (24 * 30)) + rng.normal(0, 1, n)
    pm = np.clip(40 - 0.01 * blh + 0.3 * t2m + rng.normal(0, 1.5, n), 0, None)
    df = pd.DataFrame({"date": dates, "PM2.5": pm, "t2m": t2m, "blh": blh})

    common = dict(
        target="PM2.5",
        method="meteorology",
        backend="chronos",
        covariates=["t2m", "blh"],
        n_samples=2,
        model_config={"context_length": 256, "prediction_length": 48, "device": "cpu"},
    )
    out = decompose(df, variable_order=["blh", "t2m"], **common)
    assert list(out.columns).index("blh") < list(out.columns).index("t2m")

    with pytest.raises(ConfigError, match="variable_order"):
        decompose(df, variable_order=["blh"], **common)


@needs_chronos
def test_zero_shot_decomposition_takes_groups_and_shapley(chronos3_pipeline, monkeypatch):
    """The zero-shot path shares decom_met's attribution machinery.

    Shapley over two features and Shapley over two one-feature groups evaluate
    the same four coalitions with the same seed, so they must agree exactly; and
    the Shapley split must still add up to the prediction minus emi_total.
    """
    import normet.foundation.estimator as est_mod
    from normet import decompose

    monkeypatch.setattr(est_mod, "_load_pipeline_on", lambda *a: (chronos3_pipeline, "cpu"))

    n = 700
    rng = np.random.default_rng(8)
    dates = pd.date_range("2024-01-01", periods=n, freq="h")
    t = np.arange(n)
    blh = 800 + 400 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 40, n)
    t2m = 10 + 8 * np.sin(2 * np.pi * t / (24 * 30)) + rng.normal(0, 1, n)
    pm = np.clip(40 - 0.01 * blh + 0.3 * t2m + rng.normal(0, 1.5, n), 0, None)
    df = pd.DataFrame({"date": dates, "PM2.5": pm, "t2m": t2m, "blh": blh})

    common = dict(
        target="PM2.5",
        method="meteorology",
        backend="chronos",
        covariates=["t2m", "blh"],
        n_samples=2,
        model_config={"context_length": 256, "prediction_length": 48, "device": "cpu"},
    )
    per_feature = decompose(df, attribution="shapley", **common)
    grouped = decompose(df, groups={"temperature": ["t2m"], "mixing": ["blh"]}, **common)

    np.testing.assert_allclose(grouped["temperature"], per_feature["t2m"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(grouped["mixing"], per_feature["blh"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(grouped["emi_total"], per_feature["emi_total"], rtol=1e-6)
    np.testing.assert_allclose(
        grouped["met_noise"],
        grouped["met_total"] - grouped["met_base"] - grouped[["temperature", "mixing"]].sum(axis=1),
        rtol=1e-6,
        atol=1e-6,
    )


# --------------------------------------------------- categorical covariates


@pytest.fixture
def categorical_frame() -> pd.DataFrame:
    """Hourly frame whose level is set by a categorical regime, not a number.

    ``regime`` is the only thing that separates the two levels: it is a string,
    so a numeric-only covariate path drops it and the forecast falls back to the
    pooled mean. The numeric column ``ws`` is deliberately uninformative here so
    the test cannot pass by reading it instead.
    """
    rng = np.random.default_rng(7)
    idx = pd.date_range("2020-01-01", periods=1200, freq="h")
    regime = np.where((np.arange(len(idx)) // 24) % 2 == 0, "calm", "windy")
    level = np.where(regime == "calm", 70.0, 20.0)
    ws = 2.0 + np.abs(rng.normal(2.0, 1.0, len(idx)))
    value = level + rng.normal(0, 1.5, len(idx))
    return pd.DataFrame({"value": value, "ws": ws, "regime": regime}, index=idx)


def test_is_categorical_splits_on_pandas_numeric(categorical_frame):
    from normet.foundation.estimator import _is_categorical

    assert _is_categorical(categorical_frame["regime"])
    assert _is_categorical(categorical_frame["regime"].astype("category"))
    assert not _is_categorical(categorical_frame["ws"])
    assert not _is_categorical(categorical_frame["value"])
    # booleans read as numeric, which is what we want: the ordering is already there
    assert not _is_categorical(pd.Series([True, False, True]))


def test_categorical_covariate_survives_resolution(categorical_frame):
    """A string column used to be dropped by the numeric-dtype filter."""
    est = ChronosEstimator(use_calendar=False)
    cols = est._resolve_covariates(categorical_frame, "value")
    assert "regime" in cols
    assert "ws" in cols


def test_categorical_reaches_the_input_dict_unconverted(categorical_frame):
    """Numerics are float32; categoricals stay object so upstream reads them as categories."""
    est = ChronosEstimator(use_calendar=False)
    past = categorical_frame.iloc[:100]
    future = categorical_frame.iloc[100:124]
    item = est._make_input(past["value"].to_numpy(), past, future, ["ws", "regime"])

    assert item["past_covariates"]["ws"].dtype == np.float32
    assert item["past_covariates"]["regime"].dtype == object
    assert set(item["past_covariates"]["regime"]) <= {"calm", "windy"}
    assert item["future_covariates"]["regime"].shape == (24,)


def test_categorical_missing_values_are_not_imputed(categorical_frame):
    """NaN gets its own category upstream, so filling it here would invent a level."""
    frame = categorical_frame.copy()
    frame.loc[frame.index[:10], "regime"] = np.nan
    est = ChronosEstimator(use_calendar=False)
    past = frame.iloc[:100]
    item = est._make_input(past["value"].to_numpy(), past, frame.iloc[100:124], ["regime"])

    values = item["past_covariates"]["regime"]
    assert pd.isna(pd.Series(values)).sum() == 10


@needs_chronos
def test_categorical_covariate_moves_the_forecast(make_estimator, categorical_frame):
    """The regime label must change the forecast, or it never reached the model.

    Two calls over the same history, differing only in the future value of
    ``regime``. If the label is being dropped the two forecasts are identical;
    if it is encoded, the one told "calm" must sit above the one told "windy",
    because that is the only thing separating a level of 70 from a level of 20.
    """
    est = make_estimator(context_length=512, prediction_length=24, use_calendar=False)
    anchor = categorical_frame.index[1000]

    calm = categorical_frame.copy()
    calm.loc[calm.index >= anchor, "regime"] = "calm"
    windy = categorical_frame.copy()
    windy.loc[windy.index >= anchor, "regime"] = "windy"

    common = dict(target="value", anchor=anchor, horizon=24, quantiles=(0.5,))
    q_calm = est.predict_quantiles(calm, covariates=["regime"], **common)["q0.5"]
    q_windy = est.predict_quantiles(windy, covariates=["regime"], **common)["q0.5"]

    assert not np.allclose(q_calm.to_numpy(), q_windy.to_numpy())
    assert q_calm.mean() > q_windy.mean()


# ------------------------------------------- multivariate / multisite joint


@pytest.fixture
def two_species_frame() -> pd.DataFrame:
    """One site, two species at very different levels, sharing a diurnal driver.

    The levels are far apart (~70 and ~20) on purpose: it is what makes a
    transposed variate visible. A joint call that returns the variates in the
    wrong order would otherwise pass every structural assertion.
    """
    rng = np.random.default_rng(11)
    idx = pd.date_range("2020-01-01", periods=1200, freq="h")
    driver = np.sin(2 * np.pi * np.arange(len(idx)) / 24.0)
    ws = 2.0 + np.abs(rng.normal(2.0, 1.0, len(idx)))
    no2 = 70.0 + 8.0 * driver + rng.normal(0, 1.5, len(idx))
    nox = 20.0 + 3.0 * driver + rng.normal(0, 1.0, len(idx))
    return pd.DataFrame({"no2": no2, "nox": nox, "ws": ws}, index=idx)


@pytest.fixture
def site_frames(two_species_frame) -> dict[str, pd.DataFrame]:
    """Three sites holding the same target at levels 70 / 45 / 20."""
    rng = np.random.default_rng(3)
    idx = two_species_frame.index
    frames = {}
    for name, level in (("kerbside", 70.0), ("urban", 45.0), ("rural", 20.0)):
        driver = np.sin(2 * np.pi * np.arange(len(idx)) / 24.0)
        frames[name] = pd.DataFrame(
            {
                "no2": level + 6.0 * driver + rng.normal(0, 1.5, len(idx)),
                "ws": 2.0 + np.abs(rng.normal(2.0, 1.0, len(idx))),
            },
            index=idx,
        )
    return frames


def test_multivariate_refuses_a_single_target(two_species_frame):
    """One variate is not a joint task; the univariate method is the honest route."""
    est = ChronosEstimator(use_calendar=False)
    with pytest.raises(ValueError, match="at least two targets"):
        est.predict_quantiles_multivariate(
            two_species_frame, ["no2"], anchor=two_species_frame.index[1000]
        )


def test_multivariate_refuses_an_absent_target(two_species_frame):
    est = ChronosEstimator(use_calendar=False)
    with pytest.raises(KeyError, match="target columns absent"):
        est.predict_quantiles_multivariate(
            two_species_frame, ["no2", "pm25"], anchor=two_species_frame.index[1000]
        )


def test_multivariate_excludes_every_target_from_the_covariates(two_species_frame):
    """A target must not also be fed in as a covariate of itself."""
    est = ChronosEstimator(use_calendar=False)
    cols = est._resolve_covariates(two_species_frame, ["no2", "nox"])
    assert cols == ["ws"]


def test_multisite_refuses_empty_input():
    est = ChronosEstimator(use_calendar=False)
    with pytest.raises(ValueError, match="nothing to forecast"):
        est.predict_quantiles_multisite({}, "no2", anchor="2020-01-01")


def test_multisite_refuses_a_site_without_the_target(site_frames):
    est = ChronosEstimator(use_calendar=False)
    frames = dict(site_frames)
    frames["broken"] = frames["urban"].drop(columns=["no2"])
    with pytest.raises(KeyError, match="has no column"):
        est.predict_quantiles_multisite(
            frames, "no2", anchor=site_frames["urban"].index[1000], horizon=6
        )


def test_multisite_refuses_a_site_missing_a_covariate(site_frames):
    """The batch shares one covariate schema, so a ragged site is an error, not a gap."""
    est = ChronosEstimator(use_calendar=False)
    frames = dict(site_frames)
    frames["broken"] = frames["urban"].drop(columns=["ws"])
    with pytest.raises(KeyError, match="missing covariates"):
        est.predict_quantiles_multisite(
            frames, "no2", anchor=site_frames["urban"].index[1000], horizon=6
        )


@needs_chronos
def test_multivariate_returns_one_frame_per_variate_in_order(make_estimator, two_species_frame):
    """Each variate must come back at its own level, not its neighbour's."""
    est = make_estimator(context_length=512, prediction_length=24, use_calendar=False)
    out = est.predict_quantiles_multivariate(
        two_species_frame,
        ["no2", "nox"],
        anchor=two_species_frame.index[1000],
        horizon=24,
        quantiles=(0.1, 0.5, 0.9),
    )

    assert set(out) == {"no2", "nox"}
    for name, frame in out.items():
        assert list(frame.columns) == ["q0.1", "q0.5", "q0.9"]
        assert len(frame) == 24
        assert np.isfinite(frame.to_numpy()).all()
    # levels are ~70 and ~20; a transposition would swap these
    assert out["no2"]["q0.5"].mean() > 45.0
    assert out["nox"]["q0.5"].mean() < 45.0


@needs_chronos
def test_multivariate_quantiles_are_ordered(make_estimator, two_species_frame):
    est = make_estimator(context_length=512, prediction_length=24, use_calendar=False)
    out = est.predict_quantiles_multivariate(
        two_species_frame, ["no2", "nox"], anchor=two_species_frame.index[1000], horizon=12
    )
    for frame in out.values():
        assert (frame["q0.1"] <= frame["q0.5"] + 1e-6).all()
        assert (frame["q0.5"] <= frame["q0.9"] + 1e-6).all()


@needs_chronos
@pytest.mark.parametrize("cross_learning", [True, False])
def test_multisite_keeps_each_site_at_its_own_level(make_estimator, site_frames, cross_learning):
    """Sharing across the batch must not pull the sites onto a common level.

    This is the failure cross-learning could plausibly cause, so it is asserted
    in both modes: kerbside sits near 70 and rural near 20, and if the joint
    call blurred them together the gap would collapse.
    """
    est = make_estimator(context_length=512, prediction_length=24, use_calendar=False)
    out = est.predict_quantiles_multisite(
        site_frames,
        "no2",
        anchor=site_frames["urban"].index[1000],
        horizon=24,
        cross_learning=cross_learning,
    )

    assert list(out) == list(site_frames)
    for frame in out.values():
        assert len(frame) == 24
        assert np.isfinite(frame.to_numpy()).all()
    assert out["kerbside"]["q0.5"].mean() > out["urban"]["q0.5"].mean()
    assert out["urban"]["q0.5"].mean() > out["rural"]["q0.5"].mean()


@needs_chronos
def test_multisite_without_cross_learning_matches_the_per_site_loop(make_estimator, site_frames):
    """``cross_learning=False`` is batching, nothing more, so it must agree with a loop."""
    est = make_estimator(context_length=512, prediction_length=24, use_calendar=False)
    anchor = site_frames["urban"].index[1000]
    joint = est.predict_quantiles_multisite(
        site_frames, "no2", anchor=anchor, horizon=12, cross_learning=False
    )
    for name, frame in site_frames.items():
        alone = est.predict_quantiles(frame, "no2", anchor=anchor, horizon=12)
        np.testing.assert_allclose(joint[name].to_numpy(), alone.to_numpy(), rtol=1e-4, atol=1e-4)


@needs_chronos
def test_cross_learning_actually_changes_the_answer(make_estimator, site_frames):
    """If the flag were not reaching the pipeline, both modes would be identical."""
    est = make_estimator(context_length=512, prediction_length=24, use_calendar=False)
    anchor = site_frames["urban"].index[1000]
    common = dict(target="no2", anchor=anchor, horizon=12)
    shared = est.predict_quantiles_multisite(site_frames, cross_learning=True, **common)
    apart = est.predict_quantiles_multisite(site_frames, cross_learning=False, **common)
    assert any(
        not np.allclose(shared[name].to_numpy(), apart[name].to_numpy()) for name in site_frames
    )


# --------------------------------------------------------------- fine-tuning


def test_fit_still_trains_nothing(met_frame):
    """The sklearn-shaped path must stay free; fine-tuning is asked for by name.

    ``do_all`` calls ``fit`` as a matter of course. If that ever started
    optimising, a routine call would silently become a GPU job.
    """
    est = ChronosEstimator()
    same = est.fit(met_frame[["ws", "blh"]], met_frame["value"])
    assert same is est
    assert est._pipeline is None
    assert est.target_col == "value"
    assert est.feature_cols == ["ws", "blh"]


def test_finetune_rejects_an_unknown_mode(met_frame):
    est = ChronosEstimator()
    with pytest.raises(ValueError, match="mode must be"):
        est.finetune(met_frame, "value", mode="adapter")


def test_finetune_rejects_an_absent_target(met_frame):
    est = ChronosEstimator()
    with pytest.raises(KeyError, match="target column absent"):
        est.finetune(met_frame, "pm25", mode="full")


@pytest.mark.skipif(_has("peft"), reason="peft installed, so lora is available")
def test_lora_refuses_rather_than_falling_back_to_full(met_frame):
    """Upstream warns and silently does full fine-tuning instead. That is not the ask.

    Full fine-tuning updates every one of 119M parameters where LoRA would have
    trained adapters; treating them as interchangeable hides both the cost and
    the overfitting risk.
    """
    est = ChronosEstimator()
    with pytest.raises(ImportError, match="requires peft"):
        est.finetune(met_frame, "value", mode="lora")


@needs_chronos
def test_training_inputs_keep_covariates_known_into_the_future(met_frame):
    """Meteorology is known across the forecast window; training must say so.

    A run that prepared the covariates as past-only would adapt the model to a
    problem normet never poses -- de-weathering exists precisely because the
    weather over the counterfactual window is available.
    """
    est = ChronosEstimator(context_length=256, use_calendar=False)
    prepared = est._training_inputs(met_frame, "value", ["ws", "blh"], horizon=24)

    assert len(prepared) == 1
    item = prepared[0]
    assert item["n_targets"] == 1
    assert item["n_covariates"] == 2
    assert item["n_future_covariates"] == 2
    assert item["future_covariates"].shape[-1] == 24


@needs_chronos
def test_training_inputs_accept_a_categorical_covariate(categorical_frame):
    est = ChronosEstimator(use_calendar=False)
    prepared = est._training_inputs(categorical_frame, "value", ["ws", "regime"], horizon=12)
    assert prepared[0]["n_covariates"] == 2
    assert np.isfinite(prepared[0]["context"].numpy()).any()


@needs_chronos
@pytest.mark.slow
def test_full_finetune_returns_a_new_estimator_on_tuned_weights(
    make_finetune_estimator, met_frame, tmp_path
):
    """Two optimiser steps: enough to prove the path, not to claim an improvement.

    What is asserted is the contract -- a *new* estimator comes back, the
    original keeps its pretrained pipeline, and the tuned one still forecasts.
    Whether fine-tuning helps is a question about data, not about this wiring.
    """
    est = make_finetune_estimator(context_length=256, prediction_length=24, use_calendar=False)
    before = est._pipeline

    tuned = est.finetune(
        met_frame.iloc[:600],
        "value",
        mode="full",
        prediction_length=24,
        covariates=["ws", "blh"],
        num_steps=2,
        batch_size=1,
        learning_rate=1e-6,
        # Upstream defaults this to chronos-2-finetuned/<timestamp> in the
        # working directory, which for a test run is the repository.
        output_dir=tmp_path,
        report_to=[],
    )

    assert tuned is not est
    assert est._pipeline is before, "the original must keep its pretrained weights"
    assert tuned._pipeline is not before
    assert tuned.target_col == "value"
    assert tuned.feature_cols == ["ws", "blh"]

    out = tuned.predict_quantiles(
        met_frame.iloc[:700], "value", anchor=met_frame.index[600], horizon=12
    )
    assert len(out) == 12
    assert np.isfinite(out.to_numpy()).all()


# ------------------------------------------------- calibrated counterfactual
#
# The real counterfactual and calibration machinery on a stubbed forward pass:
# no checkpoint, no torch. The stub's band is deterministic -- at level q it
# says ``median + 2 s (q - 0.5)`` -- so its 5th-95th span is ``0.9 s`` and its
# 10-90 band ``0.8 s`` around the median.


#: The native levels the stub emits and the observation noise it is scored on.
CF_LEVELS = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
CF_SIGMA = 2.0
#: The ``s`` whose 10-90 band covers 80 % of ``N(0, CF_SIGMA)``:
#: ``0.8 s = 1.2816 CF_SIGMA``.
CF_HONEST_S = 1.602 * CF_SIGMA


def _cf_estimator(s: float) -> ChronosEstimator:
    est = ChronosEstimator(context_length=96, prediction_length=48, device="cpu")
    est._pipeline = object()
    est._quantiles = np.asarray(CF_LEVELS)

    def forecast(items, cols, horizon):
        return np.stack(
            [
                np.vstack(
                    [
                        np.full(horizon, float(np.median(hist))) + 2.0 * s * (q - 0.5)
                        for q in CF_LEVELS
                    ]
                )
                for hist, _, _ in items
            ]
        )

    est._forecast_blocks = forecast  # type: ignore[method-assign]
    return est


@pytest.fixture
def cf_record() -> pd.DataFrame:
    """1200 h of level-50 Gaussian noise, then 96 h of post-intervention."""
    rng = np.random.default_rng(11)
    n = 1296
    idx = pd.date_range("2020-01-01", periods=n, freq="h")
    value = 50.0 + CF_SIGMA * rng.standard_normal(n)
    return pd.DataFrame({"value": value, "ws": 2.0 + rng.standard_normal(n)}, index=idx)


def test_counterfactual_default_keeps_the_models_own_band(cf_record):
    est = _cf_estimator(CF_HONEST_S)
    res = est.counterfactual(cf_record, "value", cf_record.index[1200], validation_hours=240)

    assert res.calibration is None
    assert "calibrated" not in res.summary
    assert len(res.counterfactual_p50) == 96
    width = res.counterfactual_p90 - res.counterfactual_p50
    assert np.abs(width.to_numpy() - 0.8 * CF_HONEST_S).max() < 1e-9


def test_the_placebo_bias_is_relative_to_the_level_magnitude():
    """A negative-valued target must not report a placebo bias of millions %.

    The placebo error is divided by the record's mean level to make it a
    percentage. With the mean, a level of -50 makes the denominator 1e-6 and a
    near-zero error reads as an enormous bias; the level's magnitude is the
    right scale (and the net-impact figure beside it already uses ``abs``).
    """
    rng = np.random.default_rng(13)
    n = 1296
    idx = pd.date_range("2020-01-01", periods=n, freq="h")
    df = pd.DataFrame(
        {"value": -50.0 + CF_SIGMA * rng.standard_normal(n), "ws": rng.standard_normal(n)},
        index=idx,
    )
    est = _cf_estimator(CF_HONEST_S)
    res = est.counterfactual(df, "value", df.index[1200], validation_hours=240)
    assert abs(res.pre_intervention_bias_pct) < 100.0


def test_counterfactual_requires_the_median_level(cf_record):
    """The roll-forward walks on the median, so a request without 0.5 is
    refused with words, not a KeyError from inside the projection."""
    est = _cf_estimator(CF_HONEST_S)
    with pytest.raises(ValueError, match="median"):
        est.counterfactual(
            cf_record,
            "value",
            cf_record.index[1200],
            validation_hours=240,
            quantiles=(0.1, 0.9),
        )


def test_counterfactual_calibrated_is_the_identity_for_an_honest_band(cf_record):
    """Fitting a band that already covers 80 % must not move the numbers."""
    est = _cf_estimator(CF_HONEST_S)
    plain = est.counterfactual(cf_record, "value", cf_record.index[1200], validation_hours=240)
    cal = est.counterfactual(
        cf_record, "value", cf_record.index[1200], validation_hours=240, calibrated=True
    )

    assert isinstance(cal.calibration, QuantileCalibration)
    # The median is a centre quantity the correction never touches: the
    # roll-forward walks the identical trajectory, so the placebo reads
    # identically.
    assert (cal.counterfactual_p50 == plain.counterfactual_p50).all()
    assert cal.pre_intervention_bias_pct == plain.pre_intervention_bias_pct
    # The 80 % point of the honest band's own errors is ~0.89 span units.
    assert 0.75 < cal.calibration.threshold[0] < 1.05
    cv = cal.calibration.coverage["empirical_calibrated"].iloc[0]
    assert abs(cv - 0.8) < 0.1
    assert cal.calibration.warnings == ()
    # The band moves by the fit's sampling wiggle, not by a redesign.
    assert (cal.counterfactual_p90 - plain.counterfactual_p90).abs().max() < 0.5
    assert cal.summary["calibrated"] is True
    assert "calibration" in cal.summary


def test_counterfactual_calibrated_widens_a_narrow_band(cf_record):
    s = CF_HONEST_S * 0.6
    est = _cf_estimator(s)
    plain = est.counterfactual(cf_record, "value", cf_record.index[1200], validation_hours=240)
    cal = est.counterfactual(
        cf_record, "value", cf_record.index[1200], validation_hours=240, calibrated=True
    )

    w_plain = (plain.counterfactual_p90 - plain.counterfactual_p50).to_numpy()
    w_cal = (cal.counterfactual_p90 - cal.counterfactual_p50).to_numpy()
    assert np.all(w_cal > w_plain)
    # The 80 % point of the narrow band's errors is ~1.48 span units.
    assert 1.2 < cal.calibration.threshold[0] < 1.85
    cv = cal.calibration.coverage["empirical_calibrated"].iloc[0]
    assert abs(cv - 0.8) < 0.1
    assert cal.calibration.warnings == ()
    # and the median, again, is where the model put it.
    assert (cal.counterfactual_p50 == plain.counterfactual_p50).all()


def test_counterfactual_calibrated_refuses_a_record_without_room(cf_record):
    """The counterfactual fits context plus 16 validation hours; the fit's span
    (context plus one block) does not, and says so."""
    est = _cf_estimator(CF_HONEST_S)
    short = cf_record.iloc[: 112 + 49]
    with pytest.raises(ConfigError, match="held-out span"):
        est.counterfactual(short, "value", short.index[112], validation_hours=16, calibrated=True)


# ------------------------------------------------------- chronos-3 default path
#
# The default moved from Chronos-2 to Chronos-3-small. These use the real
# Chronos-3 checkpoint; the Chronos-2 inference tests above stay pinned to their
# calibration checkpoint so their numbers do not move with the default.


@needs_chronos
def test_chronos3_small_forecasts_through_the_generic_loader(
    chronos3_pipeline, met_frame, chronos_device
):
    """The default checkpoint predicts raw quantiles with no post-processing."""
    est = ChronosEstimator(
        context_length=256,
        prediction_length=24,
        use_calendar=False,
        device=chronos_device,
    )
    est._pipeline = chronos3_pipeline
    est._quantiles = np.asarray(chronos3_pipeline.quantiles, dtype=float)
    # Chronos-3 emits 103 quantile levels; Chronos-2 emits 21.
    assert est._quantiles.size == 103

    out = est.predict_quantiles(
        met_frame.iloc[:800],
        "value",
        anchor=met_frame.index[700],
        horizon=12,
        covariates=["ws", "blh"],
    )
    assert len(out) == 12
    assert list(out.columns) == ["q0.1", "q0.5", "q0.9"]
    assert np.isfinite(out.to_numpy()).all()
    # Raw levels are monotone across quantiles at every horizon step.
    assert (out["q0.1"] <= out["q0.5"]).all()
    assert (out["q0.5"] <= out["q0.9"]).all()


@needs_chronos
def test_chronos3_attention_attribution_refuses_with_a_clear_error(
    chronos3_pipeline, met_frame, chronos_device
):
    """The white-box attention diagnostic reads Chronos-2's dataset class."""
    from normet.foundation.operators import chronos_attention_attribution

    est = ChronosEstimator(context_length=256, use_calendar=False, device=chronos_device)
    est._pipeline = chronos3_pipeline
    est._quantiles = np.asarray(chronos3_pipeline.quantiles, dtype=float)
    with pytest.raises(ValueError, match="Chronos-2 diagnostic"):
        chronos_attention_attribution(
            est, met_frame.iloc[:800], "value", met_frame.index[700], horizon=12
        )
