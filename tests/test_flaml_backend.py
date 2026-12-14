"""FLAML backend budget defaults: trial-bounded by default, clock on request.

The search bound decides whether model selection is reproducible, so these
tests pin which bound reaches ``AutoML.fit`` -- no FLAML import is needed.
"""

from __future__ import annotations

import pandas as pd
import pytest

from normet.backends import flaml_backend


class _FakeAutoML:
    """Records ``fit``'s kwargs instead of searching."""

    def __init__(self) -> None:
        self.best_estimator = "lgbm"
        self.best_config: dict = {}
        self.best_loss = 0.0
        self.fit_kwargs: dict = {}
        self.model: object | None = None

    def fit(self, X_train=None, y_train=None, seed=None, **kwargs):
        self.fit_kwargs = {"seed": seed, **kwargs}
        self.model = object()


@pytest.fixture
def fake_automl(monkeypatch):
    captured: dict = {}

    def factory():
        captured["automl"] = _FakeAutoML()
        return lambda: captured["automl"]

    monkeypatch.setattr(flaml_backend, "_import_flaml_automl", factory)
    return captured


def _df() -> pd.DataFrame:
    return pd.DataFrame({"value": [1.0, 2.0, 3.0, 4.0, 5.0], "x": [0.0, 1.0, 0.0, 1.0, 0.0]})


def test_default_search_is_trial_bounded(fake_automl):
    """The default must not depend on how loaded the node is.

    A wall-clock default returned a different model on a busy node with no
    sign that the search had been cut short; a fixed trial count with a
    fixed seed is reproducible.
    """
    flaml_backend.train_flaml(_df(), target="value", covariates=["x"])
    kw = fake_automl["automl"].fit_kwargs
    assert kw["max_iter"] == 30
    assert kw["time_budget"] == -1


def test_explicit_time_budget_drops_the_trial_cap(fake_automl):
    """A caller asking for 5 s must not silently be capped at 30 trials."""
    flaml_backend.train_flaml(
        _df(), target="value", covariates=["x"], model_config={"time_budget": 5}
    )
    kw = fake_automl["automl"].fit_kwargs
    assert kw["time_budget"] == 5
    assert "max_iter" not in kw


def test_explicit_max_iter_keeps_the_clock_disabled(fake_automl):
    flaml_backend.train_flaml(_df(), target="value", covariates=["x"], model_config={"max_iter": 7})
    kw = fake_automl["automl"].fit_kwargs
    assert kw["max_iter"] == 7
    assert kw["time_budget"] == -1


def test_both_bounds_pass_through(fake_automl):
    flaml_backend.train_flaml(
        _df(),
        target="value",
        covariates=["x"],
        model_config={"time_budget": 5, "max_iter": 7},
    )
    kw = fake_automl["automl"].fit_kwargs
    assert kw["max_iter"] == 7
    assert kw["time_budget"] == 5


class _OutOfTimeAutoML(_FakeAutoML):
    """A search whose clock ran out before its first trial ended (``model`` stays None)."""

    def __init__(self, trains_on_retry: bool) -> None:
        super().__init__()
        self.trains = trains_on_retry

    def fit(self, X_train=None, y_train=None, seed=None, **kwargs):
        self.fit_kwargs = {"seed": seed, **kwargs}
        self.model = object() if kwargs.get("time_budget") == -1 and self.trains else None


@pytest.mark.parametrize("trains_on_retry", [True, False])
def test_a_budget_that_trains_nothing_fits_the_starting_config_once(monkeypatch, trains_on_retry):
    """FLAML returns no model when the clock ends before its first trial; its
    predict() then answers None for every row. One untimed starting trial is fitted
    instead, and if even that trains nothing the caller is told."""
    made: list[_OutOfTimeAutoML] = []

    def factory():
        def make():
            made.append(_OutOfTimeAutoML(trains_on_retry))
            return made[-1]

        return make

    monkeypatch.setattr(flaml_backend, "_import_flaml_automl", factory)
    if not trains_on_retry:
        with pytest.raises(flaml_backend.ModelError, match="no estimator"):
            flaml_backend.train_flaml(
                _df(), target="value", covariates=["x"], model_config={"time_budget": 5}
            )
        return
    model = flaml_backend.train_flaml(
        _df(), target="value", covariates=["x"], model_config={"time_budget": 5}
    )
    assert model is made[-1] and model.model is not None and len(made) == 2
    assert made[0].fit_kwargs["time_budget"] == 5
    assert (made[1].fit_kwargs["time_budget"], made[1].fit_kwargs["max_iter"]) == (-1, 1)


def test_a_real_search_given_no_time_still_returns_a_model():
    pytest.importorskip("flaml")
    import numpy as np

    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=4000), "z": rng.normal(size=4000)})
    df["value"] = 2.0 * df["x"] + rng.normal(size=4000)
    model = flaml_backend.train_flaml(
        df, target="value", covariates=["x", "z"], model_config={"time_budget": 1e-6}
    )
    pred = np.asarray(model.predict(df[["x", "z"]]))
    assert pred.shape == (4000,) and np.corrcoef(pred, df["value"])[0, 1] > 0.8
