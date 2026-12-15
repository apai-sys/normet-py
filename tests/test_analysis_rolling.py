"""Tests for normet.analysis.rolling module.

We mock ``normalise`` and ``build_model`` to verify the rolling window logic
without needing heavy AutoML backends or real training.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import pytest

# Import module and get the actual module object from sys.modules
import normet.analysis.rolling
from normet.analysis.rolling import RollingConfig, rolling, window_column, window_columns

rolling_mod = sys.modules["normet.analysis.rolling"]

# ---------------------------------------------------------------------------
# Trivial Model & Mocks
# ---------------------------------------------------------------------------


class DummyModel:
    backend: str = "flaml"

    def __init__(self, features: list[str]) -> None:
        self.feature_names_in_ = np.array(features)
        self.feature_importances_ = np.ones(len(features))


def mock_normalise(
    df: pd.DataFrame,
    *,
    covariates: list[str],
    variables_resample: list[str] | None = None,
    n_samples: int = 300,
    seed: int = 0,
    **kwargs,
) -> pd.DataFrame:
    # Just return a copy of the dataframe with a 'normalised' column
    res = df.copy()
    res["normalised"] = res["value"] * 0.95
    return res


def mock_build_model(df: pd.DataFrame, **kwargs) -> tuple[pd.DataFrame, DummyModel]:
    return df, DummyModel(["ws", "wd"])


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def rolling_df() -> pd.DataFrame:
    # Create 30 days of data (e.g. 2024-01-01 to 2024-01-30)
    n = 30
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "date": dates,
            "value": rng.normal(10.0, 1.0, n),
            "ws": rng.uniform(2.0, 8.0, n),
            "wd": rng.uniform(0.0, 360.0, n),
        }
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_rolling_missing_df():
    with pytest.raises(ValueError, match="must be provided"):
        rolling(df=None)


def test_rolling_missing_value():
    df = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=5)})
    # pass covariates so it gets past the model/feature verification step
    with pytest.raises(ValueError, match="does not contain the target column"):
        rolling(df=df, target="nonexistent", covariates=["ws"])


def test_rolling_refuses_chronos_explicitly(rolling_df):
    from normet.core.exceptions import ConfigError
    from normet.foundation.estimator import ChronosEstimator

    est = ChronosEstimator(met_covariates=["ws", "wd"])
    with pytest.raises(ConfigError, match="not available for the chronos backend"):
        rolling(
            df=rolling_df,
            model=est,
            covariates=["ws", "wd"],
            window_days=10,
            rolling_every=5,
        )


def test_rolling_window_too_large(rolling_df):
    # Span is 30 days, ask for 40 day window
    # pass model so it gets past model building
    model = DummyModel(["ws", "wd"])
    with pytest.raises(ValueError, match="Window is larger than"):
        rolling(df=rolling_df, model=model, window_days=40, rolling_every=5)


def test_rolling_runs_successfully(rolling_df, monkeypatch):
    monkeypatch.setattr(rolling_mod, "normalise", mock_normalise)
    monkeypatch.setattr(rolling_mod, "build_model", mock_build_model)

    # Use a pre-built model to test that branch
    model = DummyModel(["ws", "wd"])
    result = rolling(
        df=rolling_df,
        model=model,
        target="value",
        covariates=["ws", "wd"],
        window_days=10,
        rolling_every=5,
        n_samples=50,
        verbose=True,
    )

    # Check that observed is returned
    assert "observed" in result.columns
    # One column per window, counted from 1: windows start on days 1, 6, 11, 16, 21.
    assert window_columns(result) == [f"window_0{i}" for i in range(1, 6)]
    # Length should match the input
    assert len(result) == len(rolling_df)
    # Check index matches
    assert (result.index == rolling_df["date"]).all()


def test_window_names_count_from_one_and_sort_in_order():
    assert [window_column(i, 9) for i in (1, 2, 9)] == ["window_01", "window_02", "window_09"]
    # Past 99 windows the padding widens, so the names still sort as the windows run.
    names = [window_column(i, 120) for i in (1, 10, 100, 120)]
    assert names == ["window_001", "window_010", "window_100", "window_120"]
    assert sorted(names) == names
    df = pd.DataFrame(columns=["observed", "window_01", "window_02", "window_days", "x"])
    assert window_columns(df) == ["window_01", "window_02"]


def test_rolling_with_training(rolling_df, monkeypatch):
    monkeypatch.setattr(rolling_mod, "normalise", mock_normalise)
    monkeypatch.setattr(rolling_mod, "build_model", mock_build_model)

    # Call without pre-built model to trigger build_model
    result = rolling(
        df=rolling_df,
        model=None,
        target="value",
        covariates=["ws", "wd"],
        window_days=12,
        rolling_every=6,
        n_samples=10,
        verbose=False,
    )

    assert "observed" in result.columns
    assert len(window_columns(result)) > 0


def test_a_rolling_config_is_not_overwritten_by_the_keyword_defaults(rolling_df, monkeypatch):
    """A ``RollingConfig`` must reach the run intact.

    The function's keyword parameters defaulted to real values
    (``n_samples=300``, ``seed=DEFAULT_SEED``, ...), and ``resolve_config``
    treats any non-``None`` keyword as an override, so a config's settings
    were replaced by the function's own defaults.
    """
    seen: dict[str, int | list[int]] = {"seeds": []}

    def spy_normalise(
        df: pd.DataFrame,
        *,
        covariates: list[str],
        n_samples: int = 300,
        seed: int = 0,
        **kwargs,
    ) -> pd.DataFrame:
        seen["n_samples"] = n_samples
        seeds = seen["seeds"]
        assert isinstance(seeds, list)
        seeds.append(seed)
        res = df.copy()
        res["normalised"] = res["value"] * 0.95
        return res

    monkeypatch.setattr(rolling_mod, "normalise", spy_normalise)
    cfg = RollingConfig(
        covariates=["ws", "wd"],
        n_samples=7,
        window_days=10,
        rolling_every=5,
        seed=123,
    )
    result = rolling(df=rolling_df, model=DummyModel(["ws", "wd"]), config=cfg)

    assert seen["n_samples"] == 7
    # Each window adds its own offset to the config's seed.
    assert seen["seeds"] == [123 + i * 997 for i in range(1, 6)]
    assert len(window_columns(result)) == 5


def test_rolling_no_features_raises_error(rolling_df):
    # When model is None, training needs covariates
    with pytest.raises(ValueError, match="must provide `covariates`"):
        rolling(
            df=rolling_df,
            model=None,
            covariates=None,
            window_days=10,
            rolling_every=5,
        )


def test_rolling_extracts_features_from_model(rolling_df, monkeypatch):
    """When model is given without covariates, extract from model."""
    monkeypatch.setattr(rolling_mod, "normalise", mock_normalise)
    monkeypatch.setattr(rolling_mod, "build_model", mock_build_model)

    model = DummyModel(["ws", "wd"])
    result = rolling(
        df=rolling_df,
        model=model,
        covariates=None,  # ← not provided; should be auto-extracted
        window_days=10,
        rolling_every=5,
        n_samples=10,
        verbose=False,
    )

    assert "observed" in result.columns
    assert len(window_columns(result)) > 0


def test_rolling_no_features_model_without_features(rolling_df):
    """Model without feature_names_in_ raises when covariates=None."""

    class FeaturelessModel:
        backend = "flaml"
        # no feature_names_in_, no feature_importances_

    with pytest.raises(ValueError, match="covariates"):
        rolling(
            df=rolling_df,
            model=FeaturelessModel(),
            covariates=None,
            window_days=10,
            rolling_every=5,
        )


def test_rolling_keeps_every_observed_row_when_the_target_has_gaps():
    """build_model drops rows with no target; the Rust exact path must key its windows by date."""
    from normet.core.rust_accel import load_rust

    if load_rust() is None:
        pytest.skip("normet_rust not built")
    rng = np.random.default_rng(3)
    n = 24 * 21
    ws = rng.gamma(2.0, 1.5, n)
    t = 10.0 + 5.0 * np.sin(2 * np.pi * np.arange(n) / 24) + rng.normal(0.0, 1.0, n)
    df = pd.DataFrame(
        {
            "date": pd.date_range("2021-01-01", periods=n, freq="h"),
            "value": 30.0 - 3.0 * ws + 0.5 * t + rng.normal(0.0, 2.0, n),
            "ws": ws,
            "t": t,
        }
    )
    lost = rng.choice(n, 40, replace=False)
    df.loc[lost, "value"] = np.nan

    out = rolling(
        df=df,
        target="value",
        covariates=["ws", "t"],
        backend="lightgbm",
        model_config={"n_trials": 1, "n_estimators": 40},
        window_days=7,
        rolling_every=7,
        n_samples=20,
        seed=1,
    )

    assert len(out) == n and int(out["observed"].isna().sum()) == lost.size
    first = out[window_columns(out)[0]].iloc[: 24 * 7]
    gap = out["observed"].iloc[: 24 * 7].isna()
    assert first[gap].isna().all() and np.isfinite(first[~gap]).all()
