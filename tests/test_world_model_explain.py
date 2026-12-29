"""PDP, ALE and permutation importance must accept a ``SeparableWorldModel``.

The world model is not an ``ml_predict`` backend: its prediction is
``decode(calendar_latent + met_latent)``, split into a term that does not move
when a meteorological column is permuted and a head that does. These tests pin
that route -- including the batched permutation path, where several repeats are
stacked into one frame and the cached calendar term has to line up with it row
for row (it was built once, for a single copy of the frame).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from normet.world_model import WorldModelConfig, fit_world_model


def _panel(n: int = 200, seed: int = 11) -> pd.DataFrame:
    """One pollutant driven mostly by ``ws``, mildly by ``temp``."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", periods=n, freq="D")
    ws = rng.uniform(1.0, 8.0, n)
    temp = 15.0 + 8.0 * np.sin(2.0 * np.pi * np.arange(n) / 365.0) + rng.normal(0, 1.5, n)
    y = np.exp(2.6 - 0.12 * ws + 0.03 * temp + rng.normal(0, 0.05, n))
    df = pd.DataFrame({"date": idx, "value": y, "ws": ws, "temp": temp})
    df["set"] = "training"
    return df


@pytest.fixture(scope="module")
def wm_and_panel():
    df = _panel()
    wm = fit_world_model(df, ["value"], ["ws", "temp"], config=WorldModelConfig(seed=1))
    return wm, df


def test_pdp_accepts_a_world_model(wm_and_panel) -> None:
    from normet.analysis.pdp import pdp

    wm, df = wm_and_panel
    out = pdp(df, wm, var_list=["ws"], grid_points=5)
    assert list(out.columns) == ["variable", "value", "pdp_mean", "pdp_std"]
    assert len(out) == 5
    assert np.isfinite(out["pdp_mean"].to_numpy()).all()
    # ws suppresses the concentration: the curve must fall across the grid.
    assert out["pdp_mean"].iloc[-1] < out["pdp_mean"].iloc[0]


def test_ale_accepts_a_world_model(wm_and_panel) -> None:
    from normet.analysis.pdp import ale

    wm, df = wm_and_panel
    out = ale(df, wm, var_list=["ws"], n_bins=4)
    assert list(out.columns) == ["variable", "value", "ale", "bin_low", "bin_high", "n_bin"]
    assert len(out) >= 2
    assert np.isfinite(out["ale"].to_numpy()).all()
    # The default ``quantile_range=(0.01, 0.99)`` trims the outermost 1 % on
    # each side, so the bins hold almost -- not quite -- every row.
    n_binned = int(out["n_bin"].sum())
    assert 0.9 * len(df) <= n_binned <= len(df)


@pytest.fixture(scope="module")
def wm_and_holdout(wm_and_panel):
    wm, train = wm_and_panel
    # Exercise the default testing subset on later, independently generated rows.
    held = _panel(n=len(train), seed=12)
    held["date"] += pd.Timedelta(days=len(train))
    held["set"] = "testing"
    assert train.date.max() < held.date.min()
    return wm, held


def test_permutation_importance_accepts_a_world_model(wm_and_holdout) -> None:
    from normet.utils.features import permutation_importance

    wm, df = wm_and_holdout
    out = permutation_importance(
        df, wm, target="value", covariates=["ws", "temp"], metric="RMSE", n_repeats=3, seed=3
    )
    assert {"variable", "importance_mean", "importance_std"} <= set(out.columns)
    imp = out.set_index("variable")["importance_mean"]
    # ws is the strong driver by construction; temp only nudges the level.
    assert imp["ws"] > imp["temp"] > 0.0


def test_permutation_importance_batches_repeats_against_a_world_model(wm_and_holdout) -> None:
    """More repeats than one stack holds must still line up.

    ``per_block = 1_000_000 // n`` rows are stacked per prediction call. The
    cached calendar latent term was built for one copy of the frame, so the
    batched branch has to tile it: until it did, the second repeat died with a
    row-count mismatch between the calendar and meteorological blocks.
    """
    from normet.utils.features import permutation_importance

    wm, df = wm_and_holdout
    per_block = max(1, 1_000_000 // len(df))
    n_repeats = per_block + 1
    out = permutation_importance(
        df,
        wm,
        target="value",
        covariates=["ws"],
        metric="RMSE",
        n_repeats=n_repeats,
        seed=5,
    )
    assert len(out) == 1
    assert np.isfinite(out["importance_mean"].iloc[0])
    assert out["importance_mean"].iloc[0] > 0.0


def test_model_feature_names_reads_the_world_model_met_columns(wm_and_panel) -> None:
    from normet.utils.features import extract_features, model_feature_names

    wm, _ = wm_and_panel
    assert model_feature_names(wm) == ["ws", "temp"]
    assert extract_features(wm) == ["ws", "temp"]
