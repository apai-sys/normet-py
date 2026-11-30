"""Tests for first-principles fixes: W fallback, JEPA alignment, missing exposure."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from normet.causal.deweathered import transport_adjusted_scm
from normet.world_model.jepa import jepa_select_donors
from normet.world_model.latent_wm import SeparableWorldModel


def test_transport_adjusted_scm_missing_exposure_is_dropped_and_hac_valid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import normet.causal.deweathered as dw

    rng = np.random.default_rng(42)
    dates = pd.date_range("2023-01-01", periods=20, freq="D")
    panel = pd.DataFrame(
        {
            "date": dates.tolist() * 3,
            "unit": ["T"] * 20 + ["D1"] * 20 + ["D2"] * 20,
            "y": rng.normal(30, 1, 60),
        }
    )
    expo = pd.DataFrame({"D1": rng.uniform(0, 2, 20), "D2": rng.uniform(0, 2, 20)}, index=dates)
    # Inject missing exposure in post period
    expo.loc[dates[15:], "D1"] = np.nan

    def fake_fit(*args: Any, **kwargs: Any) -> tuple[pd.DataFrame, pd.Series, None]:
        idx = pd.DatetimeIndex(dates)
        syn = pd.DataFrame({"synthetic": 30.0, "observed": 30.0, "effect": 0.0}, index=idx)
        w = pd.Series({"D1": 0.5, "D2": 0.5})
        return syn, w, None

    monkeypatch.setattr(dw, "_fit_scm_with_weights", fake_fit)

    res = transport_adjusted_scm(
        panel,
        treated_unit="T",
        cutoff_date="2023-01-10",
        donors=["D1", "D2"],
        spillover_exposure=expo,
        date_col="date",
        unit_col="unit",
        outcome_col="y",
        scm_backend="ascm",
    )
    assert np.isfinite(res.gamma)
    # If it didn't drop NaNs or if HAC was zero-padded incorrectly,
    # gamma_se might be NaN or structurally different.
    assert np.isfinite(res.gamma_se)


def test_separable_world_model_ill_conditioned_mixing_matrix_fallback(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=50, freq="D"),
            "y1": rng.uniform(10, 20, 50),
            "y2": rng.uniform(10, 20, 50),
        }
    ).set_index("date")

    model = SeparableWorldModel(species=["y1", "y2"])

    import normet.world_model.latent_wm as lwm

    def fake_cond(w: np.ndarray) -> float:
        return 1e8

    monkeypatch.setattr(lwm.np.linalg, "cond", fake_cond)
    model.fit(df, target_cols=["y1", "y2"], met_cols=[])

    assert "ill-conditioned" in caplog.text
    # W should be fallback identity
    np.testing.assert_array_equal(model._W, np.eye(2))


def test_jepa_select_donors_calendar_alignment_fallback() -> None:
    rng = np.random.default_rng(202)
    dates_t = pd.date_range("2024-03-01", periods=100, freq="h")
    # donor D1 overlaps exactly
    dates_d1 = pd.date_range("2024-03-01", periods=100, freq="h")
    # donor D2 has no overlap
    dates_d2 = pd.date_range("2023-03-01", periods=100, freq="h")

    panel = pd.concat(
        [
            pd.DataFrame(
                {
                    "date": dates_t,
                    "ID": "T",
                    "y": rng.normal(30, 5, 100),
                    "ws": rng.normal(3, 1, 100),
                }
            ),
            pd.DataFrame(
                {
                    "date": dates_d1,
                    "ID": "D1",
                    "y": rng.normal(30, 5, 100),
                    "ws": rng.normal(3, 1, 100),
                }
            ),
            pd.DataFrame(
                {
                    "date": dates_d2,
                    "ID": "D2",
                    "y": rng.normal(30, 5, 100),
                    "ws": rng.normal(3, 1, 100),
                }
            ),
        ],
        ignore_index=True,
    )

    ranked = jepa_select_donors(
        panel,
        date_col="date",
        unit_col="ID",
        outcome_col="y",
        met_cols=["ws"],
        treated_unit="T",
        cutoff_date="2024-03-04",
        patch_length=6,
        stride=6,
    )
    assert len(ranked) == 2
    assert set(ranked["unit"]) == {"D1", "D2"}
