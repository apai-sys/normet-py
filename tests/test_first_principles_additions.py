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
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=50, freq="D"),
            "y1": rng.uniform(10, 20, 50),
            "y2": rng.uniform(10, 20, 50),
        }
    ).set_index("date")

    model = SeparableWorldModel()

    import normet.world_model.latent_wm as lwm

    def fake_cond(w: np.ndarray) -> float:
        return 1e8

    monkeypatch.setattr(lwm.np.linalg, "cond", fake_cond)
    with pytest.warns(RuntimeWarning, match="ill-conditioned"):
        model.fit(df, target_cols=["y1", "y2"], met_cols=[])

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
        return_weights=True,
    )
    assert len(ranked) == 2
    assert set(ranked["unit"]) == {"D1", "D2"}
    assert float(ranked["weight"].sum()) == pytest.approx(1.0, abs=1e-6)


def test_calibration_single_long_block_falls_back_to_constant() -> None:
    """A single 168-step block has >= 30 steps but only 1 independent origin -> constant."""
    from normet.foundation import calibrate_quantiles

    rng = np.random.default_rng(12)
    n = 400
    idx = pd.date_range("2022-01-01", periods=n, freq="h")
    df = pd.DataFrame({"value": 30.0 + rng.normal(0.0, 2.0, n)}, index=idx)

    class _LongHorizonStub:
        context_length = 48
        prediction_length = 168

        def predict_quantiles(
            self,
            df_in: pd.DataFrame,
            target: str,
            anchor: pd.Timestamp | str,
            *,
            horizon: int | None = None,
            quantiles: tuple[float, ...] = (0.1, 0.5, 0.9),
            covariates: list[str] | None = None,
        ) -> pd.DataFrame:
            h = int(horizon or self.prediction_length)
            a_ts = pd.Timestamp(anchor)
            f_idx = df_in.index[df_in.index >= a_ts][:h]
            cols = {
                f"q{float(q):g}": np.full(len(f_idx), 30.0 + 2.0 * (q - 0.5)) for q in quantiles
            }
            return pd.DataFrame(cols, index=f_idx)

    cal_est = calibrate_quantiles(_LongHorizonStub(), df, "value", df.index[-1], n_blocks=1)
    assert cal_est.calibration.n_blocks == 1
    assert cal_est.calibration.n_points >= 30
    assert cal_est.calibration.method == "constant"


def test_world_model_embargo_folds_and_decode_diagnostics() -> None:
    """Embargo folds separate train/test boundaries; decode/fit expose diagnostics."""
    from normet.world_model._common import (
        _day_interleaved_folds,
        _inv_shifted_power_checked,
    )

    folds = _day_interleaved_folds(240, block_len=24, n_splits=3, embargo=6)
    for tr, te in folds:
        min_gap = int(np.min(np.abs(tr[:, None] - te[None, :])))
        assert min_gap >= 7

    arr = np.array([-5.0, -2.5, 0.0, 2.0], dtype=float)
    decoded, n_clamped = _inv_shifted_power_checked(arr, 0.5)
    assert n_clamped == 2
    assert float(decoded[0]) == pytest.approx(0.0, abs=1e-9)

    rng = np.random.default_rng(9)
    n = 120
    t = np.arange(n, dtype=float)
    idx = pd.date_range("2023-01-01", periods=n, freq="h")
    ws = 3.0 + np.sin(2.0 * np.pi * t / 24.0) + rng.normal(0.0, 0.4, n)
    y = np.exp(3.0 - 0.1 * ws + rng.normal(0.0, 0.05, n))
    df = pd.DataFrame({"y": y, "ws": ws}, index=idx)

    wm = SeparableWorldModel(fixed_gamma=0.5, seed=9).fit(df, target_cols="y", met_cols=["ws"])
    assert "base_met_collinearity_r2" in wm.fit_metadata_
    assert 0.0 <= float(wm.fit_metadata_["base_met_collinearity_r2"]) <= 1.0

    roll = wm.counterfactual_rollout(
        df, start=idx[60], end=idx[90], met_shifts={"ws": ("+", 1.5)}, n_boot=0
    )
    assert "decode_clamp_fraction" in roll.summary_metrics
    assert 0.0 <= float(roll.summary_metrics["decode_clamp_fraction"]) <= 1.0


def test_conformal_inference_exposes_ci_connected_and_deweathered_basis() -> None:
    from normet.causal import conformal_inference, deweathered_scm

    rng = np.random.default_rng(17)
    dates = pd.date_range("2023-01-01", periods=60, freq="D")
    rows = []
    for unit, offset in (("T", 0.0), ("D1", 0.5), ("D2", -0.5)):
        ws = 4.0 + rng.normal(0.0, 0.5, len(dates))
        eff = np.where(np.arange(len(dates)) >= 40, -4.0 if unit == "T" else 0.0, 0.0)
        y = 30.0 + offset - 1.2 * ws + eff + rng.normal(0.0, 0.2, len(dates))
        rows.append(pd.DataFrame({"date": dates, "ID": unit, "value": y, "ws": ws}))
    panel = pd.concat(rows, ignore_index=True)

    ci = conformal_inference(
        panel,
        date_col="date",
        unit_col="ID",
        outcome_col="value",
        treated_unit="T",
        cutoff_date="2023-02-10",
        donors=["D1", "D2"],
        scm_backend="sdid",
        n_perm=20,
        grid_points=11,
    )
    assert "ci_connected" in ci
    assert isinstance(ci["ci_connected"], bool)

    dscm = deweathered_scm(
        panel,
        treated_unit="T",
        cutoff_date="2023-02-10",
        donors=["D1", "D2"],
        covariates=["ws"],
        deweather_method="world_model",
        n_scm_draws=12,
        seed=17,
    )
    assert set(dscm.unit_diagnostics["uncertainty_basis"]) == {"exact_zero_mc"}
