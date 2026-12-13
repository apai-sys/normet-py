"""Met x met interactions: a stagnation build-up that needs both a low wind and a shallow layer.

The default met head is additive across variables, and the linear RC cannot see what
such a build-up leaves behind. ``met_interactions="auto"`` adds the physical products
when the out-of-fold variance says so. The rollout certificate also runs the
nonlinear audit.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from normet.world_model import SeparableWorldModel
from normet.world_model.latent_wm import _NONLINEAR_RC_MAX


def _frame(strength: float, days: int = 120, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = 24 * days
    idx = pd.date_range("2022-01-01", periods=n, freq="h")
    hr = idx.hour.to_numpy()

    def ar(phi: float) -> np.ndarray:
        e, x = rng.normal(0, 1, n), np.zeros(n)
        for t in range(1, n):
            x[t] = phi * x[t - 1] + e[t]
        return x / x.std()

    blh = np.exp(np.log(600) + 0.6 * np.sin(2 * np.pi * (hr - 9) / 24) + 0.4 * ar(0.98))
    ws = np.clip(3 + 1.2 * ar(0.97), 0.3, None)
    stag = 1 / (1 + np.exp(-(300 - blh) / 60)) / (1 + np.exp(-(2.2 - ws) / 0.4))
    M = (600 / blh) ** 0.6 * np.exp(-0.12 * (ws - 3)) * (1 + strength * stag)
    r = 0.2 * ar(0.8)
    y = 20 * M * np.exp(r)
    return pd.DataFrame({"pm": y, "blh": blh, "ws": ws}, index=idx), 20 * np.exp(r) * M.mean()


def _fit(df: pd.DataFrame, **kw) -> SeparableWorldModel:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SeparableWorldModel(**kw).fit(df, "pm", ["blh", "ws"])


def _rmse(wm: SeparableWorldModel, df: pd.DataFrame, truth: np.ndarray) -> float:
    dw = wm.normalise(df, method="exact").df["normalised"].to_numpy()
    return float(np.sqrt(np.mean((dw - truth) ** 2)))


def test_auto_adds_the_interaction_only_where_the_data_carry_one():
    plain, _ = _frame(0.0)
    assert _fit(plain).fit_metadata_["met_interactions"] == "off"

    df, truth = _frame(3.0)
    off, auto = _fit(df, met_interactions=False), _fit(df)
    md = auto.fit_metadata_
    # both candidates beat "off"; the tensor-product splines fit the threshold best
    assert md["met_interactions"] == "tensor"
    assert md["interaction_fvu_off"] - md["interaction_fvu_tensor"] > 0.005
    assert md["interaction_fvu_tensor"] < md["interaction_fvu_physical"] < md["interaction_fvu_off"]
    assert _rmse(auto, df, truth) < 0.4 * _rmse(off, df, truth)


def test_the_certificate_flags_an_interaction_the_linear_rc_misses():
    df, _ = _frame(3.0)
    off = _fit(df, met_interactions=False)
    win = (df.index[-24 * 7], df.index[-1])
    cert = off.counterfactual_rollout(df, start=win[0], end=win[1]).separability_certificate
    assert cert["latent_rc_score"] < 0.01  # linear RC: blind
    assert cert["latent_rc_nonlinear"] > _NONLINEAR_RC_MAX
    assert cert["reliable"] is False
    plain, _ = _frame(0.0)
    cert0 = (
        _fit(plain).counterfactual_rollout(plain, start=win[0], end=win[1]).separability_certificate
    )
    assert cert0["latent_rc_nonlinear"] < _NONLINEAR_RC_MAX and cert0["reliable"] is True


def test_explicit_choices_are_kept_and_survive_save_and_load(tmp_path):
    df, _ = _frame(3.0)
    forced = _fit(df, met_interactions=True)
    assert forced.fit_metadata_["met_interactions"] == "physical"
    assert "interaction_fvu_off" not in forced.fit_metadata_
    assert _fit(df, met_interactions="tensor").fit_metadata_["met_interactions"] == "tensor"
    auto = _fit(df)
    back = SeparableWorldModel.load(auto.save(tmp_path / "wm.json.gz"))
    assert back._tensor_on and not back._inter_on
    sub = df.iloc[: 24 * 10]
    np.testing.assert_allclose(
        back.normalise(sub, method="exact").df["normalised"],
        auto.normalise(sub, method="exact").df["normalised"],
    )
    with pytest.raises(ValueError, match="met_interactions"):
        SeparableWorldModel(met_interactions="maybe")


def test_tensor_terms_need_no_particular_column_names():
    """The physical products exist only for ws/blh-style names; the splines do not care."""
    df, truth = _frame(3.0)
    renamed = df.rename(columns={"blh": "mix", "ws": "wind"})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wm = SeparableWorldModel().fit(renamed, "pm", ["mix", "wind"])
        off = SeparableWorldModel(met_interactions=False).fit(renamed, "pm", ["mix", "wind"])
    md = wm.fit_metadata_
    assert md["met_interactions"] == "tensor" and "interaction_fvu_physical" not in md
    assert _rmse(wm, renamed, truth) < 0.4 * _rmse(off, renamed, truth)
    # not a sum over single variables any more: no per-variable attribution
    assert wm._met_terms(renamed.iloc[:48]) is None


def test_auto_has_no_candidates_for_a_single_unnamed_variable():
    df, _ = _frame(0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wm = SeparableWorldModel().fit(df.rename(columns={"blh": "mix"}), "pm", ["mix"])
    assert wm.fit_metadata_["met_interactions"] == "off"
    assert "no candidate" in wm.fit_metadata_["interaction_reason"]
