"""Regional what-if with a physically identified regional level.

The network factor model works on de-weathered anomalies, so it carries no
level. A source-receptor inversion does carry one: back-trajectory footprints
times fitted regional emissions give each site's regional contribution. The
synthetic network below is built that way, so its regional contribution is
known.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import normet as nm
from normet.world_model import fit_multisite_world_model, regional_contribution_from_inversion

OWN = {"S0": "R0", "S1": "R1", "S2": "R2"}
BETA = {"R0": 4.0, "R1": 6.0, "R2": 2.0}
BEARING = {
    ("S0", "R1"): 270,
    ("S0", "R2"): 180,
    ("S1", "R0"): 90,
    ("S1", "R2"): 135,
    ("S2", "R0"): 0,
    ("S2", "R1"): 315,
}


@pytest.fixture(scope="module")
def network():
    rng = np.random.default_rng(4)
    n = 24 * 60
    idx = pd.date_range("2024-01-01", periods=n, freq="h")
    hr = idx.hour.to_numpy()

    def ar(phi: float, sd: float) -> np.ndarray:
        e, x = rng.normal(0, sd, n), np.zeros(n)
        for t in range(1, n):
            x[t] = phi * x[t - 1] + e[t]
        return x

    wd = np.mod(np.deg2rad(225) + 1.2 * ar(0.995, 0.08), 2 * np.pi)
    blh = np.exp(np.log(600) + 0.5 * np.sin(2 * np.pi * (hr - 9) / 24) + 0.3 * ar(0.98, 0.2))
    ws = np.clip(3 + ar(0.97, 0.25), 0.3, None)
    disp = 600 / blh / (ws / 3)
    fps, ys, truth, rows = {}, {}, {}, []
    for s, own in OWN.items():
        F = {
            r: disp
            if r == own
            else np.maximum(0.0, np.cos(wd - np.deg2rad(BEARING[(s, r)]))) ** 2 * disp
            for r in BETA
        }
        y = 5.0 + sum(F[r] * BETA[r] for r in F) + rng.normal(0, 0.5, n)
        truth[s] = pd.Series(sum(F[r] * BETA[r] for r in F if r != own), index=idx)
        fps[s] = pd.DataFrame({"date": idx, **F})
        ys[s] = pd.Series(y, index=idx)
        rows.append(
            pd.DataFrame(
                {
                    "date": idx,
                    "ID": s,
                    "value": y,
                    "blh": blh,
                    "ws": ws,
                    "wd_sin": np.sin(wd),
                    "wd_cos": np.cos(wd),
                }
            )
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ms = fit_multisite_world_model(
            pd.concat(rows, ignore_index=True), met_cols=["blh", "ws", "wd_sin", "wd_cos"]
        )
        inv = nm.invert_multisite_footprints(fps, ys, n_bootstrap=10)
    return ms, inv, truth, ys


def test_the_inversion_gives_the_regional_level_the_anomalies_cannot(network):
    ms, inv, truth, ys = network
    contrib = regional_contribution_from_inversion(inv, "S0", local_regions=["R0"])
    np.testing.assert_allclose(contrib.to_numpy(), truth["S0"].reindex(contrib.index), atol=0.15)

    anomaly = ms.regional_what_if("S0")
    physical = ms.regional_what_if("S0", regional_contribution=contrib)
    true_mean = float(truth["S0"].mean())
    assert abs(anomaly["difference"].mean()) < 0.2  # the level is never removed
    assert physical["difference"].mean() == pytest.approx(true_mean, rel=0.03)
    assert physical.attrs["removes"] == "transport_contribution"
    cf_true = (ys["S0"] - truth["S0"]).reindex(physical.index)
    assert float(np.sqrt(np.mean((physical["counterfactual"] - cf_true) ** 2))) < 0.2
    half = ms.regional_what_if("S0", regional_contribution=contrib, regional_scale=0.5)
    np.testing.assert_allclose(half["difference"], 0.5 * physical["difference"], atol=1e-9)


def test_the_bridge_selects_regions_and_background(network):
    _, inv, _, _ = network
    sub = inv.contributions.loc[inv.contributions["site"] == "S1"]
    only_r0 = regional_contribution_from_inversion(inv, "S1", regions=["R0"])
    np.testing.assert_allclose(only_r0.to_numpy(), sub["R0"].to_numpy())
    with_bg = regional_contribution_from_inversion(
        inv, "S1", local_regions=["R1"], include_background=True
    )
    np.testing.assert_allclose(
        with_bg.to_numpy(), (sub["R0"] + sub["R2"] + sub["background"]).to_numpy()
    )
    with pytest.raises(KeyError, match="not in the inversion"):
        regional_contribution_from_inversion(inv, "S9")
    with pytest.raises(KeyError, match="regions not in the inversion"):
        regional_contribution_from_inversion(inv, "S1", regions=["R9"])
    with pytest.raises(TypeError):
        regional_contribution_from_inversion(object(), "S1")


def test_a_contribution_and_a_level_cannot_both_be_given(network):
    ms, inv, _, _ = network
    contrib = regional_contribution_from_inversion(inv, "S0", local_regions=["R0"])
    with pytest.raises(ValueError, match="not both"):
        ms.regional_what_if("S0", regional_contribution=contrib, regional_level=3.0)
    with pytest.raises(ValueError, match="no timestamps"):
        ms.regional_what_if(
            "S0", regional_contribution=pd.Series([1.0], index=[pd.Timestamp("1990-01-01")])
        )
