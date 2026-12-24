"""World-model behaviour on records with missing met, dropped hours, and unusual ids or order."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest

import normet as nm
from normet.analysis.pdp import pdp
from normet.causal import select_donors
from normet.world_model import (
    MultisiteWorldModel,
    SeparableWorldModel,
    WorldModelConfig,
)

MET = ["ws", "t2m"]


def _record(n: int = 24 * 90, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    ws = np.clip(4.0 + np.sin(2 * np.pi * t / 24) + rng.normal(0, 1.2, n), 0.3, None)
    t2m = 10.0 + 6.0 * np.sin(2 * np.pi * t / (24 * 30)) + rng.normal(0, 1.0, n)
    ar = np.zeros(n)
    for i in range(1, n):
        ar[i] = 0.8 * ar[i - 1] + rng.normal(0, 0.8)
    y = 30.0 - 3.0 * ws + 0.4 * t2m + 2.0 * np.sin(2 * np.pi * t / 24) + ar
    return pd.DataFrame(
        {"value": y, "ws": ws, "t2m": t2m}, index=pd.date_range("2022-01-01", periods=n, freq="h")
    )


def _fit(df: pd.DataFrame, **cfg: object) -> SeparableWorldModel:
    return SeparableWorldModel(WorldModelConfig(**cfg)).fit(df, "value", MET)  # type: ignore[arg-type]


def test_save_load_keeps_negative_targets(tmp_path) -> None:
    df = _record()
    df["value"] -= df["value"].mean()
    wm = _fit(df)
    path = tmp_path / "wm.json.gz"
    wm.save(path)
    before = wm.normalise(df).df["normalised"].to_numpy()
    after = SeparableWorldModel.load(path).normalise(df).df["normalised"].to_numpy()
    assert before.min() < 0.0
    np.testing.assert_allclose(after, before, atol=1e-9)


@pytest.mark.parametrize("head", ["gam", "tree"])
def test_missing_met_rows_are_neither_drawn_nor_normalised(head: str) -> None:
    df = _record()
    wm = _fit(df, met_head=head)
    gappy = df.copy()
    lost = np.asarray(gappy["ws"] > gappy["ws"].quantile(0.8))
    gappy.loc[lost, "ws"] = np.nan

    res = wm.normalise(gappy)
    clean = wm.normalise(gappy, pool_df=gappy.loc[~lost])
    for col in ("normalised", "paired"):
        np.testing.assert_allclose(res.df[col], clean.df[col], atol=1e-9)
    # The residual needs the hour's own weather; the level does not.
    paired = res.df["paired"]
    assert paired[lost].isna().all() and paired[~lost].notna().all()
    assert res.df["normalised"].notna().all()
    assert res.metadata["missing_met_fraction"] == pytest.approx(lost.mean())

    unpaired = wm.normalise(gappy, paired=False)
    assert "paired" not in unpaired.df
    pd.testing.assert_series_equal(unpaired.df["normalised"], res.df["normalised"])


def test_a_pool_without_complete_weather_is_refused() -> None:
    df = _record()
    wm = _fit(df)
    with pytest.raises(ValueError, match="weather pool"):
        wm.normalise(df, pool_df=df.assign(ws=np.nan))


def test_partial_dependence_skips_rows_with_missing_met() -> None:
    df = _record()
    wm = _fit(df, met_head="tree")
    gappy = df.copy()
    gappy.loc[gappy.index[::4], "t2m"] = np.nan
    got = pdp(gappy, wm, var_list=["ws"], training_only=False)
    want = pdp(gappy.dropna(), wm, var_list=["ws"], training_only=False)
    np.testing.assert_allclose(got["pdp_mean"], want["pdp_mean"], atol=1e-9)


def test_persistence_uses_only_hours_one_step_apart() -> None:
    df = _record(24 * 150)
    keep = np.random.default_rng(1).random(len(df)) >= 0.5
    phi_full, phi_gappy = float(_fit(df)._phi[0]), float(_fit(df[keep])._phi[0])
    assert abs(phi_gappy - phi_full) < 0.06


def test_a_scenario_missing_one_hour_stays_aligned_by_time() -> None:
    df = _record()
    wm = _fit(df)
    start, end = df.index[24 * 60], df.index[24 * 62 - 1]
    scenario = df[MET].assign(ws=df["ws"] * 1.5)
    full = wm.counterfactual_rollout(
        df, start=start, end=end, weather_scenario=scenario
    ).counterfactual["value"]
    lost = df.index[24 * 61]
    with pytest.warns(UserWarning, match="does not cover 1 of"):
        part = wm.counterfactual_rollout(
            df, start=start, end=end, weather_scenario=scenario.drop(index=lost)
        ).counterfactual["value"]
    assert np.isnan(part.loc[lost])
    np.testing.assert_allclose(part.drop(index=lost), full.drop(index=lost), atol=1e-9)


def test_a_scenario_from_another_period_is_still_read_by_row() -> None:
    df = _record()
    wm = _fit(df)
    start, end = df.index[24 * 60], df.index[24 * 62 - 1]
    other = df[MET].iloc[: 24 * 2]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cf = wm.counterfactual_rollout(
            df, start=start, end=end, weather_scenario=other
        ).counterfactual["value"]
    assert cf.notna().all()


def _panel() -> pd.DataFrame:
    return pd.concat(
        [
            _record(24 * 60, seed=k).rename_axis("date").reset_index().assign(site=k)
            for k in (1, 2, 3, 4)
        ],
        ignore_index=True,
    )


def test_integer_station_ids_match_string_ids() -> None:
    ints = _panel()
    strs = ints.assign(site=ints["site"].astype(str))
    kw: dict[str, Any] = {"unit_col": "site", "cutoff_date": "2022-02-15", "met_cols": MET}
    a = select_donors(ints, treated_unit=1, **kw)  # type: ignore[arg-type]
    b = select_donors(strs, treated_unit="1", **kw)
    pd.testing.assert_frame_equal(a, b)


def test_select_donors_leaves_a_unit_without_weather_out() -> None:
    """A donor whose weather is missing cannot be compared, so it is never selected."""
    panel = _panel()
    panel.loc[panel["site"] == 3, MET[0]] = np.nan
    kw: dict[str, Any] = {"unit_col": "site", "cutoff_date": "2022-02-15"}
    table = select_donors(panel, treated_unit="1", met_cols=MET, **kw).set_index("unit")
    assert np.isnan(table.loc["3", "similarity"]) and np.isfinite(table.loc["3", "raw_similarity"])
    assert table.loc["3", "rank"] == 3
    assert not table.loc["3", "selected"] and table.loc["3", "weight"] == 0.0
    assert table["weight"].sum() == pytest.approx(1.0)
    with pytest.raises(ValueError, match="met_cols"):
        select_donors(panel, treated_unit="3", met_cols=MET, **kw)
    with pytest.raises(KeyError, match="humidity"):
        select_donors(panel, treated_unit="1", met_cols=["humidity"], **kw)


def test_multisite_fit_accepts_integer_ids_and_config_overrides() -> None:
    model = MultisiteWorldModel(config=WorldModelConfig(seed=3), met_head="linear")
    assert (model.config.seed, model.config.met_head) == (3, "linear")
    short = _record(12, seed=9).rename_axis("date").reset_index().assign(site=99)
    panel = pd.concat([_panel(), short], ignore_index=True)
    model.fit(panel, unit_col="site", met_cols=MET)
    assert list(model.decompose().deweathered.columns) == ["1", "2", "3", "4"]
    assert model.decompose().diagnostics["skipped_sites"] == ["99"]


@pytest.mark.parametrize("method", ["emission", "meteorology"])
def test_decomposition_with_gaps_matches_the_gap_free_rows(method: str) -> None:
    df = _record()
    wm = _fit(df, met_head="linear", met_interactions=False)
    gappy = df.copy()
    lost = np.asarray(gappy["ws"] > gappy["ws"].quantile(0.8))
    gappy.loc[lost, "ws"] = np.nan
    kw = {"model": wm, "method": method, "target": "value", "covariates": MET}
    got = nm.decompose(df=gappy, **kw)
    want = nm.decompose(df=gappy[~lost], **kw)
    if method == "meteorology":
        assert set(MET) <= set(got.columns)
    # `emi_base` and the trend average over the calendar of all hours, gaps included.
    cols = [c for c in want.columns if c not in ("emi_base", "date_unix")]
    np.testing.assert_allclose(got.loc[~lost, cols], want[cols], atol=1e-6)
    assert got.loc[lost, "emi_total"].isna().all()
