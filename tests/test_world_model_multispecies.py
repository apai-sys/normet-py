"""Multi-species joint normalisation: one fit, one shared met action, one wide frame.

A ``SeparableWorldModel`` fitted over several pollutants estimates a single
meteorological action in a latent space that is additive per species, so the
species' residual cross-correlation is the *fitted* one -- not what two
independent single-species fits each leave behind. These tests pin the export
layer that keeps that joint result together, and the ``do_all`` route that
reaches it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from normet.world_model import WorldModelConfig, fit_world_model


def _panel(n_days: int = 45, seed: int = 13) -> pd.DataFrame:
    """Two pollutants sharing one meteorological driver (the joint-fit case)."""
    rng = np.random.default_rng(seed)
    n = 24 * n_days
    idx = pd.date_range("2023-01-01", periods=n, freq="h")
    t = np.arange(n, dtype=float)
    ws = np.clip(3.5 + 1.6 * np.sin(2 * np.pi * t / 24.0) + rng.normal(0, 0.4, n), 0.4, 12.0)
    blh = np.clip(
        600.0 + 260 * np.sin(2 * np.pi * (t - 6) / 24.0) + rng.normal(0, 40, n), 100.0, 1900.0
    )
    # One shared latent emission that both pollutants see, so their residuals
    # are correlated by construction.
    shared = 6.0 * np.sin(2 * np.pi * t / (24.0 * 7.0)) + rng.normal(0, 1.5, n)
    o3 = np.maximum(1.0, 42.0 + shared + 24.0 * np.exp(-ws / 2.6) + rng.normal(0, 1.0, n))
    no2 = np.maximum(1.0, 30.0 + 0.8 * shared + 18.0 * np.exp(-ws / 2.4) + rng.normal(0, 1.0, n))
    return pd.DataFrame({"date": idx, "O3": o3, "NO2": no2, "ws": ws, "blh": blh})


@pytest.fixture(scope="module")
def joint() -> tuple[object, pd.DataFrame]:
    df = _panel()
    wm = fit_world_model(
        df, ["O3", "NO2"], ["ws", "blh"], config=WorldModelConfig(met_head="gam", seed=13)
    )
    return wm, df


def test_default_frame_carries_every_species(joint) -> None:
    """``to_normet_frame()`` with no argument must not drop the second species."""
    wm, df = joint
    res = wm.normalise(df, seed=13, method="auto")
    wide = res.to_normet_frame()
    assert list(wide.columns) == [
        "O3_observed",
        "O3_normalised",
        "O3_factual",
        "O3_paired",
        "NO2_observed",
        "NO2_normalised",
        "NO2_factual",
        "NO2_paired",
    ]
    assert len(wide) == len(df)
    # The joint result really is two species, not one copied twice.
    assert not np.allclose(wide["O3_normalised"], wide["NO2_normalised"])


def test_one_species_keeps_the_unprefixed_schema(joint) -> None:
    """A single species comes back without the species prefix."""
    wm, df = joint
    res = wm.normalise(df, seed=13, method="auto")
    for spec in ("O3", ["NO2"]):
        frame = res.to_normet_frame(spec)
        assert list(frame.columns) == ["observed", "normalised", "factual", "paired"]


def test_a_subset_of_species_is_honoured(joint) -> None:
    wm, df = joint
    res = wm.normalise(df, seed=13, method="auto")
    pair = res.to_normet_frame(["O3", "NO2"])
    assert set(pair.columns) == set(res.to_normet_frame().columns)
    with pytest.raises(KeyError, match="SO2"):
        res.to_normet_frame(["O3", "SO2"])


def test_normalise_exports_the_joint_frame(joint) -> None:
    """``normet.normalise`` on a world model must return both species."""
    from normet.analysis.normalise import normalise

    wm, df = joint
    out = normalise(df, wm, covariates=["ws", "blh"], method="auto")
    assert {"O3_normalised", "NO2_normalised"} <= set(out.columns)
    assert out.index.name == "date"


def test_joint_fit_keeps_more_of_the_observed_correlation_than_separate_fits(joint) -> None:
    """The reason to fit jointly: the shared meteorological action is estimated once."""
    wm, df = joint
    joint_frame = wm.normalise(df, seed=13, method="auto").to_normet_frame()

    separate: dict[str, np.ndarray] = {}
    for sp in ("O3", "NO2"):
        m = fit_world_model(df, sp, ["ws", "blh"], config=WorldModelConfig(met_head="gam", seed=13))
        separate[sp] = (
            m.normalise(df, seed=13, method="auto").to_normet_frame(sp)["paired"].to_numpy(float)
        )

    def _r(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.corrcoef(a, b)[0, 1])

    observed = _r(df["O3"].to_numpy(float), df["NO2"].to_numpy(float))
    r_joint = _r(
        joint_frame["O3_paired"].to_numpy(float),
        joint_frame["NO2_paired"].to_numpy(float),
    )
    r_sep = _r(separate["O3"], separate["NO2"])
    # Both understate the raw correlation (de-weathering removes the shared met
    # part), but the joint fit must not lose more of it than the separate ones.
    assert r_joint >= r_sep - 0.05, (r_joint, r_sep, observed)


def test_exact_keeps_the_joint_tail_dependence(joint) -> None:
    """``method="exact"`` is per-dimension analytical, not independence.

    The quantile quadrature runs per species, so a naive reading expects the
    species to be pushed apart; the paired residual in the anchor keeps their
    joint tail instead. Independence would give P(both > Q75) == 0.0625.
    """
    wm, df = joint
    frame = wm.normalise(df, seed=13, method="exact").to_normet_frame()
    a = frame["O3_paired"].to_numpy(float)
    b = frame["NO2_paired"].to_numpy(float)
    both_hi = float(np.mean((a > np.quantile(a, 0.75)) & (b > np.quantile(b, 0.75))))
    assert abs(both_hi - 0.0625) > 0.005, f"looks independent: {both_hi:.4f}"
    # The panel's two pollutants share a positive latent emission, so the
    # de-weathered series must stay positively correlated (a joint fit that
    # silently split them would give ~0).
    r = float(np.corrcoef(a, b)[0, 1])
    assert r > 0.3, f"joint dependence lost: r={r:.4f}"


def test_do_all_accepts_a_target_list(joint) -> None:
    """One call fits and exports both pollutants."""
    from normet import do_all

    _, df = joint
    out, model, prep = do_all(
        df,
        ["O3", "NO2"],
        backend="world_model",
        covariates=["ws", "blh"],
        split_method="ts",
        method="auto",
    )
    assert list(model._species) == ["O3", "NO2"]  # type: ignore[attr-defined]
    assert {"O3_normalised", "NO2_normalised"} <= set(out.columns)
    assert len(out) == len(prep)


def test_do_all_single_target_is_unprefixed(joint) -> None:
    from normet import do_all

    _, df = joint
    out, _, _ = do_all(
        df,
        "O3",
        backend="world_model",
        covariates=["ws", "blh"],
        split_method="ts",
        method="auto",
    )
    assert list(out.columns) == ["observed", "normalised", "factual", "paired"]


def test_do_all_rejects_several_targets_on_other_backends(joint) -> None:
    from normet import do_all

    _, df = joint
    with pytest.raises(Exception, match="world_model"):
        do_all(df, ["O3", "NO2"], backend="lightgbm", covariates=["ws", "blh"])


def test_normalise_keeps_the_documented_columns_for_a_joint_fit(joint) -> None:
    """``normalise()`` documents ``observed``/``normalised``/``factual``.

    A world model fitted over two pollutants exports a wide frame
    (``O3_normalised``/``NO2_normalised``). The three documented columns were
    simply absent there, so every reader that predates multi-species support
    -- rolling, decomposition, chemistry, the GUI -- would raise KeyError on a
    joint fit. They are now also provided for the first species, while the
    other species keep their prefixed columns.
    """
    from normet.analysis.normalise import normalise

    wm, df = joint
    out = normalise(
        df,
        model=wm,
        covariates=["ws", "blh"],
        variables_resample=["ws", "blh"],
        n_cores=1,
    )
    # The promise holds.
    assert {"observed", "normalised", "factual"} <= set(out.columns)
    assert np.isfinite(out["normalised"].to_numpy(dtype=float)).all()
    # The joint fit's own columns survive too.
    for sp in ("O3", "NO2"):
        assert f"{sp}_normalised" in out.columns
    # The unprefixed columns are the first species', not an average.
    np.testing.assert_array_equal(
        out["normalised"].to_numpy(dtype=float),
        out["O3_normalised"].to_numpy(dtype=float),
    )
    assert out.index.name == "date"


def test_normalise_single_species_schema_is_unchanged(joint) -> None:
    """A one-species fit must keep exactly its historical three columns.

    The compatibility shim only fills columns that are *missing*; on a
    single-species export they are already there, so nothing is duplicated and
    no prefixed twin appears.
    """
    from normet.analysis.normalise import normalise
    from normet.world_model import WorldModelConfig, fit_world_model

    _, df = joint
    wm_one = fit_world_model(df, ["O3"], ["ws", "blh"], config=WorldModelConfig(seed=3))
    out = normalise(
        df,
        model=wm_one,
        covariates=["ws", "blh"],
        variables_resample=["ws", "blh"],
        n_cores=1,
    )
    assert list(out.columns) == ["observed", "normalised", "factual"]
    assert not any(c.startswith("O3_") for c in out.columns)
