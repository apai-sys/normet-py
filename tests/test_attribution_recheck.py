"""Independent counterexamples for the attribution and chemistry audit."""

from itertools import permutations, product
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from normet.analysis import chemistry as c
from normet.analysis import decomposition as d
from normet.analysis import events as ev
from normet.utils.prepare import add_date_variables


def frame():
    return add_date_variables(
        pd.DataFrame(
            dict(
                date=pd.date_range("2020", periods=80, freq="h"),
                value=np.repeat([10.0, 30.0], 40),
                w=np.arange(80.0),
            )
        )
    )


@pytest.mark.parametrize("scale", ["additive", "multiplicative"])
def test_fold_intercept_is_not_a_player(scale):
    pytest.importorskip("lightgbm")
    t = d.cross_fit_decompose(
        frame(),
        covariates=["date_unix", "hour", "w"],
        method="emission_shapley",
        n_folds=2,
        scale=scale,
        model_config=dict(n_trials=1, cv_folds=2, nrounds=5),
        n_cores=1,
        resample_pool="train",
        exact_base=True,
    )
    np.testing.assert_allclose(
        t[["date_unix", "hour", "date_unix_main", "emi_noise"]], 0, atol=1e-10
    )
    np.testing.assert_allclose(t.emi_base + t.emi_fold_offset, t.emi_total)
    if scale == "multiplicative":
        np.testing.assert_allclose((1 + t.emi_base) * t.emi_fold_offset_factor, 1 + t.emi_total)


def test_no_timestamp_leakage():
    df = frame()
    df.loc[40, "date"] = df.date.iloc[39]

    def record(test, model, config):
        assert set(test.date).isdisjoint(model.date)
        return (
            test.set_index("date")[["value"]]
            .rename(columns={"value": "observed"})
            .assign(emi_total=0)
        )

    with (
        patch.object(d, "train_model", side_effect=lambda df, **kw: df),
        patch.object(d, "decom_met", record),
    ):
        assert len(d.cross_fit_decompose(df, covariates=["w"], n_folds=2)) == 80


@pytest.mark.parametrize("logged", [True, False])
def test_cancelling_shap(logged):
    with (
        patch.object(d, "model_feature_names", return_value=["a", "b"]),
        patch.object(d, "_predict_tree_contrib", return_value=np.array([[0.25, -0.25, 1.0]])),
    ):
        t = d.decom_met_treeshap(
            frame().iloc[:1].assign(a=0, b=0),
            object(),
            log_transform=logged,
            scale="multiplicative",
        )
    np.testing.assert_allclose(t[["a", "b"]], np.array([[0.25, -0.25]]) * (np.e if logged else 1))
    np.testing.assert_allclose(t.a_factor * t.b_factor, 1)


def test_titration_projects_both_scenarios():
    df = frame().iloc[:4].assign(O3=80.0, NO2=20.0, NO=10.0)

    def total(frame, target, **kw):
        s = pd.Series(
            [100.0] * 4 if target == "_Ox_mol" else [10.0, 90.0, 10.0, 90.0],
            index=pd.DatetimeIndex(df.date),
        )
        return s.to_frame(), s

    def frac(frame, *args, **kw):
        return pd.DataFrame(
            {"normalised": np.where(frame._NOx_mol == 50, 0.4, 0.8)},
            index=pd.DatetimeIndex(frame.date),
        )

    with (
        patch.object(c, "_deweather_series", total),
        patch.object(c, "train_model"),
        patch.object(c, "normalise", frac),
    ):
        res = c.normalise_ox_invariant(df, unit="ppb", covariates=["w"], method="standard")
    assert res.conservation_max_err == 0
    np.testing.assert_allclose(res.species.f_no2_normalised, [0.1, 0.8] * 2)
    np.testing.assert_allclose(res.titration_reallocation, [30.0, -40.0] * 2)


def test_trajectory_and_paired_estimands():
    pytest.importorskip("lightgbm")
    df = frame().assign(P=lambda t: t.w + 1, Y=lambda t: t.w**2)
    for options in [{}, {"use_paired": True}]:
        t = c.normalise_regime_conditioned(
            df,
            "Y",
            ["P"],
            covariates=["hour", "w"],
            method="standard",
            model_config=dict(n_trials=1, cv_folds=2, nrounds=10),
            n_cores=1,
            **options,
        ).normalised
        col = "paired" if options else "normalised"
        np.testing.assert_allclose(t.precursor_regime_effect, t[col] - t[col + "_unconditioned"])
        assert (t.regime_paired - t.regime_normalised).abs().max() > 1e-3


def test_single_pair_is_not_exact():
    def run(n):
        return d._attribute_core(
            [(x, [x]) for x in "abc"],
            lambda x: np.array([float(not x)]),
            method="shapley",
            n_permutations=n,
            seed=1,
            verbose=False,
        )[-1]

    assert np.isnan(list(run(2).values())).all()
    assert not np.any(list(run(None).values()))


@pytest.mark.parametrize("count", [2, 3, 4, 5])
def test_balanced_cycle_variance(count):
    draws = np.array([sum(p, ())[:count] for p in product(permutations(range(3)), repeat=2)])
    # Inject all possible draw histories as individual rows of one coalition.
    df = frame().iloc[: len(draws)].copy()
    cfg = d.DecomposeConfig(n_samples=count, return_uncertainty=True, resample_df=df.iloc[:3])

    def simulate(df_work, model, features, resample, *args, **kwargs):
        return pd.DataFrame(draws if resample else np.zeros_like(draws), index=df.date)

    with patch.object(d, "_decom_normalise", simulate):
        t, _, _ = d._run_met_attribution(
            df, object(), ["w"], [("w", ["w"])], "shapley", cfg, df.value.to_numpy(), False
        )
    assert (t.w_se**2).mean() == pytest.approx(draws.mean(1).var())


def test_elapsed_lag():
    idx = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03", "2020-02-01", "2020-02-02"])
    t = pd.DataFrame(dict(observed=[0, 1, 2, 10, 0], normalised=0), index=idx)
    for data in [t, t.asfreq("D")]:
        r = ev.hindsight_episode_counterfactual(data, idx[0], idx[-1], coordinate="raw")
        assert r.summary_metrics["episode_residual_autocorr"] == pytest.approx(
            np.corrcoef([0, 1, 10], [1, 2, 0])[0, 1]
        )


def test_chronos_score_direction():
    scores = pd.DataFrame(dict(pit=[0.1, 0.9, np.nan], surprise=[2.0, 3.0, np.nan]))
    with patch("normet.foundation.chronos_anomaly_scores", return_value=scores):
        for direction, expected in [("high", [0.0, 3.0, np.nan]), ("low", [2.0, 0.0, np.nan])]:
            np.testing.assert_allclose(
                ev.anomaly_scores(
                    frame().iloc[:3],
                    value_col="value",
                    method="chronos",
                    direction=direction,
                    estimator=object(),
                ),
                expected,
            )


def test_irregular_lag_requires_explicit_step_for_tied_modes():
    t = pd.DataFrame(
        dict(observed=[0, 1, 2, 10, 0, 1, 5], normalised=0),
        index=pd.Timestamp("2020") + pd.to_timedelta([0, 1, 3, 4, 6, 7, 9], unit="D"),
    )

    def ac(**kw):
        return ev.hindsight_episode_counterfactual(
            t, t.index[0], t.index[-1], coordinate="raw", **kw
        ).summary_metrics["episode_residual_autocorr"]

    assert np.isnan(ac())
    assert ac(sampling_interval="1D") == pytest.approx(np.corrcoef([0, 2, 0], [1, 10, 1])[0, 1])
    with pytest.raises(ValueError):
        ac(sampling_interval="0h")


def test_missing_intervention_does_not_revert_to_factual():
    df = frame().assign(P=3.0)
    with pytest.raises(c.DataError, match="precursor"):
        c._inject_precursors(df, df.set_index("date")[["P"]].iloc[1:], ["P"])
