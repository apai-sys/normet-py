"""Regression tests for imports, default providers, evidence and fold isolation."""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

import normet as nm


def test_legacy_paths_share_implementations():
    from normet import agent
    from normet.agent import readings
    from normet.agent.mcp_spec import _MCP_METHODS, CORE_TOOLS
    from normet.analysis import diagnostics, uncertainty, verification
    from normet.app import cli, mcp_server
    from normet.core import epistemic as evidence
    from normet.core import met_coords, separability, time_align, uncertainty_types
    from normet.core import research_graph as graph
    from normet.core import verification as scores
    from normet.io import tables
    from normet.utils import profile
    from normet.viz import world_model_plots
    from normet.world_model import _common, plotting

    assert agent.evaluate_epistemic_audit is evidence.evaluate_epistemic_audit
    assert agent.ResearchGraph is graph.ResearchGraph
    assert profile.role is readings.role
    assert profile.panel_units is readings.panel_units
    assert _common._align_timestamp is time_align._align_timestamp
    assert _common._ensure_datetime_frame is time_align._ensure_datetime_frame
    assert diagnostics._align_by_date is time_align._align_by_date
    assert diagnostics.support_audit is met_coords.support_audit
    assert (
        diagnostics.counterfactual_separability_audit
        is separability.counterfactual_separability_audit
    )
    assert uncertainty.UncDecomposition is uncertainty_types.UncDecomposition
    for name in ("pinball_loss", "crps_from_quantiles", "interval_score"):
        assert getattr(verification, name) is getattr(scores, name)
    for name in plotting.__all__:
        assert inspect.signature(getattr(plotting, name)) == inspect.signature(
            getattr(world_model_plots, name)
        )
    assert cli._load_table is tables._load_table
    assert mcp_server._MCP_METHODS is _MCP_METHODS
    assert mcp_server.CORE_TOOLS == CORE_TOOLS and len(CORE_TOOLS) == 14


def test_offline_icn_result_frame_contract():
    from normet.foundation import ICNDesign, ICNResult

    assert nm.ICNDesign is ICNDesign
    level = pd.Series([1.0, 2.0], index=pd.date_range("2020", periods=2))
    result = ICNResult(level, level, level * 0, pd.DataFrame(), level, observed=level)
    pd.testing.assert_frame_equal(result.df, result.to_normet_frame())
    frame = result.df
    frame["normalised"] = 99.0
    np.testing.assert_array_equal(result.level, [1.0, 2.0])


def test_translation_registration_updates_both_directions(monkeypatch):
    from normet.core import _i18n_zh_data, i18n
    from normet.gui import ui_zh
    from normet.reporting.report import _REPORT_ZH

    assert ui_zh.TEXTS is _i18n_zh_data.TEXTS
    assert _REPORT_ZH is _i18n_zh_data._REPORT_ZH
    monkeypatch.setattr(i18n, "_extra_texts", {})
    try:
        assert i18n.translate("Probe key", "zh") is None
        assert i18n.localize_names(["测试词条"], "en") == ["测试词条"]
        i18n.register_translation_bundle("zh", {"Probe key": "测试词条"})
        assert i18n.translate("Probe key", "zh") == "测试词条"
        assert i18n.localize_names(["测试词条"], "en") == ["Probe key"]
        with pytest.raises(nm.ConfigError):
            i18n.register_translation_bundle("fr", {"File": "Fichier"})
        with pytest.raises(nm.ConfigError):
            i18n.register_translation_bundle("zh", {"Probe {n0}": "测试 {s2}"})
        with pytest.raises(nm.ConfigError):
            i18n.register_translation_bundle("zh", {"Probe {n0}": "测试 {n0:bad}"})
        assert i18n.translate("Probe key", "zh") == "测试词条"
    finally:
        i18n._catalogue.cache_clear()
        i18n._back_translation.cache_clear()


def test_model_callbacks_keep_training_and_validation_apart(monkeypatch):
    from normet.core import _hooks

    t = pd.date_range("2020", periods=24, freq="h")
    frame = pd.DataFrame(dict(date=t, value=np.arange(24.0), x=np.arange(24.0)))
    seen = []

    def fit(**kw):
        assert kw["covariates"] == ["x"]
        seen.append(kw["df"]["date"].max())
        return seen[-1]

    def predict(end, rows):
        assert end + pd.Timedelta(hours=2) < rows.date.min()
        return rows.x.to_numpy()

    monkeypatch.setattr(_hooks, "train_fn", fit)
    monkeypatch.setattr(_hooks, "predict_fn", predict)
    scores = nm.cv_score(frame, target="value", covariates=["x"], gap=2, n_splits=3)
    assert len(seen) == 3
    assert (scores.RMSE == 0).all()


def test_bad_folds_never_score_training_rows():
    x = np.arange(20.0)
    for folds in ([], [(np.arange(12), np.arange(10, 20))], [(np.arange(15), np.array([21]))]):
        with pytest.raises(nm.ConfigError, match="fold"):
            nm.counterfactual_separability_audit(x, x + 1, x, folds=folds)
    met = x.copy()
    met[-4:] = np.nan
    with pytest.raises(nm.ConfigError, match="fold"):
        nm.counterfactual_separability_audit(
            x, x + 1, met, folds=[(np.arange(16), np.arange(16, 20))]
        )


def test_short_record_separability_uses_out_of_fold_predictions(monkeypatch):
    from normet.core import separability

    ridge = separability._oof_ridge_predict
    seen = []

    def check(x, y, folds):
        assert len(folds) >= 2
        for train, test in folds:
            assert not np.intersect1d(train, test).size
        seen.append(True)
        return ridge(x, y, folds)

    monkeypatch.setattr(separability, "_oof_ridge_predict", check)
    x = np.arange(12.0)
    nm.counterfactual_separability_audit(x, x * 0.8, x, nonlinear=False, n_boot=0)
    assert seen


def test_imputation_never_learns_from_a_held_out_column():
    frame = pd.DataFrame(
        {
            "set": ["training"] * 2 + ["testing"] * 2,
            "x": [np.nan, np.nan, 9.0, 9.0],
            "category": [None, None, "held", "held"],
        }
    )
    for strategy in ("train_median", "time_interp"):
        filled = nm.impute_values(frame, strategy=strategy, dropna=False)
        assert filled[["x", "category"]].iloc[:2].isna().all().all()
    frame = pd.DataFrame(
        dict(
            date=pd.date_range("2020", periods=12, freq="h"),
            value=np.arange(12.0),
            x=[np.nan] * 6 + [9.0] * 6,
        )
    )
    with pytest.raises(nm.ConfigError, match="without training observations"):
        nm.cv_score(frame, covariates=["x"], impute="median", n_splits=1)


def test_no_silent_evaluation_on_a_different_subset_or_backend():
    from normet.core.epistemic import extract_diagnostic_signals

    df = pd.DataFrame({"set": "training", "x": np.arange(15), "value": np.arange(15)})
    with pytest.raises(nm.ConfigError, match="testing"):
        nm.compare_models(df, object(), object())
    with pytest.raises(nm.ConfigError, match="testing"):
        nm.permutation_importance(df, object(), covariates=["x"])
    with pytest.raises(nm.ConfigError, match="absent"):
        extract_diagnostic_signals(scm_result={"estimators": {"one": df}}, scm_backend="two")


def test_diagnostics_impute_per_fold_and_report_failed_predictions(monkeypatch):
    from normet.core import separability

    dates = pd.date_range("2020", periods=30, freq="h")
    x = np.arange(30.0)
    norm = pd.DataFrame({"observed": x, "normalised": np.sin(x)}, index=dates)
    met = pd.DataFrame({"ws": x}, index=dates)
    met.iloc[11, 0] = np.nan
    fold_features = separability._fold_features
    seen = []

    def record(matrix, train, test):
        filled, held_out = fold_features(matrix, train, test)
        if 0 in test:
            seen.append(filled[train == 11, 0].item())
        return filled, held_out

    monkeypatch.setattr(separability, "_fold_features", record)
    options = dict(met_cols=["ws"], nonlinear_mrf=False, audit_mediation=False, audit_eiv=False)
    for scale in [1.0, 1000.0]:
        met.iloc[:10, 0] = x[:10] * scale
        result = nm.diagnose_normalisation(norm, met, model=object(), **options)
        assert result.audit_status["separability"] == "unavailable"
        assert result.audit_status["separability_reason"]
    assert seen == [met.ws.iloc[10:].mean()] * 4
    monkeypatch.setattr(separability, "_fold_features", fold_features)
    met.iloc[:10, 0] = np.nan
    norm["factual"] = x * 0.9
    result = nm.diagnose_normalisation(norm, met, **options)
    assert result.counterfactual_diagnostics["n_obs"] == 19


def test_separability_keeps_physical_coordinates_and_rejects_mislabelled_features():
    from normet.world_model import SeparableWorldModel, WorldModelConfig

    x = np.arange(120.0)
    frame = pd.DataFrame(
        {"ws": 3 + np.cos(x / 3), "blh": 100 + 10 * np.sin(x / 4), "value": 12 + np.sin(x)},
        index=pd.date_range("2020", periods=len(x), freq="h"),
    )
    model = SeparableWorldModel(WorldModelConfig(met_interactions=True)).fit(
        frame, "value", ["ws", "blh"]
    )
    drivers = model.audit(frame)["raw_audit"]["value"]["rc_by_feature"]
    assert list(drivers) == ["ws", "blh", "_phys_vent"]
    with pytest.raises(nm.ConfigError, match="met_names"):
        nm.counterfactual_separability_audit(x, x, x, met_names=["a", "b"])
    with pytest.raises(nm.ConfigError, match="training rows"):
        nm.impute_values(
            pd.DataFrame({"set": ["testing"] * 2, "x": [np.nan, 1.0]}), strategy="train_median"
        )


@pytest.mark.filterwarnings("error:Mean of empty slice:RuntimeWarning")
def test_missing_weather_does_not_produce_spurious_gain():
    from normet.world_model import SeparableWorldModel, WorldModelConfig

    frame = pd.DataFrame(
        {"value": 12 + np.sin(np.arange(120.0))},
        index=pd.date_range("2020", periods=120, freq="h"),
    )
    model = SeparableWorldModel(WorldModelConfig()).fit(frame, "value", [])
    audit = model.audit(frame, nonlinear=True)
    assert audit["raw_audit"]["value"]["status"] == "unavailable"
    assert audit["raw_audit"]["value"]["reason"] == "No meteorological features"
    assert np.isnan(audit["separability_gain"]["mean_rc_nonlinear_latent"])


def test_tier2_split_contracts_and_dynamic_dispatch(monkeypatch):
    """Lock dataclass boundaries, operator logger names, and self-dispatch after Tier 2 splits."""
    import dataclasses

    from normet.foundation import (
        ChronosEstimator,
        CounterfactualResult,
        _op_backtest,
        _op_interpret,
        _op_scm_events,
    )
    from normet.foundation import operators as ops
    from normet.world_model import SeparableWorldModel, WorldModelConfig

    # 1. Dataclass boundaries preserved (CounterfactualResult yes, ChronosEstimator no)
    assert dataclasses.is_dataclass(CounterfactualResult)
    assert not dataclasses.is_dataclass(ChronosEstimator)

    # 2. Split operator modules preserve the canonical logger namespace
    for mod in (_op_scm_events, _op_interpret, _op_backtest):
        assert mod.log.name == "normet.foundation.operators"
    for name in ops.__all__:
        assert hasattr(ops, name)

    # 3. ChronosEstimator split helpers dispatch through self (respecting instance overrides)
    est = ChronosEstimator()
    seen_caps: list[bool] = []

    def _fake_caps() -> dict[str, object]:
        seen_caps.append(True)
        return {
            "supported": True,
            "family": "chronos-3",
            "pipeline_class": "StubPipeline",
            "has_aggregation_param": True,
            "has_aggregation_indices_param": True,
            "has_aggregation_head": True,
            "max_native_horizon": 48,
            "supported_aggregations": ("max", "mean"),
            "complete_window_only": True,
            "reason": None,
        }

    monkeypatch.setattr(est, "aggregation_capabilities", _fake_caps)
    caps = est._check_aggregation_support("max", 24)
    assert seen_caps == [True]
    assert caps["max_native_horizon"] == 48

    # 4. SeparableWorldModel split helpers preserve delegates and self-dispatch
    idx = pd.date_range("2020-01-01", periods=120, freq="h")
    x = np.linspace(0.0, 6.0 * np.pi, len(idx))
    df = pd.DataFrame({"ws": 3.0 + np.cos(x), "value": 15.0 + 2.0 * np.sin(x)}, index=idx)
    wm = SeparableWorldModel(WorldModelConfig(met_interactions=False)).fit(df, "value", ["ws"])
    seen_wm: list[str] = []
    orig_names = wm._audit_met_names
    orig_cols = wm._format_norm_cols

    def _spy_names(frame: pd.DataFrame) -> list[str]:
        seen_wm.append("names")
        return orig_names(frame)

    def _spy_cols(*args, **kwargs):
        seen_wm.append("cols")
        return orig_cols(*args, **kwargs)

    monkeypatch.setattr(wm, "_audit_met_names", _spy_names)
    monkeypatch.setattr(wm, "_format_norm_cols", _spy_cols)
    wm.normalise(df, n_samples=4, paired=False, method="exact")
    assert "names" in seen_wm and "cols" in seen_wm
