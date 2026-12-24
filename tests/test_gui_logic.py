"""What a result, a run and a setting are of: the window's state across its steps."""

from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

CALENDAR = ["date_unix", "day_julian", "weekday", "hour"]


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    yield QApplication.instance() or QApplication([])


def _table(n: int = 24 * 60) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=n, freq="h"),
            "NO2": 20 + rng.normal(size=n),
            "O3": 50 + rng.normal(size=n),
            "ws": 3 + rng.random(n),
            "t2m": 10 + rng.normal(size=n),
            "blh": 500 + 100 * rng.random(n),
        }
    )


@pytest.fixture
def win(qapp):
    from normet.gui.main_window import MainWindow

    w = MainWindow()
    w._ingest(_table(), "sample")
    w.target_combo.setCurrentText("NO2")
    yield w
    w.close()


def _trained(w, model=None):
    """The window as a finished training leaves it, without the training."""
    from normet.gui._lists import _fill_checklist

    w.backend_combo.setCurrentText("lightgbm")
    w._pending_features = ["ws", "t2m", "blh"]
    prep = w.df_raw.rename(columns={"NO2": "value"}).assign(set="training")
    prep.loc[prep.index[::4], "set"] = "testing"
    for c in CALENDAR:
        prep[c] = 0.0
    w._submitted = w._controls()
    w.df_prep, w.model = prep, model or object()
    w.trained_features, w._trained_with = ["ws", "t2m", "blh"], dict(w._submitted)
    w._submitted = None
    _fill_checklist(w.norm_vars, [*w.trained_features, *CALENDAR], set(w.trained_features))
    w._sync_enabled()


def _catch(w, monkeypatch, accept=True):
    calls = []
    monkeypatch.setattr(w.runner, "submit", lambda *a, **k: calls.append((a, k)) or accept)
    return calls


# -- the model decides what the steps run on --------------------------------------------


def test_the_steps_follow_the_model_and_not_the_backend_box(win, monkeypatch):
    _trained(win)
    win.backend_combo.setCurrentText("chronos")
    win._sync_enabled()
    assert not win._model_is_chronos() and not win._steps_use_chronos()
    assert win.unc_button.isEnabled() and win.cv_button.isEnabled()
    assert win._chronos_norm_box.isHidden()
    calls = _catch(win, monkeypatch)
    win._run_normalise()
    assert calls and calls[0][0][0] == "normalise"  # not a Chronos de-weathering of a tree model

    win.model = SimpleNamespace(context_length=512)
    win.backend_combo.setCurrentText("lightgbm")
    win._sync_enabled()
    assert win._steps_use_chronos() and not win.unc_button.isEnabled()


def test_the_cv_scores_the_model_that_was_trained(win, monkeypatch):
    _trained(win)
    win.seed_spin.setValue(99)  # changed since the training
    win.backend_combo.setCurrentText("flaml")
    calls = _catch(win, monkeypatch)
    win._run_cv()
    kwargs = calls[0][1]
    assert set(CALENDAR) <= set(kwargs["covariates"])
    assert kwargs["backend"] == "lightgbm"
    assert kwargs["seed"] == win._trained_with["seed"] != 99


def test_the_cv_names_the_split_it_is_compared_with():
    from normet.gui._run_train import cv_verdict

    folds = pd.DataFrame({"fold": [1, 2], "R2": [0.4, 0.5], "RMSE": [1.0, 1.0], "n": [10, 10]})
    (_, said), _ = cv_verdict(folds, 0.9, "month_ts")
    assert "monthly-block split" in said and "random" not in said


# -- a result is read with what it was asked for ----------------------------------------


def test_a_new_model_forgets_the_results_of_the_one_before(win):
    _trained(win)
    win.results["normalise"] = pd.DataFrame({"normalised": [1.0]})
    win._multiscale_raw, win._trend_raw, win._holdout_r2 = object(), object(), 0.9
    win.tab_norm.show_message("the normalisation before")
    win._clear_results()
    assert not win.results and win._holdout_r2 is None
    assert win._multiscale_raw is None and win._trend_raw is None
    from PySide6.QtWidgets import QLabel

    assert "the normalisation before" not in [
        lbl.text() for lbl in win.tab_norm.findChildren(QLabel)
    ]


def test_a_refused_task_leaves_the_pending_state_alone(win, monkeypatch):
    _trained(win)
    win._pending_features = ["ws"]
    _catch(win, monkeypatch, accept=False)
    win._run_train()
    assert win._pending_features == ["ws"]


def test_a_result_is_named_after_the_target_it_was_trained_on(win):
    from normet.viz import style as S

    _trained(win)
    win.target_combo.setCurrentText("O3")  # looked at since; the model is still NO2's
    idx = pd.date_range("2024-01-01", periods=48, freq="h", name="date")
    win._normalise_done(
        pd.DataFrame({"observed": np.ones(48) * 2, "normalised": np.ones(48)}, index=idx)
    )
    axes = win.tab_norm.canvas.figure.axes
    words = " ".join(t for ax in axes for t in (ax.get_title(), ax.get_ylabel()))
    assert S.formula("NO2") in words and S.formula("O3") not in words


def test_the_log_holds_the_last_engine_only(win):
    from normet.gui._run_analyse import dml_normalise_frame

    _trained(win)
    win._ran = {"build_model": {}, "normalise": {}, "decompose": {}}
    commit = win._record_task(
        dml_normalise_frame, (win.df_prep,), {"covariates": ["ws"], "variables_resample": ["ws"]}
    )
    commit()
    assert set(win._ran) == {"build_model", "decompose", "dml_normalise_frame"}


def test_the_multiscale_bands_take_only_the_same_normalisation(win, monkeypatch):
    _trained(win)
    win.results["normalise"] = pd.DataFrame({"normalised": [1.0, 2.0]})
    win._normalised_with = {
        "norm_engine": "standard",
        "norm_vars": list(win._selected_norm_vars()),
    }
    calls = _catch(win, monkeypatch)
    win._run_multiscale()
    assert calls[-1][1]["y_inf"] is not None
    win._normalised_with["norm_engine"] = "dml"
    win._run_multiscale()
    assert calls[-1][1]["y_inf"] is None  # made again, by the standard engine


# -- trends -----------------------------------------------------------------------------


def test_monthly_means_keep_their_place_in_the_year():
    from normet.gui._trend import prepared_series

    idx = pd.date_range("2020-01-01", "2023-12-31 23:00", freq="h", name="date")
    values = pd.Series(np.asarray(idx.month, dtype=float), index=idx)
    values["2021-03"] = np.nan  # a month without data
    values["2022-06-04":"2022-06-30"] = np.nan  # and one with three days of it
    monthly, note = prepared_series(values.to_frame("observed"), "observed", "monthly")
    assert len(monthly) == 48  # none dropped: position i is month i of the grid
    assert np.isnan(monthly["2021-03"].iloc[0]) and np.isnan(monthly["2022-06"].iloc[0])
    kept = monthly.dropna()
    assert (kept == kept.index.month).all()
    assert note.startswith("1 month(s)")


def test_a_monthly_trend_takes_a_yearly_cycle(win, monkeypatch):
    _trained(win)
    idx = pd.date_range("2018-01-01", "2023-12-31 23:00", freq="h", name="date")
    hourly = np.sin(np.arange(len(idx)))
    win.df_prep = pd.DataFrame({"date": idx, "value": hourly})
    win.results["normalise"] = pd.DataFrame({"observed": hourly, "normalised": hourly}, index=idx)
    win.trend_series.setCurrentText("observed target")
    win.tre_seasonal.setCurrentText("auto")
    calls = _catch(win, monkeypatch)
    win.tre_aggregate.setCurrentText("none")
    win._run_trend()
    win.tre_aggregate.setCurrentText("monthly")
    win._run_trend()
    assert [kw["seasonal_period"] for _a, kw in calls] == [24, 12]
    # A 24-step cycle of monthly means is two years: said, not run.
    win.tre_seasonal.setCurrentText("24")
    win._run_trend()
    assert len(calls) == 2


# -- the table --------------------------------------------------------------------------


def test_an_added_column_keeps_the_rows_left_out(win):
    from normet.gui import commandlog

    win._set_exclusions(["2024-01-02 .. 2024-01-04"])
    kept, whole = len(win.df_raw), len(win.df_loaded)
    assert kept < whole
    win._derive(
        win.df_raw.assign(ws_cal=win.df_raw["ws"] * 2),
        commandlog.derive("Calibrate", "calibrate_met_errors", [], exclude_lines=win.exclusions),
        "calibrated ws_cal",
    )
    assert len(win.df_loaded) == whole and len(win.df_raw) == kept
    assert win.exclusions and win.target_combo.currentText() == "NO2"
    assert win.df_loaded["ws_cal"].isna().sum() == whole - kept
    assert np.allclose(win.df_raw["ws_cal"], win.df_raw["ws"] * 2)


def test_a_session_keeps_the_engine_settings(win, qapp):
    from normet.gui.main_window import MainWindow

    win.norm_engine.setCurrentText("path_conditional")
    win.path_k_spin.setValue(7)
    win.norm_block_mode.setCurrentText("markov")
    win.norm_block_hours.setValue(24)
    config = win.get_config()
    other = MainWindow()
    try:
        other._ingest(_table(), "sample")
        other.apply_config(config)
        assert other.norm_engine.currentText() == "path_conditional"
        assert other.path_k_spin.value() == 7
        assert other.norm_block_mode.currentText() == "markov"
        assert other.norm_block_hours.value() == 24
    finally:
        other.close()


def test_the_methods_speak_of_the_engines_without_a_model():
    from normet.gui.methods import methods_paragraph

    info = {"version": "1", "rows": 10, "target": "NO2", "start": "a", "end": "b"}
    tracer = {"normalise_tracer_frame": {"args": [None, "NO2", "CO"], "bg_mode": "quantile"}}
    assert "conservative tracer CO" in methods_paragraph({**info, "ran": tracer}, "en")
    assert "CO" in methods_paragraph({**info, "ran": tracer}, "zh")
    simex = {"simex_deweather_frame": {"args": [None, "NO2", ["ws", "blh"], "blh", 0.35]}}
    assert "standard deviation 0.35" in methods_paragraph({**info, "ran": simex}, "en")
    tuned = {"load_estimator": {"args": [None, "NO2", None, ["ws"]]}, "finetune": {}}
    said = methods_paragraph({**info, "ran": tuned}, "en")
    assert "fine-tuned on this record" in said and "zero-shot" not in said


# -- the studios ------------------------------------------------------------------------


@pytest.fixture
def scm(qapp):
    from normet.gui.scm_window import SCMWindow

    w = SCMWindow()
    w.load_example()
    yield w
    w.close()


def test_an_inference_reads_the_fit_it_is_of(scm, monkeypatch):
    calls = []
    monkeypatch.setattr(scm.runner, "submit", lambda *a, **k: calls.append(a) or True)
    scm._run_fit()
    first = scm._last_design
    dates = pd.date_range("2013-01-06", periods=200, freq="W")
    path = pd.DataFrame({"observed": 10.0, "synthetic": 9.0, "effect": 1.0}, index=dates)
    scm._fit_done(({"synthetic": path, "weights": None}, None))
    fitted = scm.treated_combo.currentText()
    scm.treated_combo.setCurrentIndex(scm.treated_combo.currentIndex() + 1)
    scm._run_placebo_space()  # another unit's; the fit on the tab is still the first
    assert scm._last_design is not first
    assert scm._fit_or_none() is first and first["treated_unit"] == fitted


def test_an_inference_refits_with_what_the_backend_needs(scm):
    scm.backend_combo.setCurrentText("transport")
    assert scm._infer_kwargs()["spillover_exposure"] == scm.spillover_combo.currentText()
    scm.backend_combo.setCurrentText("deweathered")
    kwargs = scm._infer_kwargs()
    assert kwargs["covariates"] == scm._scm_covariates() and "deweather_method" in kwargs


def test_the_inference_buttons_get_their_own_words_back(scm):
    before = scm.unc_btn.toolTip()
    scm.backend_combo.setCurrentText("bayesian")
    assert "bayesian" in scm.unc_btn.toolTip()
    scm.backend_combo.setCurrentText("ascm")
    assert scm.unc_btn.toolTip() == before


def test_leave_one_out_refits_the_backend_or_says_what_stands_in(scm, monkeypatch):
    calls = []
    monkeypatch.setattr(scm.runner, "submit", lambda *a, **k: calls.append(a) or True)
    scm.backend_combo.setCurrentText("sdid")
    scm._run_loo()
    assert scm._last_design["loo_backend"] == "sdid"
    scm.backend_combo.setCurrentText("transport")
    scm._run_loo()
    assert (scm._last_design["loo_backend"], scm._last_design["loo_asked"]) == ("ascm", "transport")


def test_the_network_never_fits_on_the_value_itself(qapp):
    from normet.gui._session import _set_checked
    from normet.gui.network_window import NetworkWindow

    w = NetworkWindow()
    try:
        df = pd.concat([_table(48).assign(site=s) for s in ("A", "B")], ignore_index=True)
        w._ingest(df, "two sites")
        w.value_col.setCurrentText("NO2")
        _set_checked(w.met_list, ["NO2"])
        assert w._met_columns() == [] and not w.run_btn.isEnabled()
        _set_checked(w.met_list, ["NO2", "ws"])
        assert w._met_columns() == ["ws"] and w.run_btn.isEnabled()
    finally:
        w.close()
