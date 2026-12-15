"""The window offers a Samples box only where its step draws the weather, offscreen.

Under the default method a trained model's normalisation averages the weather exactly
or over strata, and its decompositions and rolling windows do too: a Samples box there
changed nothing, though it read as if raising it bought precision.
"""

from __future__ import annotations

import os

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture
def win(qapp):
    from normet.gui.main_window import MainWindow

    w = MainWindow()
    try:
        yield w
    finally:
        w.close()


def _row_shown(form, widget) -> bool:
    return not form.labelForField(widget).isHidden()


def test_normalise_samples_counts_only_where_the_run_draws(win):
    assert not win.norm_samples.isEnabled()  # auto on the standard engine: no draws
    assert "Not used" in win.norm_samples.toolTip()
    for set_draw, undo in (
        (
            lambda: win.norm_method.setCurrentText("mc"),
            lambda: win.norm_method.setCurrentText("auto"),
        ),
        (
            lambda: win.norm_control_vars.setChecked(True),
            lambda: win.norm_control_vars.setChecked(False),
        ),
        (lambda: win.norm_block_hours.setValue(24), lambda: win.norm_block_hours.setValue(0)),
        (
            lambda: win.norm_engine.setCurrentText("dml"),
            lambda: win.norm_engine.setCurrentText("standard"),
        ),
    ):
        set_draw()
        assert win.norm_samples.isEnabled() and "Not used" not in win.norm_samples.toolTip()
        undo()
        assert not win.norm_samples.isEnabled()
    win.norm_method.setCurrentText("fast")  # the stratified track, still no draws
    assert not win.norm_samples.isEnabled()


def test_decompose_samples_is_shown_only_on_chronos(win):
    from normet.gui import _chronos

    form = win._decom_form
    assert not _row_shown(form, win.decom_samples)
    win.backend_combo.setCurrentText(_chronos.BACKEND)
    assert _row_shown(form, win.decom_samples) and win.norm_samples.isEnabled()
    win.decom_engine.setCurrentText("icn")  # the in-context engine takes no Samples
    assert not _row_shown(form, win.decom_samples)
    win.decom_engine.setCurrentText("standard")
    win.backend_combo.setCurrentText("flaml")
    assert not _row_shown(form, win.decom_samples) and not win.norm_samples.isEnabled()


def test_rolling_and_multiscale_have_no_samples_yet_restore_it(win):
    for spin in (win.roll_samples, win.ms_samples):
        form = spin.parentWidget().layout()
        assert not _row_shown(form, spin)
    # Saved sessions and configs written before still restore the hidden values.
    win.apply_config({"roll_samples": 77, "ms_samples": 44})
    assert win.get_config()["roll_samples"] == 77 and win.get_config()["ms_samples"] == 44


def test_deterministic_steps_are_called_without_samples(win, monkeypatch):
    """The command log shows what the step used: no n_samples where nothing is drawn."""
    calls: list[tuple[str, dict]] = []
    monkeypatch.setattr(win.runner, "submit", lambda name, fn, *a, **kw: calls.append((name, kw)))
    win.load_example()
    win.model = object()
    win.trained_features = ["ws", "wd", "temp"]
    win.df_prep = win.df_raw
    win.results["normalise"] = {"normalised": None}
    win._run_decompose()
    win._run_rolling()
    win._run_multiscale()
    named = {name.split(" ")[0]: kw for name, kw in calls}
    assert set(named) >= {"decompose", "rolling", "multi-scale"}, named
    for kw in named.values():
        assert "n_samples" not in kw
