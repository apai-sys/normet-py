"""GUI extras added across the improvement rounds, offscreen: table sorting and copy-row,
window/panel-state persistence, the run-history clear confirmation, the task-finished
notification, and keyboard activation of step lights and chat tools."""

import os

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


# ---------------------------------------------------------------- tables
def test_formal_shapley_preset_sets_the_protocol(qapp):
    from normet.gui.main_window import MainWindow

    win = MainWindow()
    try:
        win.load_example()
        win._formal_shapley_preset()
        assert win.decom_method.currentText() == "meteorology"
        assert win.decom_attribution.currentText() == "shapley"
        # A trained model's coalitions average the weather deterministically: the
        # preset no longer sets the draws its normalisations never took.
        assert win.decom_samples.value() == 300
        assert win.decom_groups.text() == ""
        assert set(win._selected_features()) == set(win.FORMAL_SHAPLEY_VARS)
        status = win.statusBar().currentMessage()
        assert "256 coalitions" in status and "10 draws" not in status
        assert "deterministically" in status
    finally:
        win.close()


def test_model_config_reads_the_run_backends_own_budget(qapp):
    """The uncertainty tab's backend may not be the panel's: its budget is the one
    kept for that backend, not the spin box showing the other one's."""
    from normet.gui.main_window import MainWindow

    win = MainWindow()
    try:
        win.backend_combo.setCurrentText("flaml")
        win.budget_spin.setValue(90)
        win._budget_values["lightgbm"] = 33
        assert win._model_config("lightgbm")["n_trials"] == 33
        win.backend_combo.setCurrentText("lightgbm")
        assert win._model_config("flaml")["max_iter"] == 90
        assert win._model_config("lightgbm")["n_trials"] == 33
    finally:
        win.close()


def test_flaml_clock_scales_with_trials_and_rows():
    """The task clock wants seconds; the panel bounds the search by trials.

    The estimate only steers the "~… left" reading (FLAML reports no progress
    of its own), so the pinned property is the shape: more trials and a
    longer record both take longer, and it never returns zero.
    """
    from normet.gui._run_train import flaml_search_seconds

    assert flaml_search_seconds(30, 1_440) == pytest.approx(13.5, abs=0.5)
    assert flaml_search_seconds(60, 1_440) > flaml_search_seconds(30, 1_440)
    assert flaml_search_seconds(30, 50_000) > flaml_search_seconds(30, 1_440)
    assert flaml_search_seconds(0, 0) >= 1.0


def test_fill_sortable_orders_numbers_and_keeps_none_last(qapp):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QTableWidget

    from normet.gui._widgets import copy_table_rows, fill_sortable

    tbl = QTableWidget(0, 2)
    fill_sortable(
        tbl,
        ["a", "b"],
        [
            ["9", "x"],
            ["10", "y"],
            ["", "z"],
        ],
    )
    assert tbl.isSortingEnabled()
    tbl.sortByColumn(0, Qt.SortOrder.AscendingOrder)
    assert tbl.item(0, 0).text() == "9"
    assert tbl.item(1, 0).text() == "10"
    assert tbl.item(2, 0).text() == ""  # no key sorts last
    copy_table_rows(tbl, [0])
    assert qapp.clipboard().text() == "9\tx"


# ---------------------------------------------------------------- window state
def test_panel_page_and_result_tab_are_remembered(qapp, tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings

    from normet.gui import _settings
    from normet.gui import main_window as mw
    from normet.gui.main_window import MainWindow

    ini = str(tmp_path / "normet-gui.ini")
    monkeypatch.setattr(_settings, "config_dir", lambda: str(tmp_path))
    monkeypatch.setattr(mw, "QSettings", lambda *a: QSettings(ini, QSettings.Format.IniFormat))
    win = MainWindow()
    win.show_panel_page("Decompose")
    win.tabs.setCurrentIndex(3)
    win.close()
    s = QSettings(ini, QSettings.Format.IniFormat)
    assert s.value("panel_page") == "Decompose"
    assert s.value("result_tab") is not None
    win.deleteLater()


# ---------------------------------------------------------------- run history
def test_clear_history_asks_first(qapp, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from normet.gui import _settings
    from normet.gui._session import SessionMixin

    monkeypatch.setattr(_settings, "config_dir", lambda: str(tmp_path))
    _settings.append_history(
        {
            "time": "2026-01-01 00:00",
            "task": "train",
            "target": "pm25",
            "backend": "flaml",
            "rows": 10,
            "detail": "",
        }
    )
    assert _settings.read_history()

    class _Dlg:
        def accept(self):
            pass

    dlg = _Dlg()
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.No)
    SessionMixin._clear_history(None, dlg)  # declined: kept
    assert _settings.read_history()
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    SessionMixin._clear_history(None, dlg)  # confirmed: cleared
    assert not _settings.read_history()


# ---------------------------------------------------------------- task notify
def test_notify_done_is_silent_offscreen(qapp, tmp_path, monkeypatch):
    from normet.gui import _settings
    from normet.gui.main_window import MainWindow

    monkeypatch.setattr(_settings, "config_dir", lambda: str(tmp_path))
    win = MainWindow()
    win.runner.task_name = "train (flaml)"
    win._notify_done()  # offscreen: no beep, no crash
    win.deleteLater()


# ---------------------------------------------------------------- keyboard
def test_step_light_opens_its_page_from_the_keyboard(qapp, tmp_path, monkeypatch):
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent

    from normet.gui import _settings
    from normet.gui.main_window import MainWindow

    monkeypatch.setattr(_settings, "config_dir", lambda: str(tmp_path))
    win = MainWindow()
    win.show()
    light = win._step_lights["trend"]
    ev = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier)
    assert win.eventFilter(light, ev)  # consumed
    assert win.panel_stack.currentIndex() >= 0
    win.deleteLater()


def test_chat_tool_toggles_from_the_keyboard(qapp):
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent

    from normet.gui.chatview import Look, _Tool

    k = Look(1.0)
    tool = _Tool("test_call()", k)
    tool.finish("some result text", False)
    tool.keyPressEvent(
        QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier)
    )
    assert tool.opened
    tool.keyPressEvent(
        QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier)
    )
    assert not tool.opened
    # an errored tool never opens
    bad = _Tool("bad_call()", k)
    bad.finish("error text", True)
    bad.keyPressEvent(
        QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier)
    )
    assert not bad.opened


def test_add_met_features_ingests_the_enriched_table(qapp, monkeypatch):
    from PySide6.QtWidgets import QDialog

    from normet.gui.main_window import MainWindow

    win = MainWindow()
    try:
        win.load_example()
        n0 = win.df_raw.shape[1]
        monkeypatch.setattr(QDialog, "exec", lambda self: QDialog.DialogCode.Accepted)
        win.add_met_features()
        assert win.df_raw.shape[1] > n0
        assert {"u_wind", "v_wind", "ventilation_coef", "vpd"} <= set(win.df_raw.columns)
        assert "physics features" in win.file_label.text()
    finally:
        win.close()


def test_chem_combo_offers_an_explicit_no_column(qapp):
    """NO is optional; without "(none)" the combo silently read PM2.5 as NO."""
    from normet.gui.main_window import MainWindow

    win = MainWindow()
    try:
        win._refresh_chem_columns(["O3", "NO2", "PM2.5"])
        items = [win.ox_no_combo.itemText(i) for i in range(win.ox_no_combo.count())]
        assert items[0] == "(none)"
        assert win.ox_no_combo.currentText() == "(none)"
        win._refresh_chem_columns(["O3", "NO2", "NO", "PM2.5"])
        assert win.ox_no_combo.currentText() == "NO"
    finally:
        win.close()
