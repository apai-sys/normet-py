"""The window in Chinese (normet.gui.uilang), offscreen."""

from __future__ import annotations

import os
import re
import subprocess
import sys

import pytest

pytest.importorskip("PySide6")

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def test_every_translation_keeps_its_templates_marks():
    from normet.gui import ui_zh

    for en, tr in ui_zh.TEXTS.items():
        assert sorted(re.findall(r"\{[ns]\d+\}", en)) == sorted(re.findall(r"\{[ns]\d+\}", tr)), en


def test_the_window_in_chinese():
    """tests/_uilang_smoke.py: labels, combos, a status line, the main window."""
    here = os.path.dirname(os.path.abspath(__file__))
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "NORMET_UI_LANGUAGE": "zh"}
    proc = subprocess.run(
        [sys.executable, os.path.join(here, "_uilang_smoke.py")],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    assert proc.returncode == 0 and "uilang smoke OK" in proc.stdout, (
        proc.returncode,
        proc.stdout[-2000:],
        proc.stderr[-4000:],
    )


def test_a_name_does_not_take_the_facts_after_it():
    """A line of facts joined with " | ": a template's {s} ends at the bar, so each fact is
    translated -- "Backend: {s0}" once took "lightgbm | features: 9 | rows: 5,793" whole,
    and the two facts after it stayed English."""
    from normet.gui import uilang

    line = "Backend: lightgbm   |   features: 9   |   rows: 5,793"
    assert uilang.tr(line, "zh") == "后端：lightgbm | 特征：9 | 行数：5,793"


def test_a_unit_of_one_letter_is_translated():
    """A spin box's " d" after 14, and a window's "14 d": one letter each, which the
    two-letter test for text to translate once let through untranslated."""
    from normet.gui import uilang

    assert uilang.tr(" d", "zh") == " 天" and uilang.tr(" s", "zh") == " 秒"
    assert uilang.tr("365 d", "zh") == "365 天"
    assert uilang.tr("x", "zh") == "x"  # a letter the catalogue has no word for


def test_a_file_dialog_is_titled_in_the_systems_language(monkeypatch):
    """A file dialog is the system's panel, its buttons in the system's language: its
    title too, whichever language the window is in (a Chinese title on English buttons
    was asked against)."""
    from normet.gui import uilang

    monkeypatch.setattr(uilang, "system_language", lambda: "en")
    assert uilang.panel_caption("Open data") == "Open data"
    monkeypatch.setattr(uilang, "system_language", lambda: "zh")
    assert uilang.panel_caption("Open data") == "打开数据"


def test_a_label_head_and_a_text_of_several_lines():
    """As cume's: 'Name:' is the name the catalogue has with the language's colon; a
    text of several lines keeps its lines and their indent; a statistic before a formula
    is translated, one before any other words is not."""
    from normet.gui.uilang import tr

    assert tr("Resolution:", "zh") == "时间分辨率："
    assert tr("Features (predictors)\n  ws", "zh") == "特征（预测变量）\n  ws"
    assert tr("mean $\\mathregular{NO_{2}}$", "zh") == "$\\mathregular{NO_{2}}$ 均值"
    assert tr("mean absolute error", "zh") == "mean absolute error"


def test_dock_toggle_action_keeps_mnemonic_across_language_switches():
    code = """
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLBACKEND", "Agg")
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QDockWidget, QMainWindow, QWidget
from normet.gui import uilang
from normet.gui.main_window import MainWindow

app = QApplication.instance() or QApplication([])
uilang.install(app)
uilang.set_language("en")
win = QMainWindow()
dock = QDockWidget("Assistant", win)
dock.setWidget(QWidget())
win.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
act = dock.toggleViewAction()
act.setText("&Assistant")

main = MainWindow()
try:
    main_act = main.assistant.toggleViewAction()
    assert act.text() == "&Assistant"
    assert main_act.text() == "&Assistant"

    uilang.set_language("zh")
    assert act.text() == "&Assistant"
    assert main_act.text() == "&Assistant"
    assert uilang._orig["QAction.text"](act) == "助手(&A)"
    assert uilang._orig["QAction.text"](main_act) == "助手(&A)"

    uilang.set_language("en")
    assert act.text() == "&Assistant"
    assert main_act.text() == "&Assistant"
    assert uilang._orig["QAction.text"](act) == "&Assistant"
    assert uilang._orig["QAction.text"](main_act) == "&Assistant"
finally:
    main.close()
    win.close()
print("dock mnemonic OK")
import sys
sys.stdout.flush()
# Qt's teardown aborts now and then on the Linux runner (SIGABRT after the check
# has printed): the assertion is about the labels, not about Qt's exit, so the
# process leaves before the crash can change the status.
os._exit(0)
"""
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "NORMET_UI_LANGUAGE": "en"}
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert proc.returncode == 0 and "dock mnemonic OK" in proc.stdout, (
        proc.returncode,
        proc.stdout[-1000:],
        proc.stderr[-2000:],
    )


@pytest.mark.parametrize(
    ("integration", "said_en", "said_zh"),
    [
        (
            {"route": "quadrature", "n_strata": 160, "n_anchors": 24},
            "5,793 timestamps, the weather averaged over 160 strata and 24 anchor rows, 9 resampled variables",
            "5,793 个时间点，天气在 160 个分层和 24 个锚点行上求平均，9 个重采样变量",
        ),
        (
            {"route": "exact"},
            "5,793 timestamps, the weather averaged exactly over every row, 9 resampled variables",
            "5,793 个时间点，天气对每一行精确求平均，9 个重采样变量",
        ),
        (
            {"route": "monte_carlo", "n_samples": 200},
            "5,793 timestamps, 200 Monte-Carlo samples, 9 resampled variables",
            "5,793 个时间点，200 个蒙特卡洛样本，9 个重采样变量",
        ),
        (
            None,  # Chronos and the world model record no route: the panel's count stands
            "5,793 timestamps, 300 Monte-Carlo samples, 9 resampled variables",
            "5,793 个时间点，300 个蒙特卡洛样本，9 个重采样变量",
        ),
    ],
)
def test_the_normalise_tab_says_how_the_weather_was_averaged(integration, said_en, said_zh):
    """The tab once called every run "300 Monte-Carlo samples", the panel's count, though
    the default run averages the weather exactly or by quadrature and draws nothing."""
    import pandas as pd

    from normet.gui import uilang
    from normet.gui._run_analyse import normalise_headline

    result = pd.DataFrame({"normalised": [0.0] * 5793})
    if integration is not None:
        result.attrs["normalise_integration"] = integration
    line = normalise_headline(result, 300, 9)
    assert line == said_en
    assert uilang.tr(line + "   |   mean(normalised − observed) = -0.60", "zh") == (
        said_zh + " | 均值（归一化 − 观测）= -0.60"
    )
