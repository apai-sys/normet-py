"""File -> Methods Paragraph: written from what ran, in the window's language."""

from __future__ import annotations

import os

import pytest

from normet.gui.methods import methods_paragraph

INFO = {
    "version": "1.0.0",
    "rows": 5793,
    "start": "2020-01-01",
    "end": "2020-08-31",
    "step": "hourly",
    "step_zh": "逐时",
    "target": "NO2",
    "test": {"r2": 0.883, "rmse": 8.655, "n": 1448},
    "ran": {
        "build_model": {
            "backend": "flaml",
            "covariates": ["ws", "wd", "temp", "date_unix", "day_julian", "weekday", "hour"],
            "split_method": "random",
            "train_fraction": 0.75,
            "model_config": {"time_budget": 30, "estimator_list": ["lgbm"]},
            "seed": 7654321,
            "args": [None, "NO2"],
        },
        "normalise": {
            "variables_resample": ["ws", "wd", "temp"],
            "n_samples": 300,
            "return_quantiles": [0.05, 0.25, 0.75, 0.95],
            "args": [None, None],
        },
        "decompose": {
            "method": "meteorology",
            "n_samples": 100,
            "groups": {"wind": ["ws", "wd"], "thermo": ["temp"]},
            "args": [None, None],
        },
    },
}


def test_nothing_is_said_before_a_model():
    assert methods_paragraph({"ran": {}}) is None


def test_the_paragraph_says_what_ran_in_its_own_numbers():
    text = methods_paragraph(INFO, "en")
    assert "5,793 hourly observations of NO2, from 2020-01-01 to 2020-08-31" in text
    assert "FLAML (Wang et al., 2021) over lgbm within 30 s" in text
    assert "3 meteorological predictors (ws, wd and temp)" in text
    assert "75% of the rows, drawn at random (seed 7654321)" in text
    assert "R² = 0.88 and RMSE = 8.65 (n = 1,448)" in text
    assert "mean of 300 predictions" in text and "percentiles" in text
    assert "Shapley values among groups: wind (ws and wd) and thermo (temp)" in text
    assert "rolling" not in text.lower()  # not run, not said
    refs = text.split("References")[1]
    assert "FLAML" in refs and "Grange" in refs and "LightGBM" not in refs


def test_the_paragraph_in_chinese():
    text = methods_paragraph(INFO, "zh")
    assert "5,793 个逐时观测值" in text and "FLAML（Wang 等，2021）" in text
    assert "R² = 0.88" in text and "Shapley 值归因" in text and "参考文献" in text


@pytest.mark.parametrize(
    ("calendar", "said_en", "said_zh"),
    [
        (
            ["hour", "weekday", "day_julian", "date_unix"],
            "temp) and the calendar (trend, day of year, weekday and hour). 75%",
            "和日历变量（趋势、年内日序、星期、小时）为预测变量，",
        ),
        (
            ["hour", "date_unix"],
            "temp) and the calendar (trend and hour). 75%",
            "和日历变量（趋势、小时）为预测变量，",
        ),
        (
            [],
            "temp), with no calendar predictors. 75%",
            "为预测变量（不含日历变量），",
        ),
    ],
)
def test_the_paragraph_claims_only_the_calendar_the_model_saw(calendar, said_en, said_zh):
    call = {**INFO["ran"]["build_model"], "covariates": ["ws", "wd", "temp", *calendar]}
    info = {**INFO, "ran": {"build_model": call}}
    assert said_en in methods_paragraph(info, "en")
    assert said_zh in methods_paragraph(info, "zh")


@pytest.fixture(scope="module")
def qapp():
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


def test_the_window_keeps_what_ran(qapp):
    import normet as nm
    from normet.gui.main_window import MainWindow

    w = MainWindow()
    try:
        w.show_methods_paragraph()
        assert w.notices.get("need-model") is not None  # nothing ran yet
        w.load_example()
        target, feats = w.target_combo.currentText(), w._selected_features()
        kwargs = dict(
            backend="lightgbm",
            covariates=feats + ["date_unix", "day_julian", "weekday", "hour"],
            model_config={"n_trials": 2},
            split_method="random",
            train_fraction=0.75,
            seed=1,
        )
        commit = w._record_task(nm.build_model, (w.df_raw, target), kwargs)
        result = nm.build_model(w.df_raw, target, **kwargs)
        commit()
        w._pending_features = feats
        w._train_done(result)
        assert w._ran["build_model"]["model_config"] == {"n_trials": 2}
        assert w._ran["build_model"]["args"][0] is None  # the table is not kept
        text = methods_paragraph(w.methods_info(), "en")
        assert "random search of 2 trials" in text and "R² =" in text
        w.show_methods_paragraph()
        assert (
            "LightGBM"
            in w._methods_dialog.findChild(
                __import__("PySide6.QtWidgets").QtWidgets.QPlainTextEdit
            ).toPlainText()
        )
        w._methods_dialog.close()
    finally:
        w.close()


def test_the_manual_in_the_window_language_and_the_shortcuts(qapp, monkeypatch):
    from normet.gui import manual
    from normet.gui.main_window import MainWindow

    assert manual.manual_name("zh") == "normet_manual_zh.pdf"
    assert manual.manual_name("en") == "normet_manual.pdf"
    local = manual.manual_location("zh")
    assert local.isLocalFile() and local.toLocalFile().endswith("normet_manual_zh.pdf")
    monkeypatch.setattr(manual, "manual_path", lambda lang: None)
    assert manual.manual_location("en").toString().startswith("https://github.com/")

    w = MainWindow()
    try:
        w.show_shortcuts()
        from PySide6.QtWidgets import QTableWidget

        table = w._shortcuts_dialog.findChild(QTableWidget)
        commands = {table.item(i, 1).text() for i in range(table.rowCount())}
        assert {"Open Data…", "Save Results…", "User Manual", "Command Palette…"} <= commands
        w._shortcuts_dialog.close()
    finally:
        w.close()


def test_about_shows_the_app_icon_and_version(qapp):
    import os

    from PySide6.QtWidgets import QLabel

    import normet
    from normet.gui._widgets import app_icon_path
    from normet.gui.main_window import MainWindow

    assert os.path.isfile(app_icon_path())  # shipped in the package
    w = MainWindow()
    try:
        w._about()
        labels = w._about_dialog.findChildren(QLabel)
        assert any(lbl.pixmap() is not None and not lbl.pixmap().isNull() for lbl in labels)
        assert f"Version {normet.__version__}" in [lbl.text() for lbl in labels]
        w._about_dialog.close()
    finally:
        w.close()


@pytest.mark.parametrize(
    ("freq", "periods", "expected_en", "expected_zh"),
    [
        ("30min", 10, "half-hourly", "半小时"),
        ("h", 10, "hourly", "逐时"),
        ("3h", 10, "3-hourly", "每 3 小时"),
        ("6h", 10, "6-hourly", "每 6 小时"),
        ("12h", 10, "12-hourly", "每 12 小时"),
        ("D", 10, "daily", "逐日"),
        ("W", 10, "weekly", "逐周"),
        ("MS", 12, "monthly", "逐月"),
        ("YS", 5, "annual", "逐年"),
        ("5min", 10, "5-minute", "每 5 分钟"),
    ],
)
def test_methods_info_reports_accurate_time_step(qapp, freq, periods, expected_en, expected_zh):
    import pandas as pd

    from normet.gui.main_window import MainWindow

    w = MainWindow()
    try:
        w.df_raw = pd.DataFrame(
            {"date": pd.date_range("2020-01-01", periods=periods, freq=freq), "NO2": 1.0}
        )
        w._ran["build_model"] = {"backend": "flaml", "covariates": ["ws"], "args": [None, "NO2"]}
        info = w.methods_info()
        assert info["step"] == expected_en
        assert info["step_zh"] == expected_zh
        para = methods_paragraph(info, "en")
        assert f"{periods} {expected_en} observations" in para
        assert "  observations" not in para
        para_zh = methods_paragraph(info, "zh")
        assert f"{periods} 个{expected_zh}观测值" in para_zh
    finally:
        w.close()


@pytest.mark.parametrize(
    ("key", "call", "needle_en", "needle_zh"),
    [
        (
            "world_model_frame",
            {"args": [None, "NO2", ["ws", "blh"]], "n_samples": 300, "seed": 1},
            "separable latent world model",
            "潜空间世界模型",
        ),
        (
            "normalise_ox_frame",
            {"args": [None], "n_samples": 300, "seed": 1},
            "conserved Ox–NOx",
            "守恒 Ox–NOx",
        ),
        (
            "normalise_regime_frame",
            {"args": [None, "O3", ["NOx", "CO"]], "n_samples": 100, "seed": 1},
            "regime-conditioned",
            "体制条件化",
        ),
        (
            "dml_normalise_frame",
            {"args": [None], "n_samples": 300, "cutoff_days": 30.0, "n_splits": 5},
            "Double-ML",
            "Double-ML",
        ),
    ],
)
def test_the_paragraph_names_the_deweathering_engine(key, call, needle_en, needle_zh):
    """A run made by an engine task is described, not left out."""
    info = {**INFO, "ran": {"build_model": INFO["ran"]["build_model"], key: call}}
    assert needle_en in methods_paragraph(info, "en")
    assert needle_zh in methods_paragraph(info, "zh")


@pytest.mark.parametrize("key", ["normalise", "dml_normalise_frame"])
def test_the_paragraph_says_when_another_dataset_was_resampled(key):
    step = {
        "n_samples": 50,
        "variables_resample": ["ws", "wd"],
        "resample_rows": 8760,
        "resample_start": "2019-01-01",
        "resample_end": "2019-12-31",
    }
    info = {**INFO, "ran": {"build_model": INFO["ran"]["build_model"], key: step}}
    en, zh = methods_paragraph(info, "en"), methods_paragraph(info, "zh")
    assert "a separate dataset of 8,760 rows, 2019-01-01 to 2019-12-31" in en
    assert "from the record itself" not in en
    assert "另一份数据集（8,760 行，2019-01-01 至 2019-12-31）" in zh
    assert "None" not in en and "None" not in zh

    # A dataset without dates has no span to name.
    undated = {k: v for k, v in step.items() if k not in ("resample_start", "resample_end")}
    info = {**INFO, "ran": {"build_model": INFO["ran"]["build_model"], key: undated}}
    assert "a separate dataset of 8,760 rows" in methods_paragraph(info, "en")
    assert "（8,760 行）" in methods_paragraph(info, "zh")


def test_a_fold_by_fold_model_claims_no_held_out_rows():
    build = {**INFO["ran"]["build_model"], "out_of_fold": True}
    info = {
        **INFO,
        "test": {},
        "ran": {"build_model": build, "dml_normalise_frame": {"n_samples": 50}},
    }
    en, zh = methods_paragraph(info, "en"), methods_paragraph(info, "zh")
    assert "fitted fold by fold" in en and "held out" not in en
    assert "模型逐折拟合" in zh and "留作检验" not in zh
    # Neither named, so the engine's defaults are what ran.
    assert "cutoff 30.0 d" in en and "each of 5 contiguous blocks" in en


def test_the_paragraph_names_the_decomposition_engine():
    base = {"build_model": INFO["ran"]["build_model"]}
    icn = methods_paragraph(
        {
            **INFO,
            "ran": {
                **base,
                "icn_decompose_frame": {"args": [None, None], "met_features": ["ws", "blh"]},
            },
        },
        "en",
    )
    assert "in-context group-Shapley" in icn
    zh = methods_paragraph(
        {
            **INFO,
            "ran": {
                **base,
                "icn_decompose_frame": {"args": [None, None], "met_features": ["ws", "blh"]},
            },
        },
        "zh",
    )
    assert "上下文内分组 Shapley" in zh
    inter = methods_paragraph(
        {
            **INFO,
            "ran": {**base, "shapley_interactions_frame": {"args": [None, None]}},
        },
        "en",
    )
    assert "pairwise Shapley interactions" in inter
