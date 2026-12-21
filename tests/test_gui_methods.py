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
    # The call named no method, so the weather was integrated, not sampled.
    assert "averaged over the weather" in text and "split into 160 strata" in text
    assert "300 predictions" not in text and "percentiles" in text
    assert "Shapley values among groups: wind (ws and wd) and thermo (temp)" in text
    assert "rolling" not in text.lower()  # not run, not said
    refs = text.split("References")[1]
    assert "FLAML" in refs and "Grange" in refs and "LightGBM" not in refs


def _normalised(**call):
    ran = dict(INFO["ran"])
    ran["normalise"] = {**ran["normalise"], **call}
    return {**INFO, "ran": ran}


@pytest.mark.parametrize(
    "call", [{"method": "mc"}, {"memory_save": True}, {"sampling": "balanced"}]
)
def test_a_sampled_normalisation_says_its_draws(call):
    text = methods_paragraph(_normalised(**call), "en")
    assert "mean of 300 predictions" in text and "strata" not in text
    assert "300 次预测的平均" in methods_paragraph(_normalised(**call), "zh")


def test_a_named_fast_track_stays_fast_beside_a_sampling_option():
    text = methods_paragraph(_normalised(method="fast", sampling="balanced", n_strata=40), "en")
    assert "split into 40 strata" in text and "300 predictions" not in text


def test_a_world_model_is_described_as_one():
    ran = {
        "build_model": {**INFO["ran"]["build_model"], "backend": "world_model", "model_config": {}},
        "normalise": INFO["ran"]["normalise"],
    }
    text = methods_paragraph({**INFO, "ran": ran}, "en")
    assert "separable latent world model of NO2" in text and "fitted to all rows" in text
    assert "second fit to 75% of the rows" in text and "R² = 0.88" in text
    assert "64-point quantile quadrature" in text
    for absent in ("FLAML", "LightGBM", "gradient-boosted", "strata", "300"):
        assert absent not in text
    zh = methods_paragraph({**INFO, "ran": ran}, "zh")
    assert "潜空间世界模型" in zh and "64 点分位数求积" in zh and "FLAML" not in zh


@pytest.mark.parametrize(
    ("extra", "said"),
    [
        ({}, "each averaging the weather deterministically"),
        ({"normalise_method": "mc"}, "each of 100 draws"),
    ],
)
def test_an_emission_decomposition_says_whether_it_sampled(extra, said):
    ran = {**INFO["ran"], "decompose": {"method": "emission", "n_samples": 100, **extra}}
    assert said in methods_paragraph({**INFO, "ran": ran}, "en")


@pytest.mark.parametrize(
    ("extra", "said_en", "said_zh"),
    [
        (
            {},
            "each normalisation averaging the weather deterministically, without random draws",
            "每次归一化都确定性地对天气取平均，不做随机抽样",
        ),
        ({"normalise_method": "mc"}, "each normalisation of 100 draws", "每次归一化 100 次抽样"),
        ({"return_uncertainty": True}, "each normalisation of 100 draws", "每次归一化 100 次抽样"),
    ],
)
def test_a_meteorological_decomposition_says_whether_it_sampled(extra, said_en, said_zh):
    # Its normalisations take the exact or the quadrature route unless they draw:
    # the manual's session ran it with Samples 100 and drew nothing.
    ran = {**INFO["ran"], "decompose": {**INFO["ran"]["decompose"], **extra}}
    assert said_en in methods_paragraph({**INFO, "ran": ran}, "en")
    assert said_zh in methods_paragraph({**INFO, "ran": ran}, "zh")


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
        # The run buttons' keys are on the buttons, not on menu actions: the sheet
        # must list them too (the UI audit, 2026-12-07).
        assert any(c.endswith("Run decomposition") for c in commands)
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
        (
            "crossfit_normalise",
            {"n_samples": 300, "n_splits": 4, "embargo": 24},
            "blocked, embargoed out-of-fold",
            "带隔离带的样本外",
        ),
    ],
)
def test_the_paragraph_names_the_deweathering_engine(key, call, needle_en, needle_zh):
    """A run made by an engine task is described, not left out."""
    info = {**INFO, "ran": {"build_model": INFO["ran"]["build_model"], key: call}}
    assert needle_en in methods_paragraph(info, "en")
    assert needle_zh in methods_paragraph(info, "zh")


@pytest.mark.parametrize(
    ("call", "needle_en", "needle_zh"),
    [
        (
            {"args": [None, None, ["ws", "temp"], None, 8], "method": "deweather"},
            "8 Chronos forecasts",
            "8 次对气象重采样后 Chronos",
        ),
        (
            {
                "args": [None, None, ["ws", "temp"], None, 5],
                "method": "icn",
                "estimate": "paired",
            },
            "in-context normalisation",
            "上下文内归一化",
        ),
    ],
)
def test_the_paragraph_describes_chronos_in_its_two_modes(call, needle_en, needle_zh):
    """The zero-shot engine speaks with its own call, in either mode.

    The native app records the checkpoint beside the deweather call (it is
    loaded inside it), as the Qt window records its own load_estimator step.
    """
    info = {
        **INFO,
        "ran": {
            "load_estimator": {"args": [None, "NO2", ["ws", "temp"], ["ws", "temp"], "auto"]},
            "deweather": call,
        },
    }
    text = methods_paragraph(info, "en")
    assert "No model was trained" in text and "used zero-shot" in text
    assert needle_en in text
    assert needle_zh in methods_paragraph(info, "zh")


def test_the_chemistry_engines_speak_without_a_separate_build_model_step():
    """They fit their own models inside the call, so no build_model was recorded."""
    info = {
        "version": "1.0.0",
        "rows": 100,
        "start": "2020-01-01",
        "end": "2020-02-01",
        "step": "hourly",
        "step_zh": "逐时",
        "target": "O3",
        "ran": {
            "normalise_ox_frame": {
                "args": [None, "O3", "NO2", None],
                "covariates": ["ws", "temp"],
                "n_samples": 50,
                "method": "dml",
                "backend": "lightgbm",
            }
        },
    }
    en = methods_paragraph(info, "en")
    assert "LightGBM (Ke et al., 2017) models of the species fold by fold" in en
    assert "2 meteorological predictors (ws and temp)" in en
    assert "conserved Ox–NOx" in en
    zh = methods_paragraph(info, "zh")
    assert "守恒 Ox–NOx" in zh
    assert "气象预测变量 2 个（ws、temp）" in zh

    info["ran"] = {
        "normalise_regime_frame": {
            "args": [None, "O3", ["NOx", "CO"]],
            "covariates": ["ws"],
            "n_samples": 50,
            "method": "dml",
            "backend": "flaml",
        }
    }
    en = methods_paragraph(info, "en")
    assert "FLAML (Wang et al., 2021) models of the species" in en
    assert "regime-conditioned" in en
    assert "NOx and CO" in en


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
    assert "cutoff 30 d" in en and "each of 5 contiguous blocks" in en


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


def test_the_paragraph_says_the_average_was_exact_where_it_was():
    """With a tree model and the Rust extension the fast track averages over every row:
    no strata were used, and the paragraph must not claim them."""
    text = methods_paragraph(_normalised(integration={"route": "exact"}), "en")
    assert "every row of the record itself in turn" in text and "exact" in text
    assert "strata" not in text and "300 predictions" not in text
    zh = methods_paragraph(_normalised(integration={"route": "exact"}), "zh")
    assert "平均是精确的" in zh and "分为" not in zh


def test_the_paragraph_says_the_anchors_the_quadrature_used():
    integ = {"route": "quadrature", "n_strata": 160, "n_anchors": 24}
    text = methods_paragraph(_normalised(integration=integ), "en")
    assert "split into 160 strata" in text and "every row where" not in text
    assert "24 rows, chosen by clustering the rows' responses" in text
    assert "选出 24 行" in methods_paragraph(_normalised(integration=integ), "zh")
    plain = methods_paragraph(_normalised(integration={**integ, "n_anchors": 0}), "en")
    assert "split into 160 strata" in plain and "clustering" not in plain


def test_the_recorded_draws_override_a_guess_from_the_options():
    text = methods_paragraph(
        _normalised(integration={"route": "monte_carlo", "n_samples": 300}), "en"
    )
    assert "mean of 300 predictions" in text and "strata" not in text


def test_the_window_records_how_normalise_averaged(qapp):
    import pandas as pd

    import normet as nm
    from normet.gui.main_window import MainWindow

    w = MainWindow()
    try:
        commit = w._record_task(nm.normalise, (None, None), {"variables_resample": ["ws"]})
        result = pd.DataFrame({"normalised": [1.0]})
        result.attrs["normalise_integration"] = {"route": "exact"}
        commit(result)
        assert w._ran["normalise"]["integration"] == {"route": "exact"}
    finally:
        w.close()


def test_methods_paragraph_preserves_significant_figures():
    small = {
        **INFO,
        "test": {"r2": 0.912, "rmse": 0.004218, "n": 1448},
        "ran": {
            "build_model": {
                **INFO["ran"]["build_model"],
                "train_fraction": 0.725,
                "model_config": {"time_budget": 60.0, "estimator_list": ["lgbm"]},
            },
            "dml_normalise_frame": {"cutoff_days": 30.0, "n_splits": 5, "n_samples": 100},
        },
    }
    text = methods_paragraph(small, "en")
    assert "RMSE = 0.00422" in text and "RMSE = 0.00 " not in text
    assert "72.5% of the rows" in text
    assert "within 60 s" in text
    assert "cutoff 30 d" in text

    large = {**INFO, "test": {"r2": 0.85, "rmse": 1234.56, "n": 1448}}
    assert "RMSE = 1,235" in methods_paragraph(large, "en")

    chronos = {
        **INFO,
        "chronos_pct": 0.03,
        "ran": {"load_estimator": {"args": [None, None, None, ["ws", "temp"]]}},
    }
    assert "by <0.1% of the prediction" in methods_paragraph(chronos, "en")
    assert "偏移预测值的 <0.1%" in methods_paragraph(chronos, "zh")
