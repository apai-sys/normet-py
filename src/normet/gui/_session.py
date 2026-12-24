"""Session config round-trip, run history, methods paragraph, and CSV/HTML export."""

from __future__ import annotations

import datetime
import json
import logging
import os
from typing import Any

import pandas as pd
from PySide6 import QtCore as Qc
from PySide6 import QtWidgets as Qw

from . import _chronos, _settings, commandlog
from ._errors import read_error
from ._lists import _checked_items
from ._widgets import cfg, show_text_dialog, vbox

log = logging.getLogger(__name__)
_STEP_WORDS: dict[int, tuple[str, str]] = {
    1800: ("half-hourly", "半小时"),
    3600: ("hourly", "逐时"),
    10800: ("3-hourly", "每 3 小时"),
    21600: ("6-hourly", "每 6 小时"),
    43200: ("12-hourly", "每 12 小时"),
    86400: ("daily", "逐日"),
    604800: ("weekly", "逐周"),
}
_TASK_WORDS = {
    "load": "Load",
    "train": "Train",
    "normalise": "Normalise",
    "decompose": "Decompose",
    "rolling": "Rolling",
    "multiscale": "Multi-scale",
    "pdp": "PDP",
    "trend": "Trend",
    "events": "Events",
    "uncertainty": "Uncertainty",
}
# Declarative config fields: (json_key, widget_attr, kind, default); tre_segments precedes trend_series.
# A default of None leaves the control as it is when the config has no such key: a column
# choice follows the table, not a constant.
_CONFIG_FIELDS: tuple[tuple[str, str, str, Any], ...] = (
    ("split_method", "split_combo", "combo", "random"),
    ("train_fraction", "train_fraction_spin", "float", 0.75),
    ("lgb_rounds", "lgb_rounds", "int", 400),
    ("lgb_early", "lgb_early", "int", 30),
    ("lgb_cv_folds", "lgb_cv_folds", "int", 5),
    ("seed", "seed_spin", "int", 7_654_321),
    ("train_cores", "train_cores", "int", 0),
    ("ft_steps", "ft_steps", "int", 300),
    ("norm_method", "norm_method", "combo", "auto"),
    ("norm_strata", "norm_strata", "int", 160),
    ("norm_anchors", "norm_anchors", "int", 24),
    ("wm_paired", "wm_paired", "check", False),
    ("norm_cores", "norm_cores", "int", 0),
    ("norm_quantiles", "norm_quantiles", "check", False),
    ("norm_engine", "norm_engine", "combo", "standard"),
    ("norm_control_vars", "norm_control_vars", "check", False),
    ("norm_block_mode", "norm_block_mode", "combo", "independent"),
    ("norm_block_hours", "norm_block_hours", "int", 0),
    ("norm_dml_cutoff", "norm_dml_cutoff", "float", 30.0),
    ("norm_dml_splits", "norm_dml_splits", "int", 5),
    ("ox_o3", "ox_o3_combo", "column", None),
    ("ox_no2", "ox_no2_combo", "column", None),
    ("ox_no", "ox_no_combo", "column", None),
    ("ox_unit", "ox_unit_combo", "combo", "ug_m3"),
    ("regime_precursors", "regime_precursors", "ticks", None),
    ("wm_background", "wm_bg_combo", "combo", "none"),
    ("path_thermal", "path_thermal_vars", "ticks", None),
    ("path_k", "path_k_spin", "int", 0),
    ("path_log", "path_log_chk", "check", True),
    ("path_decouple", "path_decouple_chk", "check", False),
    ("path_heating_base", "path_heating_base_spin", "float", -50.0),
    ("tracer_column", "tracer_col_combo", "column", None),
    ("tracer_background", "tracer_bg_mode", "combo", "quantile"),
    ("simex_var", "simex_var_combo", "column", None),
    ("simex_noise", "simex_noise_spin", "float", 0.35),
    ("simex_mode", "simex_mode_combo", "combo", "multiplicative"),
    ("simex_extrapolant", "simex_extrap_combo", "combo", "quadratic"),
    ("simex_replicates", "simex_nsim_spin", "int", 8),
    ("simex_autocorr", "simex_autocorr_spin", "float", 0.0),
    ("chronos_method", "chronos_norm_method", "combo", "icn"),
    ("chronos_estimate", "chronos_norm_estimate", "combo", "level"),
    ("chronos_pairing", "chronos_norm_pairing", "combo", "auto"),
    ("chronos_point", "chronos_norm_point", "combo", "median"),
    ("chronos_log", "chronos_norm_log", "check", False),
    ("chronos_surprise", "chronos_norm_surprise", "float", 0.0),
    ("chronos_debias", "chronos_norm_debias", "check", False),
    ("cv_folds", "cv_folds_spin", "int", None),
    ("decom_engine", "decom_engine", "combo", "standard"),
    ("decom_interactions", "decom_interactions", "check", False),
    ("events_series", "events_series", "combo", None),
    ("events_method", "events_method", "combo", None),
    ("events_k", "events_k", "float", None),
    ("events_min_len", "events_min_len", "int", None),
    ("decom_method", "decom_method", "combo", "emission"),
    ("decom_samples", "decom_samples", "int", 300),
    ("decom_attribution", "decom_attribution", "combo", "auto"),
    ("decom_groups", "decom_groups", "text", ""),
    ("roll_window", "roll_window", "int", 14),
    ("roll_step", "roll_step", "int", 7),
    ("roll_samples", "roll_samples", "int", 100),
    ("ms_fast", "ms_fast", "int", 14),
    ("ms_meso", "ms_meso", "int", 90),
    ("ms_slow", "ms_slow", "int", 365),
    ("ms_samples", "ms_samples", "int", 100),
    ("tre_segments", "tre_segments", "int", 1),
    ("trend_series", "trend_series", "combo", "emission part (emi_total)"),
    ("tre_seasonal", "tre_seasonal", "combo", "auto"),
    ("tre_n_bootstrap", "tre_n_bootstrap", "int", 1000),
    ("tre_aggregate", "tre_aggregate", "combo", "none"),
    ("tre_bootstrap", "tre_bootstrap", "combo", "moving"),
    ("tre_estimator", "tre_estimator", "combo", "ols"),
    ("tre_block", "tre_block", "int", 0),
    ("trend_after", "trend_after", "check", True),
    ("pdp_grid", "pdp_grid", "int", 50),
    ("unc_samples", "unc_samples", "int", 300),
    ("unc_models", "unc_models", "int", 4),
    ("unc_backend", "unc_backend", "combo", "lightgbm"),
)


def _plain(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return {str(k): _plain(v) for k, v in value.items()} if isinstance(value, dict) else None


def _step_words(step: float) -> tuple[str, str]:
    if (exact := _STEP_WORDS.get(round(step))) is not None:
        return exact
    if 28 * 86400 <= step <= 31 * 86400:
        return ("monthly", "逐月")
    if 365 * 86400 <= step <= 366 * 86400:
        return ("annual", "逐年")
    if step < 3600:
        mins = round(step / 60)
        return (
            (f"{mins}-minute", f"每 {mins} 分钟")
            if mins >= 1 and abs(step - mins * 60) < 1
            else (f"{step:g}-second", f"每 {step:g} 秒")
        )
    return (
        (f"{step / 3600:g}-hourly", f"每 {step / 3600:g} 小时")
        if step < 86400
        else (f"{step / 86400:g}-day", f"每 {step / 86400:g} 天")
    )


def _set_checked(lst: Qw.QListWidget, wanted: set[str]) -> None:
    for i in range(lst.count()):
        it = lst.item(i)
        it.setCheckState(
            Qc.Qt.CheckState.Checked if it.text() in wanted else Qc.Qt.CheckState.Unchecked
        )


_FIT_KEYS = frozenset(
    (
        "target",
        "features",
        "backend",
        "max_iter",
        "lgb_trials",
        "flaml_estimators",
        "split_method",
        "train_fraction",
        "lgb_rounds",
        "lgb_early",
        "lgb_cv_folds",
        "seed",
    )
)
_FIT_STEPS = ("build_model", "load_estimator", "load_saved_session")
_STEP_FAMILIES: tuple[tuple[str, ...], ...] = (
    (
        "normalise",
        "deweather",
        "world_model_frame",
        "normalise_ox_frame",
        "normalise_regime_frame",
        "dml_normalise_frame",
        "normalise_path_frame",
        "normalise_tracer_frame",
        "simex_deweather_frame",
    ),
    ("decompose", "icn_decompose_frame", "shapley_interactions_frame"),
    ("trend_call", "trend_breaks_call"),
)


class SessionMixin(Qw.QMainWindow):
    _TAB_KEYS = {
        0: "data",
        1: "train",
        2: "normalise",
        3: "decompose",
        4: "multiscale",
        5: "trend",
        6: "events",
        7: "uncertainty",
        8: "rolling",
        9: "pdp",
    }

    def _controls(self) -> dict[str, Any]:
        """The panel as it stands, with the model configuration it asks for."""
        return {**self.get_config(), "model_config": self._model_config()}

    def _asked(self) -> dict[str, Any]:
        """What the task now ending was asked for: the panel may have been changed since."""
        return self._submitted if self._submitted is not None else self._controls()

    def _record_task(self, fn: Any, args: Any, kwargs: Any) -> Any:
        normalised = self.results.get("normalise")
        names = [
            (self.df_raw, "df_kept" if self.exclusions else "df"),
            (self.df_loaded, "df"),
            (self.df_prep, "df_prep"),
            (self.model, "model"),
            (self.results.get("decompose"), "decomposition"),
        ]
        if normalised is not None and "normalised" in normalised:
            names.extend(
                [(normalised, "normalised"), (normalised["normalised"], "normalised['normalised']")]
            )
        self._submitted = self._controls()
        entry = commandlog.task(fn, args, kwargs, [(o, n) for o, n in names if o is not None])
        call, step = (
            {**{k: _plain(v) for k, v in kwargs.items()}, "args": [_plain(a) for a in args]},
            getattr(fn, "__name__", ""),
        )

        def commit(result: Any = None) -> None:
            if step in _FIT_STEPS:
                self._ran.clear()
            elif step == "finetune":  # every result before it came from the weights before it
                self._ran = {k: v for k, v in self._ran.items() if k in _FIT_STEPS}
            for family in _STEP_FAMILIES:  # the window holds the last of a family only
                if step in family:
                    for other in family:
                        self._ran.pop(other, None)
            # normalise says how it averaged the weather; the methods paragraph reports it.
            if isinstance(result, pd.DataFrame) and isinstance(
                integ := result.attrs.get("normalise_integration"), dict
            ):
                call["integration"] = dict(integ)
            self._ran[step] = call
            if entry is not None:
                self._log_command(entry)

        return commit

    def methods_info(self) -> dict[str, Any]:
        import numpy as np

        import normet

        info: dict[str, Any] = {"version": normet.__version__, "ran": dict(self._ran)}
        if self.df_raw is not None and "date" in self.df_raw.columns:
            dates = pd.to_datetime(self.df_raw["date"]).dropna().sort_values()
            if len(dates):
                info.update(
                    rows=len(self.df_raw),
                    start=f"{dates.iloc[0]:%Y-%m-%d}",
                    end=f"{dates.iloc[-1]:%Y-%m-%d}",
                    target=self._model_target(),
                )
            if (
                len(dates) >= 2
                and np.isfinite(
                    step := float(
                        np.median(np.diff(dates.to_numpy()).astype("timedelta64[s]").astype(float))
                    )
                )
                and step > 0
            ):
                info["step"], info["step_zh"] = _step_words(step)
        stats = self.results.get("train")
        if (
            stats is not None
            and "set" in stats.columns
            and len(row := stats[stats["set"] == "testing"])
        ):
            r = row.iloc[0]
            info["test"] = {"r2": float(r["R2"]), "rmse": float(r["RMSE"]), "n": int(r["n"])}
        if self.chronos_check is not None:
            info["chronos_pct"] = float(self.chronos_check[0].get("pct_of_prediction", 0.0))
        return info

    def show_methods_paragraph(self) -> None:
        from . import uilang
        from .methods import methods_paragraph

        if (text := methods_paragraph(self.methods_info(), uilang.language())) is None:
            self.notify(
                "Train a model first: the Methods paragraph says what the session ran.",
                key="need-model",
                actions=(("Train model", self._run_train),),
            )
            return
        self._methods_dialog = show_text_dialog(
            self,
            "Methods paragraph",
            "What this session ran, in its own numbers, for a paper's Methods: check it against what you did, and cite normet as its release says.",
            text,
            size=(680, 520),
        )

    def save_script(self) -> None:
        if not len(self.command_log):
            self.notify("Nothing to save yet: open a table and run a step first.", key="nothing")
            return
        if path := Qw.QFileDialog.getSaveFileName(
            self, "Save session as script", "normet_session.py", "Python (*.py)"
        )[0]:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(self.command_log.script())
            log.info("Session script written to %s", path)

    def get_config(self) -> dict[str, Any]:
        backend = self.backend_combo.currentText()
        out: dict[str, Any] = {
            "target": self.target_combo.currentText(),
            "features": _checked_items(self.feature_list),
            "backend": backend,
            "max_iter": self.budget_spin.value()
            if backend == "flaml"
            else self._budget_values.get("flaml", 30),
            "lgb_trials": self.budget_spin.value()
            if backend == "lightgbm"
            else self._budget_values.get("lightgbm", 6),
            "flaml_estimators": self._selected_estimators(),
            "ft_mode": self.ft_mode.currentText(),
            "ft_model": self.ft_model.text(),
            "norm_vars": self._selected_norm_vars(),
            "norm_samples": self.norm_samples.value(),
            "exclude": list(self.exclusions),
        }
        getters = {
            "combo": lambda w: w.currentText(),
            "text": lambda w: w.text(),
            "column": lambda w: w.currentText(),
            "ticks": _checked_items,
            "check": lambda w: w.isChecked(),
            "int": lambda w: w.value(),
            "float": lambda w: w.value(),
        }
        for key, attr, kind, _ in _CONFIG_FIELDS:
            out[key] = getters[kind](getattr(self, attr))
        return out

    def apply_config(self, c: dict[str, Any]) -> None:
        if c.get("target"):
            self.target_combo.setCurrentText(c["target"])
        if feats := set(c.get("features") or []):
            _set_checked(self.feature_list, feats)
        self._budget_values["flaml"] = c.get("max_iter", c.get("time_budget", 30))
        self._budget_values["lightgbm"] = c.get("lgb_trials", 6)
        self.backend_combo.setCurrentText(_chronos.normalize_backend(c.get("backend", "flaml")))
        b = self.backend_combo.currentText()
        self.budget_spin.setValue(self._budget_values.get(b, 30 if b == "flaml" else 6))
        _set_checked(self.estimator_list, set(c.get("flaml_estimators") or ["lgbm"]))
        self.ft_mode.setCurrentText(c.get("ft_mode", self.ft_mode.currentText()))
        self.ft_model.setText(c.get("ft_model", _chronos.finetune_checkpoint()))
        if nvars := set(c.get("norm_vars") or []):
            _set_checked(self.norm_vars, nvars)
        self.norm_samples.setValue(
            c.get("norm_samples", _chronos.DEFAULT_SAMPLES if self._is_chronos() else 300)
        )
        if "exclude" in c:
            self._set_exclusions(list(c.get("exclude") or []))
        setters = {
            "combo": lambda w, v: w.setCurrentText(v),
            "text": lambda w, v: w.setText(v),
            "column": lambda w, v: w.setCurrentText(v) if w.findText(v) >= 0 else None,
            "ticks": lambda w, v: _set_checked(w, set(v)),
            "check": lambda w, v: w.setChecked(v),
            "int": lambda w, v: w.setValue(int(v)),
            "float": lambda w, v: w.setValue(v),
        }
        for key, attr, kind, default in _CONFIG_FIELDS:
            if (value := c.get(key, default)) is not None:
                setters[kind](getattr(self, attr), value)

    def save_config(self) -> None:
        if path := Qw.QFileDialog.getSaveFileName(
            self, "Save config", "normet_config.json", "JSON (*.json)"
        )[0]:
            with open(path, "w") as f:
                json.dump(self.get_config(), f, indent=2)
            self.statusBar().showMessage(f"Saved {os.path.basename(path)}")

    def load_config(self) -> None:
        if not (
            path := Qw.QFileDialog.getOpenFileName(self, "Load config", "", "JSON (*.json)")[0]
        ):
            return
        try:
            with open(path) as f:
                self.apply_config(json.load(f))
            self.statusBar().showMessage(f"Loaded {os.path.basename(path)}")
        except Exception as exc:
            Qw.QMessageBox.critical(self, "Load error", read_error(path, exc))

    def _log_history(self, task: str, detail: str) -> None:
        if not getattr(self, "_restoring", False):
            _settings.append_history(
                {
                    "time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
                    "task": task,
                    "target": self._asked().get("target", ""),
                    "backend": self._trained_with.get("backend")
                    or self.backend_combo.currentText(),
                    "rows": 0 if self.df_raw is None else len(self.df_raw),
                    "detail": detail,
                }
            )

    def show_history(self) -> None:
        recs = _settings.read_history()
        dlg = cfg(Qw.QDialog(self), window_title="Run history")
        dlg.resize(760, 420)
        if not recs:
            body: Qw.QWidget = Qw.QLabel("No runs logged yet.")
        else:
            from .uilang import tr

            cols = ["time", "task", "target", "backend", "rows", "detail"]
            tbl = cfg(
                Qw.QTableWidget(len(recs), len(cols)),
                horizontal_header_labels=["Time", "Task", "Target", "Backend", "Rows", "Detail"],
                edit_triggers=Qw.QTableWidget.EditTrigger.NoEditTriggers,
            )
            for i, rec in enumerate(reversed(recs)):
                for j, col in enumerate(cols):
                    val = str(rec.get(col, ""))
                    tbl.setItem(
                        i,
                        j,
                        Qw.QTableWidgetItem(
                            tr(_TASK_WORDS.get(val, val)) if col == "task" else val
                        ),
                    )
            tbl.resizeColumnsToContents()
            body = tbl
        vbox(
            body,
            cfg(Qw.QPushButton("Clear history"), on={"clicked": lambda: self._clear_history(dlg)}),
            margins=(12, 12, 12, 12),
            parent=dlg,
        )
        dlg.exec()

    def _clear_history(self, dlg: Qw.QDialog) -> None:
        from .uilang import tr

        if (
            Qw.QMessageBox.question(
                self, tr("Clear history"), tr("Forget every run in the history?")
            )
            == Qw.QMessageBox.Yes
        ):
            _settings.clear_history()
            dlg.accept()

    def _current_result(self) -> tuple[str, pd.DataFrame | None]:
        key = self._TAB_KEYS.get(self.tabs.currentIndex(), "")
        return (key, self.df_raw) if key == "data" else (key, self.results.get(key))

    def _export_current(self) -> None:
        key, result = self._current_result()
        if result is None:
            self.notify("Nothing to export: run the current tab's analysis first.", key="nothing")
            return
        if path := Qw.QFileDialog.getSaveFileName(
            self, "Export result", f"normet_{key}.csv", "CSV files (*.csv)"
        )[0]:
            result.to_csv(path)
            self.statusBar().showMessage(f"Saved {os.path.basename(path)}")
            log.info("Exported %s result to %s", key, path)

    def _report_config(self, key: str) -> dict[str, Any]:
        """The settings the report quotes: those the model and the normalisation ran with."""
        config = self.get_config()
        kept = dict(self._trained_with)
        if key == "normalise":
            kept.update({k: v for k, v in self._normalised_with.items() if k not in _FIT_KEYS})
            if self._normalised_with.get("norm_engine", "standard") not in ("standard", "dml"):
                kept["target"] = self._normalised_with.get("target", config["target"])
        else:
            kept = {k: v for k, v in kept.items() if k in _FIT_KEYS}
        return {**config, **{k: v for k, v in kept.items() if k in config}}

    def _export_html(self, lang: str | None = None) -> None:
        key, result = self._current_result()
        if result is None or key == "data":
            self.notify(
                "Nothing to report: switch to a result tab (Normalise, Decompose, …) that has been run.",
                key="nothing",
            )
            return
        if not (
            path := Qw.QFileDialog.getSaveFileName(
                self, "Save HTML report", f"normet_{key}_report.html", "HTML (*.html)"
            )[0]
        ):
            return
        self.statusBar().showMessage("Building report…")
        Qw.QApplication.processEvents(Qc.QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
        Qw.QApplication.setOverrideCursor(Qc.Qt.CursorShape.BusyCursor)
        try:
            from normet import generate_html_report, make_run

            from ._shell import report_language, set_report_language

            run = make_run(
                result,
                kind=key,
                config=self._report_config(key),
                df=self.df_raw,
                model=self.model,
                seed=self.seed_spin.value(),
            )
            lang = report_language() if lang is None else (set_report_language(lang), lang)[1]
            generate_html_report(run, path, lang=lang)
        except Exception as exc:
            Qw.QApplication.restoreOverrideCursor()
            self.statusBar().clearMessage()
            Qw.QMessageBox.critical(self, "Report failed", f"Could not build the report.\n{exc}")
            return
        Qw.QApplication.restoreOverrideCursor()
        self.statusBar().clearMessage()
        self.statusBar().showMessage(f"Saved {os.path.basename(path)}")
        log.info("HTML report written to %s", path)
