"""Background task lifecycle, button enablement sync, and completion notifications."""

from __future__ import annotations

import sys

from PySide6 import QtCore as Qc
from PySide6 import QtWidgets as Qw

from ._session import _TASK_WORDS
from ._widgets import NoWheelSpinBox, cfg


class TaskMixin(Qw.QMainWindow):
    def _sync_enabled(self) -> None:
        busy, has_data, has_model, has_y_inf = (
            self.runner.busy,
            self.df_raw is not None,
            self.model is not None,
            "normalise" in self.results,
        )
        chronos = has_model and self._model_is_chronos()
        self._sync_step_backend()
        self.train_button.setEnabled(not busy and has_data)
        if (hint := getattr(self, "train_hint", None)) is not None:
            hint.setText(
                "A task is running."
                if busy
                else ("" if has_data else "Open data to train the model.")
            )
        cfg(
            self.cv_button,
            enabled=not busy and has_model and not chronos,
            tool_tip="Train a model first."
            if not has_model
            else (
                "Not available for chronos — its check is the quantile backtest on the Model tab."
                if chronos
                else None
            ),
        )
        self.ft_button.setEnabled(not busy and has_model and chronos)
        cfg(
            self.ft_save_button,
            enabled=not busy and has_model and chronos,
            tool_tip="Save the current Chronos checkpoint or LoRA adapter to a folder."
            if (has_model and chronos)
            else "Load or fine-tune Chronos first.",
        )
        cfg(
            self.ft_load_button,
            enabled=not busy and has_data and self._is_chronos(),
            tool_tip="Load a previously saved Chronos checkpoint or LoRA adapter folder."
            if has_data
            else "Open or load data first.",
        )
        for b in (self.norm_button, self.decom_button, self.roll_button, self.pdp_button):
            cfg(
                b,
                enabled=not busy and has_model,
                tool_tip="Train a model first." if not has_model else None,
            )
        if has_model and chronos:
            cfg(
                self.roll_button,
                enabled=False,
                tool_tip="Not available for chronos — use flaml or lightgbm for this step.",
            )
            self.pdp_button.setToolTip(
                "Compute Chronos covariate partial dependence (with native quantile bands) across meteorological variables."
            )
        cfg(
            self.ms_button,
            enabled=not busy and has_model and has_y_inf and not chronos,
            tool_tip="Not available for chronos — the multi-scale decomposition runs rolling "
            "normalisations, which need a fitted flaml or lightgbm model."
            if chronos and has_model
            else self._ms_button_tip
            if has_y_inf
            else "Run the normalisation first — it provides Y_∞, the full-record baseline.",
        )
        chronos_emi_tip = "The emission part and its separated long-term trend need the emission decomposition, which chronos cannot make: choose the observed target, or train with flaml or lightgbm."
        for btn, combo in (
            (self.trend_button, self.trend_series),
            (self.events_button, self.events_series),
        ):
            cfg(
                btn,
                enabled=not busy and has_model,
                tool_tip="Train a model first."
                if not has_model
                else (
                    chronos_emi_tip
                    if chronos and combo.currentText().startswith(("emission", "long-term"))
                    else None
                ),
            )
        cfg(
            self.unc_button,
            enabled=not busy and has_model and not chronos,
            tool_tip="Train a model first."
            if not has_model
            else (
                "Not available for chronos -- train with flaml or lightgbm first."
                if chronos
                else None
            ),
        )
        for key, done in (
            ("need-data", has_data),
            ("need-features", has_data and bool(self._selected_features())),
            ("need-model", has_model),
            ("need-normalise", has_y_inf),
        ):
            if done:
                self.notices.clear(key)
        if hasattr(self, "_step_lights"):
            self._update_step_lights()
        has_result = bool(self.results)
        self._export_action.setEnabled(has_data)
        if hasattr(self, "_print_fig_action"):
            self._print_fig_action.setEnabled(has_data or has_result)
        self._report_action.setEnabled(has_result)
        self.export_btn.setEnabled(has_data or has_result)
        self.cancel_btn.setEnabled(busy)

    def _task_started(self, name: str) -> None:
        for b in self._run_buttons:
            b.setEnabled(False)
        self.cancel_btn.setEnabled(True)

    def _task_finished(self) -> None:
        self._submitted = None
        self._sync_enabled()
        self._notify_done()
        if getattr(self, "_trend_wanted", False):
            self._trend_wanted = False
            if self.trend_after.isChecked():
                self._run_trend()
        self.autosave_session()

    def _notify_done(self) -> None:
        try:
            if (
                Qw.QApplication.platformName() in ("offscreen", "minimal")
                or Qw.QApplication.applicationState() == Qc.Qt.ApplicationState.ApplicationActive
            ):
                return
            name = (getattr(self.runner, "task_name", "") or "").split(" ")[0]
            from .uilang import tr

            message = tr("{s0} done.").format(s0=tr(_TASK_WORDS.get(name, name.title())))
            Qw.QApplication.beep()
            Qw.QApplication.alert(self, 0)
            if sys.platform == "darwin":
                import subprocess

                body = message.replace("\\", "\\\\").replace('"', '\\"')[:200]
                subprocess.Popen(
                    ["osascript", "-e", f'display notification "{body}" with title "Normet"'],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
        except Exception:  # noqa: BLE001
            pass

    def _abandon_task(self) -> None:
        if self.runner.busy:
            self.runner.abandon()
            self.statusBar().showMessage(
                "Task abandoned — it finishes in the background and its result is discarded."
            )

    def _check_data(self) -> bool:
        if self.df_raw is None:
            self.notify(
                "Open a table first: a CSV with a date column, the pollutant and its meteorology.",
                key="need-data",
                actions=(("Open Data…", self._open_csv), ("Load example", self.load_example)),
            )
            return False
        if not self._selected_features():
            self.notify(
                "Tick at least one feature (predictor) under Columns.",
                key="need-features",
                actions=(("Met only", self._check_met_only),),
            )
            return False
        return True

    def _check_model(self) -> bool:
        if self.model is None or self.df_prep is None:
            self.notify(
                "Train a model first: every later step reads it.",
                key="need-model",
                actions=(("Train model", self._run_train),),
            )
            return False
        return True

    def _show_error(self, tb: str) -> None:
        lines = tb.splitlines()
        cfg(
            Qw.QMessageBox(self),
            icon=Qw.QMessageBox.Critical,
            window_title="Task failed",
            text=lines[-1] if lines else "Unknown error",
            detailed_text=tb if len(lines) > 1 else None,
        ).exec()
        self.log_view.appendPlainText(tb)

    def _n_cores(self, spin: NoWheelSpinBox) -> int | None:
        return None if spin.value() == 0 else spin.value()
