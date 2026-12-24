"""Main window of the normet Qt GUI, composing workflow panel, runner, session, and shell mixins."""

from __future__ import annotations

import logging
import os

import pandas as pd
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QWidget

from . import commandlog
from ._clock import TaskClock
from ._constants import MET_DEFAULTS, TIME_VARS  # noqa: F401
from ._lists import _checked_items, _fill_checklist, parse_groups  # noqa: F401
from ._panel_analyse import AnalysePanelMixin
from ._panel_inputs import InputsMixin
from ._panel_train import TrainPanelMixin
from ._run_analyse import AnalyseRunMixin
from ._run_train import TrainRunMixin
from ._saved import SavedResultsMixin
from ._session import SessionMixin
from ._shell import ShellMixin
from ._studios import StudiosMixin
from ._tasks import TaskMixin
from ._widgets import cfg
from .workers import TaskRunner

log = logging.getLogger(__name__)


class MainWindow(
    InputsMixin,
    TrainPanelMixin,
    AnalysePanelMixin,
    TrainRunMixin,
    AnalyseRunMixin,
    TaskMixin,
    SessionMixin,
    SavedResultsMixin,
    StudiosMixin,
    ShellMixin,
):
    PANEL_PAGES = ("Data", "Model", "Normalise", "Decompose", "Rolling", "PDP")

    def _refresh_title(self) -> None:
        from . import uilang

        tabs = getattr(self, "tabs", None)
        panel = uilang.tr(tabs.tabText(tabs.currentIndex())) if tabs is not None else ""
        path = getattr(self, "_data_path", None)
        table = (
            os.path.basename(path)
            if path
            else (uilang.tr("untitled table") if self.df_raw is not None else "")
        )
        self.setWindowTitle(" — ".join(p for p in ("Normet", panel, table) if p))

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Normet — meteorological normalisation & counterfactual toolkit")
        self.resize(1380, 900)
        self.setAcceptDrops(True)
        self.df_raw: pd.DataFrame | None = None
        self.df_loaded: pd.DataFrame | None = None
        self.df_prep: pd.DataFrame | None = None
        self.model: object | None = None
        self.exclusions: list[str] = []
        self.trained_features: list[str] = []
        self._pending_features: list[str] = []
        # The panel as it stood when the running task was started, when the model was
        # trained and when the normalisation the window holds was run.
        self._submitted: dict | None = None
        self._trained_with: dict = {}
        self._normalised_with: dict = {}
        self.results: dict[str, pd.DataFrame] = {}
        self._decom_views: dict[str, tuple] = {}
        self._ran: dict[str, dict] = {}
        self._pending_script: tuple[dict, str] = ({}, "")
        self._model_views: dict[str, tuple] = {}
        self._multiscale_raw = self._decom_model = self.chronos_check = self._trend_raw = (
            self._trend_table
        ) = self._trend_series = self._unc_raw = self._interaction_summary = None
        self._holdout_r2: float | None = None
        self.cv_folds: pd.DataFrame | None = None
        self._scm_window = self._network_window = self._data_window = self._transport_window = (
            self._polar_window
        ) = None
        self._restoring = self._trend_wanted = self._trend_segmented = False
        self._trend_name = self._trend_note = ""

        self.runner = cfg(
            TaskRunner(self), on={"started": self._task_started, "finished": self._task_finished}
        )
        self.task_clock, self.command_log, self.runner.record = (
            TaskClock(self, self.runner),
            commandlog.CommandLog(),
            self._record_task,
        )
        for build in (
            self._build_central,
            self._build_log,
            self._build_command_log,
            self._build_assistant,
            self._build_status_bar,
            self._build_menu,
            self._sync_enabled,
        ):
            build()

        from .theme import apply_workbench_theme

        apply_workbench_theme(self)
        if (geo := QSettings("apai-sys", "normet-gui").value("geometry")) is not None:
            self.restoreGeometry(geo)
        self._restore_panel_state()
        self.statusBar().showMessage("Open data, or load an example from the File menu, to begin.")

    def _build_param_panel(self) -> QWidget:
        from ._pages import StepPanel

        boxes = (
            (self._build_data_box(), self._build_columns_box()),
            (self._build_train_box(),),
            (self._build_normalise_box(),),
            (
                self._build_decompose_box(),
                self._build_multiscale_box(),
                self._build_trend_box(),
                self._build_events_box(),
                self._build_unc_box(),
            ),
            (self._build_rolling_box(),),
            (self._build_pdp_box(),),
        )
        panel = StepPanel(list(zip(self.PANEL_PAGES, boxes, strict=True)))
        self._run_buttons = [
            self.train_button,
            self.ft_button,
            self.ft_save_button,
            self.ft_load_button,
            self.norm_button,
            self.decom_button,
            self.roll_button,
            self.ms_button,
            self.trend_button,
            self.events_button,
            self.pdp_button,
            self.unc_button,
        ]
        self.panel_stack, self.panel_bar, self.param_scroll, self.param_panel = (
            panel.stack,
            panel.bar,
            panel.scroll,
            panel,
        )
        return panel

    def show_panel_page(self, name: str) -> None:
        self.param_panel.show_page(name)

    def _restore_panel_state(self) -> None:
        settings = QSettings("apai-sys", "normet-gui")
        if (page := settings.value("panel_page")) is not None:
            try:
                self.show_panel_page(str(page))
            except ValueError:
                pass
        if (tab := settings.value("result_tab")) is not None:
            for i in range(self.tabs.count()):
                if self.tabs.tabText(i) == str(tab):
                    self.tabs.setCurrentIndex(i)
                    break

    def closeEvent(self, event) -> None:  # noqa: N802
        settings = QSettings("apai-sys", "normet-gui")
        settings.setValue("geometry", self.saveGeometry())
        if 0 <= (i := self.param_panel.stack.currentIndex()) < len(self.param_panel.names):
            settings.setValue("panel_page", self.param_panel.names[i])
        settings.setValue("result_tab", self.tabs.tabText(self.tabs.currentIndex()))
        logging.getLogger("normet").removeHandler(self._log_handler)
        if (assistant := getattr(self, "assistant", None)) is not None:
            assistant.shutdown()
        self.runner.shutdown()
        for win in (
            self._scm_window,
            self._network_window,
            self._data_window,
            self._transport_window,
            self._polar_window,
        ):
            if win is not None:
                win.close()
        super().closeEvent(event)
