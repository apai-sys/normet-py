"""Main window chrome: menus, tabs, log dialogs, assistant dock, status bar, and action bar."""

from __future__ import annotations

import logging
import os
from typing import Any

from PySide6 import QtCore as Qc
from PySide6 import QtGui as Qg
from PySide6 import QtWidgets as Qw

from . import _settings, commandlog, theme
from ._constants import DOCS_URL
from ._data_tab import DataTab
from ._widgets import (
    CanvasTab,
    FlowLayout,
    SmoothProgress,
    app_icon_path,
    cfg,
    hbox,
    make_btn,
    set_action_icon,
    vbox,
)
from .theme import muted_color
from .welcome import Welcome
from .workers import QtLogHandler

STEP_LIGHTS = (
    ("data", "Data"),
    ("model", "Model"),
    ("normalise", "Normalised"),
    ("decompose", "Decomposed"),
    ("multiscale", "Multi-scale"),
    ("trend", "Trend"),
    ("events", "Events"),
    ("uncertainty", "Uncertainty"),
    ("rolling", "Rolling"),
    ("pdp", "PDP"),
)
LIGHT_ON, LIGHT_OFF, LIGHT_OFF_DARK = "#34c759", "#c7c7cc", "#545458"
_STEP_PAGES = {
    "data": "Data",
    "model": "Model",
    "normalise": "Normalise",
    "decompose": "Decompose",
    "multiscale": "Decompose",
    "trend": "Decompose",
    "events": "Decompose",
    "uncertainty": "Decompose",
    "rolling": "Rolling",
    "pdp": "PDP",
}
_RESULT_TABS = (
    ("tab_model", "Model", "Train a model to see its quality here."),
    (
        "tab_norm",
        "Normalise",
        "Run the normalisation to see observed vs. meteorologically normalised series.",
    ),
    (
        "tab_decom",
        "Decompose",
        "Run a decomposition to see it here — emission splits the normalised series into time scales; meteorology splits observed − normalised by met variable.",
    ),
    (
        "tab_multiscale",
        "Multi-scale",
        "Run the normalisation, then Multi-scale decomposition, to see how meteorological residuals split across fast/meso/slow timescales.",
    ),
    (
        "tab_trend",
        "Trend",
        "Run the trend analysis to see the verdict here — whether the tested series is increasing or decreasing, and which p stands for it.",
    ),
    (
        "tab_events",
        "Events",
        "Run the event search to see it here — every timestamp's anomaly score with the flagged windows shaded, and the event table.",
    ),
    (
        "tab_unc",
        "Uncertainty",
        "Run the uncertainty decomposition to see where the band's spread comes from -- met resampling, the model form, and the two's interaction, each date and in the median.",
    ),
    ("tab_roll", "Rolling", "Run the rolling normalisation to see it here."),
    ("tab_pdp", "PDP", "Compute PDP to see partial-dependence curves."),
)


def report_language() -> str:
    """Last chosen HTML report language, defaulting to the system language."""
    from . import uilang

    c = str(Qc.QSettings("apai-sys", "normet-gui").value("report_language", ""))
    return c if c in uilang.LANGUAGES else uilang.system_language()


def set_report_language(code: str) -> None:
    Qc.QSettings("apai-sys", "normet-gui").setValue("report_language", code)


def _menu_actions(menu: Qw.QMenu) -> list[Any]:
    out = []
    for act in menu.actions():
        try:
            sub = act.menu()
        except RuntimeError:
            continue
        if sub is not None:
            out += _menu_actions(sub)
        elif not act.isSeparator():
            out.append(act)
    return out


def _add_act(menu: Qw.QMenu, label: str, slot: Any, shortcut: str = "", tip: str = "") -> Any:
    act = menu.addAction(label, slot)
    if shortcut:
        act.setShortcut(shortcut)
    if tip:
        act.setToolTip(tip)
    return act


def _add_specs(menu: Qw.QMenu, specs: tuple[Any, ...]) -> None:
    for spec in specs:
        menu.addSeparator() if spec is None else _add_act(menu, *spec)


class ShellMixin(Qw.QMainWindow):
    def _build_menu(self) -> None:
        from . import uilang
        from ._examples import EXAMPLES

        mb = self.menuBar()
        fm = mb.addMenu("&File")
        _add_act(fm, "&Open Data…", self._open_csv, "Ctrl+O")
        ex_menu = fm.addMenu("Load &Example")
        for ex in EXAMPLES.values():
            if ex.key == "synthetic":
                ex_menu.addSeparator()
            _add_act(
                ex_menu, ex.title, lambda key=ex.key: self.load_example(key), tip=ex.description
            )
        _add_specs(
            ex_menu,
            (
                None,
                (
                    "Synthetic control panel (SCM Studio)",
                    self.open_scm_example,
                    "",
                    "Opens the SCM Studio with its example panel loaded.",
                ),
                (
                    "Synthetic benchmark…",
                    self.load_benchmark,
                    "",
                    "Generate a synthetic series from a known data-generating family\n(F1-F5), with its exact emission truth, to validate a normalisation.",
                ),
            ),
        )
        ex_menu.setToolTipsVisible(True)
        _add_specs(
            fm,
            (
                (
                    "Score benchmark against truth",
                    self.score_benchmark,
                    "",
                    "Score the current normalised series against the loaded benchmark's truth.",
                ),
                ("Get &Data (AQ networks + met)…", self.open_data_studio, "Ctrl+D", ""),
                (
                    "Add met &physics features…",
                    self.add_met_features,
                    "",
                    "Derive wind components, ventilation, VPD, causal ODE memory,\nand nocturnal stability/HDD proxies from the loaded meteorology.",
                ),
                (
                    "Calibrate &met errors (EIV)…",
                    self.calibrate_met_dialog,
                    "",
                    "External-validation Regression Calibration for noisy reanalysis\ncovariates such as ERA5 BLH (normet.calibrate_met_errors).",
                ),
                (
                    "Fuse latent &BLH (zero-sonde EIV)…",
                    self.fuse_blh_dialog,
                    "",
                    "Zero-sonde latent BLH RTS Kalman fusion using BLH-independent\nstability proxies (normet.fuse_latent_blh).",
                ),
            ),
        )
        self.recent_menu = fm.addMenu("Open &Recent")
        self._rebuild_recent_menu()
        _add_specs(
            fm,
            (
                None,
                ("&Save Results…", self.save_results, "Ctrl+S"),
                ("&Load Results…", lambda: self.load_results()),
                ("Reopen &Last Session", self.reopen_last_session),
                ("Load Session S&cript…", lambda: self.load_session_script()),
                None,
                ("&Methods Paragraph…", self.show_methods_paragraph),
                (
                    "Check &separability…",
                    self._run_separability,
                    "",
                    "After a normalisation: how much weather was removed, whether the\nmeteorology still explains the residual, and the counterfactual\nseparability bounds (normet.diagnose_normalisation).",
                ),
                (
                    "Check thermal &mediation (T→E→Y)…",
                    self._run_mediation_audit,
                    "",
                    "Test for non-smooth temperature-driven emissions (RKD/HDD) to detect\npotential over-adjustment bias (normet.audit_thermal_mediation).",
                ),
                (
                    "Check &EIV / nocturnal BLH…",
                    self._run_eiv_audit,
                    "",
                    "After a normalisation: compare afternoon well-mixed anchor trends\nagainst nocturnal trends to detect BLH measurement-error leakage\n(normet.audit_diurnal_eiv).",
                ),
                ("Save Session as &Script…", self.save_script),
                None,
                ("Save Con&fig…", self.save_config),
                ("Load Confi&g…", self.load_config),
                ("Run &History…", self.show_history),
                None,
                ("&Quit", self.close, "Ctrl+Q"),
            ),
        )

        em = mb.addMenu("&Edit")
        for lbl, method in (
            ("Cut", "cut"),
            ("Copy", "copy"),
            ("Paste", "paste"),
            ("Select All", "selectAll"),
        ):
            em.addAction(lbl, lambda m=method: self._clip(m))

        vm = mb.addMenu("&View")
        self._palette_action = _add_act(
            vm, "&Command Palette…", self.show_command_palette, "Ctrl+K"
        )
        _add_specs(
            vm,
            (
                None,
                ("Collapse / Expand &Panel", lambda: self.toggle_panel(), "Ctrl+B"),
                None,
                ("&Log…", lambda: self.show_log_page(0)),
                ("Command &Log…", lambda: self.show_log_page(1)),
            ),
        )
        vm.addAction(
            cfg(self.assistant.toggleViewAction(), text="&Assistant", shortcut="Ctrl+Shift+A")
        )

        def _radio_menu(title: str, items: Any, current: str, on_pick: Any) -> Qw.QMenu:
            sub, grp = vm.addMenu(title), Qg.QActionGroup(self)
            for key, lbl in items:
                grp.addAction(
                    cfg(
                        sub.addAction(lbl),
                        checkable=True,
                        checked=key == current,
                        on={"triggered": lambda _=False, k=key: on_pick(k)},
                    )
                )
            return sub

        _radio_menu(
            "&Appearance",
            (("system", "Follow System"), ("light", "Light"), ("dark", "Dark")),
            theme.stored_appearance(),
            lambda k: theme.theme_manager().set_appearance(k),
        ).setEnabled(theme.can_set_appearance())
        _radio_menu(
            "&Language",
            (("system", "Follow System"), *uilang.LANGUAGES.items()),
            uilang.choice(),
            uilang.set_choice,
        )

        _add_specs(
            mb.addMenu("&Analysis"),
            (
                ("Synthetic Control (SCM) Studio…", self.open_scm_studio, "Ctrl+Shift+S"),
                (
                    "&Network Studio…",
                    self.open_network_studio,
                    "",
                    "A pooled table of stations: one latent model per site, split into a\nshared regional plume and station-local residuals.",
                ),
                ("&Polar Plot…", self.open_polar_plot),
            ),
        )
        _add_specs(
            mb.addMenu("&Window"),
            (("Minimize", self.showMinimized, "Ctrl+M"), ("Zoom", self.showMaximized)),
        )
        hm = mb.addMenu("&Help")
        _add_specs(
            hm,
            (
                ("&User Manual", self.open_manual, "F1"),
                ("&Keyboard Shortcuts…", self.show_shortcuts),
                ("Documentation", lambda: Qg.QDesktopServices.openUrl(Qc.QUrl(DOCS_URL))),
            ),
        )
        about_act = hm.addAction("&About Normet", self._about)
        about_act.setMenuRole(Qg.QAction.MenuRole.AboutRole)

    def notify(
        self, text: str, *, key: str | None = None, actions: tuple = (), kind: str = "info"
    ) -> None:
        self.notices.notify(key or text, text, actions, kind)

    def show_command_palette(self) -> None:
        from .palette import open_palette

        open_palette(self, skip=(self._palette_action,))

    def _report_languages(self, menu: Qw.QMenu) -> None:
        from . import uilang

        for code, name in uilang.LANGUAGES.items():
            menu.addAction(name).triggered.connect(lambda _=False, c=code: self._export_html(c))

    def _clip(self, method: str) -> None:
        if (w := self.focusWidget()) is not None and hasattr(w, method):
            getattr(w, method)()

    def _build_central(self) -> None:
        from .notices import NoticeStack

        splitter = Qw.QSplitter(Qc.Qt.Orientation.Horizontal)
        splitter.setHandleWidth(1)
        self.notices = NoticeStack()
        right = vbox(
            self._build_action_bar(),
            self.notices,
            (self._build_tabs(), 1),
            margins=(0, 0, 0, 0),
            spacing=0,
            wrap=True,
        )
        splitter.addWidget(self._build_param_panel())
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setCollapsible(0, False)
        splitter.setSizes([self.param_panel.least_width, 1010])
        self.setCentralWidget(splitter)

    def _build_tabs(self) -> Qw.QTabWidget:
        self.tabs = cfg(Qw.QTabWidget(), object_name="resultTabs", document_mode=True)
        self.tabs.tabBar().setObjectName("pageTabBar")
        self.welcome = Welcome(
            {
                "open_csv": self._open_csv,
                "open_path": lambda p: self.load_csv(p, remember=True),
                "load_example": self.load_example,
                "scm_example": self.open_scm_example,
                "data_studio": self.open_data_studio,
                "transport_studio": self.open_transport_studio,
                "assistant": self.show_assistant,
            }
        )
        self.data_summary = cfg(
            Qw.QLabel("Open data, or load an example from the File menu, to begin."), word_wrap=True
        )
        self.data_tab = cfg(DataTab(), on={"exclusionsChanged": self._set_exclusions})
        self.data_preview = self.data_tab.overview
        self._data_parts = vbox(
            self.data_summary, (self.data_tab, 1), margins=(10, 8, 10, 8), spacing=6, wrap=True
        )
        self.tabs.addTab(
            vbox((self.welcome, 1), (self._data_parts, 1), margins=(0, 0, 0, 0), wrap=True), "Data"
        )
        for attr, title, placeholder in _RESULT_TABS:
            tab = CanvasTab(placeholder)
            setattr(self, attr, tab)
            self.tabs.addTab(tab, title)
        self.tabs.currentChanged.connect(lambda _i=0: self._refresh_title())
        self._sync_welcome()
        return self.tabs

    def _sync_welcome(self) -> None:
        empty = self.df_raw is None
        if empty:
            self.welcome.refresh(_settings.read_recent())
        self.welcome.setVisible(empty)
        self._data_parts.setVisible(not empty)

    def _log_window(self, title: str, body: Qw.QWidget) -> Qw.QDialog:
        dlg = cfg(Qw.QDialog(self), window_title=title, modal=False)
        vbox(body, margins=(6, 6, 6, 6), parent=dlg)
        dlg.resize(720, 420)
        return dlg

    def _build_log(self) -> None:
        self.log_view = cfg(Qw.QPlainTextEdit(), read_only=True, maximum_block_count=5_000)
        self._log_windows: list[Qw.QDialog] = [self._log_window("Log", self.log_view)]
        handler = QtLogHandler()
        handler.message.connect(self._on_log_message)
        handler.setLevel(logging.INFO)
        logging.getLogger("normet").addHandler(handler)
        logging.getLogger("normet").setLevel(logging.INFO)
        self._log_handler = handler

    def _on_log_message(self, text: str) -> None:
        self.log_view.appendPlainText(text)
        if (
            "FLAML:" in text
            and getattr(self, "runner", None) is not None
            and self.runner.is_running
        ):
            msg = text.split("FLAML:", 1)[1].strip()
            if msg:
                self.statusBar().showMessage(f"FLAML · {msg}")

    def _build_command_log(self) -> None:
        self.command_view = cfg(
            Qw.QPlainTextEdit(),
            read_only=True,
            font=Qg.QFontDatabase.systemFont(Qg.QFontDatabase.SystemFont.FixedFont),
        )
        btns = [
            make_btn(lbl, fn)
            for lbl, fn in (
                ("Copy", lambda: Qw.QApplication.clipboard().setText(self.command_log.script())),
                ("Save as Script…", self.save_script),
                ("Clear", self._clear_command_log),
            )
        ]
        body = vbox(
            (self.command_view, 1), hbox(*btns, stretch=True), margins=(0, 0, 0, 0), wrap=True
        )
        self._log_windows.append(self._log_window("Command Log", body))
        self._refresh_command_log()

    def show_log_page(self, index: int) -> None:
        dlg = self._log_windows[index]
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def _refresh_command_log(self) -> None:
        self.command_view.setPlainText(self.command_log.text())
        sb = self.command_view.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _log_command(self, entry: commandlog.Entry | None) -> None:
        self.command_log.add(entry)
        self._refresh_command_log()

    def _clear_command_log(self) -> None:
        self.command_log.clear()
        self._refresh_command_log()

    def _build_assistant(self) -> None:
        from .assistant import AssistantDock

        self.assistant = AssistantDock(self)
        self.addDockWidget(Qc.Qt.DockWidgetArea.RightDockWidgetArea, self.assistant)
        if hasattr(self, "assistant_btn"):
            self.assistant.visibilityChanged.connect(self.assistant_btn.setChecked)
        self.assistant.hide()

    def _toggle_assistant(self, show: bool | None = None) -> None:
        want = self.assistant.isHidden() if show is None else show
        self.show_assistant() if want else self.assistant.hide()

    def toggle_panel(self, show: bool | None = None) -> None:
        show = self.param_panel.isHidden() if show is None else show
        self.param_panel.setVisible(show)
        self.panel_btn.setText("◀ Collapse Panel" if show else "▶ Expand Panel")

    def start_layout(self) -> None:
        self.toggle_panel(True)
        self.assistant.hide()

    def show_assistant(self) -> None:
        self.assistant._refresh_context_chip()
        self.assistant.show()
        self.assistant.raise_()
        self.assistant.composer.setFocus()

    def _build_status_bar(self) -> None:
        self.progress = SmoothProgress()
        self.progress.layout().setContentsMargins(0, 0, 8, 0)
        self.cancel_btn = cfg(
            make_btn(
                "Cancel",
                self._abandon_task,
                enabled=False,
                tip="Abandon the running task: the UI unlocks now and the result is\ndiscarded when the background computation eventually finishes.",
            ),
            style_sheet="padding: 2px 8px; font-size: 11px;",
        )
        Qg.QShortcut(Qc.Qt.Key.Key_Escape, self).activated.connect(self._abandon_task)
        self._step_lights: dict[str, Qw.QLabel] = {}
        for key, _name in STEP_LIGHTS:
            lbl = cfg(
                Qw.QLabel(),
                props={"stepLight": True},
                text_format=Qc.Qt.TextFormat.RichText,
                cursor=Qc.Qt.CursorShape.PointingHandCursor,
            )
            lbl.installEventFilter(self)
            self._step_lights[key] = lbl
        lights = hbox(*self._step_lights.values(), margins=(0, 0, 4, 0), spacing=4, wrap=True)
        for w in (lights, self.cancel_btn, self.progress):
            self.statusBar().addPermanentWidget(w)
        theme.on_theme(self, lambda _dark: self._update_step_lights())

    def eventFilter(self, obj, event) -> bool:
        if obj in self._step_lights.values() and (
            event.type() == Qc.QEvent.Type.MouseButtonPress
            or (
                event.type() == Qc.QEvent.Type.KeyPress
                and event.key() in (Qc.Qt.Key.Key_Return, Qc.Qt.Key.Key_Enter, Qc.Qt.Key.Key_Space)
            )
        ):
            self._open_step_page(next(k for k, v in self._step_lights.items() if v is obj))
            return True
        return super().eventFilter(obj, event)

    def _open_step_page(self, key: str) -> None:
        if page := _STEP_PAGES.get(key):
            self.toggle_panel(True)
            self.show_panel_page(page)

    def _update_step_lights(self) -> None:
        done = {
            "data": self.df_raw is not None,
            "model": self.model is not None,
            **{k: k in self.results for k, _ in STEP_LIGHTS[2:]},
        }
        off = LIGHT_OFF_DARK if theme.is_dark_mode() else LIGHT_OFF
        for key, name in STEP_LIGHTS:
            cfg(
                self._step_lights[key],
                text=f'<span style="color:{LIGHT_ON if done[key] else off}">●</span> {name}',
                tool_tip=f"{name}: {'done' if done[key] else 'not run yet'} — click to open",
            )
        if hasattr(self, "assistant"):
            self.assistant._refresh_context_chip()

    def _rebuild_recent_menu(self) -> None:
        self.recent_menu.clear()
        recent = _settings.read_recent()
        if hasattr(self, "welcome"):
            self._sync_welcome()
        if not recent:
            self.recent_menu.addAction("(none)").setEnabled(False)
            return
        for p in recent:
            self.recent_menu.addAction(
                os.path.basename(p), lambda _=False, p=p: self.load_csv(p, remember=True)
            )
        self.recent_menu.addSeparator()
        self.recent_menu.addAction("Clear Recent", self._clear_recent)

    def _clear_recent(self) -> None:
        _settings.clear_recent()
        self._rebuild_recent_menu()

    def open_manual(self) -> None:
        from . import uilang
        from .manual import manual_location

        Qg.QDesktopServices.openUrl(manual_location(uilang.language()))

    def show_shortcuts(self) -> None:
        from .palette import button_commands

        rows = []
        for top in self.menuBar().actions():
            if (menu := top.menu()) is None:
                continue
            for act in _menu_actions(menu):
                try:
                    key, name = (
                        act.shortcut().toString(Qg.QKeySequence.SequenceFormat.NativeText),
                        act.text().replace("&", ""),
                    )
                except RuntimeError:
                    continue
                if key:
                    rows.append((top.text().replace("&", ""), name, key))
        seen = {(name, key) for _, name, key in rows}
        for cmd in button_commands(self):
            if (cmd.text, cmd.shortcut) not in seen:
                seen.add((cmd.text, cmd.shortcut))
                rows.append((cmd.where, cmd.text, cmd.shortcut))
        dlg = cfg(Qw.QDialog(self), window_title="Keyboard shortcuts")
        dlg.resize(520, 440)
        table = cfg(
            Qw.QTableWidget(len(rows), 3),
            horizontal_header_labels=["Menu", "Command", "Shortcut"],
            edit_triggers=Qw.QTableWidget.EditTrigger.NoEditTriggers,
        )
        table.verticalHeader().setVisible(False)
        for i, row in enumerate(rows):
            for j, val in enumerate(row):
                table.setItem(i, j, Qw.QTableWidgetItem(val))
        table.resizeColumnsToContents()
        table.horizontalHeader().setStretchLastSection(True)
        vbox(table, parent=dlg)
        self._shortcuts_dialog = dlg
        dlg.open()

    def _about(self) -> None:
        import normet

        dlg = cfg(Qw.QDialog(self), window_title="About Normet", minimum_width=380)
        icon = cfg(Qw.QLabel(), alignment=Qc.Qt.AlignmentFlag.AlignCenter)
        pix = Qg.QPixmap(app_icon_path())
        if not pix.isNull():
            r = dlg.devicePixelRatioF()
            pix = pix.scaled(
                round(96 * r),
                round(96 * r),
                Qc.Qt.AspectRatioMode.KeepAspectRatio,
                Qc.Qt.TransformationMode.SmoothTransformation,
            )
            pix.setDevicePixelRatio(r)
            icon.setPixmap(pix)
        labels = [
            cfg(
                Qw.QLabel(text),
                alignment=Qc.Qt.AlignmentFlag.AlignCenter,
                style_sheet=style,
                word_wrap=wrap,
                open_external_links=link,
            )
            for text, style, wrap, link in (
                ("Normet", "font-size: 15px; font-weight: 600;", False, False),
                (
                    f"Version {normet.__version__}",
                    f"font-size: 11px; color: {muted_color()};",
                    False,
                    False,
                ),
                (
                    "Normalisation, decomposition and counterfactual modelling for environmental time series.",
                    "",
                    True,
                    False,
                ),
                (f'<a href="{DOCS_URL}">{DOCS_URL.removeprefix("https://")}</a>', "", False, True),
            )
        ]
        vbox(icon, *labels, margins=(36, 30, 36, 30), spacing=14, parent=dlg)
        self._about_dialog = dlg
        dlg.open()

    def _current_figure_canvas(self) -> Any | None:
        """Return the active Matplotlib canvas on the visible tab, if any."""
        if not hasattr(self, "tabs"):
            return None
        cur = self.tabs.currentWidget()
        if cur is None:
            return None
        if (canvas := getattr(cur, "canvas", None)) is not None:
            return canvas
        for sub_name in ("inner", "sub_tabs", "tabs"):
            if (sub := getattr(cur, sub_name, None)) is not None and hasattr(sub, "currentWidget"):
                sub_cur = sub.currentWidget()
                if (canvas := getattr(sub_cur, "canvas", None)) is not None:
                    return canvas
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

        canvases = [c for c in cur.findChildren(FigureCanvasQTAgg) if c.isVisible()]
        return canvases[0] if canvases else None

    def _export_current_figure(self) -> None:
        canvas = self._current_figure_canvas()
        if canvas is None:
            self.notify(
                "No figure on the current tab yet — load data or run an analysis first.",
                key="no-figure-print",
                kind="info",
            )
            return
        from .printview import PrintDialog

        PrintDialog(canvas, self).exec()

    def _build_action_bar(self) -> Qw.QWidget:
        bar = cfg(Qw.QWidget(), object_name="workbenchBar")
        h = FlowLayout(bar, spacing=4)
        h.setContentsMargins(8, 5, 8, 5)
        self.panel_btn = make_btn(
            "◀ Collapse Panel",
            lambda: self.toggle_panel(),
            tip="Fold the parameter panel away or bring it back (Ctrl+B / ⌘B).",
        )
        h.addWidget(self.panel_btn)
        self.export_btn = make_btn(
            "Export",
            enabled=False,
            icon="export",
            tip="The current tab's result table as CSV,\nor the result as a single-file HTML report.",
        )
        export_menu = Qw.QMenu(self.export_btn)
        self._export_action = cfg(
            _add_act(export_menu, "Result table as CSV…", self._export_current, "Ctrl+E"),
            enabled=False,
        )
        self.addAction(self._export_action)
        self._print_fig_action = cfg(
            _add_act(
                export_menu,
                "Publication figure…",
                self._export_current_figure,
                "Ctrl+Shift+P",
                "Lay the current tab's figure out at a journal's print dimensions (Elsevier / Nature / Copernicus / ACS) and export vector PDF/SVG/EPS or high-DPI TIFF/PNG.",
            ),
            enabled=False,
        )
        self.addAction(self._print_fig_action)
        export_menu.addSeparator()
        report_menu = export_menu.addMenu("HTML report")
        self._report_languages(report_menu)
        self._report_action = cfg(report_menu.menuAction(), enabled=False)
        self.export_btn.setMenu(export_menu)
        for attr, lbl, icon, slot, tip in (
            (
                "data_btn",
                "Get data",
                "data",
                self.open_data_studio,
                "Fetch air quality (six UK networks, the EEA reporting network,\nor OpenAQ) plus reanalysis meteorology and merge them into a\nmodel-ready table. The UK networks and the EEA need no key.",
            ),
            (
                "transport_btn",
                "Transport Studio",
                "transport",
                self.open_transport_studio,
                "Build transport-aware predictors (inflow direction, transport\ndistance/speed, residence time over source regions) from HYSPLIT\nback-trajectory (tdump) output, and join them onto this data.",
            ),
            (
                "scm_btn",
                "SCM Studio",
                "scm",
                self.open_scm_studio,
                "Synthetic-control (counterfactual) analysis on panel data\n— treated unit vs. donor pool.",
            ),
        ):
            btn = make_btn(lbl, slot, tip=tip, icon=icon)
            setattr(self, attr, btn)
            h.addWidget(btn)
        set_action_icon(self.export_btn, "export")
        h.addWidget(self.export_btn)
        self.assistant_btn = cfg(
            make_btn(
                "Assistant",
                lambda: self._toggle_assistant(),
                tip="Toggle the AI Assistant dock (Ctrl+Shift+A / ⇧⌘A).",
                icon="assistant",
            ),
            checkable=True,
        )
        h.addWidget(self.assistant_btn)
        return bar
