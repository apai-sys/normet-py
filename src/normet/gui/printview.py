"""Figure-for-print dialog: journal layout, inline artist editing, preflight checks, and export."""

from __future__ import annotations

import json
import os
from collections import Counter
from typing import Any

from PySide6 import QtCore as Qc
from PySide6 import QtGui as Qg
from PySide6 import QtWidgets as Qw
from PySide6.QtWidgets import QDialog

from normet.viz import figstyle as FS

from ._widgets import cfg, hbox, make_btn, make_check, make_combo, make_spin, vbox
from .theme import apply_figure_theme, muted_color

LABELS: tuple[tuple[str, str | None], ...] = (
    ("None", None),
    ("a  b  c", "a"),
    ("(a)  (b)  (c)", "(a)"),
    ("A  B  C", "A"),
    ("(A)  (B)  (C)", "(A)"),
)
KINDS = {
    "pdf": "PDF (*.pdf)",
    "eps": "EPS (*.eps)",
    "svg": "SVG (*.svg)",
    "tiff": "TIFF (*.tiff *.tif)",
    "png": "PNG (*.png)",
}
PLACES: tuple[tuple[str, str | None], ...] = (
    ("As drawn", None),
    ("Best", "best"),
    ("Upper right", "upper right"),
    ("Upper left", "upper left"),
    ("Lower right", "lower right"),
    ("Lower left", "lower left"),
)
_BAR_SIDES: tuple[tuple[str, str | None], ...] = (
    ("Where drawn", None),
    ("Right", "right"),
    ("Left", "left"),
    ("Top", "top"),
    ("Bottom", "bottom"),
)
PREF = "figure_print"


def _prefs() -> Qc.QSettings:
    return Qc.QSettings("apai-sys", "normet-gui")


def load_settings() -> dict[str, Any]:
    try:
        got = json.loads(str(_prefs().value(PREF, "") or "{}"))
    except ValueError:
        return {}
    return got if isinstance(got, dict) else {}


def keep_settings(settings: dict[str, Any]) -> None:
    _prefs().setValue(PREF, json.dumps(settings))


def _call_later(obj: Any, f: Any, ms: int = 0) -> None:
    from shiboken6 import isValid

    Qc.QTimer.singleShot(ms, lambda: f() if isValid(obj) else None)


def _choices_dialog(dlg: QDialog, rows: list[tuple[str, Qw.QWidget]]) -> None:
    form = Qw.QFormLayout()
    for lbl, w in rows:
        form.addRow(lbl, w)
    buttons = cfg(
        Qw.QDialogButtonBox(
            Qw.QDialogButtonBox.StandardButton.Ok | Qw.QDialogButtonBox.StandardButton.Cancel
        ),
        on={"accepted": dlg.accept, "rejected": dlg.reject},
    )
    vbox(form, buttons, parent=dlg, margins=(12, 12, 12, 12))


def _dspin(
    lo: float, hi: float, val: float, step: float, dec: int, suffix: str, tip: str = ""
) -> Qw.QDoubleSpinBox:
    return make_spin(
        lo, hi, val, step=step, decimals=dec, suffix=suffix, tip=tip, cls=Qw.QDoubleSpinBox
    )


def _combo(items: Any, current: Any = ..., tip: str = "") -> Qw.QComboBox:
    c = make_combo(items, tip=tip, cls=Qw.QComboBox)
    if current is not ...:
        c.setCurrentIndex(next((i for i in range(c.count()) if c.itemData(i) == current), 0))
    return c


class _BarChoices(QDialog):
    def __init__(self, parent: Qw.QWidget, side: str | None, width: float, height: float) -> None:
        super().__init__(parent)
        self.setWindowTitle("Colour bar")
        self.place = _combo(_BAR_SIDES, side)
        self._upright = self._is_upright(side, width, height)
        self.width = _dspin(
            0.5,
            400.0,
            width,
            1.0,
            1,
            " mm",
            "Across the page: the bar's thickness where it stands upright.",
        )
        self.height = _dspin(
            0.5,
            400.0,
            height,
            1.0,
            1,
            " mm",
            "Up the page: the bar's length where it stands upright.",
        )
        self.place.currentIndexChanged.connect(self._turned)
        _choices_dialog(
            self, [("Where", self.place), ("Width", self.width), ("Height", self.height)]
        )

    @staticmethod
    def _is_upright(side: str | None, width: float, height: float) -> bool:
        return side in ("right", "left") if side is not None else height >= width

    def _turned(self, _i: int) -> None:
        side = self.place.currentData()
        upright = self._is_upright(side, self.width.value(), self.height.value())
        if side is not None and upright != self._upright:
            w, h = self.width.value(), self.height.value()
            self.width.setValue(h)
            self.height.setValue(w)
        if side is not None:
            self._upright = upright

    def chosen(self) -> tuple[str | None, float, float]:
        return self.place.currentData(), self.width.value(), self.height.value()


class _LegendChoices(QDialog):
    def __init__(self, parent: Qw.QWidget, pos: str | None, ncols: int) -> None:
        super().__init__(parent)
        self.setWindowTitle("Legend")
        self.place, self.columns = _combo(PLACES, pos), make_spin(1, 6, ncols, cls=Qw.QSpinBox)
        _choices_dialog(self, [("Where", self.place), ("Columns", self.columns)])

    def chosen(self) -> tuple[str | None, int]:
        return self.place.currentData(), self.columns.value()


class _LabelChoices(QDialog):
    def __init__(self, parent: Qw.QWidget, text: str, size: float, with_text: bool = True) -> None:
        super().__init__(parent)
        self.with_text = with_text
        self.setWindowTitle("Label" if with_text else "Tick labels")
        self.text, self.size = Qw.QLineEdit(text), _dspin(4.0, 14.0, size, 0.5, 1, " pt")
        _choices_dialog(self, ([("Text", self.text)] if with_text else []) + [("Size", self.size)])

    def chosen(self) -> tuple[str | None, float]:
        return (self.text.text() if self.with_text else None), self.size.value()


class _TickChoices(QDialog):
    def __init__(self, parent: Qw.QWidget, text: str, size: float, rotation: float) -> None:
        super().__init__(parent)
        self.setWindowTitle("Tick labels")
        self.text, self.size, self.rotation = (
            Qw.QLineEdit(text),
            _dspin(4.0, 14.0, size, 0.5, 1, " pt"),
            _dspin(-180.0, 180.0, rotation, 15.0, 0, "°"),
        )
        _choices_dialog(
            self, [("Text", self.text), ("Size", self.size), ("Rotation", self.rotation)]
        )

    def chosen(self) -> tuple[str, float, float]:
        return self.text.text(), self.size.value(), self.rotation.value()


def print_canvas(fig: Any) -> Any:
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

    class PrintCanvas(FigureCanvasQTAgg):
        def resizeEvent(self, event: Any) -> None:  # noqa: N802
            w_in, w = (
                self.figure.get_size_inches()[0],
                event.size().width() * self.device_pixel_ratio,
            )
            if w > 0 and w_in > 0:
                self.figure._set_dpi(w / w_in, forward=False)
            Qw.QWidget.resizeEvent(self, event)
            self.draw_idle()

    return PrintCanvas(fig)


def _quiet(widget: Any, setter: Any, value: Any) -> None:
    widget.blockSignals(True)
    try:
        setter(value)
    finally:
        widget.blockSignals(False)


def _renamed(formatter: Any, said: dict[float, str]) -> Any:
    from matplotlib.ticker import Formatter

    class Renamed(Formatter):
        def __call__(self, x: Any, pos: Any = None) -> str:
            return said[float(x)] if float(x) in said else formatter(x, pos)

        def format_ticks(self, values: Any) -> list[str]:
            return [
                said.get(float(v), s)
                for v, s in zip(values, formatter.format_ticks(values), strict=False)
            ]

        def get_offset(self) -> str:
            return str(formatter.get_offset())

        def set_locs(self, locs: Any) -> None:
            formatter.set_locs(locs)

        def format_data_short(self, value: Any) -> str:
            return str(formatter.format_data_short(value))

    made = Renamed()
    made.said, made.under, made._normet_renamed = said, formatter, True
    return made


class PrintDialog(QDialog):
    """Modal dialog styling a tab's figure for publication, restoring it on close."""

    def __init__(
        self,
        canvas: Any,
        parent: Qw.QWidget | None = None,
        settings: dict[str, Any] | None = None,
        on_settings: Any = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Figure for Print")
        self._home, self.fig = canvas, canvas.figure
        from ._shell import report_language
        from .uilang import figure_texts

        figure_texts(self.fig, lang=report_language())
        self._on_settings = keep_settings if on_settings is None else on_settings
        self._put_back = self._drag = None
        self._label_edits, self._label_was, self._letter_edits = {}, {}, {}
        self._tick_edits, self._tick_rots, self._tick_rot_was, self._tick_said = {}, {}, {}, {}
        self._bar_edits, self._bar_drags = {}, {}
        self._dark, self._size0 = (
            bool(getattr(self.fig, "_normet_dark", False)),
            tuple(self.fig.get_size_inches()),
        )
        self._dpi0, self._orig0 = self.fig.dpi, getattr(self.fig, "_original_dpi", self.fig.dpi)
        apply_figure_theme(self.fig, False)
        self._legends = [
            (leg, leg._loc, leg._bbox_to_anchor, getattr(leg, "_ncols", 1), leg.get_frame_on())
            for leg in self._all_legends()
        ]
        s = dict(load_settings() if settings is None else settings)

        from matplotlib.lines import Line2D

        seen: set[int] = set()
        axes_lines = [
            ln
            for ax in self.fig.axes
            for ln in ax.get_lines()
            if id(ln) not in seen and not seen.add(id(ln))
        ]  # type: ignore[func-returns-value]
        data_lines = [ln for ln in axes_lines if self._is_data_line(ln)] or list(axes_lines)
        data_ids = {id(ln) for ln in data_lines}
        self._line_styles = [
            (ln, ln.get_linewidth(), ln.get_markersize(), ln.get_marker(), id(ln) in data_ids)
            for ln in axes_lines
        ]
        for leg in self._all_legends():
            for ln in getattr(leg, "legend_handles", ()):
                if isinstance(ln, Line2D) and id(ln) not in seen:
                    seen.add(id(ln))
                    self._line_styles.append(
                        (ln, ln.get_linewidth(), ln.get_markersize(), ln.get_marker(), True)
                    )
        self._data_lines, self._line_asked, self._marker_asked = data_lines, False, False
        line_w = Counter(
            round(float(ln.get_linewidth()), 2) for ln in data_lines if ln.get_linewidth() > 0
        ).most_common(1)
        marker_s = Counter(
            round(float(ln.get_markersize()), 2)
            for ln in data_lines
            if str(ln.get_marker()).lower() not in ("none", "", " ")
        ).most_common(1)
        self.line_width = cfg(
            _dspin(
                0.0,
                8.0,
                line_w[0][0] if line_w else 1.5,
                0.1,
                1,
                " pt",
                "The data lines' width, in points. Reference lines and grid lines keep theirs.",
            ),
            enabled=bool(data_lines),
        )
        self.marker_size = cfg(
            _dspin(
                0.0,
                16.0,
                marker_s[0][0] if marker_s else 0.0,
                0.5,
                1,
                " pt",
                "The data lines' marker size, in points. Above 0, a line drawn without markers -- a time series, say -- gets round ones.",
            ),
            enabled=bool(data_lines),
        )

        self.preset_cb, self.width_cb, self.width_mm = (
            _combo([(p.name, k) for k, p in FS.PRESETS.items()]),
            Qw.QComboBox(),
            _dspin(20, 400, 89, 1.0, 1, " mm"),
        )
        self.height_auto, self.height_mm = (
            make_check("As the figure needs", True),
            _dspin(20, 400, 60, 1.0, 1, " mm"),
        )
        self.labels_cb, self.bold_chk, self.start_cb = (
            _combo(LABELS),
            make_check("Bold"),
            _combo([(f"from {c}", c) for c in "abcdefghijkl"]),
        )
        self.formula_chk = make_check("Formulas as chemistry writes them: SO₄²⁻, PM₂.₅")
        self.title_chk = make_check(
            "Titles: the figure's and the panels'",
            tip="Left off unless asked for: a journal's figure carries its titles in its caption -- the figure's own and each panel's; checked, all are drawn.",
        )
        self.zoom_cb = _combo([("Fit the window", "fit"), ("Actual size", "actual")])
        self.legend_cb = _combo(
            PLACES,
            tip="Where the legend sits: as drawn or in a corner. A dragged one stays where it was dragged until set here again.",
        )
        self.legend_size = _dspin(
            4.0,
            14.0,
            7.0,
            0.5,
            1,
            " pt",
            "The legend's own text, within the guide's sizes; the checks below say where it stands.",
        )
        self.legend_ncol = make_spin(
            1, 6, 1, tip="The legend's entries in this many columns.", cls=Qw.QSpinBox
        )
        self.legend_frame = make_check("Frame", tip="A box and background behind the legend.")
        self.dpi_cb = _combo(
            [(f"{d} dpi", d) for d in (300, 600, 1200)],
            tip="A TIFF's or PNG's resolution -- journals commonly ask 300 for colour, 600 for grey, 1200 for line art. PDF, EPS and SVG are vector files: resolution does not apply.",
        )
        self.text_scale = _dspin(
            0.75,
            1.40,
            1.00,
            0.05,
            2,
            "×",
            "Multiplier on the journal guide's font sizes (1.00× keeps the guide's exact floor).",
        )
        self.legend_row = hbox(
            (self.legend_cb, 1),
            self.legend_size,
            self.legend_ncol,
            self.legend_frame,
            margins=(0, 0, 0, 0),
            wrap=True,
        )

        form = Qw.QFormLayout()
        for row in (
            ("Journal", self.preset_cb),
            ("Width", hbox((self.width_cb, 1), self.width_mm)),
            ("Height", hbox((self.height_auto, 1), self.height_mm)),
            ("Panel labels", hbox((self.labels_cb, 1), self.start_cb, self.bold_chk)),
            *(
                [("Line width", self.line_width), ("Marker size", self.marker_size)]
                if data_lines
                else []
            ),
            ("Text scale", self.text_scale),
            ("Legend", self.legend_row),
            ("", self.formula_chk),
            ("", self.title_chk),
            ("Raster resolution", self.dpi_cb),
            ("View", self.zoom_cb),
        ):
            form.addRow(*row)

        self.source = cfg(
            Qw.QLabel(), openExternalLinks=True, wordWrap=True, textFormat=Qc.Qt.TextFormat.RichText
        )
        self.checks = cfg(Qw.QListWidget(), wordWrap=True)
        save, close = (
            cfg(
                make_btn("Save…", lambda: self._save()),
                default=True,
                property=("variant", "primary"),
            ),
            make_btn("Close", self.accept),
        )
        hint = cfg(
            Qw.QLabel(
                "Double-click a label or a tick's numbers to size them, the legend or a colour bar to edit it; drag a legend or a colour bar where it reads best."
            ),
            styleSheet=f"color: {muted_color()};",
            wordWrap=True,
        )
        panel = cfg(Qw.QWidget(), fixedWidth=420)
        vbox(
            form,
            self.source,
            Qw.QLabel("What the journal's guide asks, read from the figure:"),
            (self.checks, 1),
            hint,
            hbox(None, close, save),
            parent=panel,
            margins=(4, 4, 4, 4),
        )

        self.fig.set_dpi(self._screen_dpi())
        self.canvas = print_canvas(self.fig)
        for ev, fn in (
            ("button_press_event", self._pressed),
            ("motion_notify_event", self._moved),
            ("button_release_event", self._released),
        ):
            self.canvas.mpl_connect(ev, fn)
        self.scroll = cfg(
            Qw.QScrollArea(), widget=self.canvas, alignment=Qc.Qt.AlignmentFlag.AlignCenter
        )
        pal = self.scroll.palette()
        pal.setColor(self.scroll.backgroundRole(), pal.color(Qg.QPalette.ColorRole.Mid))
        self.scroll.setPalette(pal)
        hbox(panel, (self.scroll, 1), parent=self, margins=(8, 8, 8, 8))

        key = s.get("preset") if s.get("preset") in FS.PRESETS else "elsevier"
        self.preset_cb.setCurrentIndex(list(FS.PRESETS).index(key))
        self._fill_widths(s.get("width"))
        preset = self.preset()
        self.labels_cb.setCurrentIndex(
            next((i for i, (_, st) in enumerate(LABELS) if st == s.get("labels", preset.label)), 0)
        )
        self.bold_chk.setChecked(bool(s.get("bold", preset.label_bold)))
        self.formula_chk.setChecked(bool(s.get("formulas", True)))
        first = self._legends[0][0] if self._legends else None
        self.legend_size.setValue(preset.text)
        self.legend_ncol.setValue(getattr(first, "_ncols", 1) if first is not None else 1)
        self.legend_frame.setChecked(first.get_frame_on() if first is not None else False)
        form.setRowVisible(self.legend_row, first is not None)
        self.dpi_cb.setCurrentIndex(
            next(
                (i for i in range(self.dpi_cb.count()) if self.dpi_cb.itemData(i) == s.get("dpi")),
                0,
            )
        )

        self.preset_cb.currentIndexChanged.connect(self._preset_changed)
        self.width_cb.currentIndexChanged.connect(self._width_chosen)
        for w in (
            self.width_mm,
            self.height_mm,
            self.legend_size,
            self.legend_ncol,
            self.text_scale,
        ):
            w.valueChanged.connect(self._apply)
        for c in (
            self.height_auto,
            self.bold_chk,
            self.formula_chk,
            self.title_chk,
            self.legend_frame,
        ):
            c.toggled.connect(self._apply)
        for b in (self.labels_cb, self.start_cb, self.zoom_cb):
            b.currentIndexChanged.connect(self._apply)
        self.legend_cb.currentIndexChanged.connect(self._legend_placed)
        self.line_width.valueChanged.connect(self._line_changed)
        self.marker_size.valueChanged.connect(self._marker_changed)
        self.dpi_cb.currentIndexChanged.connect(self._settings_changed)
        room = (
            screen.availableGeometry()
            if (screen := Qg.QGuiApplication.primaryScreen()) is not None
            else None
        )
        self.resize(
            min(1300, room.width() - 80) if room else 1200,
            min(860, room.height() - 80) if room else 800,
        )
        self._apply()

    def preset(self) -> FS.Preset:
        return FS.PRESETS[self.preset_cb.currentData()]

    def settings(self) -> dict[str, Any]:
        return {
            "preset": self.preset_cb.currentData(),
            "width": self.width_mm.value(),
            "labels": self.labels_cb.currentData(),
            "bold": self.bold_chk.isChecked(),
            "formulas": self.formula_chk.isChecked(),
            "dpi": self.dpi_cb.currentData(),
        }

    def _settings_changed(self, *_: Any) -> None:
        if self._on_settings is not None:
            self._on_settings(self.settings())

    def _line_changed(self, *_: Any) -> None:
        self._line_asked = True
        self._apply()

    def _marker_changed(self, *_: Any) -> None:
        self._marker_asked = True
        self._apply()

    def _fill_widths(self, width: float | None = None) -> None:
        preset = self.preset()
        self.width_cb.blockSignals(True)
        self.width_cb.clear()
        for name, mm in preset.widths.items():
            self.width_cb.addItem(f"{name}, {mm:.0f} mm", mm)
        self.width_cb.addItem("Other width", None)
        self.width_cb.blockSignals(False)
        want, last = width or FS.suggest_width(self.fig, preset), self.width_cb.count() - 1
        index = next((i for i in range(last) if abs(self.width_cb.itemData(i) - want) < 0.05), last)
        _quiet(self.width_cb, self.width_cb.setCurrentIndex, index)
        _quiet(self.width_mm, self.width_mm.setValue, want)
        self.width_mm.setEnabled(index == last)

    def _preset_changed(self, *_: Any) -> None:
        preset = self.preset()
        self._fill_widths()
        _quiet(
            self.labels_cb,
            self.labels_cb.setCurrentIndex,
            next(i for i, (_, st) in enumerate(LABELS) if st == preset.label),
        )
        _quiet(self.bold_chk, self.bold_chk.setChecked, preset.label_bold)
        _quiet(self.legend_size, self.legend_size.setValue, preset.text)
        self._apply()

    def _width_chosen(self, *_: Any) -> None:
        mm = self.width_cb.currentData()
        self.width_mm.setEnabled(mm is None)
        if mm is not None:
            _quiet(self.width_mm, self.width_mm.setValue, mm)
        self._apply()

    def _all_legends(self) -> list[Any]:
        from matplotlib.legend import Legend

        out: list[Any] = []
        for leg in self.fig.findobj(Legend):
            if all(leg is not seen for seen in out):
                out.append(leg)
        return out

    @staticmethod
    def _is_data_line(line: Any) -> bool:
        try:
            many = len(line.get_xdata()) > 2
        except Exception:  # noqa: BLE001
            many = False
        return many or str(line.get_marker()).lower() not in ("none", "", " ")

    def _legend_placed(self, *_: Any) -> None:
        pos = self.legend_cb.currentData()
        for leg, loc, anchor, _, _ in self._legends:
            if pos is None:
                leg._loc, leg._bbox_to_anchor = loc, anchor
            else:
                leg.set_loc(pos)
                leg.set_bbox_to_anchor(None)
            leg.stale = True
        self._apply()

    def _legend_styled(self) -> None:
        for leg in self._all_legends():
            for t in [*leg.get_texts(), leg.get_title()]:
                t.set_fontsize(self.legend_size.value())
            FS.set_legend_columns(leg, self.legend_ncol.value())
            leg.set_frame_on(self.legend_frame.isChecked())
            leg.stale = True

    def _line_styled(self) -> None:
        if not self._data_lines or not (self._line_asked or self._marker_asked):
            return
        lw, ms = self.line_width.value(), self.marker_size.value()
        for line, _, _, marker, data in self._line_styles:
            if not data:
                continue
            if self._line_asked:
                line.set_linewidth(lw)
            if self._marker_asked:
                if str(marker).lower() in ("none", "", " "):
                    line.set_marker("o" if ms > 0 else "None")
                line.set_markersize(ms)
            line.stale = True

    def _double_clicked(self, event: Any) -> None:
        if (
            event.button != 1
            or not getattr(event, "dblclick", False)
            or (found := self._what_at(event.x, event.y)) is None
        ):
            return
        kind, target = found[0], found[1]
        if kind == "label":
            ask = _LabelChoices(self, target.get_text(), target.get_fontsize())
            if ask.exec() == QDialog.DialogCode.Accepted:
                said, size = ask.chosen()
                if said != target.get_text() or abs(size - target.get_fontsize()) > 1e-9:
                    self._set_label(target, said or "", size)
        elif kind == "tick":
            axis, tick = found[1], found[2]
            if tick is None:
                if (
                    ask := _LabelChoices(self, "", self._tick_size(axis), with_text=False)
                ).exec() == QDialog.DialogCode.Accepted:
                    self._set_tick_size(axis, ask.chosen()[1])
            elif (
                tick_ask := _TickChoices(
                    self, tick.label1.get_text(), self._tick_size(axis), self._tick_rot(axis)
                )
            ).exec() == QDialog.DialogCode.Accepted:
                self._set_tick(axis, tick, *tick_ask.chosen())
        elif kind == "legend":
            if (
                leg_ask := _LegendChoices(
                    self, self.legend_cb.currentData(), self.legend_ncol.value()
                )
            ).exec() == QDialog.DialogCode.Accepted:
                self._set_legend(*leg_ask.chosen())
        else:
            side0, (w0, h0) = (
                self._bar_side(target) or (self._bar_drags.get(target) or {}).get("side"),
                self._bar_mm(target),
            )
            if (bar_ask := _BarChoices(self, side0, w0, h0)).exec() == QDialog.DialogCode.Accepted:
                side, w, h = bar_ask.chosen()
                cax = target
                if side != side0:
                    cax = self._set_bar(target, side) or target
                    w0, h0 = self._bar_mm(cax)
                if abs(w - w0) > 0.05 or abs(h - h0) > 0.05:
                    self._size_bar(cax, w, h)

    def _holds(self, what: Any, x: float, y: float) -> bool:
        try:
            box = what.get_window_extent(self.canvas.get_renderer())
        except Exception:  # noqa: BLE001
            return False
        return bool(box.x0 - 2 <= x <= box.x1 + 2 and box.y0 - 2 <= y <= box.y1 + 2)

    def _legend_at(self, x: float, y: float) -> Any:
        return next(
            (
                leg
                for leg in reversed(self._all_legends())
                if leg.get_visible() and self._holds(leg, x, y)
            ),
            None,
        )

    def _bar_at(self, x: float, y: float) -> Any:
        return next(
            (
                ax
                for ax in self.fig.axes
                if self._is_bar(ax) and ax.get_visible() and self._holds(ax, x, y)
            ),
            None,
        )

    def _what_at(self, x: float, y: float) -> tuple[Any, ...] | None:
        from matplotlib.text import Text

        if (leg := self._legend_at(x, y)) is not None:
            return ("legend", leg)
        own = {id(t) for leg in self._all_legends() for t in leg.findobj(Text)}
        for ax in self.fig.axes:
            for axis in (ax.xaxis, ax.yaxis):
                own.add(id(axis.offsetText))
                for tick in axis.get_major_ticks():
                    own.update((id(tick.label1), id(tick.label2)))
        for text in reversed(self.fig.findobj(Text)):
            if (
                id(text) not in own
                and text.get_visible()
                and (getattr(text, "axes", None) is None or text.axes.get_visible())
                and text.get_text().strip()
                and self._holds(text, x, y)
            ):
                return ("label", text)
        for ax in self.fig.axes:
            if not ax.get_visible():
                continue
            for axis in (ax.xaxis, ax.yaxis):
                if axis.get_offset_text().get_text() and self._holds(axis.get_offset_text(), x, y):
                    return ("tick", axis, None)
                for tick in axis.get_major_ticks():
                    if tick.label1.get_text() and self._holds(tick.label1, x, y):
                        return ("tick", axis, tick)
        return ("bar", cax) if (cax := self._bar_at(x, y)) is not None else None

    @staticmethod
    def _is_bar(ax: Any) -> bool:
        return bool(ax.get_label() == "<colorbar>" or getattr(ax, "_colorbar", None) is not None)

    def _set_label(self, text: Any, said: str, size: float) -> None:
        self._label_was.setdefault(text, text.get_text())
        self._label_edits[text] = (said, size)
        if text.get_gid() == FS.PANEL_LABEL and text.axes is not None:
            self._letter_edits[id(text.axes)] = (said, size)
        text.set_text(said)
        text.set_fontsize(size)
        text.stale = True
        self.canvas.draw_idle()

    @staticmethod
    def _tick_size(axis: Any) -> float:
        return next((float(lbl.get_fontsize()) for lbl in axis.get_ticklabels()), 7.0)

    def _set_tick_size(self, axis: Any, size: float) -> None:
        self._tick_edits[axis] = size
        axis.set_tick_params(labelsize=size)
        self.canvas.draw_idle()

    @staticmethod
    def _tick_rot(axis: Any) -> float:
        return next((float(lbl.get_rotation()) for lbl in axis.get_ticklabels()), 0.0)

    def _set_tick(self, axis: Any, tick: Any, said: str, size: float, rotation: float) -> None:
        self._tick_edits[axis] = size
        if abs(rotation - self._tick_rot(axis)) > 1e-9:
            self._tick_rot_was.setdefault(axis, self._tick_rot(axis))
            self._tick_rots[axis] = rotation
            axis.set_tick_params(labelrotation=rotation)
        if said is not None and tick is not None and said != tick.label1.get_text():
            self._tick_said.setdefault(axis, {})[float(tick.get_loc())] = said
            self._tick_renamed(axis)
        axis.set_tick_params(labelsize=size)
        self.canvas.draw_idle()

    def _tick_renamed(self, axis: Any) -> None:
        if not (said := self._tick_said.get(axis)):
            return
        cur = axis.get_major_formatter()
        if getattr(cur, "_normet_renamed", False):
            cur.said.update(said)
        else:
            cur = _renamed(cur, dict(said))
        axis.set_major_formatter(cur)

    def _set_legend(self, pos: str | None, ncols: int) -> None:
        _quiet(
            self.legend_cb,
            self.legend_cb.setCurrentIndex,
            next(
                (i for i in range(self.legend_cb.count()) if self.legend_cb.itemData(i) == pos), 0
            ),
        )
        _quiet(self.legend_ncol, self.legend_ncol.setValue, ncols)
        self._legend_placed()

    def _bar_side(self, cax: Any) -> str | None:
        cb = getattr(cax, "_colorbar", None)
        if (parent := cb.mappable.axes if cb is not None else None) is None or parent is cax:
            return None
        c, p = cax.get_position(), parent.get_position()
        return next(
            (
                n
                for cond, n in (
                    (c.x0 >= p.x1 - 1e-9, "right"),
                    (c.x1 <= p.x0 + 1e-9, "left"),
                    (c.y0 >= p.y1 - 1e-9, "top"),
                    (c.y1 <= p.y0 + 1e-9, "bottom"),
                )
                if cond
            ),
            None,
        )

    def _set_bar(self, cax: Any, side: str | None) -> Any:
        if (cb := getattr(cax, "_colorbar", None)) is None:
            return
        mappable, parent = cb.mappable, cb.mappable.axes
        if parent is None or parent is cax:
            return
        if (was := self._bar_edits.get(mappable)) is None:
            side0 = self._bar_side(cax) or (self._bar_drags.get(cax) or {}).get("side")
            if side is None or side == side0:
                self._bar_undrag(cax)
                return
            was = self._bar_edits[mappable] = {
                "parent": parent,
                "side": side0,
                "opts": self._bar_made_opts(cax, parent, side0),
                "label": cb.ax.get_ylabel() or cb.ax.get_xlabel(),
            }
        side = was["side"] if side is None else side
        if side == self._bar_side(cax) and cax not in self._bar_drags:
            return
        self._bar_undrag(cax)
        cb.remove()
        made = self.fig.colorbar(mappable, ax=parent, location=side, **was["opts"])
        if was["label"]:
            made.set_label(was["label"])
        self.canvas.draw_idle()
        return made.ax

    def _bar_mm(self, cax: Any) -> tuple[float, float]:
        self.canvas.draw()
        pos, (fw, fh) = cax.get_position(), self.fig.get_size_inches() * 25.4
        return round(pos.width * fw, 1), round(pos.height * fh, 1)

    def _size_bar(self, cax: Any, width_mm: float, height_mm: float) -> None:
        from matplotlib.transforms import Bbox

        self.canvas.draw()
        pos, (fw, fh) = cax.get_position(), self.fig.get_size_inches() * 25.4
        w, h = min(width_mm / fw, 1.0), min(height_mm / fh, 1.0)
        side = self._bar_side(cax) or (self._bar_drags.get(cax) or {}).get("side")
        cx, cy = (pos.x0 + pos.x1) / 2, (pos.y0 + pos.y1) / 2
        x0 = {"right": pos.x0, "left": pos.x1 - w}.get(side or "", cx - w / 2)
        y0 = {"top": pos.y0, "bottom": pos.y1 - h}.get(side or "", cy - h / 2)
        box = Bbox.from_bounds(min(max(x0, 0.0), 1.0 - w), min(max(y0, 0.0), 1.0 - h), w, h)
        rec = self._bar_drags.setdefault(
            cax,
            {
                "locator": cax.get_axes_locator(),
                "pos": cax.get_position(original=True).frozen(),
                "side": side,
            },
        )
        rec.setdefault("box_aspect", cax.get_box_aspect())

        def pinned(ax: Any, renderer: Any, box: Any = box) -> Any:
            ax._box_aspect = None
            return box

        cax.set_axes_locator(pinned)
        cax.stale = True
        self.canvas.draw_idle()

    @staticmethod
    def _bar_made_opts(cax: Any, parent: Any, side: str | None) -> dict[str, float]:
        info = dict(getattr(cax, "_colorbar_info", None) or {})
        if told := {k: info[k] for k in ("fraction", "pad", "shrink", "aspect") if k in info}:
            return told
        c, p = cax.get_position(), parent.get_position()
        if side in ("right", "left") and p.width:
            frac, pad, shrink = (
                c.width / p.width,
                ((c.x0 - p.x1) if side == "right" else (p.x0 - c.x1)) / p.width,
                (c.height / p.height if p.height else None),
            )
        elif side in ("top", "bottom") and p.height:
            frac, pad, shrink = (
                c.height / p.height,
                ((c.y0 - p.y1) if side == "top" else (p.y0 - c.y1)) / p.height,
                (c.width / p.width if p.width else None),
            )
        else:
            return {}
        return {
            k: v
            for k, v in (("fraction", frac), ("pad", pad), ("shrink", shrink))
            if v is not None and v > 0
        }

    def _pressed(self, event: Any) -> None:
        if event.button != 1 or event.x is None or event.y is None:
            return
        if getattr(event, "dblclick", False):
            self._double_clicked(event)
            return
        if (leg := self._legend_at(event.x, event.y)) is not None:
            self._drag = ["legend", leg, event.x, event.y, False]
        elif (cax := self._bar_at(event.x, event.y)) is not None:
            self._drag = ["bar", cax, event.x, event.y, False]

    def _moved(self, event: Any) -> None:
        if (drag := self._drag) is None or event.x is None or event.y is None:
            return
        if not drag[4]:
            if abs(event.x - drag[2]) <= 3 and abs(event.y - drag[3]) <= 3:
                return
            drag[4] = True
            if drag[0] == "legend":
                if drag[1]._draggable is None:
                    drag[1].set_draggable(True)
                drag[1]._draggable.save_offset()
            else:
                cax = drag[1]
                self._bar_drags.setdefault(
                    cax,
                    {
                        "locator": cax.get_axes_locator(),
                        "pos": cax.get_position().frozen(),
                        "side": self._bar_side(cax),
                    },
                )["start"] = cax.get_position().frozen()
        drag[1]._draggable.update_offset(event.x - drag[2], event.y - drag[3]) if drag[
            0
        ] == "legend" else self._pin_bar(drag[1], event.x - drag[2], event.y - drag[3])
        self.canvas.draw_idle()

    def _released(self, event: Any) -> None:
        drag, self._drag = self._drag, None
        if drag is not None and drag[4] and drag[0] == "legend":
            if drag[1]._draggable is not None:
                drag[1]._draggable.finalize_offset()
            self.canvas.draw_idle()

    def _pin_bar(self, cax: Any, dx: float, dy: float) -> None:
        from matplotlib.transforms import Bbox

        rec = self._bar_drags[cax]
        x0, y0, w, h = rec.get("start", rec["pos"]).bounds
        bbox = self.fig.bbox
        box = Bbox.from_bounds(
            min(max(x0 + dx / bbox.width, 0.0), 1.0 - w),
            min(max(y0 + dy / bbox.height, 0.0), 1.0 - h),
            w,
            h,
        )
        cax.set_axes_locator(lambda ax, renderer, box=box: box)

    def _bar_undrag(self, cax: Any) -> None:
        if (rec := self._bar_drags.pop(cax, None)) is None:
            return
        cax.set_axes_locator(rec["locator"])
        if rec["locator"] is None:
            cax.set_position(rec["pos"])
        if "box_aspect" in rec:
            cax.set_box_aspect(rec["box_aspect"])
        cax.stale = True
        self.canvas.draw_idle()

    def _screen_dpi(self) -> float:
        screen = self.screen() or Qg.QGuiApplication.primaryScreen()
        dpi = float(screen.physicalDotsPerInch()) if screen is not None else 0.0
        return dpi if dpi > 20 else 96.0

    def _apply(self, *_: Any) -> None:
        if self._put_back is not None:
            self._put_back()
        preset = self.preset()
        self.source.setText(
            f"The guide: <a href='{preset.source}'>{preset.name}</a>"
            + "".join(f"<br>{n}" for n in preset.notes)
        )
        self.height_mm.setEnabled(not self.height_auto.isChecked())
        self._put_back = FS.to_print(
            self.fig,
            preset,
            self.width_mm.value(),
            None if self.height_auto.isChecked() else self.height_mm.value(),
            labels=self.labels_cb.currentData(),
            label_bold=self.bold_chk.isChecked(),
            start=self.start_cb.currentData(),
            formulas=self.formula_chk.isChecked(),
            title=self.title_chk.isChecked(),
            text_scale=self.text_scale.value(),
        )
        self.start_cb.setEnabled(self.labels_cb.currentData() is not None)
        for leg in self._all_legends():
            leg.set_draggable(True)
        self._legend_styled()
        self._line_styled()
        for text, (said, size) in self._label_edits.items():
            text.set_text(said)
            text.set_fontsize(size)
            text.stale = True
        for ax in FS.panel_axes(self.fig):
            if (edit := self._letter_edits.get(id(ax))) is None:
                continue
            for t in getattr(ax, "texts", ()):
                if t.get_gid() == FS.PANEL_LABEL:
                    t.set_text(edit[0])
                    t.set_fontsize(edit[1])
                    t.stale = True
        for axis, size in self._tick_edits.items():
            axis.set_tick_params(labelsize=size)
        for axis, rotation in self._tick_rots.items():
            axis.set_tick_params(labelrotation=rotation)
        for axis in self._tick_said:
            self._tick_renamed(axis)
        w_in, h_in = self.fig.get_size_inches()
        if self.height_auto.isChecked():
            _quiet(self.height_mm, self.height_mm.setValue, h_in * FS.MM)
        self._show(w_in, h_in)
        self._show_checks(FS.preflight(self.fig, preset))
        self._settings_changed()

    def _show(self, w_in: float, h_in: float) -> None:
        dpi = self._screen_dpi()
        if self.zoom_cb.currentData() == "fit":
            room = self.scroll.viewport().size()
            dpi = max(20.0, min((room.width() - 24) / w_in, (room.height() - 24) / h_in))
        self.fig._original_dpi = dpi
        self.fig._set_dpi(dpi * self.canvas.device_pixel_ratio, forward=False)
        self.canvas.setFixedSize(round(w_in * dpi), round(h_in * dpi))
        self.fig.set_size_inches(w_in, h_in, forward=False)
        self.canvas.draw_idle()

    def showEvent(self, event: Any) -> None:  # noqa: N802
        super().showEvent(event)
        _call_later(self, self._refit)

    def _refit(self) -> None:
        if self.zoom_cb.currentData() == "fit" and self._put_back is not None:
            self._show(*self.fig.get_size_inches())

    def resizeEvent(self, event: Any) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._refit()

    def _show_checks(self, found: list[FS.Finding]) -> None:
        from .theme import role_color
        from .uilang import tr

        self.checks.clear()
        ok_col, warn_col = Qg.QColor(role_color("ok")), Qg.QColor(role_color("warn"))
        for f in found:
            item = Qw.QListWidgetItem(("✓  " if f.ok else "⚠  ") + tr(f.said))
            item.setForeground(ok_col if f.ok else warn_col)
            self.checks.addItem(item)

    @property
    def findings(self) -> list[FS.Finding]:
        return FS.preflight(self.fig, self.preset())

    def _save(self, path: str | None = None) -> str | None:
        kinds = [k for k in self.preset().formats if k in KINDS]
        if path is None:
            path, chosen = Qw.QFileDialog.getSaveFileName(
                self,
                "Save figure for print",
                f"figure.{kinds[0]}",
                ";;".join(KINDS[k] for k in kinds),
            )
            if not path:
                return None
            if not os.path.splitext(path)[1]:
                names = [KINDS[k] for k in kinds]
                path += "." + (kinds[names.index(chosen)] if chosen in names else kinds[0])
        return self.save_to(path)

    def save_to(self, target: Any, fmt: str | None = None) -> Any:
        return FS.save_for_print(
            self.fig, target, self.preset(), fmt=fmt, dpi=self.dpi_cb.currentData()
        )

    def done(self, result: int) -> None:
        if self._put_back is not None:
            self._put_back()
            self._put_back = None
        for line, lw, ms, marker, _ in self._line_styles:
            line.set_linewidth(lw)
            line.set_markersize(ms)
            line.set_marker(marker)
            line.stale = True
        self._drag = None
        for cax in list(self._bar_drags):
            self._bar_undrag(cax)
        for leg, loc, anchor, ncols, frame in self._legends:
            leg.set_draggable(False)
            leg._loc, leg._bbox_to_anchor = loc, anchor
            FS.set_legend_columns(leg, ncols)
            leg.set_frame_on(frame)
            leg.stale = True
        for text, was in self._label_was.items():
            text.set_text(was)
            text.stale = True
        for axis, rotation in self._tick_rot_was.items():
            axis.set_tick_params(labelrotation=rotation)
        for axis in list(self._tick_said):
            if getattr(fmt := axis.get_major_formatter(), "_normet_renamed", False):
                axis.set_major_formatter(fmt.under)
        for mappable, was in self._bar_edits.items():
            if mappable.axes is None:
                continue
            for ax in [
                a
                for a in self.fig.axes
                if getattr(a, "_colorbar", None) is not None and a._colorbar.mappable is mappable
            ]:
                ax._colorbar.remove()
            if was["side"] is not None:
                back = self.fig.colorbar(
                    mappable, ax=was["parent"], location=was["side"], **was["opts"]
                )
                if was["label"]:
                    back.set_label(was["label"])
        fig, home = self.fig, self._home
        fig._original_dpi = self._orig0
        fig._set_dpi(self._dpi0, forward=False)
        fig.set_size_inches(*self._size0, forward=False)
        fig.set_canvas(home)
        apply_figure_theme(fig, self._dark)
        home.draw_idle()
        super().done(result)
