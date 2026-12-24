"""Shared widgets and declarative form/tab/dialog builders for the normet Qt GUI."""

from __future__ import annotations

import functools
import logging
import math
import numbers
import sys
import time
import weakref
from collections.abc import Callable, Sequence
from typing import Any

import pandas as pd
from PySide6 import QtCore as Qc
from PySide6 import QtGui as Qg
from PySide6 import QtWidgets as Qw

from .theme import apply_figure_theme, is_dark_mode, muted_color, theme_manager

VERDICT_COLOR = {"ok": "#248a3d", "warn": "#b25e00", "error": "#c42b1c"}
VERDICT_COLOR_DARK = {"ok": "#32d74b", "warn": "#ff9f0a", "error": "#ff6961"}
RUN_BUTTON_STYLE = (
    "QPushButton { font-weight:600; padding:7px 14px; color: #ffffff; background-color: #2c2c2e; border: 1px solid #2c2c2e; border-radius: 7px; }"
    "QPushButton:hover { background-color: #3a3a3c; border-color: #3a3a3c; }"
    "QPushButton:pressed { background-color: #1c1c1e; border-color: #1c1c1e; }"
    "QPushButton:disabled { color: palette(placeholder-text); background-color: palette(button); border-color: palette(mid); }"
)
TOGGLE_BUTTON_STYLE = "QPushButton:checked { background-color: palette(highlight); color: palette(highlighted-text); font-weight: 600; border: 1px solid palette(highlight); }"
ACTION_ICONS = ("export", "scm", "data", "transport", "assistant")
RESOLUTIONS: tuple[tuple[str, str | None, float], ...] = (
    ("As recorded", None, 0.0),
    ("Hourly", "h", 3600.0),
    ("Daily", "D", 86400.0),
    ("Weekly", "W", 7 * 86400.0),
    ("Monthly", "MS", 30.4 * 86400.0),
    ("Yearly", "YS", 365.25 * 86400.0),
)


def __getattr__(name: str) -> Any:
    if name == "ThemedToolbar":
        from ._toolbar import ThemedToolbar

        return ThemedToolbar
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def cfg(w: Any, **kw: Any) -> Any:
    """Apply Qt setters (`foo=v` -> `w.setFoo(v)`), `props={...}`, `on={sig: fn}`, and return *w*."""
    for k, v in kw.items():
        if v is None:
            continue
        if k == "props":
            for pk, pv in v.items():
                w.setProperty(pk, pv)
        elif k == "on":
            for sig, fn in v.items():
                getattr(w, sig).connect(fn)
        else:
            fn = getattr(w, "set" + "".join(p[0].upper() + p[1:] for p in k.split("_")))
            fn(*v) if isinstance(v, tuple) else fn(v)
    return w


def verdict_color(level: str, dark: bool | None = None) -> str:
    return (
        VERDICT_COLOR_DARK if (is_dark_mode() if dark is None else dark) else VERDICT_COLOR
    ).get(level, "palette(text)")


def hint_style(small: bool = False) -> str:
    return f"color:{muted_color()};{'font-size:11px;' if small else ''}"


def wrap_row(
    layout: Qw.QLayout, margins: tuple[int, int, int, int] | None = (0, 0, 0, 0)
) -> Qw.QWidget:
    w = Qw.QWidget()
    if margins is not None:
        layout.setContentsMargins(*margins)
    w.setLayout(layout)
    return w


class _NoWheelMixin:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.setFocusPolicy(Qc.Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, event) -> None:  # noqa: N802
        super().wheelEvent(event) if self.hasFocus() else event.ignore()


class NoWheelSpinBox(_NoWheelMixin, Qw.QSpinBox):
    pass


class NoWheelDoubleSpinBox(_NoWheelMixin, Qw.QDoubleSpinBox):
    pass


class NoWheelComboBox(_NoWheelMixin, Qw.QComboBox):
    pass


class NoWheelListWidget(_NoWheelMixin, Qw.QListWidget):
    pass


def run_button(text: str, tooltip: str = "") -> Qw.QPushButton:
    return cfg(Qw.QPushButton(text), property=("variant", "primary"), toolTip=tooltip or None)


def toggle_button(text: str, tooltip: str = "") -> Qw.QPushButton:
    return cfg(
        Qw.QPushButton(text),
        checkable=True,
        property=("variant", "toggle"),
        styleSheet=TOGGLE_BUTTON_STYLE,
        toolTip=tooltip or None,
    )


def make_form(
    parent: Qw.QWidget | None = None, *, margins: tuple[int, int, int, int] | None = None
) -> Qw.QFormLayout:
    form = Qw.QFormLayout(parent) if parent is not None else Qw.QFormLayout()
    return cfg(
        form,
        labelAlignment=Qc.Qt.AlignmentFlag.AlignLeft | Qc.Qt.AlignmentFlag.AlignVCenter,
        contentsMargins=margins,
    )


def make_spin(
    lo: float,
    hi: float,
    val: float,
    *,
    step: float | None = None,
    decimals: int | None = None,
    suffix: str = "",
    prefix: str = "",
    special: str = "",
    tip: str = "",
    enabled: bool = True,
    double: bool = False,
    wheel: bool = False,
    cls: type | None = None,
    on_change: Callable[..., Any] | None = None,
) -> Any:
    spin_cls = cls or (
        (Qw.QDoubleSpinBox if wheel else NoWheelDoubleSpinBox)
        if double
        else (Qw.QSpinBox if wheel else NoWheelSpinBox)
    )
    return cfg(
        spin_cls(),
        range=(lo, hi),
        decimals=decimals,
        singleStep=step,
        suffix=suffix or None,
        prefix=prefix or None,
        specialValueText=special or None,
        toolTip=tip or None,
        value=val,
        enabled=False if not enabled else None,
        on={"valueChanged": on_change} if on_change is not None else None,
    )


def make_combo(
    items: Sequence[Any] = (),
    *,
    data_items: Sequence[tuple[str, Any]] = (),
    tip: str = "",
    current: str | None = None,
    on_change: Callable[..., Any] | None = None,
    wheel: bool = False,
    cls: type | None = None,
) -> Qw.QComboBox:
    box = (cls or (Qw.QComboBox if wheel else NoWheelComboBox))()
    for it in items:
        box.addItem(it[0], it[1]) if isinstance(it, tuple) and len(it) == 2 else box.addItem(it)
    for label, data in data_items:
        box.addItem(label, data)
    return cfg(
        box,
        currentText=current,
        toolTip=tip or None,
        on={"currentTextChanged": on_change} if on_change is not None else None,
    )


def make_check(
    text: str, checked: bool = False, *, tip: str = "", on_toggle: Callable[..., Any] | None = None
) -> Qw.QCheckBox:
    return cfg(
        Qw.QCheckBox(text),
        checked=True if checked else None,
        toolTip=tip or None,
        on={"toggled": on_toggle} if on_toggle is not None else None,
    )


def make_btn(
    text: str,
    on_click: Callable[..., Any] | None = None,
    *,
    tip: str = "",
    enabled: bool = True,
    shortcut: str | None = None,
    primary: bool = False,
    icon: str = "",
) -> Qw.QPushButton:
    btn = run_button(text, tip) if primary else cfg(Qw.QPushButton(text), toolTip=tip or None)
    cfg(
        btn,
        enabled=False if not enabled else None,
        shortcut=shortcut or None,
        on={"clicked": on_click} if on_click is not None else None,
    )
    return set_action_icon(btn, icon) if icon else btn


def make_checklist(
    *,
    max_h: int | None = None,
    min_h: int | None = None,
    tip: str = "",
    items: Sequence[str] = (),
    checked: Sequence[str] = (),
) -> Qw.QListWidget:
    lw = cfg(
        Qw.QListWidget(),
        selectionMode=Qw.QAbstractItemView.SelectionMode.NoSelection,
        minimumHeight=min_h,
        maximumHeight=max_h,
        toolTip=tip or None,
    )
    if items:
        tick = set(checked)
        for name in items:
            it = Qw.QListWidgetItem(name)
            it.setFlags(it.flags() | Qc.Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(
                Qc.Qt.CheckState.Checked if name in tick else Qc.Qt.CheckState.Unchecked
            )
            lw.addItem(it)
    return lw


def _box(
    cls: type[Qw.QBoxLayout],
    *items: Any,
    stretch: bool = False,
    margins: tuple[int, int, int, int] | None = None,
    spacing: int | None = None,
    wrap: bool = False,
    parent: Qw.QWidget | None = None,
) -> Any:
    lay = cls(parent) if parent is not None else cls()
    cfg(
        lay,
        contentsMargins=margins
        if margins is not None
        else ((0, 0, 0, 0) if parent is not None else None),
        spacing=spacing,
    )
    for w in items:
        if w is None:
            lay.addStretch(1)
        elif isinstance(w, int):
            lay.addSpacing(w)
        elif isinstance(w, Qw.QLayout):
            lay.addLayout(w)
        elif isinstance(w, tuple):
            lay.addLayout(*w) if isinstance(w[0], Qw.QLayout) else lay.addWidget(*w)
        else:
            lay.addWidget(w)
    if stretch:
        lay.addStretch(1)
    return wrap_row(lay, None if margins is not None else (0, 0, 0, 0)) if wrap else lay


def hbox(
    *items: Any,
    stretch: bool = False,
    margins: tuple[int, int, int, int] | None = None,
    spacing: int | None = None,
    wrap: bool = False,
    parent: Qw.QWidget | None = None,
) -> Any:
    return _box(
        Qw.QHBoxLayout,
        *items,
        stretch=stretch,
        margins=margins,
        spacing=spacing,
        wrap=wrap,
        parent=parent,
    )


def vbox(
    *items: Any,
    stretch: bool = False,
    margins: tuple[int, int, int, int] | None = None,
    spacing: int | None = None,
    wrap: bool = False,
    parent: Qw.QWidget | None = None,
) -> Any:
    return _box(
        Qw.QVBoxLayout,
        *items,
        stretch=stretch,
        margins=margins,
        spacing=spacing,
        wrap=wrap,
        parent=parent,
    )


def show_text_dialog(
    parent: Qw.QWidget, title: str, intro: str, text: str, *, size: tuple[int, int] = (720, 520)
) -> Qw.QDialog:
    dlg = cfg(Qw.QDialog(parent), windowTitle=title)
    dlg.resize(*size)
    buttons = cfg(
        Qw.QDialogButtonBox(Qw.QDialogButtonBox.StandardButton.Close), on={"rejected": dlg.reject}
    )
    buttons.addButton("Copy", Qw.QDialogButtonBox.ButtonRole.ActionRole).clicked.connect(
        lambda: Qw.QApplication.clipboard().setText(text)
    )
    vbox(
        cfg(Qw.QLabel(intro), wordWrap=True),
        cfg(Qw.QPlainTextEdit(text), readOnly=True, property=("normetKeepText", True)),
        buttons,
        parent=dlg,
        margins=(12, 12, 12, 12),
    )
    dlg.open()
    return dlg


def init_studio_chrome(
    win: Any,
    panel: Qw.QWidget,
    action_bar: Qw.QWidget | None,
    content: Qw.QWidget,
    *,
    sizes: list[int],
    status: str,
    notices: bool = False,
    cancel_tip: str = "",
    collapsible: bool = True,
) -> Qw.QSplitter:
    right = Qw.QWidget()
    items: list[Any] = [action_bar] if action_bar is not None else []
    if notices:
        from .notices import NoticeStack

        win.notices = NoticeStack()
        items.append(win.notices)
    vbox(*items, (content, 1), parent=right, margins=(0, 4, 4, 0))
    splitter = Qw.QSplitter(Qc.Qt.Orientation.Horizontal)
    for idx, (w, s) in enumerate(((panel, 0), (right, 1))):
        splitter.addWidget(w)
        splitter.setStretchFactor(idx, s)
    if not collapsible:
        splitter.setCollapsible(0, False)
    splitter.setSizes(sizes)
    win.setCentralWidget(splitter)
    win.progress = SmoothProgress()
    win.progress.layout().setContentsMargins(0, 0, 8, 0)
    win.cancel_btn = make_btn("Cancel", win._abandon, tip=cancel_tip, enabled=False)
    for w in (win.cancel_btn, win.progress):
        win.statusBar().addPermanentWidget(w)
    win.statusBar().showMessage(status)
    return splitter


class SortItem(Qw.QTableWidgetItem):
    """Table cell displayed as text and sorted by a numeric/explicit key (None last)."""

    def __init__(self, text: str, key: Any = None):
        super().__init__(text)
        self.key = key

    def __lt__(self, other: Any) -> bool:
        a, b = self.key, getattr(other, "key", None)
        if a is None or b is None:
            return a is not None and b is None
        try:
            return a < b
        except TypeError:
            return str(a) < str(b)


def _cell_text(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, numbers.Integral):
        return str(int(value))
    if isinstance(value, numbers.Real):
        n = float(value)
        return (
            "—"
            if math.isnan(n)
            else (str(int(n)) if abs(n) < 1e12 and n == round(n) else f"{n:.4g}")
        )
    return str(value)


def fill_sortable(table: Qw.QTableWidget, header: list[str], rows: list[list[Any]]) -> None:
    cfg(
        table,
        sortingEnabled=False,
        columnCount=len(header),
        horizontalHeaderLabels=header,
        rowCount=len(rows),
    )
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            if isinstance(cell, tuple):
                text, key = cell
            else:
                text, key = _cell_text(cell), cell
                if isinstance(key, str):
                    try:
                        key = float(key)
                    except ValueError:
                        key = None
            table.setItem(r, c, SortItem(str(text), key))
    table.resizeColumnsToContents()
    table.horizontalHeader().setSortIndicator(-1, Qc.Qt.SortOrder.AscendingOrder)
    table.setSortingEnabled(True)


def copy_table_rows(table: Qw.QTableWidget, rows: list[int]) -> None:
    Qw.QApplication.clipboard().setText(
        "\n".join(
            "\t".join(
                table.item(r, c).text() if table.item(r, c) else ""
                for c in range(table.columnCount())
            )
            for r in rows
        )
    )


def table_context_menu(table: Qw.QTableWidget, pos) -> None:
    if (row := table.rowAt(pos.y())) < 0:
        return
    table.selectRow(row)
    menu = Qw.QMenu(table)
    menu.addAction("Copy row", lambda: copy_table_rows(table, [row]))
    menu.exec(table.mapToGlobal(pos))


def _draw_action_icon(p: Qg.QPainter, name: str, s: float) -> None:
    def line(x1: float, y1: float, x2: float, y2: float) -> None:
        p.drawLine(Qc.QPointF(x1 * s, y1 * s), Qc.QPointF(x2 * s, y2 * s))

    def poly(*xy: float) -> None:
        p.drawPolyline([Qc.QPointF(x * s, y * s) for x, y in zip(xy[::2], xy[1::2], strict=True)])

    if name == "export":
        line(8, 3, 8, 10)
        poly(5, 7, 8, 10, 11, 7)
        poly(4, 12, 4, 13.5, 12, 13.5, 12, 12)
    elif name == "scm":
        poly(6.5, 3, 6.5, 7, 3.5, 12.5, 12.5, 12.5, 9.5, 7, 9.5, 3)
        line(5.5, 3, 10.5, 3)
        line(5.2, 10, 10.8, 10)
    elif name == "data":
        p.drawEllipse(Qc.QPointF(8 * s, 8 * s), 5 * s, 5 * s)
        p.drawEllipse(Qc.QPointF(8 * s, 8 * s), 2.2 * s, 5 * s)
        line(3, 8, 13, 8)
    elif name == "transport":
        p.drawEllipse(Qc.QPointF(8 * s, 8 * s), 5.5 * s, 5.5 * s)
        p.save()
        p.setBrush(p.pen().color())
        poly(8, 4.2, 10.2, 11.4, 8, 9.6, 5.8, 11.4, 8, 4.2)
        p.restore()
    elif name == "assistant":
        # Crisp four-point sparkle matching Apple Sequoia / cume AI glyph
        path = Qg.QPainterPath()
        path.moveTo(8 * s, 2.2 * s)
        path.quadTo(8 * s, 8 * s, 13.8 * s, 8 * s)
        path.quadTo(8 * s, 8 * s, 8 * s, 13.8 * s)
        path.quadTo(8 * s, 8 * s, 2.2 * s, 8 * s)
        path.quadTo(8 * s, 8 * s, 8 * s, 2.2 * s)
        p.drawPath(path)


def action_icon(name: str, dark: bool | None = None) -> Qg.QIcon:
    tint, icon = (
        Qg.QColor("#F2F2F7" if (is_dark_mode() if dark is None else dark) else "#1C1C1E"),
        Qg.QIcon(),
    )
    for px, dpr in ((16, 1.0), (32, 2.0)):
        pm = Qg.QPixmap(px, px)
        pm.fill(Qc.Qt.GlobalColor.transparent)
        p = Qg.QPainter(pm)
        p.setRenderHint(Qg.QPainter.RenderHint.Antialiasing)
        p.setPen(
            cfg(
                Qg.QPen(tint, max(1.0, 1.3 * px / 16.0)),
                capStyle=Qc.Qt.PenCapStyle.RoundCap,
                joinStyle=Qc.Qt.PenJoinStyle.RoundJoin,
            )
        )
        p.setBrush(Qc.Qt.BrushStyle.NoBrush)
        _draw_action_icon(p, name, px / 16.0)
        p.end()
        pm.setDevicePixelRatio(dpr)
        icon.addPixmap(pm)
    return icon


def set_action_icon(button: Qw.QPushButton, name: str) -> Qw.QPushButton:
    button.setIconSize(Qc.QSize(16, 16))

    def paint(dark: bool) -> None:
        button.setIcon(action_icon(name, dark))

    theme_manager().themeChanged.connect(paint)
    paint(theme_manager().dark)
    return button


def app_icon_path() -> str:
    from importlib.resources import files

    return str(files("normet.gui").joinpath("assets", "normet.png"))


def _apply_hint_style(lbl: Qw.QLabel, small: bool, dark: bool | None = None) -> None:
    lbl.setStyleSheet(f"color:{muted_color(dark)};{'font-size:11px;' if small else ''}")


def _style_verdict(lbl: Qw.QLabel, level: str, dark: bool | None = None) -> None:
    lbl.setStyleSheet(f"color:{verdict_color(level, dark)};font-weight:600;padding:4px;")


def hint_label(text: str, small: bool = True) -> Qw.QLabel:
    lbl = cfg(Qw.QLabel(text), wordWrap=True)
    _apply_hint_style(lbl, small)
    try:
        theme_manager().themeChanged.connect(lambda dark: _apply_hint_style(lbl, small, dark))
    except RuntimeError:
        pass
    return lbl


def as_figure(obj: Any):
    import matplotlib.pyplot as plt

    if obj is None:
        return plt.gcf()
    if hasattr(obj, "add_subplot"):
        return obj
    fig = getattr(obj, "figure", None) or (obj.get_figure() if hasattr(obj, "get_figure") else None)
    return fig if fig is not None else plt.gcf()


@functools.cache
def _canvas_class() -> type:
    from matplotlib.backend_bases import cursors
    from matplotlib.backends import backend_qt
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    from shiboken6 import isValid

    if sys.platform == "darwin":
        # Qt 6.11 QCocoaCursor crashes (SIGTRAP in CGImageCreate) on WaitCursor/SizeAllCursor.
        backend_qt.cursord[cursors.WAIT] = Qc.Qt.CursorShape.BusyCursor
        backend_qt.cursord[cursors.MOVE] = Qc.Qt.CursorShape.OpenHandCursor

    class FullWidthCanvas(FigureCanvasQTAgg):
        _draw_held = False

        def setCursor(self, cursor: Any) -> None:  # noqa: N802
            if sys.platform == "darwin":
                shape = cursor.shape() if isinstance(cursor, Qg.QCursor) else cursor
                if shape == Qc.Qt.CursorShape.WaitCursor:
                    cursor = Qc.Qt.CursorShape.BusyCursor
                elif shape == Qc.Qt.CursorShape.SizeAllCursor:
                    cursor = Qc.Qt.CursorShape.OpenHandCursor
            super().setCursor(cursor)

        def draw_idle(self) -> None:
            if not self.isVisible():
                self._draw_held = True
                return
            super().draw_idle()

        def showEvent(self, event: Any) -> None:  # noqa: N802
            super().showEvent(event)
            if self._draw_held:
                self._draw_held = False
                super().draw_idle()

        def _draw_idle(self) -> None:
            if isValid(self):
                super()._draw_idle()

        def resizeEvent(self, event: Any) -> None:  # noqa: N802
            super().resizeEvent(event)
            w, h = self.width() * self.device_pixel_ratio, self.height() * self.device_pixel_ratio
            if w > 0 and h > 0:
                dpi = self.figure.dpi
                self.figure.set_size_inches(w / dpi + 1e-9, h / dpi + 1e-9, forward=False)

    return FullWidthCanvas


def adaptive_layout(fig: Any) -> None:
    from matplotlib.layout_engine import PlaceHolderLayoutEngine

    if isinstance(fig.get_layout_engine(), (type(None), PlaceHolderLayoutEngine)):
        try:
            fig.set_layout_engine("constrained", h_pad=0.04, w_pad=0.04, hspace=0.02, wspace=0.02)
        except Exception:  # noqa: BLE001
            pass


class FlowLayout(Qw.QLayout):
    """Wrapping horizontal flow layout."""

    def __init__(
        self, parent: Qw.QWidget | None = None, spacing: int = 8, center: bool = False
    ) -> None:
        super().__init__(parent)
        self._items, self._gap, self._center = [], spacing, center

    def addItem(self, item: Any) -> None:  # noqa: N802
        self._items.append(item)

    def addWidget(self, w: Qw.QWidget) -> None:  # noqa: N802
        self.addItem(Qw.QWidgetItem(w))
        self.addChildWidget(w)
        self.invalidate()

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, i: int) -> Any:  # noqa: N802
        return self._items[i] if 0 <= i < len(self._items) else None

    def takeAt(self, i: int) -> Any:  # noqa: N802
        return self._items.pop(i) if 0 <= i < len(self._items) else None

    def expandingDirections(self) -> Qc.Qt.Orientation:  # noqa: N802
        return Qc.Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        return self._place(Qc.QRect(0, 0, width, 0), move=False)

    def setGeometry(self, rect: Qc.QRect) -> None:  # noqa: N802
        super().setGeometry(rect)
        self._place(rect, move=True)

    def sizeHint(self) -> Qc.QSize:  # noqa: N802
        return self.minimumSize()

    def minimumSize(self) -> Qc.QSize:  # noqa: N802
        size = Qc.QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        m = self.contentsMargins()
        return size + Qc.QSize(m.left() + m.right(), m.top() + m.bottom())

    def _place(self, rect: Qc.QRect, move: bool) -> int:
        m = self.contentsMargins()
        r = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        x, y, row_h, lines = r.x(), r.y(), 0, [[]]
        for item in self._items:
            hint = item.sizeHint()
            if x + hint.width() > r.right() + 1 and row_h > 0:
                x, y, row_h = r.x(), y + row_h + self._gap, 0
                lines.append([])
            lines[-1].append((item, x, y))
            x, row_h = x + hint.width() + self._gap, max(row_h, hint.height())
        if move:
            for line in lines:
                hangs = [it.alignment() & Qc.Qt.AlignmentFlag.AlignTop for it, _, _ in line]
                tall = max(
                    (
                        it.sizeHint().height()
                        for (it, _, _), h in zip(line, hangs, strict=True)
                        if not h
                    ),
                    default=0,
                )
                for (item, ix, iy), hang in zip(line, hangs, strict=True):
                    hint = item.sizeHint()
                    item.setGeometry(
                        Qc.QRect(
                            ix,
                            iy + ((tall - hint.height()) // 2 if self._center and not hang else 0),
                            hint.width(),
                            hint.height(),
                        )
                    )
        return y + row_h - rect.y() + m.bottom()


def _time_index(df: pd.DataFrame) -> pd.DatetimeIndex | None:
    return (
        df.index
        if isinstance(df.index, pd.DatetimeIndex)
        else (
            pd.DatetimeIndex(pd.to_datetime(df["date"], errors="coerce"))
            if "date" in df.columns
            else None
        )
    )


def resample_frame(df: pd.DataFrame, rule: str | None) -> pd.DataFrame:
    if rule is None or (idx := _time_index(df)) is None:
        return df
    by_date = not isinstance(df.index, pd.DatetimeIndex)
    d = (df.drop(columns="date") if by_date else df).select_dtypes("number").set_axis(idx, axis=0)
    out = d[d.index.notna()].resample(rule).mean()
    return out.rename_axis("date").reset_index() if by_date else out


def _step_seconds(idx: pd.DatetimeIndex) -> float:
    idx = idx[idx.notna()]
    if len(idx) < 2:
        return 0.0
    step = pd.Series(idx).sort_values().diff().dropna().median()
    return float(step.total_seconds()) if pd.notna(step) else 0.0


def _follow_language(tab: CanvasTab) -> None:
    from . import uilang

    ref = weakref.ref(tab)

    def changed(_code: str) -> None:
        if (t := ref()) is not None:
            try:
                t._relanguage()
            except RuntimeError:
                pass

    uilang.on_change(changed)


class WrappedLabel(Qw.QLabel):
    """Word-wrapped QLabel whose size hints always match its wrapped height."""

    def __init__(
        self,
        text: str = "",
        *,
        target_width: int = 364,
        min_width: int = 240,
        parent: Qw.QWidget | None = None,
    ) -> None:
        super().__init__(text, parent)
        self._target_w = target_width
        self._min_w = min_width
        self.setWordWrap(True)
        self.setSizePolicy(Qw.QSizePolicy.Policy.Preferred, Qw.QSizePolicy.Policy.Minimum)

    def _effective_width(self) -> int:
        w = self.width()
        return w if w >= 120 else self._target_w

    def _wrapped_height(self, width: int) -> int:
        self.ensurePolished()
        w = max(120, width)
        h = self.heightForWidth(w)
        if h <= 0:
            m = self.contentsMargins()
            rect = self.fontMetrics().boundingRect(
                Qc.QRect(0, 0, max(80, w - m.left() - m.right()), 10_000),
                int(self.alignment()) | int(Qc.Qt.TextFlag.TextWordWrap),
                self.text(),
            )
            h = rect.height() + m.top() + m.bottom()
        return h + 6

    def sizeHint(self) -> Qc.QSize:  # noqa: N802
        w = self._effective_width()
        return Qc.QSize(self._target_w, self._wrapped_height(w))

    def minimumSizeHint(self) -> Qc.QSize:  # noqa: N802
        w = self._effective_width()
        return Qc.QSize(min(self._min_w, self._target_w), self._wrapped_height(w))

    def setText(self, text: str) -> None:  # noqa: N802
        super().setText(text)
        self.updateGeometry()

    def resizeEvent(self, event: Any) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.updateGeometry()

    def changeEvent(self, event: Any) -> None:  # noqa: N802
        super().changeEvent(event)
        if event.type() in (
            Qc.QEvent.Type.FontChange,
            Qc.QEvent.Type.StyleChange,
            Qc.QEvent.Type.Polish,
        ):
            self.updateGeometry()


class CanvasTab(Qw.QWidget):
    """Result tab holding optional controls, verdict banner, notes, sortable table, and figure."""

    DENSE_POINTS = 2000

    def __init__(self, placeholder: str = "Run an analysis to see results here.") -> None:
        super().__init__()
        self._placeholder = placeholder
        self._layout = vbox(parent=self, margins=(0, 0, 0, 0))
        self.canvas = self._verdict = self._verdict_level = self._series = self._views = (
            self._resolution
        ) = self.bar_lead = self.rule = None
        self.bar_tail, self.bar_top = [], []
        self._show_placeholder()
        theme_manager().themeChanged.connect(self._retheme)
        _follow_language(self)

    def _relanguage(self) -> None:
        if self.canvas is not None:
            from .uilang import figure_texts

            figure_texts(self.canvas.figure)
            self.canvas.draw_idle()

    def _retheme(self, dark: bool) -> None:
        if self._verdict is not None:
            _style_verdict(self._verdict, self._verdict_level, dark)
        if self.canvas is not None:
            apply_figure_theme(self.canvas.figure, dark)
            self.canvas.draw_idle()

    def _show_placeholder(self) -> None:
        card = cfg(Qw.QFrame(), objectName="emptyStateCard", minimumWidth=320, maximumWidth=460)
        card.setSizePolicy(Qw.QSizePolicy.Policy.Preferred, Qw.QSizePolicy.Policy.Minimum)
        badge = cfg(
            Qw.QLabel("✦"),
            objectName="emptyStateBadge",
            alignment=Qc.Qt.AlignmentFlag.AlignCenter,
            fixedSize=(36, 36),
        )
        body = cfg(
            WrappedLabel(self._placeholder, target_width=364, min_width=260),
            objectName="emptyStateBody",
            alignment=Qc.Qt.AlignmentFlag.AlignCenter,
        )
        lay = vbox(
            (badge, 0, Qc.Qt.AlignmentFlag.AlignHCenter),
            body,
            parent=card,
            margins=(28, 24, 28, 26),
            spacing=14,
        )
        lay.setSizeConstraint(Qw.QLayout.SizeConstraint.SetMinimumSize)
        holder = vbox(
            None,
            (card, 0, Qc.Qt.AlignmentFlag.AlignHCenter),
            None,
            margins=(24, 24, 24, 24),
            wrap=True,
        )
        holder.layout().setStretch(0, 10)
        holder.layout().setStretch(2, 13)
        self._layout.addWidget(holder, 1)

    def clear(self) -> None:
        import matplotlib.pyplot as plt

        going = {self._layout.itemAt(i).widget() for i in range(self._layout.count())}
        for kept in (self.bar_lead, *self.bar_tail):
            if kept is not None and kept.parentWidget() in going:
                kept.hide()
                kept.setParent(self)
        while self._layout.count():
            if (w := self._layout.takeAt(0).widget()) is not None:
                w.setParent(None)
                w.deleteLater()
        if self.canvas is not None:
            plt.close(self.canvas.figure)
        self.canvas = self._series = self._views = self._verdict = self._verdict_level = None

    def reset(self) -> None:
        """Back to the empty tab, with the words that say what fills it."""
        self.clear()
        self._show_placeholder()

    def show_message(self, *lines: str) -> None:
        self.clear()
        for text in lines:
            self._layout.addWidget(cfg(Qw.QLabel(text), wordWrap=True, styleSheet="padding:6px;"))
        self._layout.addStretch(1)

    def show_figure(self, fig: Any, top_widget: Qw.QWidget | None = None) -> None:
        self.show_result(fig=fig, top_widget=top_widget)

    def show_timeseries(
        self,
        render: Callable[[pd.DataFrame], Any],
        data: pd.DataFrame,
        *,
        default: str | None = None,
        **kwargs: Any,
    ) -> None:
        self._series, self._views = (render, data, {"_default": default, **kwargs}), None
        self._draw_series()

    def show_views(
        self,
        views: dict[str, tuple[Callable[[pd.DataFrame], Any], pd.DataFrame, dict[str, Any]]],
        current: str,
        label: str = "Method",
    ) -> None:
        render, data, kwargs = views[current]
        self._series, self._views = (
            (render, data, {"_default": None, **kwargs}),
            (label, views, current),
        )
        self._draw_series()

    def _usable_resolutions(self, data: pd.DataFrame) -> list[tuple[str, str | None, bool]]:
        idx = _time_index(data)
        step = _step_seconds(idx) if idx is not None else 0.0
        span = (
            float((idx.max() - idx.min()).total_seconds()) if idx is not None and len(idx) else 0.0
        )
        return [
            (
                lbl,
                rule,
                rule is None or (idx is not None and secs > step * 1.01 and span >= 2 * secs),
            )
            for lbl, rule, secs in RESOLUTIONS
        ]

    def _dense_default(self, data: pd.DataFrame) -> str:
        idx = _time_index(data)
        return (
            "Daily"
            if idx is not None and len(idx) > self.DENSE_POINTS and _step_seconds(idx) < 86400
            else "As recorded"
        )

    def _draw_series(self) -> None:
        if self._series is None:
            return
        render, data, opts = self._series
        kwargs = {k: v for k, v in opts.items() if k != "_default"}
        options = self._usable_resolutions(data)
        usable = {lbl: rule for lbl, rule, ok in options if ok}
        label = self._resolution or opts.get("_default") or self._dense_default(data)
        label = label if label in usable else "As recorded"
        bar, groups, views = Qw.QWidget(), [], self._views
        if views is not None and len(views[1]) > 1:
            title, results, shown = views

            def picked(key: str) -> None:
                r_, d_, kw_ = results[key]
                self._series, self._views = (
                    (r_, d_, {"_default": None, **kw_}),
                    (title, results, key),
                )
                Qc.QTimer.singleShot(0, self._draw_series)

            groups.append(
                hbox(
                    Qw.QLabel(title),
                    make_combo(
                        list(results),
                        current=shown,
                        tip="Which of the results to draw.",
                        on_change=picked,
                    ),
                    margins=(0, 0, 0, 0),
                    wrap=True,
                )
            )
        combo = NoWheelComboBox()
        for name, _, ok in options:
            combo.addItem(name)
            if not ok:
                cfg(
                    combo.model().item(combo.count() - 1),
                    enabled=False,
                    toolTip="Not coarser than the record's own time step, or too few points.",
                )
        cfg(
            combo,
            currentText=label,
            toolTip="Draw the figure at this time step: each period's mean of every series\n(bands too). Only the figure changes; the result and its export do not.",
        )
        if _time_index(data) is not None:
            groups.append(hbox(Qw.QLabel("Resolution"), combo, margins=(0, 0, 0, 0), wrap=True))
        if self.bar_lead is not None or self.bar_tail:
            flow = cfg(FlowLayout(bar, spacing=12, center=True), contentsMargins=(4, 2, 4, 0))
            for w in [self.bar_lead, *groups, *self.bar_tail]:
                if w is not None:
                    flow.addWidget(w)
                    if w in self.bar_top:
                        flow.setAlignment(w, Qc.Qt.AlignmentFlag.AlignTop)
                    w.show()
        else:
            row = hbox(parent=bar, margins=(4, 2, 4, 0))
            for i, w in enumerate(groups):
                if i:
                    row.addSpacing(12)
                row.addWidget(w)
            row.addStretch(1)
        combo.currentTextChanged.connect(
            lambda name: (
                setattr(self, "_resolution", name),
                Qc.QTimer.singleShot(0, self._draw_series),
            )
        )
        try:
            self.rule = usable[label]
            fig = render(resample_frame(data, self.rule))
        except Exception:  # noqa: BLE001
            if usable[label] is None:
                raise
            logging.getLogger(__name__).exception("Figure at %s failed", label)
            self._resolution, self.rule = "As recorded", None
            fig = render(data)
            combo.blockSignals(True)
            combo.setCurrentText("As recorded")
            combo.blockSignals(False)
        series = self._series
        self.show_result(fig, top_widget=bar, **kwargs)
        self._series, self._views = series, views

    def show_result(
        self,
        fig: Any = None,
        *,
        verdict: tuple[str, str] | None = None,
        lines: list[str] | None = None,
        header: list[str] | None = None,
        rows: list[list[Any]] | None = None,
        export_fn: Any = None,
        top_widget: Qw.QWidget | None = None,
        own_words: bool = False,
    ) -> None:
        self.clear()
        if top_widget is not None:
            self._layout.addWidget(top_widget)
        if export_fn is not None:
            self._layout.addWidget(
                cfg(make_btn("⬇  Export data (CSV)", export_fn), maximumWidth=190)
            )
        if verdict is not None:
            level, text = verdict
            lbl = cfg(Qw.QLabel(text), wordWrap=True)
            _style_verdict(lbl, level)
            self._verdict, self._verdict_level = lbl, level
            self._layout.addWidget(lbl)
        for text in lines or []:
            self._layout.addWidget(cfg(Qw.QLabel(text), wordWrap=True))
        if header and rows:
            table = cfg(
                Qw.QTableWidget(),
                editTriggers=Qw.QTableWidget.EditTrigger.NoEditTriggers,
                maximumHeight=300,
                contextMenuPolicy=Qc.Qt.ContextMenuPolicy.CustomContextMenu,
                on={"customContextMenuRequested": table_context_menu},
            )
            fill_sortable(table, list(header), [list(row) for row in rows])
            if own_words:
                from .uilang import translate_cells

                translate_cells(table)
            self._layout.addWidget(table)
        if fig is not None:
            fig = as_figure(fig)
            adaptive_layout(fig)
            apply_figure_theme(fig, theme_manager().dark)
            from ._toolbar import ThemedToolbar
            from .figure_interact import readout as _fig_readout
            from .uilang import figure_texts

            figure_texts(fig)
            self.canvas = _canvas_class()(fig)
            hover = cfg(
                Qw.QLabel(""),
                styleSheet=hint_style(),
                alignment=Qc.Qt.AlignmentFlag.AlignLeft | Qc.Qt.AlignmentFlag.AlignBottom,
            )
            self._layout.addWidget(ThemedToolbar(self.canvas, self))
            self._layout.addWidget(self.canvas, 1)
            self._layout.addWidget(hover)
            self.canvas.mpl_connect(
                "motion_notify_event", lambda e: hover.setText(_fig_readout(fig, e))
            )
            self.canvas.mpl_connect("figure_leave_event", lambda _e: hover.setText(""))
            self.canvas.draw_idle()
        else:
            self._layout.addStretch(1)


class SmoothProgress(Qw.QWidget):
    """Thin animated progress bar that creeps while quiet and fades out on completion."""

    SCALE, CREEP = 10, 8.0

    def __init__(self, parent=None, height: int = 6):
        super().__init__(parent)
        self.bar = cfg(
            Qw.QProgressBar(),
            range=(0, 100 * self.SCALE),
            value=0,
            textVisible=False,
            fixedHeight=height,
        )
        vbox(None, self.bar, None, parent=self, margins=(0, 0, 0, 0))
        cfg(self, minimumWidth=96, maximumWidth=180)
        self._shade = cfg(Qw.QGraphicsOpacityEffect(self.bar), opacity=0.0)
        self.bar.setGraphicsEffect(self._shade)
        self._moving = cfg(
            Qc.QPropertyAnimation(self.bar, b"value", self),
            easingCurve=Qc.QEasingCurve.Type.OutCubic,
        )
        self._fading = cfg(
            Qc.QPropertyAnimation(self._shade, b"opacity", self),
            easingCurve=Qc.QEasingCurve.Type.InOutQuad,
            on={"finished": self._faded},
        )
        self._creep = cfg(Qc.QTimer(self), interval=100, on={"timeout": self._step})
        self._hold = cfg(
            Qc.QTimer(self),
            singleShot=True,
            on={"timeout": lambda: self._run_anim(self._fading, self._shade.opacity(), 0.0, 450)},
        )
        self._pct, self._at, self._running = 0, 0.0, False
        self.restyle()

    def value(self) -> int:
        return int(self._pct)

    def running(self) -> bool:
        return self._running

    @staticmethod
    def _run_anim(anim: Qc.QPropertyAnimation, start: Any, end: Any, ms: int) -> None:
        anim.stop()
        cfg(anim, startValue=start, endValue=end, duration=ms)
        anim.start()

    def start(self) -> None:
        if self._running:
            return
        self._hold.stop()
        self._moving.stop()
        self._pct, self._at, self._running = 0, time.monotonic(), True
        self._run_anim(
            self._moving, self.bar.value(), 0, 200
        ) if self._shade.opacity() > 0.0 and self.bar.value() > 0 else self.bar.setValue(0)
        self._run_anim(self._fading, self._shade.opacity(), 1.0, 180)
        self._creep.start()

    def report(self, pct) -> None:
        if not self._running:
            self.start()
        if (pct := max(0, min(100, int(pct)))) <= self._pct:
            return
        self._pct, self._at = pct, time.monotonic()
        if (end := pct * self.SCALE) > (cur := self.bar.value()):
            self._run_anim(self._moving, cur, end, int(min(900, 220 + 0.6 * (end - cur))))

    def finish(self, done: bool = True) -> None:
        if not self._running:
            return
        self._running = False
        self._creep.stop()
        if done:
            self.report_end()
            self._hold.start(900 + self._moving.duration())
        else:
            self._hold.start(250)

    def report_end(self) -> None:
        self._pct = 100
        if (end := 100 * self.SCALE) > (cur := self.bar.value()):
            self._run_anim(self._moving, cur, end, int(min(700, 220 + 0.6 * (end - cur))))

    def _step(self) -> None:
        if (
            self._moving.state() == Qc.QAbstractAnimation.State.Running
            or time.monotonic() - self._at < 0.8
        ):
            return
        cap = int((self._pct + min(self.CREEP, (100 - self._pct) * 0.3)) * self.SCALE)
        if (cur := self.bar.value()) < cap:
            self.bar.setValue(cur + max(1, (cap - cur) // 40))

    def _faded(self) -> None:
        if not self._running and self._shade.opacity() <= 0.01:
            self.bar.setValue(0)
            self._pct = 0

    def restyle(self) -> None:
        pal, role = Qw.QApplication.palette(), Qg.QPalette.ColorRole
        accent = pal.color(role.Accent) if hasattr(role, "Accent") else pal.color(role.Highlight)
        g, ink = pal.color(role.Window), pal.color(role.WindowText)
        t = 0.16 if g.lightnessF() < 0.5 else 0.12
        track = Qg.QColor.fromRgbF(
            *(
                a + (b - a) * t
                for a, b in zip(
                    (g.redF(), g.greenF(), g.blueF()),
                    (ink.redF(), ink.greenF(), ink.blueF()),
                    strict=True,
                )
            )
        )
        r = self.bar.height() // 2
        self.bar.setStyleSheet(
            f"QProgressBar {{ border: none; border-radius: {r}px; background: {track.name()}; }} QProgressBar::chunk {{ border-radius: {r}px; background: {accent.name()}; }}"
        )

    def changeEvent(self, e) -> None:  # noqa: N802
        super().changeEvent(e)
        if e.type() == Qc.QEvent.Type.PaletteChange:
            self.restyle()
