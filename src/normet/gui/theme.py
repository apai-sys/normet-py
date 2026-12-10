"""Light and dark appearance for the GUI, and the figures that follow it.

The window follows the
system's appearance (macOS / Windows / Linux dark mode, through Qt's colour
scheme) unless View → Appearance pins it to Light or Dark.

Figures are always *drawn* in the light colours of :mod:`normet.viz.style` (or
matplotlib's defaults, for one drawn without it) — normet's plotting helpers,
the HTML report and scripts all share one look — and a
figure shown on a dark window is recoloured in place by
:func:`apply_figure_theme`: its faces, text, ticks, spines, grid and any mark
drawn in black ink. Colours that carry data (a series' own colour, a colour
map) are left alone. Every change is recorded on the figure, so
:func:`light_figure` can put it back for the time a figure is saved: an
exported PNG/PDF is on a white page with dark ink whatever the window shows.
"""

from __future__ import annotations

import contextlib
import os
import tempfile
from collections.abc import Callable, Iterator
from typing import Any

from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, QSettings, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPalette, QPen
from PySide6.QtWidgets import QApplication

#: The dark theme's figure colours.
DARK = {
    "figure": "#1c1c1e",
    "axes": "#242426",
    "ink": "#f2f2f7",
    "tick": "#aeaeb2",
    "edge": "#48484a",
    "grid": "#38383a",
}

#: The light colours -- normet.viz.style's, and matplotlib's defaults -- mapped to the dark
#: theme's by role.
_TEXT = {"#000000": DARK["ink"], "#1a1a1a": DARK["ink"], "#333333": DARK["tick"]}
_LINE = {
    "#000000": DARK["ink"],
    "#1a1a1a": DARK["ink"],
    "#b0b0b0": DARK["grid"],
    "#e5e5ea": DARK["grid"],
}
_FACE = {"#ffffff": DARK["axes"]}
_EDGE = {
    "#000000": DARK["edge"],
    "#1a1a1a": DARK["edge"],
    "#262626": DARK["edge"],
    "#cccccc": DARK["edge"],
}
_COLLECTION = {"#000000": DARK["ink"], "#1a1a1a": DARK["ink"], "#ffffff": DARK["axes"]}

#: View → Appearance choices, as stored in QSettings.
APPEARANCES = ("system", "light", "dark")


def _settings() -> QSettings:
    return QSettings("apai-sys", "normet-gui")


def is_dark_mode(app: QApplication | None = None) -> bool:
    """Whether the application is showing a dark palette now."""
    app = app or QApplication.instance()  # type: ignore[assignment]
    if app is None:
        return False
    return app.palette().color(QPalette.ColorRole.Window).lightnessF() < 0.5


#: The muted secondary-text colour per theme: the light grey reads on the light
#: window, the dark theme's tick grey on the dark one. A fixed #8e8e93 is
#: legible on both but goes flat on dark.
MUTED = "#8e8e93"
MUTED_DARK = "#aeaeb2"


def muted_color(dark: bool | None = None) -> str:
    """The secondary-text colour for the window's theme; None asks the system."""
    if dark is None:
        dark = is_dark_mode()
    return MUTED_DARK if dark else MUTED


#: Paired colours for UI roles matching cume's Apple Sequoia palette (zero blue chrome).
ROLE_COLORS: dict[str, tuple[str, str]] = {
    "link": ("#3a3a3c", "#d1d1d6"),
    "note": ("#8a6d3b", "#e5c07b"),
    "ok": ("#248a3d", "#32d74b"),
    "warn": ("#b25e00", "#ff9f0a"),
    "fail": ("#c42b1c", "#ff6961"),
}


def role_color(role: str, dark: bool | None = None) -> str:
    """A UI role's colour for the window's theme; None asks the system."""
    if dark is None:
        dark = is_dark_mode()
    light, dark_hex = ROLE_COLORS[role]
    return dark_hex if dark else light


#: Cohesive Apple Sequoia neutral graphite/ivory surface tokens (1:1 parity with cume).
SURFACE_TOKENS: dict[str, tuple[str, str]] = {
    "canvas": ("#f5f5f7", "#1c1c1e"),
    "surface": ("#ffffff", "#262629"),
    "surface_alt": ("#f9f9fb", "#2c2c2f"),
    "surface_subtle": ("rgba(0, 0, 0, 0.04)", "rgba(255, 255, 255, 0.055)"),
    "input_bg": ("#ffffff", "#19191b"),
    "control_bg": ("rgba(255, 255, 255, 0.92)", "rgba(255, 255, 255, 0.075)"),
    "border": ("rgba(0, 0, 0, 0.11)", "rgba(255, 255, 255, 0.12)"),
    "border_subtle": ("rgba(0, 0, 0, 0.065)", "rgba(255, 255, 255, 0.07)"),
    "ink": ("#1d1d1f", "#f5f5f7"),
    "ink_muted": ("#6e6e73", "#98989d"),
    "ink_disabled": ("rgba(29, 29, 31, 0.34)", "rgba(245, 245, 247, 0.34)"),
    "accent": ("#2c2c2e", "#e5e5ea"),
    "accent_hover": ("#3a3a3c", "#f5f5f7"),
    "accent_pressed": ("#1c1c1e", "#d1d1d6"),
    "accent_soft": ("rgba(29, 29, 31, 0.075)", "rgba(245, 245, 247, 0.11)"),
    "accent_border": ("rgba(29, 29, 31, 0.20)", "rgba(245, 245, 247, 0.24)"),
    "btn_primary_bg": ("#2c2c2e", "#e5e5ea"),
    "btn_primary_fg": ("#ffffff", "#1c1c1e"),
    "btn_primary_hover": ("#3a3a3c", "#f5f5f7"),
    "btn_primary_pressed": ("#1c1c1e", "#d1d1d6"),
    "btn_checked_bg": ("rgba(29, 29, 31, 0.075)", "rgba(245, 245, 247, 0.12)"),
    "btn_checked_border": ("rgba(29, 29, 31, 0.20)", "rgba(245, 245, 247, 0.24)"),
    "hover": ("rgba(0, 0, 0, 0.045)", "rgba(255, 255, 255, 0.065)"),
    "pressed": ("rgba(0, 0, 0, 0.085)", "rgba(255, 255, 255, 0.11)"),
    "ok_soft": ("rgba(36, 138, 61, 0.09)", "rgba(50, 215, 75, 0.13)"),
    "warn_soft": ("rgba(178, 94, 0, 0.09)", "rgba(255, 159, 10, 0.14)"),
    "fail_soft": ("rgba(196, 43, 28, 0.09)", "rgba(255, 105, 97, 0.14)"),
    "scroll_handle": ("rgba(0, 0, 0, 0.16)", "rgba(255, 255, 255, 0.20)"),
    "scroll_hover": ("rgba(0, 0, 0, 0.30)", "rgba(255, 255, 255, 0.36)"),
}


def surface_tokens(dark: bool | None = None) -> dict[str, str]:
    """Return the theme's surface, border, ink, and accent tokens as a dict."""
    if dark is None:
        dark = is_dark_mode()
    idx = 1 if dark else 0
    return {k: pair[idx] for k, pair in SURFACE_TOKENS.items()}


_CHEVRON_PATHS: dict[tuple[str, bool, bool], str] = {}
_CHECKBOX_PATHS: dict[tuple[bool, bool, bool], str] = {}


def _arrow_url(direction: str, dark: bool, disabled: bool = False) -> str:
    """Render a crisp 24x24 anti-aliased up/down chevron PNG once per (dir, theme, state)."""
    key = (direction, dark, disabled)
    path = _CHEVRON_PATHS.get(key)
    if path and os.path.exists(path):
        return path.replace("\\", "/")
    try:
        img = QImage(24, 24, QImage.Format.Format_ARGB32)
        img.fill(Qt.GlobalColor.transparent)
        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if disabled:
            color = QColor(242, 242, 247, 72) if dark else QColor(29, 29, 31, 68)
        else:
            color = QColor("#aeaeb2" if dark else "#6e6e73")
        pen = QPen(color, 2.3)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        if direction == "up":
            p.drawPolyline([QPointF(5.5, 15.0), QPointF(12.0, 8.5), QPointF(18.5, 15.0)])
        else:
            p.drawPolyline([QPointF(5.5, 9.0), QPointF(12.0, 15.5), QPointF(18.5, 9.0)])
        p.end()
        tag = f"{direction}_{'dark' if dark else 'light'}{'_dis' if disabled else ''}"
        out = os.path.join(tempfile.gettempdir(), f"normet_qt_chevron_{tag}.png")
        img.save(out, "PNG")
        _CHEVRON_PATHS[key] = out
        return out.replace("\\", "/")
    except Exception:  # noqa: BLE001
        return ""


def _checkbox_url(checked: bool, dark: bool, disabled: bool = False) -> str:
    """Render a crisp 32x32 (@2x for 16px) macOS-style rounded checkbox PNG."""
    key = (checked, dark, disabled)
    path = _CHECKBOX_PATHS.get(key)
    if path and os.path.exists(path):
        return path.replace("\\", "/")
    try:
        img = QImage(32, 32, QImage.Format.Format_ARGB32)
        img.fill(Qt.GlobalColor.transparent)
        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(2.0, 2.0, 28.0, 28.0)
        if checked:
            fill = QColor("#e5e5ea" if dark else "#2c2c2e")
            if disabled:
                fill.setAlpha(110)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(fill)
            p.drawRoundedRect(rect, 7.0, 7.0)
            mark = (
                QColor(28, 28, 30, 190 if disabled else 255)
                if dark
                else QColor(255, 255, 255, 190 if disabled else 255)
            )
            pen = QPen(mark, 3.2)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            p.setPen(pen)
            p.drawPolyline([QPointF(8.5, 16.5), QPointF(13.8, 21.8), QPointF(23.5, 10.5)])
        else:
            if disabled:
                bg = QColor(255, 255, 255, 10) if dark else QColor(0, 0, 0, 8)
                bd = QColor(255, 255, 255, 36) if dark else QColor(0, 0, 0, 36)
            else:
                bg = QColor("#19191b" if dark else "#ffffff")
                bd = QColor(255, 255, 255, 68) if dark else QColor(0, 0, 0, 56)
            p.setPen(QPen(bd, 2.0))
            p.setBrush(bg)
            p.drawRoundedRect(rect, 7.0, 7.0)
        p.end()
        tag = f"{'on' if checked else 'off'}_{'dark' if dark else 'light'}{'_dis' if disabled else ''}"
        out = os.path.join(tempfile.gettempdir(), f"normet_qt_chk_{tag}.png")
        img.save(out, "PNG")
        _CHECKBOX_PATHS[key] = out
        return out.replace("\\", "/")
    except Exception:  # noqa: BLE001
        return ""


def workbench_stylesheet(dark: bool | None = None) -> str:
    """Unified, theme-aware Apple Sequoia Qt workbench stylesheet (1:1 parity with cume)."""
    if dark is None:
        dark = is_dark_mode()
    t = surface_tokens(dark)
    ok = role_color("ok", dark)
    warn = role_color("warn", dark)
    fail = role_color("fail", dark)
    chev_down = _arrow_url("down", dark, False)
    chev_up = _arrow_url("up", dark, False)
    chev_down_dis = _arrow_url("down", dark, True)
    chev_up_dis = _arrow_url("up", dark, True)
    chk_on = _checkbox_url(True, dark, False)
    chk_off = _checkbox_url(False, dark, False)
    chk_on_dis = _checkbox_url(True, dark, True)
    chk_off_dis = _checkbox_url(False, dark, True)
    chev_rule = (
        f"QComboBox::down-arrow {{ image: url({chev_down}); width: 10px; height: 10px; }}\n"
        f"QComboBox::down-arrow:disabled {{ image: url({chev_down_dis}); width: 10px; height: 10px; }}\n"
        f"QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{ image: url({chev_up}); width: 8px; height: 8px; }}\n"
        f"QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{ image: url({chev_down}); width: 8px; height: 8px; }}\n"
        f"QSpinBox::up-arrow:disabled, QDoubleSpinBox::up-arrow:disabled {{ image: url({chev_up_dis}); width: 8px; height: 8px; }}\n"
        f"QSpinBox::down-arrow:disabled, QDoubleSpinBox::down-arrow:disabled {{ image: url({chev_down_dis}); width: 8px; height: 8px; }}\n"
        f"QDockWidget#assistantDock QToolButton::menu-arrow {{ image: url({chev_down}); width: 8px; height: 8px; }}"
        if (chev_down and chev_up)
        else ""
    )
    chk_rule = (
        "QCheckBox { spacing: 7px; }\n"
        "QCheckBox::indicator, QTableWidget::indicator, QTableView::indicator, QListWidget::indicator { width: 15px; height: 15px; }\n"
        f"QCheckBox::indicator:unchecked, QTableWidget::indicator:unchecked, QTableView::indicator:unchecked, QListWidget::indicator:unchecked {{ image: url({chk_off}); }}\n"
        f"QCheckBox::indicator:checked, QTableWidget::indicator:checked, QTableView::indicator:checked, QListWidget::indicator:checked {{ image: url({chk_on}); }}\n"
        f"QCheckBox::indicator:unchecked:disabled, QTableWidget::indicator:unchecked:disabled, QTableView::indicator:unchecked:disabled, QListWidget::indicator:unchecked:disabled {{ image: url({chk_off_dis}); }}\n"
        f"QCheckBox::indicator:checked:disabled, QTableWidget::indicator:checked:disabled, QTableView::indicator:checked:disabled, QListWidget::indicator:checked:disabled {{ image: url({chk_on_dis}); }}"
        if (chk_on and chk_off)
        else ""
    )
    return f"""
QMainWindow, QDialog {{
    background-color: {t['canvas']};
    color: {t['ink']};
}}
QMainWindow::separator {{
    background-color: {t['border_subtle']};
    width: 1px;
    height: 1px;
}}
QMainWindow::separator:hover {{
    background-color: {t['btn_checked_border']};
}}
{chk_rule}
QTabWidget::pane {{
    background: transparent;
    border: none;
}}
QScrollArea {{
    background: transparent;
}}
QScrollArea > QWidget > QWidget {{
    background: transparent;
}}
QSplitter::handle {{
    background-color: {t['border_subtle']};
}}
QSplitter::handle:horizontal {{ width: 1px; }}
QSplitter::handle:vertical {{ height: 1px; }}
QSplitter::handle:hover {{ background-color: {t['btn_checked_border']}; }}
QGroupBox {{
    background-color: transparent;
    border: none;
    border-top: 1px solid {t['border_subtle']};
    border-radius: 0px;
    margin-top: 18px;
    padding: 8px 4px 4px 4px;
    font-weight: 600;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 2px;
    top: 2px;
    padding: 0 4px 0 0;
    color: {t['ink_muted']};
    font-weight: 600;
}}
QPushButton {{
    background-color: {t['control_bg']};
    color: {t['ink']};
    border: 1px solid {t['border']};
    border-radius: 6px;
    padding: 4px 10px;
}}
QPushButton:hover {{
    background-color: {t['surface']};
    border-color: {t['ink_muted']};
}}
QPushButton:pressed {{
    background-color: {t['pressed']};
}}
QPushButton:disabled {{
    color: {t['ink_disabled']};
    background-color: transparent;
    border-color: {t['border_subtle']};
}}
QPushButton:flat {{
    background-color: transparent;
    border: none;
    padding: 2px 4px;
}}
QPushButton:flat:hover {{
    background-color: {t['hover']};
    border-radius: 5px;
}}
QPushButton[variant="primary"] {{
    background-color: {t['btn_primary_bg']};
    color: {t['btn_primary_fg']};
    border: 1px solid {t['btn_primary_bg']};
    border-radius: 7px;
    font-weight: 600;
    padding: 7px 14px;
}}
QPushButton[variant="primary"]:hover {{
    background-color: {t['btn_primary_hover']};
    border-color: {t['btn_primary_hover']};
}}
QPushButton[variant="primary"]:pressed {{
    background-color: {t['btn_primary_pressed']};
    border-color: {t['btn_primary_pressed']};
}}
QPushButton[variant="primary"]:disabled {{
    background-color: {t['surface_subtle']};
    color: {t['ink_disabled']};
    border-color: {t['border_subtle']};
}}
QPushButton[variant="toggle"]:checked {{
    background-color: {t['btn_primary_bg']};
    color: {t['btn_primary_fg']};
    border: 1px solid {t['btn_primary_bg']};
    font-weight: 600;
}}
QPushButton[variant="pill"] {{
    background-color: {t['surface_subtle']};
    color: {t['ink']};
    border: 1px solid {t['border_subtle']};
    border-radius: 9px;
    padding: 3px 10px;
    font-size: 11px;
}}
QPushButton[variant="pill"]:hover {{
    background-color: {t['hover']};
    border-color: {t['border']};
}}
QPushButton[variant="pill"]:checked {{
    background-color: {t['btn_primary_bg']};
    color: {t['btn_primary_fg']};
    border-color: {t['btn_primary_bg']};
    font-weight: 600;
}}
QLineEdit, QPlainTextEdit, QComboBox {{
    background-color: {t['input_bg']};
    color: {t['ink']};
    border: 1px solid {t['border']};
    border-radius: 6px;
    padding: 3px 6px;
    selection-background-color: {t['accent_soft']};
    selection-color: {t['ink']};
}}
QSpinBox, QDoubleSpinBox {{
    background-color: {t['input_bg']};
    color: {t['ink']};
    border: 1px solid {t['border']};
    border-radius: 6px;
    padding: 2px 20px 2px 6px;
    selection-background-color: {t['accent_soft']};
    selection-color: {t['ink']};
}}
QSpinBox::up-button, QDoubleSpinBox::up-button {{
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: 18px;
    border: none;
    border-left: 1px solid {t['border_subtle']};
    border-top-right-radius: 5px;
    background: transparent;
}}
QSpinBox::down-button, QDoubleSpinBox::down-button {{
    subcontrol-origin: border;
    subcontrol-position: bottom right;
    width: 18px;
    border: none;
    border-left: 1px solid {t['border_subtle']};
    border-bottom-right-radius: 5px;
    background: transparent;
}}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{
    background-color: {t['hover']};
}}
QComboBox {{ padding-right: 20px; }}
QLineEdit:focus, QPlainTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    border-color: {t['btn_checked_border']};
}}
QLineEdit:disabled, QPlainTextEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{
    background-color: {t['surface_subtle']};
    color: {t['ink_disabled']};
    border-color: {t['border_subtle']};
}}
QComboBox::drop-down {{
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 18px;
    border: none;
}}
{chev_rule}
QComboBox QAbstractItemView {{
    background-color: {t['surface']};
    color: {t['ink']};
    border: 1px solid {t['border']};
    selection-background-color: {t['btn_checked_bg']};
    selection-color: {t['ink']};
    outline: none;
}}
QTableWidget, QTableView, QListWidget {{
    background-color: {t['surface']};
    alternate-background-color: {t['surface_alt']};
    color: {t['ink']};
    gridline-color: {t['border_subtle']};
    border: 1px solid {t['border_subtle']};
    border-radius: 8px;
    selection-background-color: {t['btn_checked_bg']};
    selection-color: {t['ink']};
}}
QHeaderView::section {{
    background-color: {t['surface_alt']};
    color: {t['ink_muted']};
    border: none;
    border-right: 1px solid {t['border_subtle']};
    border-bottom: 1px solid {t['border']};
    padding: 5px 8px;
    font-weight: 600;
    font-size: 11px;
}}
QTabBar::tab {{
    background: transparent;
    color: {t['ink_muted']};
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 4px 10px;
    margin: 2px 2px 2px 0;
    font-weight: 500;
}}
QTabBar::tab:hover {{
    background-color: {t['hover']};
    color: {t['ink']};
}}
QTabBar::tab:selected {{
    background-color: {t['surface']};
    color: {t['ink']};
    border-color: {t['border_subtle']};
    font-weight: 600;
}}
QStatusBar {{
    background-color: {t['canvas']};
    color: {t['ink_muted']};
    border-top: 1px solid {t['border_subtle']};
}}
QStatusBar::item {{ border: none; }}
QMenu {{
    background-color: {t['surface']};
    color: {t['ink']};
    border: 1px solid {t['border']};
    border-radius: 8px;
    padding: 4px;
}}
QMenu::item {{
    padding: 5px 22px 5px 12px;
    border-radius: 5px;
}}
QMenu::item:selected {{
    background-color: {t['btn_primary_bg']};
    color: {t['btn_primary_fg']};
}}
QMenu::item:disabled {{ color: {t['ink_disabled']}; }}
QMenu::separator {{
    height: 1px;
    background: {t['border_subtle']};
    margin: 4px 8px;
}}
QScrollBar:vertical {{ background: transparent; width: 9px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {t['scroll_handle']}; border-radius: 4px; min-height: 28px; }}
QScrollBar::handle:vertical:hover {{ background: {t['scroll_hover']}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: none; height: 0px; }}
QScrollBar:horizontal {{ background: transparent; height: 9px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {t['scroll_handle']}; border-radius: 4px; min-width: 28px; }}
QScrollBar::handle:horizontal:hover {{ background: {t['scroll_hover']}; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{ background: none; width: 0px; }}
QDockWidget {{
    background-color: {t['canvas']};
    color: {t['ink']};
}}
QDockWidget#assistantDock QToolButton {{
    background-color: {t['control_bg']};
    color: {t['ink']};
    border: 1px solid {t['border']};
    border-radius: 6px;
    padding: 2px 8px;
}}
QDockWidget#assistantDock QToolButton[popupMode="1"] {{ padding-right: 18px; }}
QDockWidget#assistantDock QToolButton:hover {{
    background-color: {t['surface']};
    border-color: {t['ink_muted']};
}}
QDockWidget#assistantDock QToolButton:checked {{
    background-color: {t['surface']};
    color: {t['ink']};
    border-color: {t['border']};
    font-weight: 600;
}}
QDockWidget::title {{
    background-color: {t['canvas']};
    color: {t['ink_muted']};
    border-bottom: 1px solid {t['border_subtle']};
    padding: 6px 10px;
    font-weight: 600;
}}
QLabel[badge="ok"] {{
    background-color: {t['ok_soft']};
    color: {ok};
    border-radius: 10px;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 600;
}}
QLabel[badge="warn"] {{
    background-color: {t['warn_soft']};
    color: {warn};
    border-radius: 10px;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 600;
}}
QLabel[badge="fail"] {{
    background-color: {t['fail_soft']};
    color: {fail};
    border-radius: 10px;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 600;
}}
QLabel[badge="muted"] {{
    background-color: {t['surface_subtle']};
    color: {t['ink_muted']};
    border-radius: 10px;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 500;
}}
"""


def on_theme(widget: Any, fn: Callable[[bool], None]) -> None:
    """Invoke ``fn(dark)`` immediately and whenever the theme changes while ``widget`` lives."""
    mgr = theme_manager()
    fn(mgr.dark)

    def _slot(dark: bool) -> None:
        try:
            fn(dark)
        except RuntimeError:
            pass

    mgr.themeChanged.connect(_slot)
    if hasattr(widget, "destroyed"):
        widget.destroyed.connect(lambda: _safe_disconnect(mgr.themeChanged, _slot))


def _safe_disconnect(sig: Any, slot: Any) -> None:
    try:
        sig.disconnect(slot)
    except (RuntimeError, TypeError):
        pass


def apply_workbench_theme(widget: Any) -> None:
    """Apply :func:`workbench_stylesheet` and neutral Sequoia highlight palette to a window."""

    def _apply(dark: bool, w: Any = widget) -> None:
        t = surface_tokens(dark)
        pal = QPalette(w.palette())
        pal.setColor(QPalette.ColorRole.Highlight, QColor(t["btn_primary_bg"]))
        pal.setColor(QPalette.ColorRole.HighlightedText, QColor(t["btn_primary_fg"]))
        w.setPalette(pal)
        w.setStyleSheet(workbench_stylesheet(dark))

    on_theme(widget, _apply)


def _refresh_widget_palettes() -> None:
    """Let every widget that inherits its palette resolve it again, and every style
    sheet that names a palette role be applied again.

    A switch of the colour scheme changes the application's palette, and most widgets
    follow it; but a plain container that resolved its palette at its last polish keeps
    the old one until it is shown again -- the parameter panel and a scroll area's
    widget stayed light in a dark window (measured in cume, 2026-11-12: the window's
    palette #323232, theirs still #ececec). A palette with no roles of the widget's
    own is cleared, and its next polish resolves it against its parent's; a palette
    set on the widget (a category's colour, the print page's white) is its own and is
    left. A style sheet's ``palette(role)`` is resolved when the sheet is applied, so
    a sheet that names one -- the welcome cards' ``palette(base)`` -- is applied
    again, or the card keeps the light colour it was polished with.
    """
    app = QApplication.instance()
    if not isinstance(app, QApplication):
        return
    for w in app.allWidgets():
        try:
            if not int(w.palette().resolveMask()):
                w.setPalette(QPalette())
            sheet = w.styleSheet()
            if "palette(" in sheet:
                w.setStyleSheet(sheet)
        except RuntimeError:  # deleted while the list was walked
            pass


def _hex(color: Any) -> str | None:
    from matplotlib.colors import to_hex

    try:
        return to_hex(color, keep_alpha=False).lower()
    except (ValueError, TypeError):
        return None


def apply_figure_theme(fig: Any, dark: bool) -> None:
    """Show *fig* in the dark theme (``dark=True``) or as it was drawn.

    Going dark records each colour it changes on the figure; going light
    replays that record, so the figure returns exactly to its own colours.
    Applying the theme a figure already has does nothing.
    """
    if fig is None or bool(getattr(fig, "_normet_dark", False)) == dark:
        return
    if not dark:
        for setter, was in reversed(getattr(fig, "_normet_undo", [])):
            setter(was)
        fig._normet_undo = []
        import matplotlib as mpl

        tick = mpl.rcParams["xtick.color"]  # what the figure was drawn with
        for ax in fig.get_axes():
            ax.tick_params(colors=tick, which="both")
        fig._normet_dark = False
        return

    import numpy as np
    from matplotlib.collections import Collection
    from matplotlib.colors import to_rgba
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.text import Text

    undo: list[tuple[Callable[[Any], Any], Any]] = []

    def swap(get: Callable[[], Any], set_: Callable[[Any], Any], table: dict[str, str]) -> None:
        was = get()
        to = table.get(_hex(was) or "")
        if to is not None:
            set_(to)
            undo.append((set_, was))

    def swap_each(get: Callable[[], Any], set_: Callable[[Any], Any]) -> None:
        was = get()
        try:
            rows = np.asarray(was, dtype=float).reshape(-1, 4)
        except (ValueError, TypeError):  # "face", "none": not colours
            return
        to = [_COLLECTION.get(_hex(row) or "") for row in rows]
        if any(t is not None for t in to):
            set_(
                np.array(
                    [
                        to_rgba(t, alpha=row[3]) if t is not None else row
                        for t, row in zip(to, rows, strict=True)
                    ]
                )
            )
            undo.append((set_, was))

    swap(fig.get_facecolor, fig.set_facecolor, {"#ffffff": DARK["figure"]})
    for artist in fig.findobj():
        if artist is fig.patch:
            continue
        if isinstance(artist, Text):
            swap(artist.get_color, artist.set_color, _TEXT)
        elif isinstance(artist, Line2D):
            swap(artist.get_color, artist.set_color, _LINE)
            swap(artist.get_markeredgecolor, artist.set_markeredgecolor, _LINE)
            swap(artist.get_markerfacecolor, artist.set_markerfacecolor, _LINE)
        elif isinstance(artist, Patch):
            swap(artist.get_facecolor, artist.set_facecolor, _FACE)
            swap(artist.get_edgecolor, artist.set_edgecolor, _EDGE)
        elif isinstance(artist, Collection) and artist.get_array() is None:
            # One coloured by its values (a heat map, points by a variable) is in
            # the data's colours; setting them would end its mapping.
            swap_each(artist.get_edgecolor, artist.set_edgecolor)
            swap_each(artist.get_facecolor, artist.set_facecolor)
    for ax in fig.get_axes():
        # Through tick_params, so ticks made later (a zoom, a pan) are coloured too.
        ax.tick_params(colors=DARK["tick"], which="both")
    fig._normet_undo = undo
    fig._normet_dark = True


@contextlib.contextmanager
def light_figure(fig: Any) -> Iterator[None]:
    """For the time a figure is written to a file, the colours it was drawn in."""
    dark = bool(getattr(fig, "_normet_dark", False))
    apply_figure_theme(fig, False)
    try:
        yield
    finally:
        apply_figure_theme(fig, dark)


def stored_appearance() -> str:
    value = str(_settings().value("appearance", "system"))
    return value if value in APPEARANCES else "system"


def can_set_appearance() -> bool:
    """Whether this Qt lets the application choose its own colour scheme (6.8+)."""
    app = QApplication.instance()
    return app is not None and hasattr(app.styleHints(), "setColorScheme")


class ThemeManager(QObject):
    """Tells the windows when the application turns light or dark.

    ``themeChanged(dark)`` is emitted on a change of the system's appearance
    and on a View → Appearance choice; widgets that draw figures connect to it.
    """

    themeChanged = Signal(bool)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent or QApplication.instance())
        self._dark = is_dark_mode()
        app = QApplication.instance()
        if app is not None:
            hints = app.styleHints()
            if hasattr(hints, "colorSchemeChanged"):
                hints.colorSchemeChanged.connect(lambda _scheme: self._check())
            app.installEventFilter(self)

    @property
    def dark(self) -> bool:
        return self._dark

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        if event.type() == QEvent.Type.ApplicationPaletteChange:
            self._check()
        return super().eventFilter(watched, event)

    def _check(self) -> None:
        dark = is_dark_mode()
        if dark != self._dark:
            self._dark = dark
            # The palette has changed under the widgets: some resolved it at their
            # last polish and a style sheet resolved palette(role) when it was applied,
            # so both are given the new one before anything redraws.
            _refresh_widget_palettes()
            self.themeChanged.emit(dark)

    def set_appearance(self, appearance: str) -> None:
        """Pin the window to "light" or "dark", or follow the "system"; remembered."""
        if appearance not in APPEARANCES:
            raise ValueError(f"appearance must be one of {APPEARANCES}, not {appearance!r}")
        _settings().setValue("appearance", appearance)
        apply_stored_appearance()
        self._check()


def apply_stored_appearance() -> None:
    """Set the application's colour scheme from the stored View → Appearance choice."""
    if not can_set_appearance():
        return
    scheme = {
        "system": Qt.ColorScheme.Unknown,
        "light": Qt.ColorScheme.Light,
        "dark": Qt.ColorScheme.Dark,
    }[stored_appearance()]
    QApplication.instance().styleHints().setColorScheme(scheme)  # type: ignore[union-attr]


_MANAGER: ThemeManager | None = None


def theme_manager() -> ThemeManager:
    """The application's one ThemeManager, made on first use."""
    global _MANAGER
    if _MANAGER is not None:
        from shiboken6 import isValid

        if not isValid(_MANAGER):
            _MANAGER = None
    if _MANAGER is None:
        _MANAGER = ThemeManager()
    return _MANAGER
