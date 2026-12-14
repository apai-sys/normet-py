"""Light and dark appearance for the GUI, Sequoia workbench tokens, and figure theming."""

from __future__ import annotations

import contextlib
import os
import tempfile
from collections.abc import Callable, Iterator
from typing import Any

from PySide6 import QtCore as Qc
from PySide6 import QtGui as Qg
from PySide6 import QtWidgets as Qw

DARK = {
    "figure": "#1c1c1e",
    "axes": "#242426",
    "ink": "#f2f2f7",
    "tick": "#aeaeb2",
    "edge": "#48484a",
    "grid": "#38383a",
}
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
APPEARANCES = ("system", "light", "dark")
MUTED, MUTED_DARK = "#8e8e93", "#aeaeb2"
ROLE_COLORS: dict[str, tuple[str, str]] = {
    "link": ("#3a3a3c", "#d1d1d6"),
    "note": ("#8a6d3b", "#e5c07b"),
    "ok": ("#248a3d", "#32d74b"),
    "warn": ("#b25e00", "#ff9f0a"),
    "fail": ("#c42b1c", "#ff6961"),
}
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
_CHEVRON_PATHS: dict[tuple[str, bool, bool], str] = {}
_CHECKBOX_PATHS: dict[tuple[bool, bool, bool], str] = {}


def _settings() -> Qc.QSettings:
    return Qc.QSettings("apai-sys", "normet-gui")


def _sequoia_palette(dark: bool) -> Qg.QPalette:
    """Build an explicit Apple Sequoia neutral QPalette so Light/Dark switches apply everywhere."""
    t = surface_tokens(dark)
    pal = Qg.QPalette()
    r = Qg.QPalette.ColorRole
    mapping = {
        r.Window: t["canvas"],
        r.WindowText: t["ink"],
        r.Base: t["surface"],
        r.AlternateBase: t["surface_alt"],
        r.ToolTipBase: t["surface"],
        r.ToolTipText: t["ink"],
        r.Text: t["ink"],
        r.PlaceholderText: MUTED_DARK if dark else MUTED,
        r.Button: t["surface_alt"] if dark else t["surface"],
        r.ButtonText: t["ink"],
        r.Mid: "#3a3a3c" if dark else "#d1d1d6",
        r.Dark: "#48484a" if dark else "#aeaeb2",
        r.Highlight: t["btn_primary_bg"],
        r.HighlightedText: t["btn_primary_fg"],
        r.Link: role_color("link", dark),
    }
    for role, col in mapping.items():
        pal.setColor(role, Qg.QColor(col))
    if hasattr(r, "Accent"):
        pal.setColor(r.Accent, Qg.QColor(t["btn_primary_bg"]))
    return pal


def is_dark_mode(app: Qw.QApplication | None = None) -> bool:
    """Whether the application is showing a dark palette now."""
    app = app or Qw.QApplication.instance()  # type: ignore[assignment]
    if app is None:
        return False
    if app.palette().color(Qg.QPalette.ColorRole.Window).lightnessF() < 0.5:
        return True
    hints = app.styleHints()
    if hasattr(hints, "colorScheme"):
        try:
            if hints.colorScheme() == Qc.Qt.ColorScheme.Dark:
                return True
        except Exception:  # noqa: BLE001
            pass
    return False


def muted_color(dark: bool | None = None) -> str:
    """Secondary-text colour for the window's theme."""
    return MUTED_DARK if (is_dark_mode() if dark is None else dark) else MUTED


def role_color(role: str, dark: bool | None = None) -> str:
    """UI role colour for the window's theme."""
    return ROLE_COLORS[role][1 if (is_dark_mode() if dark is None else dark) else 0]


def surface_tokens(dark: bool | None = None) -> dict[str, str]:
    """Return the theme's surface, border, ink, and accent tokens as a dict."""
    idx = 1 if (is_dark_mode() if dark is None else dark) else 0
    return {k: pair[idx] for k, pair in SURFACE_TOKENS.items()}


def _render_icon(
    cache: dict, key: tuple, size: int, filename: str, draw: Callable[[Qg.QPainter], None]
) -> str:
    if (path := cache.get(key)) and os.path.exists(path):
        return path.replace("\\", "/")
    try:
        img = Qg.QImage(size, size, Qg.QImage.Format.Format_ARGB32)
        img.fill(Qc.Qt.GlobalColor.transparent)
        p = Qg.QPainter(img)
        p.setRenderHint(Qg.QPainter.RenderHint.Antialiasing)
        draw(p)
        p.end()
        out = os.path.join(tempfile.gettempdir(), filename)
        img.save(out, "PNG")
        cache[key] = out
        return out.replace("\\", "/")
    except Exception:  # noqa: BLE001
        return ""


def _round_pen(color: Qg.QColor, width: float) -> Qg.QPen:
    pen = Qg.QPen(color, width)
    pen.setCapStyle(Qc.Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qc.Qt.PenJoinStyle.RoundJoin)
    return pen


def _arrow_url(direction: str, dark: bool, disabled: bool = False) -> str:
    def draw(p: Qg.QPainter) -> None:
        col = (
            (Qg.QColor(242, 242, 247, 72) if dark else Qg.QColor(29, 29, 31, 68))
            if disabled
            else Qg.QColor("#aeaeb2" if dark else "#6e6e73")
        )
        p.setPen(_round_pen(col, 2.3))
        ys = (15.0, 8.5, 15.0) if direction == "up" else (9.0, 15.5, 9.0)
        p.drawPolyline([Qc.QPointF(5.5, ys[0]), Qc.QPointF(12.0, ys[1]), Qc.QPointF(18.5, ys[2])])

    tag = f"{direction}_{'dark' if dark else 'light'}{'_dis' if disabled else ''}"
    return _render_icon(
        _CHEVRON_PATHS, (direction, dark, disabled), 24, f"normet_qt_chevron_{tag}.png", draw
    )


def _checkbox_url(checked: bool, dark: bool, disabled: bool = False) -> str:
    def draw(p: Qg.QPainter) -> None:
        rect = Qc.QRectF(2.0, 2.0, 28.0, 28.0)
        if checked:
            fill = Qg.QColor("#e5e5ea" if dark else "#2c2c2e")
            if disabled:
                fill.setAlpha(110)
            p.setPen(Qc.Qt.PenStyle.NoPen)
            p.setBrush(fill)
            p.drawRoundedRect(rect, 7.0, 7.0)
            mark = (
                Qg.QColor(28, 28, 30, 190 if disabled else 255)
                if dark
                else Qg.QColor(255, 255, 255, 190 if disabled else 255)
            )
            p.setPen(_round_pen(mark, 3.2))
            p.drawPolyline([Qc.QPointF(8.5, 16.5), Qc.QPointF(13.8, 21.8), Qc.QPointF(23.5, 10.5)])
        else:
            bg = (
                (Qg.QColor(255, 255, 255, 10) if dark else Qg.QColor(0, 0, 0, 8))
                if disabled
                else Qg.QColor("#19191b" if dark else "#ffffff")
            )
            bd = (
                (Qg.QColor(255, 255, 255, 36) if dark else Qg.QColor(0, 0, 0, 36))
                if disabled
                else (Qg.QColor(255, 255, 255, 68) if dark else Qg.QColor(0, 0, 0, 56))
            )
            p.setPen(Qg.QPen(bd, 2.0))
            p.setBrush(bg)
            p.drawRoundedRect(rect, 7.0, 7.0)

    tag = f"{'on' if checked else 'off'}_{'dark' if dark else 'light'}{'_dis' if disabled else ''}"
    return _render_icon(
        _CHECKBOX_PATHS, (checked, dark, disabled), 32, f"normet_qt_chk_{tag}.png", draw
    )


def workbench_stylesheet(dark: bool | None = None) -> str:
    """Unified, theme-aware Apple Sequoia Qt workbench stylesheet (1:1 parity with cume)."""
    dark = is_dark_mode() if dark is None else dark
    t = surface_tokens(dark)
    ok, warn, fail = (role_color(r, dark) for r in ("ok", "warn", "fail"))
    cd, cu, cdd, cud = (_arrow_url(d, dark, dis) for dis in (False, True) for d in ("down", "up"))
    co, cf, cod, cfd = (_checkbox_url(c, dark, dis) for dis in (False, True) for c in (True, False))
    chev_rule = (
        f"QComboBox::down-arrow {{ image: url({cd}); width: 10px; height: 10px; }}\n"
        f"QComboBox::down-arrow:disabled {{ image: url({cdd}); width: 10px; height: 10px; }}\n"
        f"QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{ image: url({cu}); width: 8px; height: 8px; }}\n"
        f"QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{ image: url({cd}); width: 8px; height: 8px; }}\n"
        f"QSpinBox::up-arrow:disabled, QDoubleSpinBox::up-arrow:disabled {{ image: url({cud}); width: 8px; height: 8px; }}\n"
        f"QSpinBox::down-arrow:disabled, QDoubleSpinBox::down-arrow:disabled {{ image: url({cdd}); width: 8px; height: 8px; }}\n"
        f"QDockWidget#assistantDock QToolButton::menu-arrow {{ image: url({cd}); width: 8px; height: 8px; }}"
        if (cd and cu)
        else ""
    )
    ind = "QCheckBox::indicator{s}, QTableWidget::indicator{s}, QTableView::indicator{s}, QListWidget::indicator{s}"
    chk_rule = (
        f"QCheckBox {{ spacing: 7px; }}\n"
        f"{ind.format(s='')} {{ width: 15px; height: 15px; }}\n"
        f"{ind.format(s=':unchecked')} {{ image: url({cf}); }}\n"
        f"{ind.format(s=':checked')} {{ image: url({co}); }}\n"
        f"{ind.format(s=':unchecked:disabled')} {{ image: url({cfd}); }}\n"
        f"{ind.format(s=':checked:disabled')} {{ image: url({cod}); }}"
        if (co and cf)
        else ""
    )
    return f"""
QMainWindow, QDialog, QDockWidget {{ background-color: {t["canvas"]}; color: {t["ink"]}; }}
QMainWindow::separator, QSplitter::handle {{ background-color: {t["border_subtle"]}; }}
QMainWindow::separator {{ width: 1px; height: 1px; }}
QSplitter::handle:horizontal {{ width: 1px; }}
QSplitter::handle:vertical {{ height: 1px; }}
QMainWindow::separator:hover, QSplitter::handle:hover {{ background-color: {t["btn_checked_border"]}; }}
QWidget#workbenchBar {{ background-color: {t["canvas"]}; border-bottom: 1px solid {t["border_subtle"]}; }}
QWidget#workbenchBar QPushButton {{ background-color: transparent; border: 1px solid transparent; border-radius: 6px; padding: 4px 8px; color: {t["ink"]}; font-weight: 500; }}
QWidget#workbenchBar QPushButton:hover {{ background-color: {t["hover"]}; border-color: {t["border_subtle"]}; }}
QWidget#workbenchBar QPushButton:pressed {{ background-color: {t["pressed"]}; }}
QWidget#workbenchBar QPushButton:disabled {{ background-color: transparent; border-color: transparent; color: {t["ink_disabled"]}; }}
QWidget#workbenchBar QPushButton:checked {{ background-color: {t["surface"]}; color: {t["ink"]}; border-color: {t["border"]}; font-weight: 600; }}
QWidget#workbenchBar QPushButton::menu-indicator {{ subcontrol-origin: padding; subcontrol-position: right center; right: 4px; }}
QWidget#panelRail {{ background-color: {t["canvas"]}; border-right: 1px solid {t["border_subtle"]}; }}
QTabBar#panelSegmentBar {{ background-color: {t["canvas"]}; border-bottom: 1px solid {t["border_subtle"]}; padding: 5px 6px; }}
QTabBar#panelSegmentBar::tab {{ background: transparent; color: {t["ink_muted"]}; border: 1px solid transparent; border-radius: 6px; padding: 4px 7px; margin: 1px; font-weight: 500; }}
QTabBar#panelSegmentBar::tab:hover {{ background-color: {t["hover"]}; color: {t["ink"]}; }}
QTabBar#panelSegmentBar::tab:selected {{ background-color: {t["surface"]}; color: {t["ink"]}; border-color: {t["border_subtle"]}; font-weight: 600; }}
QTabWidget#resultTabs::pane {{ background: transparent; border: none; border-top: 1px solid {t["border_subtle"]}; }}
QTabBar#pageTabBar {{ background: transparent; border: none; padding: 2px 10px 0 10px; }}
QTabBar#pageTabBar::tab {{ background: transparent; color: {t["ink_muted"]}; border: none; border-bottom: 2px solid transparent; border-radius: 0px; padding: 6px 11px; margin: 0 2px 0 0; font-weight: 500; }}
QTabBar#pageTabBar::tab:hover {{ color: {t["ink"]}; background-color: {t["hover"]}; border-top-left-radius: 5px; border-top-right-radius: 5px; }}
QTabBar#pageTabBar::tab:selected {{ color: {t["ink"]}; background: transparent; border-bottom: 2px solid {t["ink"]}; font-weight: 600; }}
QTabBar#pageTabBar QToolButton {{ background-color: {t["canvas"]}; border: 1px solid {t["border_subtle"]}; border-radius: 5px; margin: 2px; }}
QTabBar#pageTabBar QToolButton:hover {{ background-color: {t["hover"]}; }}
{chk_rule}
QTabWidget::pane {{ background: transparent; border: none; }}
QScrollArea, QScrollArea > QWidget > QWidget {{ background: transparent; }}
QGroupBox {{ background-color: transparent; border: none; border-top: 1px solid {t["border_subtle"]}; border-radius: 0px; margin-top: 18px; padding: 8px 4px 4px 4px; font-weight: 600; }}
QGroupBox[untitled="true"] {{ border-top: none; margin-top: 2px; padding-top: 2px; }}
QGroupBox::title {{ subcontrol-origin: margin; subcontrol-position: top left; left: 2px; top: 2px; padding: 0 4px 0 0; color: {t["ink_muted"]}; font-weight: 600; }}
QFrame#welcomeCard {{ background-color: {t["surface"]}; border: 1px solid {t["border_subtle"]}; border-radius: 12px; }}
QLabel#welcomeTitle {{ font-size: 20px; font-weight: 600; color: {t["ink"]}; }}
QLabel#welcomeLead {{ font-size: 13px; color: {t["ink_muted"]}; }}
QLabel#welcomeCardTitle {{ font-size: 13px; font-weight: 600; color: {t["ink"]}; }}
QPushButton#welcomeLink {{ background: transparent; border: none; border-radius: 6px; text-align: left; padding: 4px 6px; font-weight: 600; color: {t["ink"]}; }}
QPushButton#welcomeLink:hover {{ background-color: {t["hover"]}; }}
QPushButton#welcomeLink:disabled {{ color: {t["ink_disabled"]}; font-weight: 400; }}
QLabel#welcomeSub {{ color: {t["ink_muted"]}; font-size: 11px; padding-left: 6px; }}
QFrame#emptyStateCard {{ background-color: {t["surface"]}; border: 1px solid {t["border_subtle"]}; border-radius: 12px; }}
QLabel#emptyStateBadge {{ background-color: {t["surface_subtle"]}; color: {t["ink_muted"]}; border-radius: 10px; font-size: 16px; }}
QLabel#emptyStateBody {{ color: {t["ink_muted"]}; font-size: 13px; padding: 2px 4px 4px 4px; }}
QLabel[stepLight="true"] {{ font-size: 11px; color: {t["ink_muted"]}; padding: 1px 4px; border-radius: 4px; }}
QLabel[stepLight="true"]:hover {{ background-color: {t["hover"]}; color: {t["ink"]}; }}
QPushButton {{ background-color: {t["control_bg"]}; color: {t["ink"]}; border: 1px solid {t["border"]}; border-radius: 6px; padding: 4px 10px; }}
QPushButton:hover {{ background-color: {t["surface"]}; border-color: {t["ink_muted"]}; }}
QPushButton:pressed {{ background-color: {t["pressed"]}; }}
QPushButton:disabled {{ color: {t["ink_disabled"]}; background-color: transparent; border-color: {t["border_subtle"]}; }}
QPushButton:flat {{ background-color: transparent; border: none; padding: 2px 4px; }}
QPushButton:flat:hover {{ background-color: {t["hover"]}; border-radius: 5px; }}
QPushButton[variant="primary"] {{ background-color: {t["btn_primary_bg"]}; color: {t["btn_primary_fg"]}; border: 1px solid {t["btn_primary_bg"]}; border-radius: 7px; font-weight: 600; padding: 7px 14px; }}
QPushButton[variant="primary"]:hover {{ background-color: {t["btn_primary_hover"]}; border-color: {t["btn_primary_hover"]}; }}
QPushButton[variant="primary"]:pressed {{ background-color: {t["btn_primary_pressed"]}; border-color: {t["btn_primary_pressed"]}; }}
QPushButton[variant="primary"]:disabled {{ background-color: {t["surface_subtle"]}; color: {t["ink_disabled"]}; border-color: {t["border_subtle"]}; }}
QPushButton[variant="toggle"]:checked, QPushButton[variant="pill"]:checked {{ background-color: {t["btn_primary_bg"]}; color: {t["btn_primary_fg"]}; border: 1px solid {t["btn_primary_bg"]}; font-weight: 600; }}
QPushButton[variant="pill"] {{ background-color: {t["surface_subtle"]}; color: {t["ink"]}; border: 1px solid {t["border_subtle"]}; border-radius: 9px; padding: 3px 10px; font-size: 11px; }}
QPushButton[variant="pill"]:hover {{ background-color: {t["hover"]}; border-color: {t["border"]}; }}
QLineEdit, QPlainTextEdit, QComboBox, QSpinBox, QDoubleSpinBox {{ background-color: {t["input_bg"]}; color: {t["ink"]}; border: 1px solid {t["border"]}; border-radius: 6px; padding: 3px 6px; selection-background-color: {t["accent_soft"]}; selection-color: {t["ink"]}; }}
QPlainTextEdit#exclude_box {{ padding: 0px 6px; }}
QSpinBox, QDoubleSpinBox {{ padding: 2px 20px 2px 6px; }}
QSpinBox::up-button, QDoubleSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::down-button {{ subcontrol-origin: border; width: 18px; border: none; border-left: 1px solid {t["border_subtle"]}; background: transparent; }}
QSpinBox::up-button, QDoubleSpinBox::up-button {{ subcontrol-position: top right; border-top-right-radius: 5px; }}
QSpinBox::down-button, QDoubleSpinBox::down-button {{ subcontrol-position: bottom right; border-bottom-right-radius: 5px; }}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover, QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{ background-color: {t["hover"]}; }}
QComboBox {{ padding-right: 20px; }}
QLineEdit:focus, QPlainTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border-color: {t["btn_checked_border"]}; }}
QLineEdit:disabled, QPlainTextEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{ background-color: {t["surface_subtle"]}; color: {t["ink_disabled"]}; border-color: {t["border_subtle"]}; }}
QComboBox::drop-down {{ subcontrol-origin: padding; subcontrol-position: top right; width: 18px; border: none; }}
{chev_rule}
QComboBox QAbstractItemView {{ background-color: {t["surface"]}; color: {t["ink"]}; border: 1px solid {t["border"]}; selection-background-color: {t["btn_checked_bg"]}; selection-color: {t["ink"]}; outline: none; }}
QTableWidget, QTableView, QListWidget {{ background-color: {t["surface"]}; alternate-background-color: {t["surface_alt"]}; color: {t["ink"]}; gridline-color: {t["border_subtle"]}; border: 1px solid {t["border_subtle"]}; border-radius: 8px; selection-background-color: {t["btn_checked_bg"]}; selection-color: {t["ink"]}; }}
QHeaderView::section {{ background-color: {t["surface_alt"]}; color: {t["ink_muted"]}; border: none; border-right: 1px solid {t["border_subtle"]}; border-bottom: 1px solid {t["border"]}; padding: 5px 8px; font-weight: 600; font-size: 11px; }}
QTabBar::tab {{ background: transparent; color: {t["ink_muted"]}; border: 1px solid transparent; border-radius: 6px; padding: 4px 10px; margin: 2px 2px 2px 0; font-weight: 500; }}
QTabBar::tab:hover {{ background-color: {t["hover"]}; color: {t["ink"]}; }}
QTabBar::tab:selected {{ background-color: {t["surface"]}; color: {t["ink"]}; border-color: {t["border_subtle"]}; font-weight: 600; }}
QStatusBar {{ background-color: {t["canvas"]}; color: {t["ink_muted"]}; border-top: 1px solid {t["border_subtle"]}; padding: 1px 6px; font-size: 11px; }}
QStatusBar::item {{ border: none; }}
QMenu {{ background-color: {t["surface"]}; color: {t["ink"]}; border: 1px solid {t["border"]}; border-radius: 8px; padding: 4px; }}
QMenu::item {{ padding: 5px 22px 5px 12px; border-radius: 5px; }}
QMenu::item:selected {{ background-color: {t["btn_primary_bg"]}; color: {t["btn_primary_fg"]}; }}
QMenu::item:disabled {{ color: {t["ink_disabled"]}; }}
QMenu::separator {{ height: 1px; background: {t["border_subtle"]}; margin: 4px 8px; }}
QScrollBar:vertical {{ background: transparent; width: 9px; margin: 2px; }}
QScrollBar:horizontal {{ background: transparent; height: 9px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {t["scroll_handle"]}; border-radius: 4px; min-height: 28px; }}
QScrollBar::handle:horizontal {{ background: {t["scroll_handle"]}; border-radius: 4px; min-width: 28px; }}
QScrollBar::handle:vertical:hover, QScrollBar::handle:horizontal:hover {{ background: {t["scroll_hover"]}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical, QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: none; height: 0px; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal, QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{ background: none; width: 0px; }}
QDockWidget#assistantDock QToolButton {{ background-color: {t["control_bg"]}; color: {t["ink"]}; border: 1px solid {t["border"]}; border-radius: 6px; padding: 2px 8px; }}
QDockWidget#assistantDock QToolButton[popupMode="1"] {{ padding-right: 18px; }}
QDockWidget#assistantDock QToolButton:hover {{ background-color: {t["surface"]}; border-color: {t["ink_muted"]}; }}
QDockWidget#assistantDock QToolButton:checked {{ background-color: {t["surface"]}; color: {t["ink"]}; border-color: {t["border"]}; font-weight: 600; }}
QDockWidget::title {{ background-color: {t["canvas"]}; color: {t["ink_muted"]}; border-bottom: 1px solid {t["border_subtle"]}; padding: 6px 10px; font-weight: 600; }}
QLabel[badge="ok"], QLabel[badge="warn"], QLabel[badge="fail"], QLabel[badge="muted"] {{ border-radius: 10px; padding: 2px 8px; font-size: 11px; font-weight: 600; }}
QLabel[badge="ok"] {{ background-color: {t["ok_soft"]}; color: {ok}; }}
QLabel[badge="warn"] {{ background-color: {t["warn_soft"]}; color: {warn}; }}
QLabel[badge="fail"] {{ background-color: {t["fail_soft"]}; color: {fail}; }}
QLabel[badge="muted"] {{ background-color: {t["surface_subtle"]}; color: {t["ink_muted"]}; font-weight: 500; }}
"""


def _safe_disconnect(sig: Any, slot: Any) -> None:
    try:
        sig.disconnect(slot)
    except (RuntimeError, TypeError):
        pass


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


def apply_workbench_theme(widget: Any) -> None:
    """Apply :func:`workbench_stylesheet` and neutral Sequoia palette to a window."""

    def _apply(dark: bool, w: Any = widget) -> None:
        w.setPalette(_sequoia_palette(dark))
        w.setStyleSheet(workbench_stylesheet(dark))

    on_theme(widget, _apply)


def _refresh_widget_palettes() -> None:
    if not isinstance(app := Qw.QApplication.instance(), Qw.QApplication):
        return
    for w in app.allWidgets():
        try:
            if not int(w.palette().resolveMask()):
                w.setPalette(Qg.QPalette())
            if "palette(" in (sheet := w.styleSheet()):
                w.setStyleSheet(sheet)
        except RuntimeError:
            pass


def _hex(color: Any) -> str | None:
    from matplotlib.colors import to_hex

    try:
        return to_hex(color, keep_alpha=False).lower()
    except (ValueError, TypeError):
        return None


def apply_figure_theme(fig: Any, dark: bool) -> None:
    """Show *fig* in the dark theme (``dark=True``) or restore its light colours."""
    if fig is None or bool(getattr(fig, "_normet_dark", False)) == dark:
        return
    if not dark:
        for setter, was in reversed(getattr(fig, "_normet_undo", [])):
            setter(was)
        fig._normet_undo, fig._normet_dark = [], False
        import matplotlib as mpl

        for ax in fig.get_axes():
            ax.tick_params(colors=mpl.rcParams["xtick.color"], which="both")
        return

    import numpy as np
    from matplotlib.collections import Collection
    from matplotlib.colors import to_rgba
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.text import Text

    undo: list[tuple[Callable[[Any], Any], Any]] = []

    def swap(get: Callable[[], Any], set_: Callable[[Any], Any], table: dict[str, str]) -> None:
        if (to := table.get(_hex(was := get()) or "")) is not None:
            set_(to)
            undo.append((set_, was))

    def swap_each(get: Callable[[], Any], set_: Callable[[Any], Any]) -> None:
        was = get()
        try:
            rows = np.asarray(was, dtype=float).reshape(-1, 4)
        except (ValueError, TypeError):
            return
        to = [_COLLECTION.get(_hex(row) or "") for row in rows]
        if any(t is not None for t in to):
            set_(
                np.array(
                    [
                        to_rgba(t, alpha=r[3]) if t is not None else r
                        for t, r in zip(to, rows, strict=True)
                    ]
                )
            )
            undo.append((set_, was))

    swap(fig.get_facecolor, fig.set_facecolor, {"#ffffff": DARK["figure"]})
    for a in fig.findobj():
        if a is fig.patch:
            continue
        if isinstance(a, Text):
            swap(a.get_color, a.set_color, _TEXT)
        elif isinstance(a, Line2D):
            for g, s in (
                (a.get_color, a.set_color),
                (a.get_markeredgecolor, a.set_markeredgecolor),
                (a.get_markerfacecolor, a.set_markerfacecolor),
            ):
                swap(g, s, _LINE)
        elif isinstance(a, Patch):
            swap(a.get_facecolor, a.set_facecolor, _FACE)
            swap(a.get_edgecolor, a.set_edgecolor, _EDGE)
        elif isinstance(a, Collection) and a.get_array() is None:
            swap_each(a.get_edgecolor, a.set_edgecolor)
            swap_each(a.get_facecolor, a.set_facecolor)
    for ax in fig.get_axes():
        ax.tick_params(colors=DARK["tick"], which="both")
    fig._normet_undo, fig._normet_dark = undo, True


@contextlib.contextmanager
def light_figure(fig: Any) -> Iterator[None]:
    """Temporarily restore *fig* to its light colours while saving."""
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
    """Whether this Qt supports application-level colour scheme selection (6.8+)."""
    app = Qw.QApplication.instance()
    return app is not None and hasattr(app.styleHints(), "setColorScheme")


class ThemeManager(Qc.QObject):
    """Emits ``themeChanged(dark)`` on system appearance or View → Appearance changes."""

    themeChanged = Qc.Signal(bool)

    def __init__(self, parent: Qc.QObject | None = None) -> None:
        super().__init__(parent or Qw.QApplication.instance())
        self._dark = is_dark_mode()
        self._refreshing = False
        if (app := Qw.QApplication.instance()) is not None:
            if hasattr(hints := app.styleHints(), "colorSchemeChanged"):
                hints.colorSchemeChanged.connect(self._on_scheme_changed)
            app.installEventFilter(self)

    @property
    def dark(self) -> bool:
        return self._dark

    def eventFilter(self, watched: Qc.QObject, event: Qc.QEvent) -> bool:  # noqa: N802
        if event.type() == Qc.QEvent.Type.ApplicationPaletteChange and not self._refreshing:
            self._check()
        return super().eventFilter(watched, event)

    def _on_scheme_changed(self, scheme: Any = None) -> None:
        if scheme == Qc.Qt.ColorScheme.Dark:
            self._apply_dark(True)
        elif scheme == Qc.Qt.ColorScheme.Light:
            self._apply_dark(False)
        else:
            self._check()

    def _apply_dark(self, dark: bool) -> None:
        if dark == self._dark:
            return
        self._dark = dark
        self._refreshing = True
        try:
            _refresh_widget_palettes()
        finally:
            self._refreshing = False
        self.themeChanged.emit(dark)

    def _check(self) -> None:
        self._apply_dark(is_dark_mode())

    def set_appearance(self, appearance: str) -> None:
        """Pin the window to "light", "dark", or "system"."""
        if appearance not in APPEARANCES:
            raise ValueError(f"appearance must be one of {APPEARANCES}, not {appearance!r}")
        _settings().setValue("appearance", appearance)
        apply_stored_appearance()
        self._check()


def apply_stored_appearance() -> None:
    """Set the application's colour scheme from the stored View → Appearance choice."""
    app = Qw.QApplication.instance()
    if app is None:
        return
    choice = stored_appearance()
    if can_set_appearance():
        schemes = {
            "system": Qc.Qt.ColorScheme.Unknown,
            "light": Qc.Qt.ColorScheme.Light,
            "dark": Qc.Qt.ColorScheme.Dark,
        }
        app.styleHints().setColorScheme(schemes[choice])  # type: ignore[union-attr]
    if choice in ("light", "dark"):
        app.setPalette(_sequoia_palette(choice == "dark"))
    else:
        app.setPalette(Qg.QPalette())


_MANAGER: ThemeManager | None = None


def theme_manager() -> ThemeManager:
    """Return the singleton ThemeManager, created on first use."""
    global _MANAGER
    if _MANAGER is not None:
        from shiboken6 import isValid

        if not isValid(_MANAGER):
            _MANAGER = None
    if _MANAGER is None:
        _MANAGER = ThemeManager()
    return _MANAGER
