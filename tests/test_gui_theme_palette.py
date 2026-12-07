"""The GUI's appearance, command palette and welcome (offscreen; skipped without PySide6)."""

from __future__ import annotations

import os

import pytest

pytest.importorskip("PySide6")

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


def _figure():
    import matplotlib

    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure

    fig = Figure()
    ax = fig.add_subplot()
    ax.plot([0, 1], [0, 1], color="black", label="observed")
    ax.plot([0, 1], [1, 0], color="#2c7bb6", label="normalised")
    ax.axhline(0.5, color="k", lw=0.5)
    ax.scatter([0.2, 0.8], [0.3, 0.7], c=[1.0, 2.0])  # coloured by value: left alone
    ax.bar([0.5], [0.4], color="white", edgecolor="black")
    ax.set_title("t")
    ax.grid(True)
    ax.legend()
    return fig, ax


def _colours(fig):
    from matplotlib.colors import to_hex

    out = [to_hex(fig.get_facecolor())]
    for a in fig.findobj():
        for get in ("get_color", "get_facecolor", "get_edgecolor"):
            f = getattr(a, get, None)
            if f is None:
                continue
            try:
                out.append(repr(f()))
            except Exception:
                pass
    return out


def test_dark_figure_round_trips_to_its_own_colours(qapp):
    from matplotlib.colors import to_hex

    from normet.gui.theme import DARK, apply_figure_theme, light_figure

    fig, ax = _figure()
    before = _colours(fig)

    apply_figure_theme(fig, True)
    assert to_hex(fig.get_facecolor()) == DARK["figure"]
    assert to_hex(ax.title.get_color()) == DARK["ink"]
    lines = ax.get_lines()
    assert to_hex(lines[0].get_color()) == DARK["ink"]  # black ink follows the theme
    assert to_hex(lines[1].get_color()) == "#2c7bb6"  # a series' own colour does not
    apply_figure_theme(fig, True)  # applying it again changes nothing more

    with light_figure(fig):
        assert _colours(fig) == before
    assert to_hex(fig.get_facecolor()) == DARK["figure"]

    apply_figure_theme(fig, False)
    assert _colours(fig) == before


def test_canvas_tab_follows_the_theme(qapp):
    from matplotlib.colors import to_hex

    from normet.gui._widgets import CanvasTab
    from normet.gui.theme import DARK, theme_manager

    tab = CanvasTab()
    fig, _ = _figure()
    tab.show_result(fig)
    tab._retheme(True)
    assert to_hex(tab.canvas.figure.get_facecolor()) == DARK["figure"]
    tab._retheme(False)
    assert to_hex(tab.canvas.figure.get_facecolor()) == "#ffffff"
    assert theme_manager() is theme_manager()
    tab.clear()


def test_matches_ranks_prefix_then_name_then_place():
    from normet.gui.palette import Command, matches

    cmds = [
        Command("Export HTML Report…", "File", lambda: None),
        Command("Open CSV…", "File", lambda: None),
        Command("Load Example Data", "File", lambda: None),
        Command("Example disabled", "File", lambda: None, enabled=False),
        Command("Model", "Tab", lambda: None),
    ]
    assert [c.text for c in matches(cmds, "exa")] == ["Load Example Data", "Example disabled"]
    assert [c.text for c in matches(cmds, "open")] == ["Open CSV…"]
    assert [c.text for c in matches(cmds, "tab")] == ["Model"]
    assert matches(cmds, "") == cmds


def test_palette_lists_menus_and_tabs(qapp):
    from normet.gui.main_window import MainWindow
    from normet.gui.palette import (
        CommandPalette,
        button_commands,
        menu_commands,
        open_palette,
        tab_commands,
    )

    win = MainWindow()
    try:
        names = {c.text for c in menu_commands(win, skip=(win._palette_action,))}
        assert {"Open Data…", "Synthetic site, one year hourly (normet)", "Run History…"} <= names
        assert "Command Palette…" not in names
        buttons = button_commands(win)
        assert {c.text for c in buttons} >= {"▶  Run decomposition", "▶  Train model"}
        assert all(c.where in win.PANEL_PAGES for c in buttons)
        assert any(c.shortcut for c in buttons)

        tabs = tab_commands(win.tabs)
        assert [c.text for c in tabs][:2] == ["Data", "Model"]
        tabs[1].run()
        assert win.tabs.currentWidget() is win.tab_model

        dlg = CommandPalette(menu_commands(win) + tabs, win)
        dlg.field.setText("synthetic site")
        assert dlg.shown()[0].text == "Synthetic site, one year hourly (normet)"
        dlg._run()
        assert dlg.chosen is not None and dlg.chosen.text.startswith("Synthetic site")
        dlg.deleteLater()

        # The Export menu hangs from the bar's button, not the menu bar, and the
        # palette finds its commands as it finds File's: one export home still
        # one place to look.
        dlg = open_palette(win)
        try:
            places = {(c.text, c.where) for c in dlg.shown()}
            assert ("Result table as CSV…", "Export") in places
            assert ("English", "Export › HTML report") in places
        finally:
            dlg.close()
            dlg.deleteLater()
    finally:
        win.close()


def test_welcome_until_a_table_is_open(qapp, monkeypatch, tmp_path):
    from normet.gui import _settings
    from normet.gui.main_window import MainWindow

    csv = tmp_path / "site.csv"
    csv.write_text("date,PM2.5\n2024-01-01,1\n")
    monkeypatch.setattr(_settings, "read_recent", lambda: [str(csv)])

    win = MainWindow()
    try:
        assert not win.welcome.isHidden() and win._data_parts.isHidden()
        assert set(win.welcome.cards) == {"examples", "recent", "data"}
        (button, line) = win.welcome.cards["recent"].rows[0]
        assert button.text() == "site.csv"
        assert line.toolTip().endswith(f"24 bytes · {line.toolTip()[-10:]}")  # folder · size · date
        win.load_example()
        assert win.welcome.isHidden() and not win._data_parts.isHidden()
    finally:
        win.close()


def test_appearance_is_remembered(qapp, tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings

    from normet.gui import theme

    ini = str(tmp_path / "normet-gui.ini")
    monkeypatch.setattr(theme, "_settings", lambda: QSettings(ini, QSettings.Format.IniFormat))
    monkeypatch.setattr(theme, "apply_stored_appearance", lambda: None)
    assert theme.stored_appearance() == "system"
    theme.theme_manager().set_appearance("dark")
    assert theme.stored_appearance() == "dark"
    assert QSettings(ini, QSettings.Format.IniFormat).value("appearance") == "dark"
    with pytest.raises(ValueError):
        theme.theme_manager().set_appearance("sepia")


def test_a_theme_switch_reaches_a_palette_style_sheet(qapp):
    """A style sheet's `palette(role)` is resolved when the sheet is applied.

    The welcome cards' background is `palette(base)`; after a switch to the dark
    theme a card kept the light `palette(base)` it was polished with, and a plain
    container kept the whole light palette (measured in cume, 2026-11-12). A theme
    change re-applies such a sheet and clears inherited palettes, so the card and its
    container take the new palette's colours.
    """
    from PySide6.QtGui import QColor, QPalette
    from PySide6.QtWidgets import QFrame, QVBoxLayout, QWidget

    from normet.gui.theme import _refresh_widget_palettes

    was = QPalette(qapp.palette())

    light = QPalette()
    light.setColor(QPalette.ColorRole.Window, QColor(0xEF, 0xEF, 0xEF))
    light.setColor(QPalette.ColorRole.Base, QColor(0xFF, 0xFF, 0xFF))
    light.setColor(QPalette.ColorRole.WindowText, QColor(0, 0, 0))
    dark = QPalette(light)
    dark.setColor(QPalette.ColorRole.Window, QColor(0x32, 0x32, 0x32))
    dark.setColor(QPalette.ColorRole.Base, QColor(0x17, 0x17, 0x17))
    dark.setColor(QPalette.ColorRole.WindowText, QColor(0xFF, 0xFF, 0xFF))

    try:
        qapp.setPalette(light)
        _refresh_widget_palettes()
        holder = QWidget()
        QVBoxLayout(holder).addWidget(QFrame())
        card = holder.findChild(QFrame)
        assert card is not None
        card.setObjectName("themeCard")
        card.setStyleSheet("#themeCard { background: palette(base); }")
        card.setMinimumSize(60, 60)
        holder.show()
        qapp.processEvents()
        assert card.grab().toImage().pixelColor(30, 30).name() == "#ffffff"

        qapp.setPalette(dark)
        _refresh_widget_palettes()
        qapp.processEvents()
        assert card.grab().toImage().pixelColor(30, 30).name() == "#171717"
        assert holder.palette().color(QPalette.ColorRole.Window) == QColor(0x32, 0x32, 0x32)
        holder.close()
    finally:
        qapp.setPalette(was)
        _refresh_widget_palettes()


def test_toolbar_icons_follow_the_theme(qapp):
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    from matplotlib.figure import Figure

    from normet.gui import theme
    from normet.gui._widgets import ThemedToolbar

    toolbar = ThemedToolbar(FigureCanvasQTAgg(Figure()))
    home = toolbar._actions["home"]
    assert toolbar.iconSize().width() == ThemedToolbar.ICON  # 16 pt

    def ink():
        img = home.icon().pixmap(24, 24).toImage()
        pixels = [img.pixelColor(x, y) for x in range(img.width()) for y in range(img.height())]
        drawn = [c for c in pixels if c.alpha() > 128]
        return sum(c.lightness() for c in drawn) / len(drawn)

    # As the window's theme announces itself, the icons are tinted for it.
    theme.theme_manager().themeChanged.emit(True)
    assert ink() > 200  # light icons on a dark bar
    theme.theme_manager().themeChanged.emit(False)
    assert ink() < 80  # and dark again on a light one


def test_the_action_bar_icons_are_drawn_in_the_theme_ink(qapp):
    """The action bar's icons are line drawings in the window's ink, not emoji: each
    renders at 16 pt, in the dark ink on a light window and the light ink on a dark
    one (the 2026-12-07 UI audit, finding 20)."""
    from normet.gui._widgets import ACTION_ICONS, action_icon

    def ink(icon):
        img = icon.pixmap(16, 16).toImage()
        pixels = [img.pixelColor(x, y) for x in range(img.width()) for y in range(img.height())]
        drawn = [c for c in pixels if c.alpha() > 128]
        assert drawn, "the icon drew nothing"
        return sum(c.lightness() for c in drawn) / len(drawn)

    for name in ACTION_ICONS:
        assert ink(action_icon(name, dark=False)) < 80, name
        assert ink(action_icon(name, dark=True)) > 200, name


def test_checked_filter_buttons_wear_the_window_accent(qapp):
    """A select-all toggle's checked fill is the palette's highlight -- the system
    accent -- and follows a theme switch. It used to be a fixed #2c7bb6 with white
    text, apart from the accent and unchanged on a dark window (the 2026-12-07 UI
    audit, finding 18)."""
    from PySide6.QtGui import QColor, QPalette

    from normet.gui._widgets import TOGGLE_BUTTON_STYLE, toggle_button
    from normet.gui.theme import _refresh_widget_palettes

    assert "#2c7bb6" not in TOGGLE_BUTTON_STYLE
    assert "#1f5a86" not in TOGGLE_BUTTON_STYLE

    was = QPalette(qapp.palette())
    light = QPalette(was)
    light.setColor(QPalette.ColorRole.Highlight, QColor("#2c7bb6"))
    light.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    dark = QPalette(light)
    dark.setColor(QPalette.ColorRole.Highlight, QColor("#0a84ff"))

    def centre(btn):
        return btn.grab().toImage().pixelColor(45, 15)

    def near(colour, expected):
        # The Linux CI runner's raster rounds the fill one step off (#2c7bb7 for
        # #2c7bb6, 2026-12-07); the light and dark accents differ by far more.
        want = QColor(expected)
        return all(
            abs(a - b) <= 2 for a, b in zip(colour.getRgb()[:3], want.getRgb()[:3], strict=True)
        )

    try:
        qapp.setPalette(light)
        _refresh_widget_palettes()
        btn = toggle_button("All")
        btn.setChecked(True)
        btn.resize(90, 30)
        btn.show()
        qapp.processEvents()
        assert near(centre(btn), "#2c7bb6"), centre(btn).name()

        qapp.setPalette(dark)
        _refresh_widget_palettes()
        qapp.processEvents()
        assert near(centre(btn), "#0a84ff"), centre(btn).name()
        btn.close()
    finally:
        qapp.setPalette(was)
        _refresh_widget_palettes()


def test_notice_bars_recolour_with_the_theme(qapp):
    """A notice's bar takes its kind's ink for the window's theme, and an open bar
    is repainted when the theme changes (2026-12-07 UI audit, finding 18)."""
    from normet.gui import theme
    from normet.gui.notices import KINDS, NoticeBar

    bar = NoticeBar("no time", "One row has no time.", kind="fail")
    theme.theme_manager().themeChanged.emit(False)
    assert f"border-left: 3px solid {KINDS['fail'][0]}" in bar.styleSheet()
    theme.theme_manager().themeChanged.emit(True)
    assert f"border-left: 3px solid {KINDS['fail'][1]}" in bar.styleSheet()
    bar.close()
    theme.theme_manager().themeChanged.emit(False)
