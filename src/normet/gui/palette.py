"""Command palette (Ctrl+K): searchable popup over menus, shortcut buttons, and result tabs."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from PySide6 import QtCore as Qc
from PySide6 import QtGui as Qg
from PySide6 import QtWidgets as Qw

from ._widgets import cfg, vbox


@dataclass
class Command:
    text: str
    where: str
    run: Callable[[], Any]
    enabled: bool = True
    shortcut: str = ""
    checked: bool | None = None


def _clean(text: str) -> str:
    return text.replace("&&", "\0").replace("&", "").replace("\0", "&")


def menu_commands(
    window: Qw.QMainWindow,
    skip: Iterable[Any] = (),
    extra: Iterable[tuple[str, Qw.QMenu | None]] = (),
) -> list[Command]:
    """Collect visible non-separator menu actions across the menubar and *extra* menus."""
    skip_set, out, menus = set(skip), [], {m.menuAction(): m for m in window.findChildren(Qw.QMenu)}

    def walk(menu: Qw.QMenu, path: list[str]) -> None:
        menu.aboutToShow.emit()
        for act in menu.actions():
            if act.isSeparator() or not act.isVisible() or act in skip_set:
                continue
            if (sub := menus.get(act)) is not None:
                walk(sub, [*path, _clean(act.text())])
            else:
                out.append(
                    Command(
                        _clean(act.text()),
                        " › ".join(path),
                        act.trigger,
                        act.isEnabled(),
                        act.shortcut().toString(Qg.QKeySequence.SequenceFormat.NativeText),
                        act.isChecked() if act.isCheckable() else None,
                    )
                )

    for act in window.menuBar().actions():
        if act in menus and act.isVisible():
            walk(menus[act], [_clean(act.text())])
    for path, menu in extra:
        if menu is not None:
            walk(menu, [path])
    return out


def _button_menus(window: Qw.QMainWindow) -> list[tuple[str, Qw.QMenu | None]]:
    return (
        [("Export", btn.menu())] if (btn := getattr(window, "export_btn", None)) is not None else []
    )


def tab_commands(tabs: Qw.QTabWidget) -> list[Command]:
    return [
        Command(
            tabs.tabText(i),
            "Tab",
            lambda w=tabs.widget(i): tabs.setCurrentWidget(w),
            tabs.isTabEnabled(i),
        )
        for i in range(tabs.count())
    ]


def button_commands(window: Qw.QMainWindow) -> list[Command]:
    """Collect buttons carrying keyboard shortcuts, grouped by their left-panel page."""
    out, stack, pages = [], getattr(window, "panel_stack", None), getattr(window, "PANEL_PAGES", ())
    for btn in window.findChildren(Qw.QAbstractButton):
        key, text = (
            btn.shortcut().toString(Qg.QKeySequence.SequenceFormat.NativeText),
            _clean(btn.text()).strip(),
        )
        if not key or not text:
            continue
        where, w = "Button", btn
        while w is not None and stack is not None:
            if 0 <= (page := stack.indexOf(w)) < len(pages):
                where = pages[page]
                break
            w = w.parentWidget()
        out.append(Command(text, where, btn.click, btn.isEnabled(), key))
    return out


def matches(commands: list[Command], query: str) -> list[Command]:
    """Filter and rank *commands* matching all words in *query* (enabled first)."""
    if not (words := query.lower().split()):
        return list(commands)
    q, ranked = " ".join(words), []
    for n, c in enumerate(commands):
        name, where = c.text.lower(), c.where.lower()
        if all(w in name or w in where for w in words):
            ranked.append(
                (
                    not c.enabled,
                    0 if name.startswith(q) else (1 if all(w in name for w in words) else 2),
                    n,
                    c,
                )
            )
    return [c for *_, c in sorted(ranked, key=lambda r: r[:3])]


class CommandPalette(Qw.QDialog):
    """Frameless searchable command popup."""

    def __init__(self, commands: list[Command], parent: Qw.QWidget | None = None) -> None:
        super().__init__(parent, Qc.Qt.WindowType.Popup | Qc.Qt.WindowType.FramelessWindowHint)
        cfg(
            self,
            object_name="commandPalette",
            style_sheet="#commandPalette { border: 1px solid palette(mid); }",
        )
        self._commands, self.chosen, self._most = commands, None, None
        self.field = cfg(
            Qw.QLineEdit(),
            placeholder_text="Find a command or a tab",
            clear_button_enabled=True,
            on={"textChanged": self._fill},
        )
        self.field.installEventFilter(self)
        self.list = cfg(
            Qw.QTreeWidget(),
            column_count=3,
            header_hidden=True,
            root_is_decorated=False,
            uniform_row_heights=True,
            selection_mode=Qw.QAbstractItemView.SelectionMode.SingleSelection,
            focus_policy=Qc.Qt.FocusPolicy.NoFocus,
            on={
                "itemActivated": lambda _i, _c: self._run(),
                "itemClicked": lambda _i, _c: self._run(),
            },
        )
        head = self.list.header()
        head.setStretchLastSection(False)
        head.setSectionResizeMode(0, Qw.QHeaderView.ResizeMode.Stretch)
        for col in (1, 2):
            head.setSectionResizeMode(col, Qw.QHeaderView.ResizeMode.ResizeToContents)
        vbox(self.field, self.list, margins=(8, 8, 8, 8), spacing=6, parent=self)
        self._fill("")

    def shown(self) -> list[Command]:
        return [
            self.list.topLevelItem(i).data(0, Qc.Qt.ItemDataRole.UserRole)
            for i in range(self.list.topLevelItemCount())
        ]

    def _fill(self, query: str) -> None:
        self.list.clear()
        first = None
        for c in matches(self._commands, query):
            mark = "" if c.checked is None else ("✓ " if c.checked else "    ")
            item = Qw.QTreeWidgetItem([mark + c.text, c.where, c.shortcut])
            item.setData(0, Qc.Qt.ItemDataRole.UserRole, c)
            item.setTextAlignment(
                2, Qc.Qt.AlignmentFlag.AlignRight | Qc.Qt.AlignmentFlag.AlignVCenter
            )
            for col in (1, 2):
                item.setForeground(col, self.palette().placeholderText())
            if not c.enabled:
                item.setFlags(item.flags() & ~Qc.Qt.ItemFlag.ItemIsEnabled)
            elif first is None:
                first = item
            self.list.addTopLevelItem(item)
        if first is not None:
            self.list.setCurrentItem(first)
        self._fit()

    def _fit(self) -> None:
        rows = self.list.topLevelItemCount()
        row = self.list.sizeHintForRow(0) if rows else 0
        self.list.setFixedHeight(
            2 * self.list.frameWidth() + min(rows, 14) * max(row, 1) + (4 if rows else 0)
        )
        self.adjustSize()
        if self._most is not None:
            self.setMaximumHeight(self._most)
        self.resize(self.width(), self.sizeHint().height())

    def _step(self, by: int) -> None:
        if not (n := self.list.topLevelItemCount()):
            return
        k = self.list.indexOfTopLevelItem(self.list.currentItem())
        for _ in range(n):
            k = (k + by) % n if k >= 0 else 0
            if (item := self.list.topLevelItem(k)).flags() & Qc.Qt.ItemFlag.ItemIsEnabled:
                self.list.setCurrentItem(item)
                return

    def eventFilter(self, obj: Qc.QObject, event: Qc.QEvent) -> bool:  # noqa: N802
        if obj is self.field and event.type() == Qc.QEvent.Type.KeyPress:
            key = event.key()  # type: ignore[attr-defined]
            if key in (Qc.Qt.Key.Key_Down, Qc.Qt.Key.Key_Up):
                self._step(1 if key == Qc.Qt.Key.Key_Down else -1)
                return True
            if key in (Qc.Qt.Key.Key_Return, Qc.Qt.Key.Key_Enter):
                self._run()
                return True
        return super().eventFilter(obj, event)

    def _run(self) -> None:
        if (
            item := self.list.currentItem()
        ) is not None and item.flags() & Qc.Qt.ItemFlag.ItemIsEnabled:
            self.chosen = item.data(0, Qc.Qt.ItemDataRole.UserRole)
            self.accept()

    def place(self, window: Qw.QWidget) -> None:
        g = window.geometry()
        w = min(620, max(360, g.width() - 80))
        self.setFixedWidth(w)
        self._most = max(160, g.height() - 120)
        self._fit()
        top = window.mapToGlobal(window.rect().topLeft())
        self.move(top.x() + (g.width() - w) // 2, top.y() + 60)


def open_palette(window: Qw.QMainWindow, skip: Iterable[Any] = ()) -> CommandPalette:
    """Open command palette over *window*, running chosen command after popup closes."""
    from shiboken6 import isValid

    commands = menu_commands(window, skip, _button_menus(window)) + button_commands(window)
    if isinstance((tabs := getattr(window, "tabs", None)), Qw.QTabWidget):
        commands += tab_commands(tabs)
    dlg = CommandPalette(commands, window)
    dlg.place(window)

    def done(result: int) -> None:
        if result and dlg.chosen is not None:
            chosen = dlg.chosen
            Qc.QTimer.singleShot(0, lambda: chosen.run() if isValid(window) else None)
        dlg.deleteLater()

    dlg.finished.connect(done)
    dlg.open()
    dlg.field.setFocus()
    return dlg


__all__ = [
    "Command",
    "CommandPalette",
    "button_commands",
    "matches",
    "menu_commands",
    "open_palette",
    "tab_commands",
]
