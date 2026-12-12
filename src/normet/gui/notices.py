"""Inline non-blocking notice banners with action buttons and theme-aware Sequoia styling."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from PySide6 import QtCore as Qc
from PySide6 import QtGui as Qg
from PySide6 import QtWidgets as Qw

from ._widgets import cfg, hbox, vbox
from .theme import is_dark_mode, theme_manager

KINDS = {
    "info": ("#2c2c2e", "#e5e5ea"),
    "warn": ("#b25e00", "#ff9f0a"),
    "fail": ("#c42b1c", "#ff6961"),
}
Action = tuple[str, Callable[[], object]]


def notice_color(kind: str, dark: bool | None = None) -> str:
    light, dark_hex = KINDS.get(kind, KINDS["info"])
    return dark_hex if (is_dark_mode() if dark is None else dark) else light


class NoticeBar(Qw.QFrame):
    """Single inline notice banner with optional action buttons and close control."""

    def __init__(
        self,
        key: str,
        text: str,
        actions: Sequence[Action] = (),
        kind: str = "info",
        on_close: Callable[[str], None] | None = None,
        parent: Qw.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.key, self.kind, self._on_close = key, kind, on_close
        self.setObjectName("notice")
        theme_manager().themeChanged.connect(self._paint)
        self._paint(theme_manager().dark)
        self.label = cfg(
            Qw.QLabel(text),
            word_wrap=True,
            text_format=Qc.Qt.TextFormat.PlainText,
            text_interaction_flags=Qc.Qt.TextInteractionFlag.TextSelectableByMouse,
        )
        self.buttons = [
            cfg(
                Qw.QPushButton(name),
                on={"clicked": lambda _=False, run=run: (self.close_notice(), run())},
            )
            for name, run in actions
        ]
        self.close_btn = cfg(
            Qw.QPushButton("×"),
            flat=True,
            fixed_width=28,
            tool_tip="Close this notice",
            on={"clicked": self.close_notice},
        )
        hbox(
            (self.label, 1),
            *self.buttons,
            self.close_btn,
            margins=(10, 4, 4, 4),
            spacing=8,
            parent=self,
        )

    def _paint(self, dark: bool) -> None:
        c = Qg.QColor(notice_color(self.kind, dark))
        self.setStyleSheet(
            f"#notice {{ background: rgba({c.red()}, {c.green()}, {c.blue()}, 26); border: 1px solid rgba({c.red()}, {c.green()}, {c.blue()}, 54); border-left: 3px solid {c.name()}; border-radius: 7px; }}"
        )

    def close_notice(self) -> None:
        self.hide()
        if self._on_close is not None:
            self._on_close(self.key)


class NoticeStack(Qw.QWidget):
    """Keyed stack of inline NoticeBars (newest first; dismissed text suppressed until changed)."""

    def __init__(self, parent: Qw.QWidget | None = None) -> None:
        super().__init__(parent)
        self._bars: dict[str, NoticeBar] = {}
        self._closed: dict[str, str] = {}
        self._lay = vbox(margins=(4, 4, 4, 0), spacing=4, parent=self)
        self.hide()

    def notify(
        self, key: str, text: str, actions: Sequence[Action] = (), kind: str = "info"
    ) -> NoticeBar | None:
        if self._closed.get(key) == text:
            self.clear(key)
            return None
        self.clear(key)
        bar = NoticeBar(key, text, actions, kind, on_close=self._close)
        self._bars[key] = bar
        self._lay.insertWidget(0, bar)
        self.show()
        return bar

    def _close(self, key: str) -> None:
        if (bar := self._bars.get(key)) is not None:
            self._closed[key] = bar.label.text()
        self.clear(key)

    def clear(self, key: str) -> None:
        if (bar := self._bars.pop(key, None)) is not None:
            bar.hide()
            self._lay.removeWidget(bar)
            bar.deleteLater()
        self.setVisible(bool(self._bars))

    def get(self, key: str) -> NoticeBar | None:
        return self._bars.get(key)

    def keys(self) -> list[str]:
        return list(self._bars)
