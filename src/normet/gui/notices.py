"""Notice bars: a line above the results for what wants the user's attention, with the
step that answers it on a button and a × to put it away -- where a dialog would stop the
window until it was answered, or a status-bar message would be gone with the next one.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from .theme import is_dark_mode, theme_manager

#: A notice's kind and the colour of its bar, per theme: the light window's
#: system blue, amber and red, and the lighter inks of its dark theme. The fixed
#: #ff3b30 used for every window clipped against the dark background (the
#: 2026-12-07 UI audit, finding 18).
KINDS = {
    "info": ("#2c2c2e", "#e5e5ea"),
    "warn": ("#b25e00", "#ff9f0a"),
    "fail": ("#c42b1c", "#ff6961"),
}


def notice_color(kind: str, dark: bool | None = None) -> str:
    """The notice bar's ink for *kind* in the window's theme; None asks the system."""
    if dark is None:
        dark = is_dark_mode()
    light, dark_hex = KINDS.get(kind, KINDS["info"])
    return dark_hex if dark else light


Action = tuple[str, Callable[[], object]]


class NoticeBar(QFrame):
    """One notice: its text, its buttons, and × to close it. A button runs its step and
    closes the notice, which has then been answered."""

    def __init__(
        self,
        key: str,
        text: str,
        actions: Sequence[Action] = (),
        kind: str = "info",
        on_close: Callable[[str], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.key, self.kind = key, kind
        self._on_close = on_close
        self.setObjectName("notice")
        theme_manager().themeChanged.connect(self._paint)
        self._paint(theme_manager().dark)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 4, 4, 4)
        lay.setSpacing(8)
        self.label = QLabel(text)
        self.label.setWordWrap(True)
        self.label.setTextFormat(Qt.TextFormat.PlainText)
        self.label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(self.label, 1)
        self.buttons: list[QPushButton] = []
        for name, run in actions:
            b = QPushButton(name)
            b.clicked.connect(lambda _=False, run=run: (self.close_notice(), run()))
            lay.addWidget(b)
            self.buttons.append(b)
        self.close_btn = QPushButton("×")
        self.close_btn.setFlat(True)
        self.close_btn.setFixedWidth(28)
        self.close_btn.setToolTip("Close this notice")
        self.close_btn.clicked.connect(self.close_notice)
        lay.addWidget(self.close_btn)

    def _paint(self, dark: bool) -> None:
        """The bar in the window's theme: a restrained Sequoia tinted capsule with hairline border."""
        c = QColor(notice_color(self.kind, dark))
        self.setStyleSheet(
            f"#notice {{ background: rgba({c.red()}, {c.green()}, {c.blue()}, 26);"
            f" border: 1px solid rgba({c.red()}, {c.green()}, {c.blue()}, 54);"
            f" border-left: 3px solid {c.name()}; border-radius: 7px; }}"
        )

    def close_notice(self) -> None:
        self.hide()
        if self._on_close is not None:
            self._on_close(self.key)


class NoticeStack(QWidget):
    """The window's notices, newest first, one per key: a notice under a key already
    shown takes its place. One closed is not shown again while its text is the same --
    the same step asked for again says nothing new -- but is when the text changes."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._bars: dict[str, NoticeBar] = {}
        self._closed: dict[str, str] = {}  # key -> the text last closed under it
        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(4, 4, 4, 0)
        self._lay.setSpacing(4)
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
        bar = self._bars.get(key)
        if bar is not None:
            self._closed[key] = bar.label.text()
        self.clear(key)

    def clear(self, key: str) -> None:
        bar = self._bars.pop(key, None)
        if bar is not None:
            bar.hide()
            self._lay.removeWidget(bar)
            bar.deleteLater()
        self.setVisible(bool(self._bars))

    def get(self, key: str) -> NoticeBar | None:
        return self._bars.get(key)

    def keys(self) -> list[str]:
        return list(self._bars)
