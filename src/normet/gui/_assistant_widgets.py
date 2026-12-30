"""Custom Qt widgets and dialogs for :mod:`normet.gui.assistant`."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from PySide6 import QtCore as Qc
from PySide6 import QtGui as Qg
from PySide6 import QtWidgets as Qw

from normet.agent import assistant_cli, llm

from . import uilang
from ._widgets import WrappedLabel, cfg, hbox, vbox
from .chatview import Look

_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")
_MUTED = "color: palette(placeholder-text);"


class _Composer(Qw.QPlainTextEdit):
    send = Qc.Signal()

    def __init__(self) -> None:
        super().__init__()
        self.suggestion = ""

    def keyPressEvent(self, e: Qg.QKeyEvent) -> None:  # noqa: N802
        if e.key() in (Qc.Qt.Key.Key_Return, Qc.Qt.Key.Key_Enter) and not (
            e.modifiers() & Qc.Qt.KeyboardModifier.ShiftModifier
        ):
            self.send.emit()
            return
        if e.key() == Qc.Qt.Key.Key_Tab and self.suggestion and not self.toPlainText().strip():
            self.setPlainText(self.suggestion)
            self.moveCursor(Qg.QTextCursor.MoveOperation.End)
            return
        super().keyPressEvent(e)


class _ModelBox(Qw.QComboBox):
    def __init__(self, on_open: Callable[[], None]) -> None:
        super().__init__()
        self._on_open = on_open

    def showPopup(self) -> None:  # noqa: N802
        self._on_open()
        super().showPopup()


def _ok_cancel(dlg: Qw.QDialog) -> Qw.QDialogButtonBox:
    return cfg(
        Qw.QDialogButtonBox(
            Qw.QDialogButtonBox.StandardButton.Ok | Qw.QDialogButtonBox.StandardButton.Cancel
        ),
        on={"accepted": dlg.accept, "rejected": dlg.reject},
    )


def _muted_note(text: str, wrap: bool = True) -> Qw.QLabel:
    return cfg(Qw.QLabel(text), wordWrap=wrap, styleSheet=_MUTED)


class _ServerDialog(Qw.QDialog):
    def __init__(self, parent: Qw.QWidget, provider: str, kind: str, address: str = "") -> None:
        super().__init__(parent)
        self.setWindowTitle("API key" if kind == "builtin" else "Model server")
        self.key_edit = cfg(Qw.QLineEdit(), echoMode=Qw.QLineEdit.EchoMode.Password)
        self.addr_edit = cfg(
            Qw.QLineEdit(address),
            placeholderText="http://127.0.0.1:11443/v1" if kind == "custom" else None,
        )
        items: list[Any] = [Qw.QLabel(f"Key for {provider}:"), self.key_edit]
        if kind == "hpc":
            items.append(
                _muted_note(
                    "The address is hpc-agent's forward, found at each message. Without a key here, the one hpc-agent keeps in OpenCode's config is used."
                )
            )
        elif kind == "custom":
            items += [
                Qw.QLabel("Address of the server (OpenAI-compatible):"),
                self.addr_edit,
                *(
                    [_muted_note("Empty the address to remove this server.", wrap=False)]
                    if address
                    else []
                ),
            ]
        vbox(*items, _ok_cancel(self), parent=self, margins=(12, 12, 12, 12))


class _AddServerDialog(Qw.QDialog):
    def __init__(self, parent: Qw.QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle("Add a server")
        items: list[Any] = []
        for attr, title, initial, ph, secret in (
            ("name_edit", "Name of the server", "local", "", False),
            (
                "addr_edit",
                "Address of the server (OpenAI-compatible).",
                "",
                "http://127.0.0.1:8080/v1",
                False,
            ),
            ("model_edit", "Model the server serves", "", "qwen3:32b", False),
            ("key_edit", "API key, if the server wants one", "", "", True),
        ):
            edit = cfg(
                Qw.QLineEdit(initial),
                placeholderText=ph or None,
                echoMode=Qw.QLineEdit.EchoMode.Password if secret else None,
            )
            setattr(self, attr, edit)
            items += [cfg(Qw.QLabel(title), wordWrap=True), edit]
        self.error = cfg(Qw.QLabel(""), wordWrap=True)
        vbox(*items, self.error, _ok_cancel(self), parent=self, margins=(12, 12, 12, 12))

    def accept(self) -> None:
        name, address = self.name_edit.text().strip(), self.addr_edit.text().strip()
        for bad, msg in (
            (not _NAME.match(name), "A name is letters, digits, '_', '-' and '.'."),
            (
                name in assistant_cli.AGENTS or name in llm.hpc_clusters(),
                f"{name} is a model's own name; choose another one.",
            ),
            (
                not address.startswith(("http://", "https://")),
                "The address begins with http:// or https://.",
            ),
            (not self.model_edit.text().strip(), "Give the model the server serves."),
        ):
            if bad:
                self.error.setText(msg)
                return
        super().accept()


class _ContextChip(Qw.QToolButton):
    def __init__(self, parent: Qw.QWidget | None = None) -> None:
        super().__init__(parent)
        self._full = ""
        cfg(
            self,
            sizePolicy=(Qw.QSizePolicy.Policy.Preferred, Qw.QSizePolicy.Policy.Preferred),
            minimumWidth=24,
        )

    def minimumSizeHint(self) -> Qc.QSize:  # noqa: N802
        return Qc.QSize(24, super().minimumSizeHint().height())

    def set_full_text(self, text: str) -> None:
        self._full = text
        self.setToolTip(text)
        self._fit_text()

    def resizeEvent(self, event: Any) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._fit_text()

    def _fit_text(self) -> None:
        if self._full:
            uilang.set_elided(
                self, self._full, max(32, self.width() - 16 if self.width() > 64 else 220)
            )


class _PromptCard(Qw.QFrame):
    chosen = Qc.Signal(str)

    def __init__(self, question: str, look: Look, parent: Qw.QWidget | None = None) -> None:
        super().__init__(parent)
        self._look, self._hover = look, False
        self.label, self._glyph = (
            WrappedLabel(question, target_width=230, min_width=120),
            Qw.QLabel("⤵"),
        )
        for w in (self.label, self._glyph):
            w.setAttribute(Qc.Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        cfg(
            self,
            objectName="welcome_card",
            cursor=Qc.Qt.CursorShape.PointingHandCursor,
            toolTip="Insert into message box",
        )
        self.setSizePolicy(Qw.QSizePolicy.Policy.Preferred, Qw.QSizePolicy.Policy.Minimum)
        hbox(
            (self.label, 1),
            (self._glyph, 0, Qc.Qt.AlignmentFlag.AlignVCenter),
            parent=self,
            margins=(11, 9, 11, 9),
            spacing=8,
        )
        self.style_look(look)

    def style_look(self, look: Look) -> None:
        self._look, c = look, Qg.QColor.name
        self.setStyleSheet(
            f"QFrame#welcome_card {{ background: {c(look.hover if self._hover else look.card)}; border: 1px solid {c(look.border)}; border-radius: 10px; }}"
        )
        cfg(
            self.label,
            font=look.font(max(11.0, look.size - 0.5)),
            styleSheet=f"color: {c(look.text)};",
        )
        cfg(self._glyph, font=look.font(look.small), styleSheet=f"color: {c(look.muted)};")

    def enterEvent(self, event: Any) -> None:  # noqa: N802
        self._hover = True
        self.style_look(self._look)
        super().enterEvent(event)

    def leaveEvent(self, event: Any) -> None:  # noqa: N802
        self._hover = False
        self.style_look(self._look)
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event: Any) -> None:  # noqa: N802
        if event.button() == Qc.Qt.MouseButton.LeftButton:
            self.chosen.emit(self.label.text())
            event.accept()
            return
        super().mouseReleaseEvent(event)


class _Welcome(Qw.QWidget):
    chosen = Qc.Signal(str)

    def __init__(self, look: Look, parent: Qw.QWidget | None = None) -> None:
        super().__init__(parent)
        self._look, self.cards = look, []
        self.tile = cfg(
            Qw.QLabel("✦"), alignment=Qc.Qt.AlignmentFlag.AlignCenter, fixedSize=(32, 32)
        )
        self.title = Qw.QLabel("Ask about your analysis")
        self.subtitle = WrappedLabel(
            "Reads the active table, fits and results through normet's tools.",
            target_width=220,
            min_width=120,
        )
        self.cards_lay = vbox(spacing=8)
        vbox(
            hbox(
                (self.tile, 0, Qc.Qt.AlignmentFlag.AlignTop),
                (vbox(self.title, self.subtitle, spacing=2), 1),
                spacing=10,
            ),
            self.cards_lay,
            parent=self,
            margins=(0, 6, 0, 0),
            spacing=12,
        )
        self.style_look(look)

    def style_look(self, look: Look) -> None:
        self._look, c = look, Qg.QColor.name
        cfg(
            self.tile,
            font=look.font(16),
            styleSheet=f"background: {c(look.hover)}; color: {c(look.accent)}; border-radius: 8px;",
        )
        cfg(self.title, font=look.font(14, bold=True), styleSheet=f"color: {c(look.text)};")
        cfg(self.subtitle, font=look.font(look.small), styleSheet=f"color: {c(look.muted)};")
        for card in self.cards:
            card.style_look(look)

    def set_prompts(self, questions: list[str]) -> None:
        while self.cards_lay.count():
            if (w := self.cards_lay.takeAt(0).widget()) is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        self.cards = []
        for q in questions:
            card = cfg(_PromptCard(q, self._look), on={"chosen": self.chosen.emit})
            self.cards_lay.addWidget(card)
            self.cards.append(card)


class _QtCliRelay(Qc.QObject):
    """Thread-safe Qt signal relay for headless :class:`~normet.agent.assistant_cli.CliChat`."""

    text = Qc.Signal(str)
    step = Qc.Signal(str)
    turn_done = Qc.Signal(object)
    failed = Qc.Signal(str)
    ended = Qc.Signal()
