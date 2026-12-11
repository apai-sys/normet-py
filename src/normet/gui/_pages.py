"""Tabbed stacked left-hand workflow panel (StepPanel)."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6 import QtCore as Qc
from PySide6 import QtWidgets as Qw

from ._widgets import cfg, vbox


class StepPanel(Qw.QWidget):
    """Left panel organizing workflow step group boxes into top-bar pages."""

    def __init__(
        self,
        pages: Sequence[tuple[str, Sequence[Qw.QGroupBox]]],
        least: int = 336,
        parent: Qw.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("panelRail")
        self.names, self.stack = tuple(name for name, _ in pages), Qw.QStackedWidget()
        for _, boxes in pages:
            if boxes:
                boxes[0].setTitle("")
                boxes[0].setProperty("untitled", True)
            page = cfg(
                vbox(*boxes, stretch=True, margins=(10, 8, 10, 10), spacing=6, wrap=True),
                size_policy=(Qw.QSizePolicy.Policy.Preferred, Qw.QSizePolicy.Policy.Preferred),
            )
            self.stack.addWidget(page)
        self.scroll = cfg(
            Qw.QScrollArea(),
            widget=self.stack,
            widget_resizable=True,
            horizontal_scroll_bar_policy=Qc.Qt.ScrollBarPolicy.ScrollBarAlwaysOff,
            frame_shape=Qw.QScrollArea.Shape.NoFrame,
        )
        self.bar = cfg(
            Qw.QTabBar(),
            object_name="panelSegmentBar",
            expanding=True,
            document_mode=True,
            uses_scroll_buttons=False,
            on={"currentChanged": self.show_index},
        )
        for name in self.names:
            self.bar.addTab(name)
        vbox(self.bar, (self.scroll, 1), margins=(0, 0, 0, 0), spacing=0, parent=self)
        self._least = least
        self.least_width = self._width_needed()
        self.setMinimumWidth(self.least_width)
        self.show_index(0)

    def _width_needed(self) -> int:
        need = max(
            max(self.stack.widget(i).minimumSizeHint().width() for i in range(self.stack.count())),
            self.bar.minimumSizeHint().width(),
        )
        return max(
            need + (self.scroll.verticalScrollBar().sizeHint().width() or 15) + 4, self._least
        )

    def refit(self) -> None:
        for layout in self.stack.findChildren(Qw.QLayout):
            layout.invalidate()
        if (need := self._width_needed()) > self.least_width:
            self.least_width = need
            self.setMinimumWidth(need)
            self.updateGeometry()

    def sizeHint(self) -> Qc.QSize:  # noqa: N802
        return Qc.QSize(self.least_width, super().sizeHint().height())

    def show_index(self, i: int) -> None:
        for k in range(self.stack.count()):
            p = Qw.QSizePolicy.Policy.Preferred if k == i else Qw.QSizePolicy.Policy.Ignored
            self.stack.widget(k).setSizePolicy(p, p)
        self.stack.setCurrentIndex(i)
        self.stack.adjustSize()
        self.stack.updateGeometry()
        if self.bar.currentIndex() != i:
            self.bar.blockSignals(True)
            self.bar.setCurrentIndex(i)
            self.bar.blockSignals(False)
        self.scroll.verticalScrollBar().setValue(0)

    def show_page(self, name: str) -> None:
        self.show_index(self.names.index(name))
