"""Welcome landing screen shown on the Data tab before any table is opened."""

from __future__ import annotations

import datetime as _dt
import os
from collections.abc import Callable, Sequence

from PySide6 import QtCore as Qc
from PySide6 import QtWidgets as Qw

from . import uilang
from ._widgets import FlowLayout, cfg, hbox, vbox

RECENT_SHOWN, CARD_WIDTH = 5, 270

def _size(n: float) -> str:
    for unit in ("bytes", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "bytes" else f"{n:.1f} {unit}"
        n /= 1024
    return ""

def file_line(path: str) -> str:
    """Format a table's parent folder, size, and mtime."""
    try:
        st = os.stat(path)
    except OSError:
        return os.path.dirname(path)
    return f"{os.path.basename(os.path.dirname(path))} · {_size(st.st_size)} · {_dt.date.fromtimestamp(st.st_mtime).isoformat()}"

class _Paragraph(Qw.QLabel):
    WIDEST, NARROWEST = 520, 240

    def sizeHint(self) -> Qc.QSize:  # noqa: N802
        return Qc.QSize(self.WIDEST, self.heightForWidth(self.WIDEST))

    def minimumSizeHint(self) -> Qc.QSize:  # noqa: N802
        return Qc.QSize(self.NARROWEST, super().minimumSizeHint().height())

class _CardsHost(Qw.QWidget):
    wanted = 0

    def sizeHint(self) -> Qc.QSize:  # noqa: N802
        w = max(self.wanted, self.minimumSizeHint().width())
        return Qc.QSize(w, self.heightForWidth(w))

class Card(Qw.QFrame):
    """Titled action card containing elided link rows with two-line captions."""

    def __init__(self, title: str, parent: Qw.QWidget | None = None) -> None:
        super().__init__(parent)
        cfg(self, object_name="welcomeCard", style_sheet="#welcomeCard { border: 1px solid palette(mid); border-radius: 10px; background: palette(base); }", fixed_width=CARD_WIDTH)
        self._lay = vbox(cfg(Qw.QLabel(title), style_sheet="font-weight: 600; font-size: 14px;"), 4, None, margins=(14, 12, 14, 12), spacing=2, parent=self)
        self.rows: list[tuple[Qw.QPushButton, Qw.QLabel]] = []

    def add(self, text: str, line: str, run: Callable[[], object], tip: str = "", enabled: bool = True) -> Qw.QPushButton:
        b = cfg(
            Qw.QPushButton(text), flat=True, cursor=Qc.Qt.CursorShape.PointingHandCursor, tool_tip=tip or text, enabled=enabled,
            style_sheet="QPushButton { text-align: left; padding: 2px 0; font-weight: 600; color: palette(text); } QPushButton:hover { text-decoration: underline; } QPushButton:disabled { color: palette(placeholder-text); font-weight: 400; }",
            on={"clicked": lambda _=False: run()},
        )
        inner = CARD_WIDTH - 28
        uilang.set_elided(b, text, inner)
        sub = cfg(Qw.QLabel(), style_sheet="color: palette(placeholder-text); font-size: 11px;", tool_tip=line, word_wrap=True, text=line, fixed_width=inner)
        sub.ensurePolished()
        sub.setFixedHeight(2 * sub.fontMetrics().lineSpacing())
        n = self._lay.count() - 1
        self._lay.insertWidget(n, b)
        self._lay.insertWidget(n + 1, sub)
        self._lay.insertSpacing(n + 2, 4)
        self.rows.append((b, sub))
        return b

class Welcome(Qw.QWidget):
    """Welcome view with primary buttons and dynamic example/recent/studio cards."""

    def __init__(self, actions: dict[str, Callable[..., object]], parent: Qw.QWidget | None = None):
        super().__init__(parent)
        self._actions, self.cards = actions, {}
        title = cfg(Qw.QLabel("Start with a time series"), style_sheet="font-size:18px; font-weight:600;", alignment=Qc.Qt.AlignmentFlag.AlignCenter)
        said = cfg(_Paragraph("Open a table of times, a pollutant and its meteorology — CSV, Excel, Parquet and more — or drop one onto the window; or start from an example below."), word_wrap=True, alignment=Qc.Qt.AlignmentFlag.AlignCenter)
        said.setMinimumHeight(said.heightForWidth(_Paragraph.WIDEST))
        self._said = said
        self.open_btn = cfg(Qw.QPushButton("Open Data…"), props={"variant": "primary"}, on={"clicked": lambda: actions["open_csv"]()})
        btns: list[Qw.QWidget] = [self.open_btn]
        if "assistant" in actions:
            self.ask_btn = cfg(Qw.QPushButton("Ask the Assistant"), style_sheet="padding:8px 16px;", on={"clicked": lambda: actions["assistant"]()})
            btns.append(self.ask_btn)
        self._cards_host = _CardsHost()
        self._row = FlowLayout(self._cards_host, spacing=12)
        self._row.setContentsMargins(0, 0, 0, 0)
        outer = vbox(None, title, (said, 0, Qc.Qt.AlignmentFlag.AlignHCenter), 8, hbox(None, *btns, None), 20, (self._cards_host, 0, Qc.Qt.AlignmentFlag.AlignHCenter), margins=(11, 11, 11, 11), parent=self)
        outer.addStretch(2)

    def resizeEvent(self, event) -> None:  # noqa: N802
        m = self.layout().contentsMargins()
        self._said.setMinimumHeight(self._said.heightForWidth(max(_Paragraph.NARROWEST, min(_Paragraph.WIDEST, event.size().width() - m.left() - m.right()))))
        super().resizeEvent(event)

    def refresh(self, recent: Sequence[str]) -> None:
        while self._row.count():
            if (w := self._row.takeAt(0).widget()) is not None:
                w.hide()
                w.deleteLater()
        a, self.cards = self._actions, {}
        from ._examples import EXAMPLES

        card = Card("Examples")
        for ex in EXAMPLES.values():
            card.add(ex.title, ex.description.split(":")[0].rstrip("."), lambda key=ex.key: a["load_example"](key), tip=ex.description)
        card.add("Synthetic control", "A weekly panel of units, one treated", a["scm_example"], tip="Opens the SCM Studio with its example panel loaded.")
        self.cards["examples"] = card
        if recent:
            rc = Card("Recent tables")
            for p in recent[:RECENT_SHOWN]:
                rc.add(os.path.basename(p), file_line(p), lambda p=p: a["open_path"](p), tip=p, enabled=os.path.exists(p))
            self.cards["recent"] = rc
        dc = Card("Get data")
        dc.add("Air quality + meteorology", "Six UK networks, the EEA (Europe) or OpenAQ (world), with ERA5", a["data_studio"])
        dc.add("Transport predictors", "HYSPLIT back-trajectories joined onto your table", a["transport_studio"])
        self.cards["data"] = dc
        for c in self.cards.values():
            self._row.addWidget(c)
        self._row.invalidate()
        self._cards_host.wanted = min(len(self.cards) * CARD_WIDTH + (len(self.cards) - 1) * 12, 3 * CARD_WIDTH + 24)
        self._cards_host.updateGeometry()
