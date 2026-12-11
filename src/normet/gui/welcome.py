"""Welcome landing screen shown on the Data tab before any table is opened."""

from __future__ import annotations

import datetime as _dt
import os
from collections.abc import Callable, Sequence

from PySide6 import QtCore as Qc
from PySide6 import QtGui as Qg
from PySide6 import QtWidgets as Qw

from . import uilang
from ._widgets import FlowLayout, WrappedLabel, app_icon_path, cfg, hbox, vbox

RECENT_SHOWN, CARD_WIDTH = 5, 288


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
        cfg(self, object_name="welcomeCard", fixed_width=CARD_WIDTH)
        self._lay = vbox(
            cfg(Qw.QLabel(title), object_name="welcomeCardTitle"),
            6,
            None,
            margins=(12, 14, 12, 14),
            spacing=2,
            parent=self,
        )
        self.rows: list[tuple[Qw.QPushButton, Qw.QLabel]] = []

    def add(
        self, text: str, line: str, run: Callable[[], object], tip: str = "", enabled: bool = True
    ) -> Qw.QPushButton:
        b = cfg(
            Qw.QPushButton(text),
            object_name="welcomeLink",
            flat=True,
            cursor=Qc.Qt.CursorShape.PointingHandCursor,
            tool_tip=tip or text,
            enabled=enabled,
            on={"clicked": lambda _=False: run()},
        )
        f = b.font()
        f.setWeight(Qg.QFont.Weight.DemiBold)
        b.setFont(f)
        inner = CARD_WIDTH - 24
        sub = cfg(
            WrappedLabel(line, target_width=inner, min_width=inner),
            object_name="welcomeSub",
            tool_tip=line,
            alignment=Qc.Qt.AlignmentFlag.AlignLeft | Qc.Qt.AlignmentFlag.AlignTop,
            fixed_width=inner,
        )
        n = self._lay.count() - 1
        self._lay.insertWidget(n, b)
        self._lay.insertWidget(n + 1, sub)
        self._lay.insertSpacing(n + 2, 8)
        uilang.set_elided(b, text, inner - 18)
        self.rows.append((b, sub))
        return b


class Welcome(Qw.QWidget):
    """Welcome view with primary buttons and dynamic example/recent/studio cards."""

    def __init__(self, actions: dict[str, Callable[..., object]], parent: Qw.QWidget | None = None):
        super().__init__(parent)
        self._actions, self.cards = actions, {}
        hero_items: list[object] = []
        pix = Qg.QPixmap(app_icon_path())
        if not pix.isNull():
            r = self.devicePixelRatioF()
            pix = pix.scaled(
                round(52 * r),
                round(52 * r),
                Qc.Qt.AspectRatioMode.KeepAspectRatio,
                Qc.Qt.TransformationMode.SmoothTransformation,
            )
            pix.setDevicePixelRatio(r)
            hero_items += [
                cfg(Qw.QLabel(), pixmap=pix, alignment=Qc.Qt.AlignmentFlag.AlignCenter),
                8,
            ]
        title = cfg(
            Qw.QLabel("Start with a time series"),
            object_name="welcomeTitle",
            alignment=Qc.Qt.AlignmentFlag.AlignCenter,
        )
        said = cfg(
            _Paragraph(
                "Open a table of times, a pollutant and its meteorology — CSV, Excel, Parquet and more — or drop one onto the window; or start from an example below."
            ),
            object_name="welcomeLead",
            word_wrap=True,
            alignment=Qc.Qt.AlignmentFlag.AlignCenter,
        )
        said.setMinimumHeight(said.heightForWidth(_Paragraph.WIDEST))
        self._said = said
        self.open_btn = cfg(
            Qw.QPushButton("Open Data…"),
            props={"variant": "primary"},
            on={"clicked": lambda: actions["open_csv"]()},
        )
        btns: list[Qw.QWidget] = [self.open_btn]
        if "assistant" in actions:
            self.ask_btn = cfg(
                Qw.QPushButton("Ask the Assistant"),
                style_sheet="padding: 7px 14px; border-radius: 7px;",
                on={"clicked": lambda: actions["assistant"]()},
            )
            btns.append(self.ask_btn)
        self._cards_host = _CardsHost()
        self._row = FlowLayout(self._cards_host, spacing=12)
        self._row.setContentsMargins(0, 0, 0, 0)
        outer = vbox(
            None,
            *hero_items,
            title,
            4,
            (said, 0, Qc.Qt.AlignmentFlag.AlignHCenter),
            12,
            hbox(None, *btns, None, spacing=10),
            24,
            (self._cards_host, 0, Qc.Qt.AlignmentFlag.AlignHCenter),
            margins=(16, 16, 16, 16),
            parent=self,
        )
        outer.addStretch(2)

    def resizeEvent(self, event) -> None:  # noqa: N802
        m = self.layout().contentsMargins()
        self._said.setMinimumHeight(
            self._said.heightForWidth(
                max(
                    _Paragraph.NARROWEST,
                    min(_Paragraph.WIDEST, event.size().width() - m.left() - m.right()),
                )
            )
        )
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
            card.add(
                ex.title,
                ex.description.split(":")[0].rstrip("."),
                lambda key=ex.key: a["load_example"](key),
                tip=ex.description,
            )
        card.add(
            "Synthetic control",
            "A weekly panel of units, one treated",
            a["scm_example"],
            tip="Opens the SCM Studio with its example panel loaded.",
        )
        self.cards["examples"] = card
        if recent:
            rc = Card("Recent tables")
            for p in recent[:RECENT_SHOWN]:
                rc.add(
                    os.path.basename(p),
                    file_line(p),
                    lambda p=p: a["open_path"](p),
                    tip=p,
                    enabled=os.path.exists(p),
                )
            self.cards["recent"] = rc
        dc = Card("Get data")
        dc.add(
            "Air quality + meteorology",
            "Six UK networks, the EEA (Europe) or OpenAQ (world), with ERA5",
            a["data_studio"],
        )
        dc.add(
            "Transport predictors",
            "HYSPLIT back-trajectories joined onto your table",
            a["transport_studio"],
        )
        self.cards["data"] = dc
        for c in self.cards.values():
            self._row.addWidget(c)
        self._row.invalidate()
        self._cards_host.wanted = min(
            len(self.cards) * CARD_WIDTH + (len(self.cards) - 1) * 12, 3 * CARD_WIDTH + 24
        )
        self._cards_host.updateGeometry()
