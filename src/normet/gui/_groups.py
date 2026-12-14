"""Tabular editor for meteorological decomposition variable groups."""

from __future__ import annotations

from PySide6 import QtCore as Qc
from PySide6 import QtGui as Qg
from PySide6 import QtWidgets as Qw

from normet.viz import style as S

from ._lists import parse_groups
from ._widgets import cfg, hbox, hint_label, make_btn, vbox

PRESETS: dict[str, tuple[str, ...]] = {
    "Wind": ("ws", "wd", "u10", "v10", "u", "v", "wind", "ws_era5", "wd_era5", "wspd", "wdir"),
    "Temperature and humidity": (
        "t2m",
        "temp",
        "d2m",
        "rh",
        "rh2m",
        "temp_era5",
        "temperature",
        "humidity",
        "q",
        "dewpoint",
    ),
    "Boundary layer and pressure": ("blh", "pblh", "sp", "msl", "pressure", "atmos_pres", "slp"),
    "Sky and rain": ("tcc", "ssrd", "tp", "cloud", "radiation", "rain", "precip", "precipitation"),
}
ALONE = ""


def _from_start(box: Qw.QComboBox) -> None:
    if (edit := box.lineEdit()) is not None and not edit.hasFocus():
        edit.setCursorPosition(0)
    box.setToolTip(box.currentText())


def suggested_group(name: str) -> str:
    key = name.lower()
    return next((g for g, members in PRESETS.items() if key in members), ALONE)


class GroupEditor(Qw.QWidget):
    """Variable-to-group table editor with ``text()``/``setText()`` compatibility."""

    def __init__(self, parent: Qw.QWidget | None = None) -> None:
        super().__init__(parent)
        self._variables: list[str] = []
        self._groups: dict[str, str] = {}
        self.table = t = cfg(
            Qw.QTableWidget(0, 2),
            horizontal_header_labels=["Variable", "Group"],
            selection_mode=Qw.QAbstractItemView.SelectionMode.NoSelection,
            edit_triggers=Qw.QAbstractItemView.EditTrigger.NoEditTriggers,
            minimum_height=120,
            maximum_height=220,
            tool_tip="Each meteorological variable the model was trained on, and the group its contribution is counted in: pick one, type a name of your own, or leave it empty for a contribution of its own.",
        )
        t.verticalHeader().setVisible(False)
        for col in (0, 1):
            t.horizontalHeader().setSectionResizeMode(
                col, Qw.QHeaderView.ResizeMode.ResizeToContents
            )
        self.suggest_btn = make_btn(
            "Suggest groups",
            self.suggest,
            tip="Put each recognised variable in its group: wind; temperature and humidity; boundary layer and pressure; sky and rain.",
        )
        self.clear_btn = make_btn(
            "Each alone", self.clear, tip="No groups: each variable a contribution of its own."
        )
        self.summary = hint_label("Train a model to group its meteorological variables.")
        vbox(
            t,
            hbox(self.suggest_btn, self.clear_btn, margins=(0, 0, 0, 0)),
            self.summary,
            margins=(0, 0, 0, 0),
            parent=self,
        )

    def set_variables(self, names: list[str]) -> None:
        self._variables = list(names)
        self.table.setRowCount(len(names))
        for r, name in enumerate(names):
            item = Qw.QTableWidgetItem(name)
            item.setFlags(Qc.Qt.ItemFlag.ItemIsEnabled)
            self.table.setItem(r, 0, item)
            box = cfg(Qw.QComboBox(), editable=True)
            box.addItems([ALONE, *PRESETS])
            box.setCurrentText(self._groups.get(name, ALONE))
            _from_start(box)
            box.currentTextChanged.connect(
                lambda text, name=name, box=box: (self._chosen(name, text), _from_start(box))
            )
            self.table.setCellWidget(r, 1, box)
        self._paint()
        self.updateGeometry()

    def minimumSizeHint(self) -> Qc.QSize:  # noqa: N802
        hint, t = super().minimumSizeHint(), self.table
        names = max(t.sizeHintForColumn(0), t.horizontalHeader().sectionSizeHint(0))
        probe = cfg(
            Qw.QComboBox(),
            editable=True,
            size_adjust_policy=Qw.QComboBox.SizeAdjustPolicy.AdjustToContents,
        )
        probe.addItems([*PRESETS, *self._groups.values()])
        return Qc.QSize(
            max(
                hint.width(),
                names
                + probe.sizeHint().width()
                + t.verticalScrollBar().sizeHint().width()
                + 2 * t.frameWidth(),
            ),
            hint.height(),
        )

    def _chosen(self, name: str, group: str) -> None:
        if g := group.strip():
            self._groups[name] = g
        else:
            self._groups.pop(name, None)
        self._paint()

    def _box(self, row: int) -> Qw.QComboBox:
        box = self.table.cellWidget(row, 1)
        assert isinstance(box, Qw.QComboBox)
        return box

    def suggest(self) -> None:
        for r, name in enumerate(self._variables):
            self._box(r).setCurrentText(suggested_group(name))

    def clear(self) -> None:
        self._groups = {}
        for r in range(len(self._variables)):
            self._box(r).setCurrentText(ALONE)
        self._paint()

    def _in_groups(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for name in self._variables + [v for v in self._groups if v not in self._variables]:
            if g := self._groups.get(name):
                out.setdefault(g, []).append(name)
        return out

    def _paint(self) -> None:
        groups = list(self._in_groups())
        for r, name in enumerate(self._variables):
            g = self._groups.get(name)
            colour = (
                Qg.QColor(S.PALETTE[groups.index(g) % len(S.PALETTE)])
                if g
                else Qg.QColor(0, 0, 0, 0)
            )
            if g:
                colour.setAlpha(60)
            if (item := self.table.item(r, 0)) is not None:
                item.setBackground(colour)
        if not self._variables:
            self.summary.setText("Train a model to group its meteorological variables.")
        elif not groups:
            self.summary.setText("No groups: each variable a contribution of its own.")
        else:
            alone = [v for v in self._variables if v not in self._groups]
            self.summary.setText(
                f"{len(groups) + len(alone)} contributions: {len(groups)} group(s)"
                + (f" and {len(alone)} variable(s) alone" if alone else "")
                + "."
            )

    def text(self) -> str:
        return "; ".join(f"{g}: {', '.join(v)}" for g, v in self._in_groups().items())

    def setText(self, text: str) -> None:  # noqa: N802
        self._groups = {}
        for part in filter(None, (p.strip() for p in (text or "").split(";"))):
            name, _, members = part.partition(":")
            for m in members.split(","):
                if m.strip() and name.strip():
                    self._groups[m.strip()] = name.strip()
        self.set_variables(self._variables)

    def groups(self, variables: list[str]) -> dict[str, list[str]] | None:
        if not (parsed := parse_groups(self.text(), variables)):
            return None
        grouped = {v for members in parsed.values() for v in members}
        for v in variables:
            if v not in grouped:
                parsed[v] = [v]
        return parsed
