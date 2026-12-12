"""Checkable QListWidget helpers and meteorological group string parser."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QListWidget, QListWidgetItem

ALL_TIP = "Tick every one; once all are ticked, untick every one."


def _checked_items(widget: QListWidget) -> list[str]:
    return [
        widget.item(i).text()
        for i in range(widget.count())
        if widget.item(i).checkState() == Qt.CheckState.Checked
    ]


def _fill_checklist(widget: QListWidget, names: list[str], checked: set[str]) -> None:
    widget.clear()
    for name in names:
        item = QListWidgetItem(name)
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        item.setCheckState(Qt.CheckState.Checked if name in checked else Qt.CheckState.Unchecked)
        widget.addItem(item)


def _set_all(widget: QListWidget, checked: bool) -> None:
    state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
    for i in range(widget.count()):
        widget.item(i).setCheckState(state)


def _toggle_all(widget: QListWidget) -> None:
    _set_all(
        widget,
        not (
            widget.count() > 0
            and all(
                widget.item(i).checkState() == Qt.CheckState.Checked for i in range(widget.count())
            )
        ),
    )


def parse_groups(text: str, variables: list[str]) -> dict[str, list[str]] | None:
    """Parse ``"group: v1, v2; ..."`` into a validated dict, or None when empty."""
    if not (text := text.strip()):
        return None
    groups: dict[str, list[str]] = {}
    for part in filter(None, (p.strip() for p in text.split(";"))):
        name, colon, members = part.partition(":")
        if not colon or not (name := name.strip()):
            raise ValueError(f"write each group as name: var, var — not {part!r}")
        names = [m.strip() for m in members.split(",") if m.strip()]
        if unknown := [m for m in names if m not in variables]:
            raise ValueError(
                f"{', '.join(unknown)} not among the variables trained on ({', '.join(variables)})"
            )
        groups[name] = names
    return groups
