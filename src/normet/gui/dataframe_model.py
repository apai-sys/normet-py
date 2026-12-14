"""Read-only Qt table model over a pandas DataFrame preview."""

from __future__ import annotations

from typing import Any

import pandas as pd
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt


class DataFrameModel(QAbstractTableModel):
    """Expose up to ``max_rows`` rows of a DataFrame to a QTableView."""

    def __init__(self, df: pd.DataFrame | None = None, max_rows: int = 500) -> None:
        super().__init__()
        self._max_rows, self._df = max_rows, (pd.DataFrame() if df is None else df.head(max_rows))

    def set_dataframe(self, df: pd.DataFrame) -> None:
        self.beginResetModel()
        self._df = df.head(self._max_rows)
        self.endResetModel()

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: N802
        return 0 if parent.isValid() else len(self._df)

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: N802
        return 0 if parent.isValid() else self._df.shape[1]

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if not index.isValid() or role != Qt.ItemDataRole.DisplayRole:
            return None
        v = self._df.iat[index.row(), index.column()]
        return "" if pd.isna(v) else (f"{v:.4g}" if isinstance(v, float) else str(v))

    def headerData(
        self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole
    ) -> Any:  # noqa: N802
        return (
            None
            if role != Qt.ItemDataRole.DisplayRole
            else str(
                self._df.columns[section]
                if orientation == Qt.Orientation.Horizontal
                else self._df.index[section]
            )
        )
