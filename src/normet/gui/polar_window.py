"""Analysis -> Polar Plot dialog: pollutant concentration binned by wind direction and speed."""

from __future__ import annotations

import numpy as np
import pandas as pd
from PySide6 import QtWidgets as Qw

from ._widgets import CanvasTab, hbox, make_combo, vbox

STATISTICS = (("Mean", "mean"), ("Median", "median"), ("95th percentile", "p95"), ("Max", "max"))
WS_NAMES = ("ws", "wind_speed", "windspeed", "ws10", "wspd")
WD_NAMES = ("wd", "wind_direction", "winddir", "wd10", "wdir")


def wind_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, str | None, str | None]:
    """Return ``(df, ws_col, wd_col)``, deriving ``ws``/``wd`` from ``u10``/``v10`` when absent."""
    lower = {str(c).lower(): c for c in df.columns}
    ws, wd = (
        next((lower[n] for n in WS_NAMES if n in lower), None),
        next((lower[n] for n in WD_NAMES if n in lower), None),
    )
    if ws is not None and wd is not None:
        return df, str(ws), str(wd)
    if "u10" in lower and "v10" in lower:
        u, v = df[lower["u10"]].astype(float), df[lower["v10"]].astype(float)
        df = df.copy()
        df["ws"], df["wd"] = np.hypot(u, v), (np.degrees(np.arctan2(-u, -v)) + 360.0) % 360.0
        return df, "ws", "wd"
    return df, None, None


class PolarWindow(Qw.QDialog):
    """Interactive polar plot dialog redrawn on variable/statistic/wind changes."""

    def __init__(self, df: pd.DataFrame, target: str | None = None, parent=None) -> None:  # noqa: ANN001
        super().__init__(parent)
        self.setWindowTitle("Normet — Polar plot")
        self.resize(760, 640)
        self.df, ws, wd = wind_columns(df)
        numeric = [str(c) for c in self.df.columns if pd.api.types.is_numeric_dtype(self.df[c])]
        self.var_combo = make_combo(
            numeric, current=target if target in numeric else None, on_change=self.redraw
        )
        self.stat_combo = make_combo([lbl for lbl, _ in STATISTICS], on_change=self.redraw)
        self.ws_combo = make_combo(numeric, current=ws, on_change=self.redraw)
        self.wd_combo = make_combo(numeric, current=wd, on_change=self.redraw)
        form = Qw.QFormLayout()
        form.addRow("Variable", self.var_combo)
        form.addRow("Statistic", self.stat_combo)
        form.addRow(
            "Wind",
            hbox(
                Qw.QLabel("Speed"),
                (self.ws_combo, 1),
                Qw.QLabel("Direction"),
                (self.wd_combo, 1),
                wrap=True,
            ),
        )
        self.tab = CanvasTab("Choose a variable and the wind columns.")
        vbox(form, (self.tab, 1), margins=(11, 11, 11, 11), parent=self)
        self.has_wind = ws is not None and wd is not None
        self.redraw()

    def statistic(self) -> str:
        return dict(STATISTICS)[self.stat_combo.currentText()]

    def redraw(self, *_args: object) -> None:
        from normet import polar_plot

        var, ws, wd = (c.currentText() for c in (self.var_combo, self.ws_combo, self.wd_combo))
        if not (var and ws and wd):
            self.tab.show_message("This table has no wind speed and direction to plot against.")
            return
        try:
            ax = polar_plot(self.df, target=var, ws_col=ws, wd_col=wd, statistic=self.statistic())
        except Exception as exc:  # noqa: BLE001
            self.tab.show_message(f"No polar plot: {exc}")
            return
        self.tab.show_result(
            ax,
            lines=[
                f"{self.stat_combo.currentText()} of {var} in bins of wind direction (10°) and speed ({ws}); rows missing any of the three left out."
            ],
        )
