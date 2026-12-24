"""The Data tab: overview (with row exclusions), cycles, wind roses/polar plots, and statistics."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from PySide6 import QtCore as Qc
from PySide6 import QtGui as Qg
from PySide6 import QtWidgets as Qw
from PySide6.QtWidgets import QMenu

from normet.viz import style as S

from ._widgets import (
    CanvasTab,
    NoWheelComboBox,
    cfg,
    fill_sortable,
    hbox,
    hint_style,
    make_btn,
    table_context_menu,
    vbox,
)
from .dataframe_model import DataFrameModel

PICK_HINT = "Drag across the plot, or click it, to list the rows of a span (Shift adds another); select rows in the list and right-click to leave them out."
_CLICK_PX, _NEAR_PX, PICKED_ROWS = 4, 10, 20_000
_SPAN = re.compile(r"^\s*(?P<a>[^.]+?)\s*(?:\.\.\s*(?P<b>.+?))?\s*$")
_EXCLUDED, _PICKED, _MISSING = "#8e8e93", S.MODELLED, "#d1d1d6"


def _adding(event: Any = None) -> bool:
    held = {str(k).lower() for k in (getattr(event, "modifiers", None) or ())} | {
        k for k in str(getattr(event, "key", None) or "").lower().split("+") if k
    }
    if held & {"shift", "ctrl", "control", "cmd", "super", "meta"}:
        return True
    keys = Qw.QApplication.keyboardModifiers()
    return any(
        keys & m
        for m in (
            Qc.Qt.KeyboardModifier.ShiftModifier,
            Qc.Qt.KeyboardModifier.ControlModifier,
            Qc.Qt.KeyboardModifier.MetaModifier,
        )
    )


def _naive(dates: pd.Series) -> pd.Series:
    d = pd.to_datetime(dates)
    return (
        d.dt.tz_localize(None) if hasattr(d, "dt") and getattr(d.dt, "tz", None) is not None else d
    )


def _date_only(text: str) -> bool:
    return bool(re.fullmatch(r"\s*\d{4}-\d{2}-\d{2}\s*", text))


def _merged(
    spans: list[tuple[pd.Timestamp, pd.Timestamp]],
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    out: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _stamp(t: pd.Timestamp) -> str:
    return t.strftime("%Y-%m-%d") if t == t.normalize() else t.strftime("%Y-%m-%d %H:%M")


def parse_exclusions(text: str | Sequence[str]) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Parse Exclude box lines ('start .. end' or single time) into merged naive timestamp spans."""
    out = []
    for line in text.splitlines() if isinstance(text, str) else list(text):
        if not (line := line.split("#", 1)[0].strip()):
            continue
        m = _SPAN.match(line)
        a, b = (
            (m.group("a") if m else line),
            ((m.group("b") if m else None) or (m.group("a") if m else line)),
        )
        try:
            start, end = pd.Timestamp(a.strip()), pd.Timestamp(b.strip())
        except (ValueError, TypeError):
            raise ValueError(f"not a time, nor 'start .. end': {line!r}") from None
        if _date_only(b):
            end = end + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        if end < start:
            start, end = end, start
        out.append((start.tz_localize(None), end.tz_localize(None)))
    return _merged(out)


def exclusion_lines(spans: Sequence[tuple[pd.Timestamp, pd.Timestamp]]) -> list[str]:
    """Format merged exclusion spans for the Exclude box; whole days are written as dates."""
    out = []
    for a, b in _merged(list(spans)):
        after = (b + pd.Timedelta(minutes=1)).floor("min")
        if a == a.normalize() and after == after.normalize():
            last = (after - pd.Timedelta(days=1)).normalize()
            out.append(_stamp(a) if last == a else f"{_stamp(a)} .. {_stamp(last)}")
        else:
            end = b.strftime("%Y-%m-%d %H:%M") if b == b.normalize() else _stamp(b)
            out.append(a.strftime("%Y-%m-%d %H:%M") if a == b else f"{_stamp(a)} .. {end}")
    return out


def excluded_mask(
    dates: pd.Series, spans: Sequence[tuple[pd.Timestamp, pd.Timestamp]]
) -> np.ndarray:
    d = _naive(dates)
    out = np.zeros(len(d), dtype=bool)
    for a, b in spans:
        out |= ((d >= a) & (d <= b)).to_numpy()
    return out


def put_back(whole: pd.DataFrame, kept: pd.DataFrame, left_out: np.ndarray) -> pd.DataFrame:
    """*whole* with the columns *kept* has made or changed.

    *kept* is *whole* without the rows of *left_out*, in the same order. Those rows took no
    part in what was made, so they hold missing values in its columns.
    """
    stay = np.flatnonzero(~np.asarray(left_out, dtype=bool))
    if len(kept) != len(stay):
        raise ValueError(f"{len(kept)} rows were made from {len(stay)}: they cannot be put back")
    out = whole.copy()
    for col in kept.columns:
        if col in whole.columns:
            before = whole[col].iloc[stay].reset_index(drop=True)
            if before.equals(kept[col].reset_index(drop=True)):
                continue
        out[col] = kept[col].set_axis(stay).reindex(range(len(whole))).to_numpy()
    return out


def _subtract(
    spans: list[tuple[pd.Timestamp, pd.Timestamp]], cut: tuple[pd.Timestamp, pd.Timestamp]
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    out = []
    for a, b in spans:
        if b < cut[0] or a > cut[1]:
            out.append((a, b))
            continue
        if a < cut[0]:
            out.append((a, cut[0] - pd.Timedelta(seconds=1)))
        if b >= (after := cut[1].floor("min") + pd.Timedelta(minutes=1)):
            out.append((after, b))
    return out


def _period_name(span: tuple[pd.Timestamp, pd.Timestamp], rule: str | None) -> str:
    a, b = span
    fmt = {"h": "%Y-%m-%d %H:00", "D": "%Y-%m-%d", "MS": "%Y-%m", "YS": "%Y"}.get(rule or "")
    return a.strftime(fmt) if fmt else f"{a:%Y-%m-%d} – {b:%Y-%m-%d}"


def _runs(dates: pd.Series, positions: np.ndarray) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    pos = np.unique(np.asarray(positions, dtype=int))
    if not len(pos):
        return []
    breaks, d = np.flatnonzero(np.diff(pos) > 1), _naive(dates)
    return [
        (d.iat[a], d.iat[b])
        for a, b in zip(np.r_[pos[0], pos[breaks + 1]], np.r_[pos[breaks], pos[-1]], strict=True)
    ]


class _RowsModel(DataFrameModel):
    def __init__(self, max_rows: int) -> None:
        super().__init__(max_rows=max_rows)
        self.left_out = np.zeros(0, dtype=bool)

    def data(self, index: Qc.QModelIndex, role: int = Qc.Qt.ItemDataRole.DisplayRole) -> Any:
        if role == Qc.Qt.ItemDataRole.ForegroundRole:
            return (
                Qg.QColor(_EXCLUDED)
                if index.isValid()
                and index.row() < len(self.left_out)
                and self.left_out[index.row()]
                else None
            )
        return super().data(index, role)


def _on_rows(
    spans: list[tuple[pd.Timestamp, pd.Timestamp]], dates: pd.Series
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    d, out = np.sort(_naive(dates).dropna().to_numpy()), []
    for a, b in spans:
        if len(inside := d[(d >= np.datetime64(a)) & (d <= np.datetime64(b))]):
            first, last = pd.Timestamp(inside[0]), pd.Timestamp(inside[-1])
            out.append((first, first) if first == last else (first, b))
    return out


def overview_figure(
    d: pd.DataFrame,
    variable: str,
    spans: Sequence[tuple[pd.Timestamp, pd.Timestamp]] = (),
    picked: Sequence[tuple[pd.Timestamp, pd.Timestamp]] = (),
) -> Any:
    """Scaled heatmap strips of all numeric columns above the selected variable series."""
    import matplotlib.pyplot as plt
    from matplotlib import dates as mdates

    cols = [c for c in d.columns if pd.api.types.is_numeric_dtype(d[c])]
    n = max(1, len(cols))
    fig = plt.figure(figsize=(8, 2.0 + min(3.6, 0.17 * n)), layout="constrained")
    gs = fig.add_gridspec(2, 1, height_ratios=[min(3.6, 0.17 * n) + 0.3, 1.4])
    ax_s = fig.add_subplot(gs[1])
    ax_h = fig.add_subplot(gs[0], sharex=ax_s)
    if len(d) and cols:
        vals = d[cols].to_numpy(dtype=float)
        lo, hi = np.nanmin(vals, axis=0), np.nanmax(vals, axis=0)
        scaled = (vals - lo) / np.where(hi > lo, hi - lo, 1.0)
        x = mdates.date2num(pd.DatetimeIndex(d.index).to_pydatetime())
        cmap = plt.get_cmap("viridis").copy()
        cmap.set_bad(_MISSING)
        ax_h.imshow(
            np.ma.masked_invalid(scaled.T),
            aspect="auto",
            interpolation="nearest",
            cmap=cmap,
            extent=(x[0], x[-1] if len(x) > 1 else x[0] + 1, n - 0.5, -0.5),
        )
        ax_h.set_yticks(range(n), [S.formula(c) for c in cols])
        ax_h.tick_params(axis="y", labelsize=S.SMALL_SIZE, length=0)
        ax_h.tick_params(axis="x", labelbottom=False)
        ax_h.set_title("Every variable, each scaled to its own range (grey: missing)", loc="left")
    if variable in d.columns:
        S.line(
            ax_s, d.index, d[variable].values, lw=0.5 if len(d) > 1500 else 0.9, color=S.OBSERVED
        )
        ax_s.set_ylabel(S.formula(variable))
    for group, kw_line, kw_span in (
        (
            spans,
            {"color": _EXCLUDED, "alpha": 0.8, "lw": 1.2, "zorder": 3},
            {"color": _EXCLUDED, "alpha": 0.45, "lw": 0, "zorder": 3},
        ),
        (
            picked,
            {"color": _PICKED, "alpha": 0.8, "lw": 1.2, "zorder": 4},
            {"facecolor": _PICKED, "edgecolor": _PICKED, "alpha": 0.25, "lw": 1, "zorder": 4},
        ),
    ):
        for a, b in group:
            for ax in (ax_h, ax_s):
                ax.axvline(a, **kw_line) if a == b else ax.axvspan(a, b, **kw_span)
    if isinstance(d.index, pd.DatetimeIndex):
        S.format_time_axis(ax_s)
        if len(d):
            ax_s.set_xlim(d.index.min(), d.index.max())
    ax_s.margins(x=0)
    S.grid(ax_s)
    return fig


class DataTab(Qw.QWidget):
    """Data tab pages: Overview (with exclusions), Cycles, Wind, and Statistics."""

    exclusionsChanged = Qc.Signal(object)

    def __init__(self, parent: Qw.QWidget | None = None) -> None:
        super().__init__(parent)
        self.pages = cfg(
            Qw.QTabWidget(), documentMode=True, on={"currentChanged": lambda _i: self._draw_page()}
        )
        vbox((self.pages, 1), parent=self, margins=(0, 0, 0, 0))
        self.df = self.kept = self._press = None
        self.target, self._n_picked = "", 0
        self.spans: list[tuple[pd.Timestamp, pd.Timestamp]] = []
        self.picked: list[tuple[pd.Timestamp, pd.Timestamp]] = []
        self._band: list[Any] = []
        self._drawn_frame: dict[str, Any] = {}

        ov = Qw.QWidget()
        self.overview = CanvasTab("The table at a glance appears here once data is loaded.")
        self.var_combo = cfg(
            NoWheelComboBox(),
            toolTip="The variable drawn below the strips, as measured.",
            on={"currentTextChanged": lambda _t: self.draw_overview()},
        )
        lead = Qw.QWidget(self)
        hbox(Qw.QLabel("Time series of"), self.var_combo, parent=lead)
        self.exclude_btn = make_btn(
            "Exclude picked",
            self.exclude_picked,
            tip="Leave the rows selected in the list -- or, with none selected, every row picked -- out of every step (training, normalisation, ...): they are written to the Exclude box.",
        )
        self.restore_btn = make_btn(
            "Restore picked",
            self.restore_picked,
            tip="Put the rows selected in the list -- or, with none selected, every row picked -- back, where they are left out.",
        )
        self.clear_btn = make_btn(
            "Clear pick", self.clear_pick, tip="Pick nothing (Escape on the plot)."
        )
        buttons = Qw.QWidget(self)
        hbox(self.exclude_btn, self.restore_btn, self.clear_btn, parent=buttons)
        box = Qw.QWidget(self)
        self.exclude_box = eb = Qw.QPlainTextEdit()
        edge = 2 * eb.frameWidth() + eb.document().documentMargin()
        cfg(
            eb,
            objectName="exclude_box",
            placeholderText="Rows left out, a span a line",
            maximumHeight=2 * eb.fontMetrics().lineSpacing() + round(edge),
            lineWrapMode=Qw.QPlainTextEdit.LineWrapMode.WidgetWidth,
            wordWrapMode=Qg.QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere,
            horizontalScrollBarPolicy=Qc.Qt.ScrollBarPolicy.ScrollBarAlwaysOff,
            toolTip="Rows left out of every step, a line each: 2020-03-23 .. 2020-04-05, or one date",
            minimumWidth=160,
            maximumWidth=180,
        )
        self.apply_btn = make_btn(
            "Apply", self.apply_box, tip="Leave out the rows the box names (as edited by hand)."
        )
        hbox(
            (eb, 1),
            (self.apply_btn, 0, Qc.Qt.AlignmentFlag.AlignTop),
            parent=box,
            margins=(0, 0, 0, 0),
        )
        self.overview.bar_lead, self.overview.bar_tail, self.overview.bar_top = (
            lead,
            [buttons, box],
            [box],
        )
        for w in (lead, buttons, box):
            w.hide()

        self.pick_info = cfg(
            Qw.QLabel(PICK_HINT),
            wordWrap=True,
            sizePolicy=(Qw.QSizePolicy.Policy.Ignored, Qw.QSizePolicy.Policy.Preferred),
        )
        self.pick_info.setMaximumHeight(2 * self.pick_info.fontMetrics().lineSpacing() + 4)
        self.hover = cfg(
            Qw.QLabel(""),
            styleSheet=hint_style(),
            alignment=Qc.Qt.AlignmentFlag.AlignRight | Qc.Qt.AlignmentFlag.AlignTop,
        )
        plot = cfg(Qw.QWidget(), minimumHeight=360)
        vbox(
            (self.overview, 1),
            hbox(
                (self.pick_info, 1),
                (self.hover, 0, Qc.Qt.AlignmentFlag.AlignTop),
                margins=(0, 0, 0, 0),
            ),
            parent=plot,
            margins=(0, 0, 0, 0),
        )

        self.rows_model = _RowsModel(max_rows=PICKED_ROWS)
        self.rows_view = rv = cfg(
            Qw.QTableView(),
            model=self.rows_model,
            alternatingRowColors=True,
            selectionBehavior=Qw.QAbstractItemView.SelectionBehavior.SelectRows,
            selectionMode=Qw.QAbstractItemView.SelectionMode.ExtendedSelection,
            contextMenuPolicy=Qc.Qt.ContextMenuPolicy.CustomContextMenu,
            on={"customContextMenuRequested": self._rows_menu},
        )
        header = cfg(
            rv.verticalHeader(),
            contextMenuPolicy=Qc.Qt.ContextMenuPolicy.CustomContextMenu,
            on={"customContextMenuRequested": lambda pos: self._rows_menu(pos, header)},
        )
        rv.selectionModel().selectionChanged.connect(lambda *_: self._sync_buttons())
        self.rows_panel = rows = cfg(Qw.QWidget(), minimumHeight=120, visible=False)
        vbox((rv, 1), parent=rows, margins=(0, 0, 0, 0))
        self._listed = np.zeros(0, dtype=int)
        self._split = split = cfg(
            Qw.QSplitter(Qc.Qt.Orientation.Vertical), childrenCollapsible=False
        )
        for i, (w, s) in enumerate(((plot, 3), (rows, 2))):
            split.addWidget(w)
            split.setStretchFactor(i, s)
        vbox((split, 1), parent=ov, margins=(0, 4, 0, 0))
        self.pages.addTab(ov, "Overview")

        self.cycle_combo, self.cycles = self._add_canvas_page(
            "Cycles",
            "Cycles of",
            "A variable's diurnal, weekly and seasonal cycles.",
            self.draw_cycles,
        )
        self.wind_combo, self.wind = self._add_canvas_page(
            "Wind",
            "Pollutant",
            "The wind rose, the pollution rose and the polar plot.",
            self.draw_wind,
        )

        st = Qw.QWidget()
        self.stats = cfg(
            Qw.QTableWidget(),
            editTriggers=Qw.QTableWidget.EditTrigger.NoEditTriggers,
            contextMenuPolicy=Qc.Qt.ContextMenuPolicy.CustomContextMenu,
            on={"customContextMenuRequested": table_context_menu},
        )
        self.stats.verticalHeader().setVisible(False)
        self.stats_note = Qw.QLabel("")
        vbox((self.stats, 1), self.stats_note, parent=st, margins=(0, 4, 0, 0))
        self.pages.addTab(st, "Statistics")
        self._sync_buttons()

    def _add_canvas_page(
        self, title: str, label: str, placeholder: str, slot: Any
    ) -> tuple[NoWheelComboBox, CanvasTab]:
        page = Qw.QWidget()
        combo = cfg(NoWheelComboBox(), on={"currentTextChanged": lambda _t: slot()})
        canvas = CanvasTab(placeholder)
        vbox(hbox(Qw.QLabel(label), combo, None), (canvas, 1), parent=page, margins=(0, 4, 0, 0))
        self.pages.addTab(page, title)
        return combo, canvas

    def set_data(
        self,
        df: pd.DataFrame,
        kept: pd.DataFrame,
        target: str,
        spans: Sequence[tuple[pd.Timestamp, pd.Timestamp]] = (),
    ) -> None:
        fresh = df is not self.df or target != self.target
        self.df, self.kept, self.target, self.spans = df, kept, target, list(spans)
        if fresh:
            self.picked = []
            cfg(self.pick_info, text=PICK_HINT, toolTip="")
        self._show_picked_rows()
        self.exclude_box.setPlainText("\n".join(exclusion_lines(self.spans)))
        numeric = [
            str(c) for c in df.columns if c != "date" and pd.api.types.is_numeric_dtype(df[c])
        ]
        first = target if target in numeric else (numeric[0] if numeric else "")
        for combo in (self.var_combo, self.cycle_combo, self.wind_combo):
            was = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(numeric)
            combo.setCurrentText(was if was in numeric and not fresh else first)
            combo.blockSignals(False)
        self._drawn: set[int] = set()
        self._draw_page()
        self._sync_buttons()

    def _framed(self, df: pd.DataFrame | None) -> pd.DataFrame | None:
        if df is None or "date" not in df.columns:
            return df
        d = df.set_index("date")
        return d[d.index.notna()]

    def _draw_page(self) -> None:
        i = self.pages.currentIndex()
        if self.df is None or i in getattr(self, "_drawn", set()):
            return
        self._drawn.add(i)
        (self.draw_overview, self.draw_cycles, self.draw_wind, self.draw_stats)[i]()

    def redraw(self) -> None:
        self._drawn = set()
        self._draw_page()

    def draw_overview(self) -> None:
        if (d := self._framed(self.df)) is None:
            return
        variable, whole = self.var_combo.currentText() or self.target, d.select_dtypes("number")

        def render(frame: pd.DataFrame) -> Any:
            fig = overview_figure(frame, variable, self.spans, self.picked)
            from matplotlib import dates as mdates

            bins = (
                pd.Series(whole.index, index=whole.index)
                .resample(self.overview.rule)
                .agg(["min", "max"])
                .reindex(frame.index)
                if self.overview.rule is not None and len(whole)
                else None
            )
            self._drawn_frame = {
                "frame": frame,
                "x": mdates.date2num(pd.DatetimeIndex(frame.index).to_pydatetime())
                if len(frame)
                else np.zeros(0),
                "columns": [c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c])],
                "variable": variable,
                "bins": bins,
            }
            Qc.QTimer.singleShot(0, self, self._attach_pick)
            return fig

        self.overview.show_timeseries(render, whole)

    def _attach_pick(self) -> None:
        from shiboken6 import isValid

        canvas = getattr(self.overview, "canvas", None)
        if canvas is None or not isValid(canvas) or getattr(self, "_events_on", None) is canvas:
            return
        self._events_on, self._press, self._band = canvas, None, []
        toolbar = getattr(canvas, "toolbar", None)
        label = getattr(toolbar, "locLabel", None)
        if toolbar is not None and label is not None and isValid(toolbar):
            for action in toolbar.actions():
                if toolbar.widgetForAction(action) is label:
                    action.setVisible(False)
        canvas.setFocusPolicy(Qc.Qt.FocusPolicy.ClickFocus)
        for name, fn in (
            ("button_press_event", self._on_press),
            ("motion_notify_event", self._on_motion),
            ("button_release_event", self._on_release),
            ("key_press_event", self._on_key),
            ("figure_leave_event", lambda _e: self.hover.setText("")),
        ):
            canvas.mpl_connect(name, fn)

    def _axes(self) -> tuple[Any, Any] | None:
        axes = (
            canvas.figure.axes
            if (canvas := getattr(self.overview, "canvas", None)) is not None
            else []
        )
        return (axes[0], axes[1]) if len(axes) >= 2 else None

    def _on_press(self, event: Any) -> None:
        axes, toolbar = self._axes(), getattr(event.canvas, "toolbar", None)
        busy = toolbar is not None and toolbar.mode
        if event.button == 3 and axes is not None and event.inaxes in axes and not busy:
            self._press = None
            self._plot_menu(event)
            return
        self._press = (
            (event.x, event.y, event.xdata, _adding(event))
            if (
                axes is not None
                and event.button == 1
                and event.inaxes in axes
                and event.xdata is not None
                and not busy
            )
            else None
        )

    def _on_motion(self, event: Any) -> None:
        if self._press is None:
            self._hover(event)
            return
        if (axes := self._axes()) is None or event.inaxes not in axes or event.xdata is None:
            return
        from matplotlib.patches import Rectangle
        from matplotlib.transforms import blended_transform_factory

        for artist in self._band:
            artist.remove()
        lo, hi = sorted((self._press[2], event.xdata))
        self._band = [
            ax.add_artist(
                Rectangle(
                    (lo, 0),
                    hi - lo,
                    1,
                    transform=blended_transform_factory(ax.transData, ax.transAxes),
                    facecolor=_PICKED,
                    alpha=0.2,
                    edgecolor=_PICKED,
                    lw=1,
                    ls="--",
                    zorder=6,
                )
            )
            for ax in axes
        ]
        self._press = (*self._press[:4], event.xdata)
        event.canvas.draw_idle()

    def _on_release(self, event: Any) -> None:
        if self._press is None:
            return
        px, py, x0, add = self._press[:4]
        x1, self._press = (self._press[4] if len(self._press) > 4 else x0), None
        for artist in self._band:
            artist.remove()
        self._band = []
        if event.xdata is not None and event.inaxes in (self._axes() or ()):
            x1 = event.xdata
        if np.hypot(event.x - px, event.y - py) < _CLICK_PX:
            if (i := self._point_at(event)) is not None:
                self._pick_point(i, add)
            return
        from matplotlib import dates as mdates

        lo, hi = sorted((x0, x1))
        self.pick(
            pd.Timestamp(mdates.num2date(lo)).tz_localize(None),
            pd.Timestamp(mdates.num2date(hi)).tz_localize(None),
            add=add,
        )

    def _plot_menu(self, event: Any) -> None:
        from matplotlib import dates as mdates

        t = pd.Timestamp(mdates.num2date(event.xdata)).tz_localize(None)
        if (
            not any(a <= t <= b for a, b in self.picked)
            and (i := self._point_at(event)) is not None
        ):
            self._pick_point(i, add=False)
        if not self.picked:
            return
        self.rows_view.clearSelection()
        menu = QMenu(self.overview)
        menu.addAction(f"Exclude {self._n_picked:,} picked rows", self.exclude_picked)
        menu.addAction(f"Restore {self._n_picked:,} picked rows", self.restore_picked).setEnabled(
            self._restorable(self.picked)
        )
        menu.addSeparator()
        menu.addAction("Clear pick", self.clear_pick)
        menu.exec(Qg.QCursor.pos())

    def _point_at(self, event: Any) -> int | None:
        drawn, axes = self._drawn_frame, self._axes()
        x = drawn.get("x")
        if x is None or not len(x) or axes is None or event.xdata is None:
            return None
        if event.inaxes is axes[0] and drawn["variable"] in drawn["frame"].columns:
            y = drawn["frame"][drawn["variable"]].to_numpy(dtype=float)
            if (ok := np.flatnonzero(np.isfinite(y))).size:
                xy = axes[0].transData.transform(np.column_stack([x[ok], y[ok]]))
                d = np.hypot(xy[:, 0] - event.x, xy[:, 1] - event.y)
                if d[k := int(np.argmin(d))] <= _NEAR_PX * (
                    getattr(event.canvas, "device_pixel_ratio", 1) or 1
                ):
                    return int(ok[k])
        return int(np.argmin(np.abs(x - event.xdata)))

    def _period(self, i: int) -> tuple[pd.Timestamp, pd.Timestamp] | None:
        drawn = self._drawn_frame
        if (bins := drawn.get("bins")) is None:
            t = pd.Timestamp(drawn["frame"].index[i])
            return (t, t)
        lo, hi = bins.iloc[i]
        return None if pd.isna(lo) else (pd.Timestamp(lo), pd.Timestamp(hi))

    def _pick_point(self, i: int, add: bool) -> None:
        if (span := self._period(i)) is None:
            return
        a, b = span[0].floor("min"), span[1].floor("min")
        if add and any(p0 <= a and b <= p1 for p0, p1 in self.picked):
            self.picked = _subtract(self.picked, (a, b))
            self._picked_changed()
            return
        self.pick(a, b, add=add)

    def _hover(self, event: Any) -> None:
        axes, drawn = self._axes(), self._drawn_frame
        if (
            axes is None
            or event.inaxes not in axes
            or not drawn
            or (i := self._point_at(event)) is None
        ):
            self.hover.setText("")
            return
        frame = drawn["frame"]
        column = (
            drawn["columns"][int(np.clip(round(event.ydata), 0, len(drawn["columns"]) - 1))]
            if event.inaxes is axes[1] and drawn["columns"]
            else drawn["variable"]
        )
        if column not in frame.columns:
            self.hover.setText("")
            return
        v = frame[column].iat[i]
        value, span = ("—" if pd.isna(v) else f"{float(v):.4g}"), self._period(i)
        if drawn.get("bins") is not None:
            self.hover.setText(
                ""
                if span is None
                else f"{_period_name(span, self.overview.rule)}: mean {column} = {value}"
            )
            return
        t = pd.Timestamp(frame.index[i])
        self.hover.setText(
            f"{_stamp(t)}: {column} = {value}{', left out' if any(a <= t <= b for a, b in self.spans) else ''}"
        )

    def pick(self, a: pd.Timestamp, b: pd.Timestamp, add: bool = False) -> None:
        span = (min(a, b).floor("min"), max(a, b).floor("min"))
        self.picked = _merged([*self.picked, span]) if add else [span]
        self._picked_changed()

    def _picked_changed(self) -> None:
        if not self.picked:
            self.clear_pick()
            return
        self._n_picked = self._show_picked_rows()
        self._sync_buttons()
        self.draw_overview()

    def _say_pick(self, rows: str) -> None:
        if len(self.picked) == 1:
            ((s0, s1),) = self.picked
            txt = f"Picked {_stamp(s0)} – {_stamp(s1)} ({rows})"
        else:
            lines = exclusion_lines(self.picked)
            txt = f"Picked {len(lines)} spans ({rows}): {'; '.join(lines[:3])}{f'; … {len(lines) - 3} more' if len(lines) > 3 else ''}"
        cfg(self.pick_info, text=txt, toolTip="\n".join(exclusion_lines(self.picked)))

    def _on_key(self, event: Any) -> None:
        if event.key == "escape" and self.picked:
            self.clear_pick()

    def _show_picked_rows(self) -> int:
        if self.df is None or not self.picked or "date" not in self.df.columns:
            self._listed = np.zeros(0, dtype=int)
            self.rows_panel.hide()
            return 0
        inside = excluded_mask(self.df["date"], self.picked)
        self._listed, rows = np.flatnonzero(inside), self.df[inside].copy()
        out = excluded_mask(rows["date"], self.spans)
        from .uilang import tr

        rows.insert(0, tr("Left out"), np.where(out, tr("yes"), ""))
        self.rows_model.left_out = out[:PICKED_ROWS]
        self.rows_model.set_dataframe(rows)
        self.rows_view.resizeColumnsToContents()
        shown = min(len(rows), PICKED_ROWS)
        self._say_pick(
            f"{len(rows):,} rows"
            + (f", {int(out.sum()):,} left out" if out.any() else "")
            + (f", the first {shown:,} listed" if shown < len(rows) else "")
        )
        if len(rows) and not self.rows_panel.isVisible():
            total = max(self._split.height(), 600)
            self._split.setSizes([total * 2 // 3, total - total * 2 // 3])
        self.rows_panel.setVisible(bool(len(rows)))
        self._sync_buttons()
        return len(rows)

    def selected_rows(self) -> np.ndarray:
        model = self.rows_view.selectionModel()
        picked = [
            r
            for r in (
                sorted({ix.row() for ix in model.selectedRows()}) if model is not None else []
            )
            if r < len(self._listed)
        ]
        return self._listed[picked] if picked else np.zeros(0, dtype=int)

    def _acted_on(self) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
        return (
            _runs(self.df["date"], sel)
            if len(sel := self.selected_rows()) and self.df is not None
            else list(self.picked)
        )

    def _rows_menu(self, pos: Any, where: Qw.QWidget | None = None) -> None:
        view, where = self.rows_view, where or self.rows_view.viewport()
        row = (
            view.verticalHeader().logicalIndexAt(pos)
            if where is view.verticalHeader()
            else view.indexAt(pos).row()
        )
        if row >= 0 and not view.selectionModel().isRowSelected(row, Qc.QModelIndex()):
            ix = self.rows_model.index(row, 0)
            view.selectionModel().select(
                ix,
                Qc.QItemSelectionModel.SelectionFlag.ClearAndSelect
                | Qc.QItemSelectionModel.SelectionFlag.Rows,
            )
            view.selectionModel().setCurrentIndex(ix, Qc.QItemSelectionModel.SelectionFlag.NoUpdate)
        n, menu = len(self.selected_rows()), QMenu(view)
        for text, enabled, slot in (
            (f"Exclude {n:,} selected rows", n > 0, self.exclude_picked),
            (
                f"Restore {n:,} selected rows",
                n > 0 and self._restorable(self._acted_on()),
                self.restore_picked,
            ),
        ):
            act = menu.addAction(text, slot)
            act.setEnabled(enabled)
        menu.addSeparator()
        menu.addAction("Select all", view.selectAll)
        menu.exec(where.mapToGlobal(pos))

    def clear_pick(self) -> None:
        self.picked, self._listed = [], np.zeros(0, dtype=int)
        self.rows_panel.hide()
        cfg(self.pick_info, text=PICK_HINT, toolTip="")
        self._sync_buttons()
        self.draw_overview()

    def exclude_picked(self) -> None:
        if spans := self._acted_on():
            self._apply([*self.spans, *spans])

    def restore_picked(self) -> None:
        spans = self.spans
        for cut in self._acted_on():
            spans = _subtract(spans, cut)
        if self.df is not None and "date" in self.df.columns:
            spans = [s for s in spans if s in self.spans] + _on_rows(
                [s for s in spans if s not in self.spans], self.df["date"]
            )
        self._apply(spans)

    def apply_box(self) -> None:
        try:
            spans = parse_exclusions(self.exclude_box.toPlainText())
        except ValueError as exc:
            Qw.QMessageBox.warning(self, "Exclude", str(exc))
            return
        self._apply(spans)

    def _apply(self, spans: list[tuple[pd.Timestamp, pd.Timestamp]]) -> None:
        self.spans = _merged(spans)
        self.exclude_box.setPlainText("\n".join(exclusion_lines(self.spans)))
        self._show_picked_rows()
        self._sync_buttons()
        self.exclusionsChanged.emit(exclusion_lines(self.spans))

    def _restorable(self, spans: Sequence[tuple[pd.Timestamp, pd.Timestamp]]) -> bool:
        return any(not (b < p0 or a > p1) for a, b in self.spans for p0, p1 in spans)

    def _sync_buttons(self) -> None:
        has = self.df is not None
        self.exclude_btn.setEnabled(has and bool(self.picked))
        self.restore_btn.setEnabled(has and self._restorable(self._acted_on()))
        self.clear_btn.setEnabled(bool(self.picked))
        self.apply_btn.setEnabled(has)

    def draw_cycles(self) -> None:
        d, var = self._framed(self.kept), self.cycle_combo.currentText()
        if d is None or not var or var not in d.columns:
            return
        from normet.viz.plotting import cycle_profiles, usable_cycles

        if not isinstance(d.index, pd.DatetimeIndex) or not usable_cycles(d.index):
            self.cycles.show_result(None, lines=["The record's time step shows no cycle."])
            return
        self.cycles.show_result(
            cycle_profiles(d[[var]], [var], ylabel=S.formula(var)),
            lines=[
                f"Mean {var} by the hour of the day, the day of the week and the month, each with its 95 % confidence interval -- over the rows kept."
            ],
        )

    def draw_wind(self) -> None:
        d, var = self._framed(self.kept), self.wind_combo.currentText()
        if d is None or not var:
            return
        from normet.viz.plotting import polar_plot, pollution_rose, wind_rose

        from .polar_window import wind_columns

        frame, ws, wd = wind_columns(d)
        if ws is None or wd is None:
            self.wind.show_result(
                None,
                lines=["The table has no wind speed and direction (ws and wd, or u10 and v10)."],
            )
            return
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(
            1, 3, subplot_kw={"projection": "polar"}, figsize=(12, 3.8), layout="constrained"
        )
        wind_rose(frame, ws_col=ws, wd_col=wd, ax=axes[0])
        if var in frame.columns and var not in (ws, wd):
            pollution_rose(frame, target=var, wd_col=wd, ax=axes[1])
            polar_plot(frame, target=var, ws_col=ws, wd_col=wd, ax=axes[2])
        else:
            for ax in axes[1:]:
                ax.set_axis_off()
        self.wind.show_result(
            fig,
            lines=[
                f"How often the wind blows from each direction (by speed); the same cut by {var}'s concentration; and {var}'s mean by wind direction and speed -- over the rows kept."
            ],
        )

    def draw_stats(self) -> None:
        if (d := self.kept) is None:
            return
        rows = []
        for c in d.columns:
            if c == "date":
                continue
            s = d[c]
            missing = 100.0 * s.isna().mean() if len(s) else 0.0
            if pd.api.types.is_numeric_dtype(s):
                q = s.quantile([0.25, 0.5, 0.75])
                vals = [s.mean(), s.std(), s.min(), q[0.25], q[0.5], q[0.75], s.max()]
                rows.append(
                    [str(c), f"{s.notna().sum():,}", f"{missing:.1f}%", *(f"{v:.4g}" for v in vals)]
                )
            else:
                rows.append([str(c), f"{s.notna().sum():,}", f"{missing:.1f}%", *[""] * 7])
        self.stats.clear()
        fill_sortable(
            self.stats,
            ["Column", "Values", "Missing", "Mean", "SD", "Min", "25%", "Median", "75%", "Max"],
            rows,
        )
        self.stats.horizontalHeader().setSectionResizeMode(
            Qw.QHeaderView.ResizeMode.ResizeToContents
        )
        left = 0 if self.df is None else len(self.df) - len(d)
        self.stats_note.setText(
            f"{len(d):,} rows kept"
            + (f"; {left:,} left out (Overview → Exclude)." if left else ".")
        )
